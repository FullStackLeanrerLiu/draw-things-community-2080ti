import Foundation

/// pass48: 跨所有模型通用的显存门控（single source of truth）。
///
/// 旧实现的问题（pass48 勘察结论）：
/// 1. `ResidencyPolicy.streamingPreferred` 用**磁盘文件字节**（i4x 4.12GB）判断整块驻留，
///    但 ccv 加载量化 ckpt 后 f16 展开声明约 13.2GB（[PARAM-WARN]），会误判"放得下"。
/// 2. `KVLadder.resolveHonest` 的 KV 几何硬编码 qwen `layers=60/channels=3072`，且 Plan 主要
///    写 PipelineHint（advisory），与 UNetProtocol 真实 codec/offload/window 是两套决策。
/// 3. `DT_DIT_OFFLOAD_ALL=1` 一刀切强制全量逐层读盘，pass47 双参考 512/1024 暖请求被压到
///    72–75s；而 auto（不设该 env）文生图 512/768/1024 实测 12/21/32s。
/// 4. 请求时真实 free 显存（DeviceMemoryProbe）只在 KV 阶梯用，未进入统一的"权重+KV+workspace+
///    encoder 峰值+预留"总预算；跨 zimage/flux/edit/moss 的统一入口也未审计。
///
/// MemoryGate 在**请求级、采样前、已知全部输入**时一次性算出 `Decision`，写入 PipelineHint，
/// 由 UNetProtocol 在 DiT 加载时消费并真实驱动 codec / offload / 热层窗口。env 显式 override
/// 仅在用户明确设置时生效，默认走 auto 门控；`DT_MEM_GATE=0` 可整体回退旧分散逻辑（A/B 安全）。
public enum MemoryGate {

  /// 门控档位（单调降级，UNetProtocol 据此映射到具体分配策略）。
  public enum Tier: String, Sendable {
    /// 权重整块常驻（运行时展开后仍够），KV 原生 fp16，无逐层读盘。
    case resident
    /// int8 权重整块常驻（真 int8 编码或显式强制）。
    case residentInt8
    /// DiT 块级换出 + 前 N 个热 block 常驻（partial externalOnDemand）。
    case blockSwap
    /// 全量逐层 externalOnDemand（最稳、最慢，用于超大模型/极小卡）。
    case fullOffload
    /// 块级换出 + 按面积比缩小参考图分辨率（多参考大 KV，画质换显存，需显式 arm 才真正缩放）。
    case referenceScale
    /// 连最小工作集（当前层 + 压缩 KV + 采样 workspace）都超：请求前明确拒绝并给可执行建议。
    case reject
  }

  /// 跨模型 KV 几何。未知模型用保守上界（qwen 60 层 × 3072 hidden × K/V × fp16 ≈ 0.70MB/token），
  /// 宁可选保守档位（慢一点）也不低估 KV 导致 OOM。精确几何可由调用方按 modelVersion 注入。
  public struct KVGeometry: Sendable {
    /// 每 token 的 K+V 字节数（fp16 真实承载；sm75 融合反量化 kernel 未落地前不做 int8/int4 预算）。
    public var bytesPerTokenFp16: UInt64
    /// 参考图进入 DiT 前的空间降采样倍数（VAE 8× × patch 2 = 16；多数 MMDiT 一致）。
    public var referencePatch: Int
    public init(bytesPerTokenFp16: UInt64, referencePatch: Int = 16) {
      self.bytesPerTokenFp16 = bytesPerTokenFp16
      self.referencePatch = max(referencePatch, 1)
    }
    /// 保守通用上界：qwenImage2_1 精确值 60×3072×2(K,V)×2B = 737,280 B/token。
    public static let conservative = KVGeometry(bytesPerTokenFp16: 737_280)
  }

  /// 门控输入。全部为值类型，便于单测与跨模块传递。
  public struct Input: Sendable {
    /// DiT 权重 checkpoint 路径（可多个，如主模型 + LoRA 合并）。
    public var ditFilePaths: [String]
    public var outputWidth: Int
    public var outputHeight: Int
    /// 各参考图的**原生**像素尺寸（不是已缩放的）；纯文生图为空。
    public var referenceSizes: [(width: Int, height: Int)]
    /// 请求入口实时空闲显存（DeviceMemoryProbe.snapshot().freeBytes）；nil=用总量-预留静态估算。
    public var runtimeFreeBytes: UInt64?
    /// ccv 进程级硬闸（CCV_VRAM_HARD_MB）；nil=读环境变量/不额外限制。
    public var hardCapMB: Int?
    /// 跨模型 KV 几何；nil=保守上界。
    public var kvGeometry: KVGeometry?
    /// env 显式强制档位（DT_DIT_OFFLOAD_ALL / DT_DIT_RESIDENT_INT8）；nil=纯 auto。
    public var forceTier: Tier?
    /// 是否允许把 referenceScale 真正作用到参考张量（DT_KV_REF_SCALE_APPLY=1）；默认 false=仅建议。
    public var allowReferenceScaleApply: Bool
    /// DiT 阶段 encoder（文本/视觉塔）是否仍驻留（DT_ENCODER_RELEASE=0 时为 true）。
    public var encoderResident: Bool
    /// encoder 运行时峰值字节（encoderResident=true 时由调用方估算传入）。
    public var encoderResidentBytes: UInt64
    /// 日志标签（模型名/version）。
    public var modelLabel: String
    public init(
      ditFilePaths: [String], outputWidth: Int, outputHeight: Int,
      referenceSizes: [(width: Int, height: Int)] = [],
      runtimeFreeBytes: UInt64? = nil, hardCapMB: Int? = nil,
      kvGeometry: KVGeometry? = nil, forceTier: Tier? = nil,
      allowReferenceScaleApply: Bool = false, encoderResident: Bool = false,
      encoderResidentBytes: UInt64 = 0, modelLabel: String = ""
    ) {
      self.ditFilePaths = ditFilePaths
      self.outputWidth = outputWidth
      self.outputHeight = outputHeight
      self.referenceSizes = referenceSizes
      self.runtimeFreeBytes = runtimeFreeBytes
      self.hardCapMB = hardCapMB
      self.kvGeometry = kvGeometry
      self.forceTier = forceTier
      self.allowReferenceScaleApply = allowReferenceScaleApply
      self.encoderResident = encoderResident
      self.encoderResidentBytes = encoderResidentBytes
      self.modelLabel = modelLabel
    }
  }

  /// 门控决策（单一事实源）。UNetProtocol 只读本结构映射分配策略。
  public struct Decision: Sendable {
    public var tier: Tier
    /// DiT 权重运行时展开估算（全量，仅用于常驻档判断）。
    public var ditRuntimeBytes: UInt64
    /// 本档实际计划常驻的 DiT 权重字节（resident=全量；blockSwap=热窗口；fullOffload=当前层工作集）。
    public var ditResidentBytes: UInt64
    public var kvBytes: UInt64
    public var workspaceBytes: UInt64
    public var encoderPeakBytes: UInt64
    public var activationReserveBytes: UInt64
    public var totalDemandBytes: UInt64
    public var availableBytes: UInt64
    /// blockSwap/referenceScale 档的热层常驻层数（0=不保留热层/全换出）。
    public var windowLayers: Int
    /// 参考图缩放系数（<=1，只缩不放）；1=原生。
    public var referenceScale: Double
    /// 实际 KV 承载精度（sm75 融合 kernel 未落地前恒为 fp16）。
    public var effectivePrecision: String
    public var reasons: [String]
    public var recommendations: [String]
    public var envOverride: String
    public var fits: Bool
    /// 本档是否需要把参考缩放真正落到张量（allowReferenceScaleApply 且 scale<1）。
    public var referenceScaleArmed: Bool
  }

  /// 从环境变量解析显式强制档位。返回 nil 表示纯 auto（默认）。
  /// 优先级：DT_DIT_OFFLOAD_ALL=1（最保守，兼容 pass47 回归脚本）> DT_DIT_RESIDENT_INT8=1。
  public static func resolveForceTierFromEnv() -> Tier? {
    let env = ProcessInfo.processInfo.environment
    if env["DT_DIT_OFFLOAD_ALL"] == "1" { return .fullOffload }
    if env["DT_DIT_RESIDENT_INT8"] == "1" { return .residentInt8 }
    return nil
  }

  /// 门控总开关：DT_MEM_GATE=0 时调用方回退旧分散逻辑（A/B 安全）。默认开。
  public static var enabled: Bool {
    ProcessInfo.processInfo.environment["DT_MEM_GATE"] != "0"
  }

  /// 量化 ckpt 加载到 GPU 后的运行时权重占用保守估算。
  ///
  /// 磁盘文件是打包/量化形态，ccv 计算时按量化格式反量化/展开；实测（2080Ti 11GB，pass45-47）：
  /// i4x 4.12GB→f16 声明约 13.2GB（×3.2）、q6p 5.64GB→约 13.2GB（×2.35）、q8p 7.39GB→约 13.2GB
  /// （×1.8）、i8x 走 int8 rowwise 约 ×1.3（与 ResidencyPolicy.int8ResidentEstimateBytes 同口径）。
  /// 未知格式一律按保守 f16 展开上界 ×2.6：判错的代价是请求 abort，宁可降级到换出档。
  /// 加载后应以 ccv [PARAM-WARN] declared 真实声明回写校正（后续反馈闭环），本估算只用于加载前决策。
  public static func runtimeWeightEstimate(_ path: String) -> UInt64 {
    let disk = ResidencyPolicy.checkpointFootprint(path)
    guard disk > 0 else { return 0 }
    let n = (path as NSString).lastPathComponent.lowercased()
    let mult: Double
    if n.contains("i8x") { mult = 1.3 }
    else if n.contains("q6p") { mult = 2.35 }
    else if n.contains("q8p") { mult = 1.8 }
    else if n.contains("i4x") { mult = 3.2 }
    else if n.contains("f16") || n.contains("fp16") || n.contains("bf16") { mult = 1.05 }
    else { mult = 2.6 }
    return UInt64(Double(disk) * mult)
  }

  /// 参考图在给定缩放系数下的真实 fp16 KV 字节（通用几何，不依赖 qwen 常量）。
  public static func referenceKvBytes(
    sizes: [(width: Int, height: Int)], geometry: KVGeometry, scale: Double
  ) -> UInt64 {
    var tokens = 0
    for s in sizes {
      let w = max(Int((Double(s.width) * scale).rounded()), geometry.referencePatch)
      let h = max(Int((Double(s.height) * scale).rounded()), geometry.referencePatch)
      tokens += (w / geometry.referencePatch) * (h / geometry.referencePatch)
    }
    return UInt64(tokens) * geometry.bytesPerTokenFp16
  }

  /// 统一决策入口（纯函数；不直接读环境，除 deviceMemory 静态探测外无副作用，便于单测）。
  public static func evaluate(_ input: Input) -> Decision {
    var reasons: [String] = []
    var recs: [String] = []
    let geom = input.kvGeometry ?? .conservative

    // 1) 可用显存：实时 free - 预留，与硬闸 cap - 预留取小；snapshot 无效时回退总量-预留。
    let total = ResidencyPolicy.deviceMemoryBytes
    let hardCapMB = input.hardCapMB
      ?? Int(ProcessInfo.processInfo.environment["CCV_VRAM_HARD_MB"] ?? "")
    let capBytes: UInt64 = (hardCapMB != nil && hardCapMB! > 0)
      ? UInt64(hardCapMB!) * 1_048_576 : total
    let reserve = ResidencyPolicy.reservedFreeBytes // 1536MB 固定安全预留（含 allocator slack）
    var avail: UInt64
    if let free = input.runtimeFreeBytes, free > 0 {
      let fromFree = free > reserve ? free - reserve : 0
      let fromCap = capBytes > reserve ? capBytes - reserve : 0
      avail = min(fromFree, fromCap)
    } else {
      avail = capBytes > reserve ? capBytes - reserve : 0
    }

    // 2) 权重运行时全量估算 + 磁盘 footprint（热层/单 block 换算用）。
    let wRuntime = input.ditFilePaths.reduce(UInt64(0)) { $0 + runtimeWeightEstimate($1) }
    let wDisk = input.ditFilePaths.reduce(UInt64(0)) { $0 + ResidencyPolicy.checkpointFootprint($1) }
    let hasI8x = input.ditFilePaths.contains {
      ($0 as NSString).lastPathComponent.lowercased().contains("i8x")
    }
    // 单 block 估算：优先用磁盘 footprint / 60（qwen 系层数），未知模型用运行时/60 保守。
    let perBlockDisk = wDisk > 0 ? wDisk / 60 : (wRuntime > 0 ? wRuntime / 60 : 0)

    // 3) 采样 workspace（分辨率）+ encoder 残留峰值 + 激活预留。
    let ws = ResidencyPolicy.workspaceEstimateBytes(width: input.outputWidth, height: input.outputHeight)
    let encPeak = input.encoderResident ? input.encoderResidentBytes : 0
    let activationReserve: UInt64 = 0 // reservedFreeBytes 已含 allocator/激活余量，避免重复扣减
    let fixed = ws + encPeak + activationReserve

    // 4) 原生参考 KV（真实 fp16；sm75 融合反量化 kernel 未落地）。
    let kvNative = referenceKvBytes(sizes: input.referenceSizes, geometry: geom, scale: 1.0)

    let baseDecision = Decision(
      tier: .reject, ditRuntimeBytes: wRuntime, ditResidentBytes: 0,
      kvBytes: kvNative, workspaceBytes: ws, encoderPeakBytes: encPeak,
      activationReserveBytes: activationReserve, totalDemandBytes: 0,
      availableBytes: avail, windowLayers: 0, referenceScale: 1.0,
      effectivePrecision: "fp16", reasons: reasons, recommendations: recs,
      envOverride: "", fits: false, referenceScaleArmed: false
    )

    // 5) env 显式强制：保留兼容通道（pass47 回归脚本 OFFLOAD_ALL=1、pass46 RESIDENT_INT8=1）。
    if let force = input.forceTier {
      switch force {
      case .fullOffload:
        reasons.append("env-override:DT_DIT_OFFLOAD_ALL=1 -> fullOffload")
        let win = 4 // 与 pass47 稳定回归一致的保守热层；UNetProtocol 仍可被 DT_DIT_LAYER_WINDOW 覆盖
        let ditResident = perBlockDisk > 0 ? perBlockDisk * UInt64(win) : 0
        return finish(baseDecision, tier: .fullOffload, ditResident: ditResident,
                      kv: kvNative, scale: 1.0, window: win, override: "DT_DIT_OFFLOAD_ALL=1",
                      reasons: reasons, recs: recs, fits: true)
      case .residentInt8:
        reasons.append("env-override:DT_DIT_RESIDENT_INT8=1 -> residentInt8(skip conservative guard; hard cap backs stop)")
        return finish(baseDecision, tier: .residentInt8, ditResident: wRuntime,
                      kv: kvNative, scale: 1.0, window: 0, override: "DT_DIT_RESIDENT_INT8=1",
                      reasons: reasons, recs: recs, fits: true)
      default:
        break // resident/blockSwap/referenceScale/reject 不允许 env 直接强制，走 auto 判定
      }
    }

    // 6) 档1 resident：全量运行时权重 + 原生 KV + workspace + encoder 残留 全部放得下。
    if wRuntime + kvNative + fixed <= avail {
      reasons.append("resident: wRuntime=\(wRuntime >> 20)MB + kv=\(kvNative >> 20)MB + fixed=\(fixed >> 20)MB <= avail=\(avail >> 20)MB")
      return finish(baseDecision, tier: .resident, ditResident: wRuntime,
                    kv: kvNative, scale: 1.0, window: 0, override: "",
                    reasons: reasons, recs: recs, fits: true)
    }

    // 7) 档2 residentInt8：真 i8x 且 int8 常驻估算（×1.3）+ KV + ws 放得下。
    let wInt8 = wDisk > 0 ? UInt64(Double(wDisk) * 1.3) : wRuntime
    if hasI8x, wInt8 + kvNative + fixed <= avail {
      reasons.append("residentInt8: i8x wInt8=\(wInt8 >> 20)MB + kv=\(kvNative >> 20)MB + fixed=\(fixed >> 20)MB <= avail=\(avail >> 20)MB")
      return finish(baseDecision, tier: .residentInt8, ditResident: wInt8,
                    kv: kvNative, scale: 1.0, window: 0, override: "",
                    reasons: reasons, recs: recs, fits: true)
    }

    // 8) 档3 blockSwap：全量权重放不下，但热窗口（2.5GB/22% 卡）+ 当前层 + 原生 KV + ws 放得下。
    let hotWindow = ResidencyPolicy.hotWindowBudgetBytes()
    // pass48-P0: 多参考/图像条件请求里 encoder（text+vision）声明峰值高、KV 与 workspace 叠加，
    // 热层保留过多会把 ccv 推过硬闸（实测双参考 win=12 时 used=11263MB Signal6；pass47 稳定档 win=4）。
    // 因此有参考图时把热层上限收紧到 4；纯文生图无 KV 仍用自适应窗口（最多 12）。
    let hasReferences = !input.referenceSizes.isEmpty
    let winCap = hasReferences ? 4 : 12
    let windowLayers = perBlockDisk > 0
      ? max(0, min(Int(hotWindow / perBlockDisk), winCap)) : 0
    let swapResident = min(wRuntime, hotWindow + (perBlockDisk > 0 ? perBlockDisk * 2 : 0))
    if swapResident + kvNative + fixed <= avail {
      reasons.append("blockSwap: swapResident=\(swapResident >> 20)MB(hot=\(hotWindow >> 20)MB win=\(windowLayers)L\(hasReferences ? ",refs-conservative" : "")) + kv=\(kvNative >> 20)MB + fixed=\(fixed >> 20)MB <= avail=\(avail >> 20)MB")
      return finish(baseDecision, tier: .blockSwap, ditResident: swapResident,
                    kv: kvNative, scale: 1.0, window: windowLayers, override: "",
                    reasons: reasons, recs: recs, fits: true)
    }

    // 9) 档4 referenceScale：块换出下原生参考 KV 仍超，按面积比平方根缩参考（只缩不放）。
    let floorDit = min(wRuntime, hotWindow)
    let headroom = avail > floorDit + fixed ? avail - floorDit - fixed : 0
    var scale = 1.0
    if kvNative > 0, headroom > 0 {
      let ratio = Double(headroom) / Double(kvNative)
      scale = min(1.0, max(0.25, ratio.squareRoot()))
    } else if kvNative > 0 {
      scale = 0.5
    }
    let kvScaled = referenceKvBytes(sizes: input.referenceSizes, geometry: geom, scale: scale)
    let scaleArmed = input.allowReferenceScaleApply && scale < 0.999
    if scaleArmed, floorDit + kvScaled + fixed <= avail {
      // 只有真正允许把缩放落到参考张量时，才允许用"缩放后 KV"作为放得下的依据。
      reasons.append("referenceScale: floorDit=\(floorDit >> 20)MB + kvScaled=\(kvScaled >> 20)MB(scale=\(String(format: "%.2f", scale))) + fixed=\(fixed >> 20)MB <= avail=\(avail >> 20)MB armed=true")
      return finish(baseDecision, tier: .referenceScale, ditResident: floorDit,
                    kv: kvScaled, scale: scale, window: windowLayers, override: "",
                    reasons: reasons, recs: recs, fits: true, armed: true)
    }
    // 未 arm（advisory）时缩放不会真正减少 KV，不能用 kvScaled 做乐观判定：记录建议后继续向下，
    // 由 fullOffload 用原生 fp16 KV 保守预算兜底，确保 auto 双参考落到 pass47 验证过的全换出路径。
    if kvNative > 0, scale < 0.999 {
      recs.append("多参考 KV 偏大：当前未启用 DT_KV_REF_SCALE_APPLY，门控走保守全换出；确认换脸画质可接受后可设该开关启用参考缩放。")
    }

    // 10) 档5 fullOffload：权重只留当前层工作集；KV 仅在缩放真正 arm 时用缩后值，否则用原生 fp16 保守值。
    let minDit = perBlockDisk > 0 ? perBlockDisk * 2 : min(wRuntime, 512 * 1_048_576)
    let kvForOffload = scaleArmed ? kvScaled : kvNative
    let offloadScale = scaleArmed ? scale : 1.0
    if minDit + kvForOffload + fixed <= avail {
      reasons.append("fullOffload: minDit=\(minDit >> 20)MB + kv=\(kvForOffload >> 20)MB(\(scaleArmed ? "scale=\(String(format: "%.2f", scale))" : "native-fp16")) + fixed=\(fixed >> 20)MB <= avail=\(avail >> 20)MB win=4")
      return finish(baseDecision, tier: .fullOffload, ditResident: minDit,
                    kv: kvForOffload, scale: offloadScale, window: 4, override: "",
                    reasons: reasons, recs: recs, fits: true)
    }

    // 11) 档6 reject：最小工作集仍超，请求前明确拒绝（避免 ccv 硬闸 Signal6/transport inactive）。
    reasons.append("reject: minDit=\(minDit >> 20)MB + kv=\(kvForOffload >> 20)MB + fixed=\(fixed >> 20)MB > avail=\(avail >> 20)MB")
    if wRuntime > capBytes {
      recs.append("DiT 权重运行时估算 \(wRuntime >> 20)MB 超过硬闸 \(capBytes >> 20)MB：换更低量化（如 q4/i4x）或更小分辨率。")
    }
    if kvNative > 0 {
      recs.append("多参考 KV 原生 \(kvNative >> 20)MB 过大：减少参考图数量/分辨率，或设 DT_KV_REF_SCALE_APPLY=1 允许缩放（画质换显存）。")
    }
    recs.append("输出 workspace 估算 \(ws >> 20)MB：降低输出分辨率/步数；确认无其他进程占用显存（nvidia-smi）。")
    return finish(baseDecision, tier: .reject, ditResident: 0, kv: kvForOffload,
                  scale: offloadScale, window: 4, override: "", reasons: reasons, recs: recs, fits: false)
  }

  private static func finish(
    _ base: Decision, tier: Tier, ditResident: UInt64, kv: UInt64, scale: Double,
    window: Int, override: String, reasons: [String], recs: [String], fits: Bool,
    armed: Bool = false
  ) -> Decision {
    var d = base
    d.tier = tier
    d.ditResidentBytes = ditResident
    d.kvBytes = kv
    d.referenceScale = scale
    d.windowLayers = window
    d.envOverride = override
    d.reasons = reasons
    d.recommendations = recs
    d.fits = fits
    d.referenceScaleArmed = armed
    d.totalDemandBytes = ditResident + kv + d.workspaceBytes + d.encoderPeakBytes + d.activationReserveBytes
    return d
  }

  /// 统一日志行（DT_MEM_GATE_TRACE=1 或 DT_TRACE_RESIDENCY=1 时打印）。
  public static func log(_ d: Decision, label: String) {
    let trace = ProcessInfo.processInfo.environment["DT_MEM_GATE_TRACE"] != nil
      || ProcessInfo.processInfo.environment["DT_TRACE_RESIDENCY"] != nil
    guard trace else { return }
    print(
      "[MEM-GATE] \(label) tier=\(d.tier.rawValue) fits=\(d.fits) "
        + "wRuntime=\(d.ditRuntimeBytes >> 20)MB wResident=\(d.ditResidentBytes >> 20)MB "
        + "kv=\(d.kvBytes >> 20)MB ws=\(d.workspaceBytes >> 20)MB enc=\(d.encoderPeakBytes >> 20)MB "
        + "demand=\(d.totalDemandBytes >> 20)MB avail=\(d.availableBytes >> 20)MB "
        + "win=\(d.windowLayers) scale=\(String(format: "%.2f", d.referenceScale)) prec=\(d.effectivePrecision) "
        + "override=\(d.envOverride.isEmpty ? "auto" : d.envOverride)"
    )
    for r in d.reasons { print("[MEM-GATE]   \(r)") }
    for rec in d.recommendations { print("[MEM-GATE]   recommendation: \(rec)") }
  }
}
