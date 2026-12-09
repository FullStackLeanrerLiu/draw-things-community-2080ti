import Foundation

/// 参考图条件（image conditioning）的 KV 常驻预算阶梯。
///
/// 这里的量级必须先摆清楚，否则任何"放不下就降级"的写法都只是在猜。Qwen-Image 的 DiT 是
/// `layers = 60`、`channels = 3072`（`ModelZoo/ComputeUnits.swift` 里 qwenImage2_1 的配置），
/// 因此每 token 的 K+V 是 `60 × 3072 × 2` 个元素：
///
///   fp16  0.70 MB/token    1024×1536 一张参考图 = 6144 token = 4.3 GB
///   int8  0.35 MB/token    同上 2.1 GB（L2 默认档）
///   4bit  0.18 MB/token    同上 1.1 GB
///
/// 也就是说两张 1024×1536 的参考图，fp16 KV 就已经是 8.6 GB，而在 11.26 GB 卡上还要同时
/// 放下 3.93 GB 的 DiT 和约 3.8 GB 的采样工作区。这就是「参考图一多就卡死」的全部原因，
/// 和搬运策略无关：容量本身就是超的。
///
/// 阶梯（按用户口径）：
///   1. L2 默认开：KV 走 int8 rowwise（1 字节，几乎无损），DiT 常驻；
///   2. 实测显存放不下：加 L3，KV 走 4bit；
///   3. 还不够：DiT 改 UniBlockSwap，只钉一部分权重块；
///   4. 还不够：再加 L1，按比例降参考图分辨率（token 数随像素线性下降）；
///   5. 参考图本身比原生分辨率大时永不放大——上采只会白烧 token。
///
/// 所有判断都用**实时**空闲显存（`ResidencyPolicy.deviceMemorySnapshot`），不用静态总量。
///
/// 关键的一条：KV 一旦降精度就**只以压缩形态常驻显存**，反量化发生在 attention kernel 内部
/// 逐 tile 进行（解到 smem/寄存器，tile 只有几十 KB），**绝不落一份完整 fp16 副本**。
/// 反例就是把 KV 先整体解成 fp16 再算——3 张参考图在 1024×1536 下那又是 12.9 GB，
/// 降精度省下来的显存当场还回去，等于没做。
/// 所以这里任何地方都不该出现"fp16 scratch = 全量 KV"的预算项。
public enum KVLadder {

  /// DiT 结构常量，与 ModelZoo 里 qwenImage2_1 的声明保持一致。
  public static let layers = 60
  public static let channels = 3072
  /// 参考图进 DiT 前的空间降采样倍数（VAE 8× × patch 2）。
  public static let referencePatch = 16

  /// pass47: ccv SDPA 融合反量化 KV kernel 的落地状态。当前 sm75 构建的 flash_attn SDPA
  /// （ccv_nnc_scaled_dot_product_attention_flash_attn.cu）dispatch 日志恒为 int8=0 int4=0，
  /// 即 KV 仍以 fp16 承载；int8/int4 仅为存储/带宽目标。kernel 落地后把对应标志翻 true，
  /// resolveHonest 才会让显式 DT_KV_PRECISION=int8/int4 真正生效（否则如实回退 fp16 并记录原因）。
  public static let fusedInt8KVKernel = false
  public static let fusedInt4KVKernel = false

  /// 解析 DT_KV_PRECISION 显式覆盖（fp16/int8/int4，大小写不敏感）；非法/未设置返回 nil。
  public static func requestedPrecision(fromEnv raw: String?) -> KVPrecision? {
    guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !raw.isEmpty else {
      return nil
    }
    switch raw {
    case "fp16", "f16", "16": return .fp16
    case "int8", "i8", "8": return .int8
    case "int4", "i4", "4": return .int4
    default: return nil
    }
  }

  /// KV 精度。
  ///
  /// 这张卡是 SM75（RTX 2080Ti，compute_cap 7.5）：**没有 fp8 硬件路径**，`cvt.rn.satfinite.e4m3`
  /// 是 sm_89+ 指令，ccv 里 e4m3 也只出现在 CPU/MPS 的 conform kernel 和 CUTLASS 的 sm90 头文件里。
  /// 所以"L2 用 fp8"在这块卡上是伪需求：要么手写 E4M3 编解码软件模拟，要么换成
  /// **int8 + per-row scale**——体积同为 1 字节，编译期不需任何新硬件指令，
  /// 精度上 int8 的尾数也比 e4m3 宽，KV 这种近似零均值分布更合适。
  ///
  /// 注意 ccv 现成的 `ccv_nnc_dequantize_8i_rowwise()` **不是**这里能用的原语：
  /// 它会把整块输入解成一个完整 fp16 输出张量，正好是我们不要的那份副本。
  /// 这里要的是把反量化**融进 attention 的 K/V tile 加载**内层循环。
  ///
  /// L3 要再省一半只能到 4bit（打包存放），同样只是存储格式，反量化到 fp16 再进 MMA，
  /// Turing 的 tensor core 只做 fp16×fp16→fp32，够用。
  public enum KVPrecision: String, Sendable {
    case fp16
    case int8
    case int4

    public var bytesPerElement: Int {
      switch self {
      case .fp16: return 2
      case .int8, .int4: return 1
      }
    }

    /// 4bit 以打包形式存放，实际是半字节。
    public var bitsPerElement: Int {
      switch self {
      case .fp16: return 16
      case .int8: return 8
      case .int4: return 4
      }
    }
  }

  public enum DiTMode: String, Sendable {
    case resident
    case uniBlockSwap
  }

  public struct Plan: Sendable {
    public var precision: KVPrecision
    public var ditMode: DiTMode
    /// 参考图分辨率缩放系数，<= 1；1 表示按原生分辨率。
    public var referenceScale: Double
    public var kvBytes: UInt64
    public var ditResidentBytes: UInt64
    public var availableBytes: UInt64
    public var workspaceBytes: UInt64
    /// pass43b-P0: 压缩阶梯（int8/int4）估算的 KV 字节，仅代表 P3 融合反量化落地后的存储目标；
    /// 当前 ccv kernel 实际以 fp16 承载 KV 时，kvBytes 为真实 fp16 字节，compressedKvBytes 仅作对照。
    public var compressedKvBytes: UInt64 = 0
    /// 决策时额外计入的激活/分配器预留（availableBytes 通常已扣除 reservedFreeBytes，默认 0 避免重复）。
    public var activationReserveBytes: UInt64 = 0
    /// pass43b-P0: 多参考保守缩放的建议尺寸（只缩不放，advisory；真正缩张量在 P0b 身份 A/B 后接入）。
    public var recommendedReferencePixels: [(width: Int, height: Int)] = []
    /// pass47: 调用方通过 DT_KV_PRECISION 显式请求的 KV 精度（nil=未显式指定，走诚实 fp16 决策）。
    public var requestedPrecision: KVPrecision? = nil
    /// pass47: 显式请求被回退的原因（如融合反量化 kernel 未落地）；空串表示未回退。
    public var precisionFallbackReason: String = ""
    /// 走过的档位说明，进日志用。
    public var steps: [String]

    public var totalBytes: UInt64 { kvBytes + ditResidentBytes + workspaceBytes + activationReserveBytes }
    public var fits: Bool { totalBytes <= availableBytes }
  }

  /// 一张参考图在给定边长下产生的 token 数。
  public static func referenceTokens(width: Int, height: Int) -> Int {
    let w = max(width / referencePatch, 1)
    let h = max(height / referencePatch, 1)
    return w * h
  }

  /// 每 token 的 KV 字节数（K 和 V 都算）。
  public static func bytesPerToken(_ precision: KVPrecision) -> UInt64 {
    let elements = UInt64(layers) * UInt64(channels) * 2
    return elements * UInt64(precision.bitsPerElement) / 8
  }

  public static func kvBytes(
    referenceSizes: [(width: Int, height: Int)], precision: KVPrecision, scale: Double
  ) -> UInt64 {
    let tokens = referenceSizes.reduce(0) { total, size in
      total
        + referenceTokens(
          width: Int((Double(size.width) * scale).rounded()),
          height: Int((Double(size.height) * scale).rounded()))
    }
    return UInt64(tokens) * bytesPerToken(precision)
  }

  /// UniBlockSwap 时留在卡上的权重下限：够覆盖 embedding、norm 和第一个 block 即可，
  /// 其余按块换入。低于这个数就没有意义了，直接进 L1。
  public static let uniBlockSwapResidentFloor: UInt64 = 2 * 1_048_576 * 1024

  /// 实时阶梯决策。
  ///
  /// - Parameters:
  ///   - referenceSizes: 各参考图的**原生**尺寸（像素），不是已经缩过的。
  ///   - ditBytes: DiT checkpoint 实际字节数。
  ///   - workspaceBytes: 采样工作区估算。
  ///   - availableBytes: 当前可用的显存（实时空闲 − 安全余量）。
  public static func resolve(
    referenceSizes: [(width: Int, height: Int)],
    ditBytes: UInt64,
    workspaceBytes: UInt64,
    availableBytes: UInt64,
    activationReserveBytes: UInt64 = 0,
    honestBudget: Bool = true,
    forcedPrecision: KVPrecision? = nil
  ) -> Plan {
    // pass43b-P0: 默认走诚实 fp16 KV 预算门；DT_KV_HONEST_BUDGET=0 回退旧压缩阶梯仅用于 A/B。
    if honestBudget {
      return resolveHonest(
        referenceSizes: referenceSizes, ditBytes: ditBytes, workspaceBytes: workspaceBytes,
        availableBytes: availableBytes, activationReserveBytes: activationReserveBytes,
        forcedPrecision: forcedPrecision)
    }
    return resolveLegacy(
      referenceSizes: referenceSizes, ditBytes: ditBytes, workspaceBytes: workspaceBytes,
      availableBytes: availableBytes)
  }

  /// pass43b-P0 诚实预算：P3 融合反量化 attention kernel 落地前，ccv 实际以 fp16 承载 KV
  /// （[SDPA-DIAG] dispatch int8=0 int4=0）。resident/uniBlockSwap/参考缩放判定必须用真实
  /// fp16 KV；int8/int4 压缩估算只作为未来存储/带宽目标记录（compressedKvBytes），不能用于驻留判定。
  private static func resolveHonest(
    referenceSizes: [(width: Int, height: Int)],
    ditBytes: UInt64,
    workspaceBytes: UInt64,
    availableBytes: UInt64,
    activationReserveBytes: UInt64,
    forcedPrecision: KVPrecision?
  ) -> Plan {
    var steps = [String]()
    steps.append("HONEST:fp16-kv")
    // pass47: 显式精度请求与 kernel 支持对账。融合反量化 kernel 未落地前，int8/int4 只记录为
    // requestedPrecision 并回退 fp16 真实预算，绝不假装已压缩（否则预算与实际 KV 分配脱节）。
    let requested = forcedPrecision
    var fallbackReason = ""
    if let requested, requested != .fp16 {
      let supported = requested == .int8 ? fusedInt8KVKernel : fusedInt4KVKernel
      if !supported {
        fallbackReason =
          "fused-dequant-kernel-unavailable: requested \(requested.rawValue) but ccv SDPA dispatch int8=0/int4=0; storage stays fp16"
        steps.append("KV-PRECISION-FALLBACK:\(requested.rawValue)->fp16")
      }
    }
    func realKv(_ scale: Double) -> UInt64 {
      kvBytes(referenceSizes: referenceSizes, precision: .fp16, scale: scale)
    }
    func compressedKv(_ precision: KVPrecision, _ scale: Double) -> UInt64 {
      kvBytes(referenceSizes: referenceSizes, precision: precision, scale: scale)
    }
    func ditResident(_ mode: DiTMode) -> UInt64 {
      mode == .resident ? ditBytes : min(ditBytes, uniBlockSwapResidentFloor)
    }
    func honestFits(_ mode: DiTMode, _ scale: Double) -> Bool {
      realKv(scale) + ditResident(mode) + workspaceBytes + activationReserveBytes <= availableBytes
    }
    func recommended(_ scale: Double) -> [(width: Int, height: Int)] {
      referenceSizes.map {
        clampedReferenceSize(
          requestedWidth: $0.width, requestedHeight: $0.height,
          nativeWidth: $0.width, nativeHeight: $0.height, scale: scale)
      }
    }
    let compressedInt8 = compressedKv(.int8, 1.0)
    let compressedInt4 = compressedKv(.int4, 1.0)

    // 1) 真实 fp16 KV + 全量 DiT 也放得下：resident（当前 kernel 即 fp16，precision 如实标 fp16）。
    if honestFits(.resident, 1.0) {
      steps.append("resident")
      return Plan(
        precision: .fp16, ditMode: .resident, referenceScale: 1.0,
        kvBytes: realKv(1.0), ditResidentBytes: ditBytes, availableBytes: availableBytes,
        workspaceBytes: workspaceBytes, compressedKvBytes: compressedInt8,
        activationReserveBytes: activationReserveBytes, recommendedReferencePixels: recommended(1.0),
        requestedPrecision: requested, precisionFallbackReason: fallbackReason, steps: steps)
    }

    // 2) 全量 DiT 放不下，但块级换出（DiT 只钉下限）+ 原生参考放得下：uniBlockSwap。
    if honestFits(.uniBlockSwap, 1.0) {
      steps.append("dit:uniBlockSwap(honest-fp16)")
      let precision: KVPrecision =
        compressedInt8 + ditResident(.uniBlockSwap) + workspaceBytes + activationReserveBytes <= availableBytes
        ? .int8 : .int4
      return Plan(
        precision: .fp16, ditMode: .uniBlockSwap, referenceScale: 1.0,
        kvBytes: realKv(1.0), ditResidentBytes: ditResident(.uniBlockSwap),
        availableBytes: availableBytes, workspaceBytes: workspaceBytes,
        compressedKvBytes: precision == .int8 ? compressedInt8 : compressedInt4,
        activationReserveBytes: activationReserveBytes, recommendedReferencePixels: recommended(1.0),
        requestedPrecision: requested, precisionFallbackReason: fallbackReason, steps: steps)
    }

    // 3) 块换出 + 原生参考仍超：按真实 fp16 KV 反推参考缩放（token 随边长平方，取面积比平方根），只缩不放。
    let floorDit = ditResident(.uniBlockSwap)
    let headroom = availableBytes > floorDit + workspaceBytes + activationReserveBytes
      ? availableBytes - floorDit - workspaceBytes - activationReserveBytes : 0
    let fullFp16 = realKv(1.0)
    var scale = 1.0
    if headroom > 0, fullFp16 > 0 {
      let ratio = Double(headroom) / Double(fullFp16)
      scale = min(1.0, max(0.25, ratio.squareRoot()))
    } else {
      scale = 0.5
    }
    steps.append("L1:refScale=\(String(format: "%.2f", scale))(honest-fp16)")
    let fits = honestFits(.uniBlockSwap, scale)
    if !fits { steps.append("OVER:advisory-only") }
    return Plan(
      precision: .fp16, ditMode: .uniBlockSwap, referenceScale: scale,
      kvBytes: realKv(scale), ditResidentBytes: floorDit, availableBytes: availableBytes,
      workspaceBytes: workspaceBytes, compressedKvBytes: compressedKv(.int4, scale),
      activationReserveBytes: activationReserveBytes, recommendedReferencePixels: recommended(scale),
      requestedPrecision: requested, precisionFallbackReason: fallbackReason, steps: steps)
  }

  /// 旧压缩阶梯（pass43a 及以前）：int8/int4 压缩 KV 估算驱动 resident/uniBlockSwap。
  /// 仅在 DT_KV_HONEST_BUDGET=0 的 A/B 回退路径使用；P3 融合反量化落地后可删除。
  private static func resolveLegacy(
    referenceSizes: [(width: Int, height: Int)],
    ditBytes: UInt64,
    workspaceBytes: UInt64,
    availableBytes: UInt64
  ) -> Plan {
    var steps = [String]()
    // L2 默认开：fp8 KV，DiT 常驻。
    var precision = KVPrecision.int8
    var ditMode = DiTMode.resident
    var scale = 1.0
    steps.append("L2:kv=int8-rowwise")

    func evaluate() -> (kv: UInt64, dit: UInt64) {
      let dit = ditMode == .resident ? ditBytes : min(ditBytes, uniBlockSwapResidentFloor)
      let kv = kvBytes(referenceSizes: referenceSizes, precision: precision, scale: scale)
      return (kv, dit)
    }

    var current = evaluate()
    if current.kv + current.dit + workspaceBytes <= availableBytes {
      return Plan(
        precision: precision, ditMode: ditMode, referenceScale: scale, kvBytes: current.kv,
        ditResidentBytes: current.dit, availableBytes: availableBytes,
        workspaceBytes: workspaceBytes, steps: steps)
    }

    // L3：KV 降到 4bit。
    precision = .int4
    steps.append("L3:kv=int4")
    current = evaluate()
    if current.kv + current.dit + workspaceBytes <= availableBytes {
      return Plan(
        precision: precision, ditMode: ditMode, referenceScale: scale, kvBytes: current.kv,
        ditResidentBytes: current.dit, availableBytes: availableBytes,
        workspaceBytes: workspaceBytes, steps: steps)
    }

    // L2+L3+UniBlockSwap：DiT 只钉下限，其余块级换入。
    ditMode = .uniBlockSwap
    steps.append("dit:uniBlockSwap")
    current = evaluate()
    if current.kv + current.dit + workspaceBytes <= availableBytes {
      return Plan(
        precision: precision, ditMode: ditMode, referenceScale: scale, kvBytes: current.kv,
        ditResidentBytes: current.dit, availableBytes: availableBytes,
        workspaceBytes: workspaceBytes, steps: steps)
    }

    // L2+L3+L1：按比例降参考图分辨率，直到放得下。
    let headroom =
      availableBytes > current.dit + workspaceBytes
      ? availableBytes - current.dit - workspaceBytes : 0
    let fullResKV = kvBytes(referenceSizes: referenceSizes, precision: precision, scale: 1)
    if headroom > 0, fullResKV > 0 {
      // token 数随 边长比 的平方变化，所以缩放系数取面积比的平方根。
      let ratio = Double(headroom) / Double(fullResKV)
      scale = min(1.0, max(0.25, ratio.squareRoot()))
      steps.append("L1:refScale=\(String(format: "%.2f", scale))")
    } else {
      scale = 0.5
      steps.append("L1:refScale=0.50(floor)")
    }
    current = evaluate()

    // 仍超出就如实标记，不做粗暴拒绝：块级换出已经把权重压到下限，
    // 剩下的只能靠调用方继续缩参考图或减步数。
    return Plan(
      precision: precision, ditMode: ditMode, referenceScale: scale, kvBytes: current.kv,
      ditResidentBytes: current.dit, availableBytes: availableBytes,
      workspaceBytes: workspaceBytes, steps: steps)
  }

  /// 参考图**不允许上采**：比原生大的目标尺寸只会白烧 token。
  /// 返回实际应当使用的尺寸（只缩不放）。
  public static func clampedReferenceSize(
    requestedWidth: Int, requestedHeight: Int, nativeWidth: Int, nativeHeight: Int, scale: Double
  ) -> (width: Int, height: Int) {
    let targetW = Double(requestedWidth) * scale
    let targetH = Double(requestedHeight) * scale
    let width = Int(min(targetW, Double(nativeWidth)).rounded())
    let height = Int(min(targetH, Double(nativeHeight)).rounded())
    return (max(width, referencePatch), max(height, referencePatch))
  }
}
