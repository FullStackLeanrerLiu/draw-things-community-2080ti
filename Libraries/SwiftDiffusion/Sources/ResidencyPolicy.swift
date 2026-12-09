import Foundation

/// Where the "how much memory is there really" question is answered.
///
/// The Apple tiers in `DeviceCapability` were built for unified memory: there, GPU
/// budget == physicalMemory == the number the app sees. On a discrete CUDA card that
/// equivalence is false, and using physicalMemory makes a 64 GiB host look like a
/// 64 GiB GPU. Everything that decides residency, tiling or offload must therefore
/// come through here.
public enum ResidencyPolicy {
  /// The device's real memory. On Apple silicon this is physicalMemory; on CUDA it is
  /// the card's total, queried from the driver (or from the VRAM cap the entrypoint
  /// publishes when no driver tool is present in the image).
  public static let deviceMemoryBytes: UInt64 = {
    #if canImport(Metal)
      return ProcessInfo.processInfo.physicalMemory
    #else
      if let env = ProcessInfo.processInfo.environment["DT_DEVICE_MEMORY_MB"],
        let mb = UInt64(env), mb > 0
      {
        return mb * 1_024 * 1_024
      }
      let process = Process()
      process.executableURL = URL(fileURLWithPath: "/usr/bin/nvidia-smi")
      process.arguments = ["--query-gpu=memory.total", "--format=csv,noheader,nounits"]
      let pipe = Pipe()
      process.standardOutput = pipe
      process.standardError = Pipe()
      if (try? process.run()) != nil {
        process.waitUntilExit()
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        if let line = String(data: data, encoding: .utf8)?.split(separator: "\n").first,
          let mb = UInt64(line.trimmingCharacters(in: .whitespaces)), mb > 0
        {
          return mb * 1_024 * 1_024
        }
      }
      // No driver tool in the runtime image: the VRAM cap is the next best truth
      // (cap + 512 MiB headroom == the card's total, see ccv_nnc_vram_budget_bytes).
      if let env = ProcessInfo.processInfo.environment["CCV_VRAM_HARD_MB"],
        let mb = UInt64(env), mb > 0
      {
        return (mb + 512) * 1_024 * 1_024
      }
      return ProcessInfo.processInfo.physicalMemory
    #endif
  }()

  /// What the rest of this request needs, so a stage can be judged against the whole
  /// pipeline instead of against the card alone. The text encoder is the first stage and
  /// the generator (DiT) is the next one; whichever of the two is larger should be the one
  /// that streams, because streaming cost scales with the number of bytes touched.
  private final class PipelineHint: @unchecked Sendable {
    static let shared = PipelineHint()
    var generatorBytes: UInt64 = 0
    var generatorFilePaths: [String] = []
    var forceGeneratorStreaming = false
    // Control hints (shuffle / pose / custom / depth ...) make ccv build the encoder graph
    // *and* keep the generator weights live in the same request: the declared parameter set
    // grows from 290 to 607 tensors (13312MB for a 7045MB q8p checkpoint) and the card ends
    // up exactly full, where the next 4MB cuBLAS workspace aborts the process. File-size
    // based residency cannot see that inflation, so an active control hint always streams
    // the generator instead of pinning it.
    var controlHintCount: Int = 0
    // An image-conditioned request (reference image or inpaint mask) runs the VAE encoders
    // and keeps the 8371MB text tower live into the generator stage, so the encoder must
    // stream instead of pinning: measured 9880MB used right before the DiT read, and the
    // DiT read then pushed the card to 11263MB where the guard aborts.
    var imageConditioned = false
    // pass45-P0: 本请求的参考图数量（0=文生图，1=单参考换脸/图生图，2+=多参考）。预取策略按它
    // 区分：多参考时编码器与参考 VAE 已经在抢盘，再预取只会互相拖。
    var referenceCount: Int = 0
    // pass37-B: KV 阶梯决策结果（由 LocalImageGenerator 写入，UNetProtocol 读取）
    var kvPrecision: String = "int8"
    var ditBlockSwap: Bool = false
    var referenceScale: Double = 1.0
    var layerWindowMB: Int = 0
    var kvPlanSummary: String = ""
    // pass47: KV 死旋钮接线——显式请求精度 / 回退原因 / 参考缩放是否真正执行 / 阶梯换算出的常驻层数。
    var requestedPrecision: String = ""
    var precisionFallback: String = ""
    var referenceScaleApply: Bool = false
    var kvLayerWindowLayers: Int = 0
    // pass48: 统一显存门控 MemoryGate 决策（请求级、采样前写入，UNetProtocol 加载 DiT 时消费）。
    var gateTier: String = ""
    var gateWindowLayers: Int = 0
    var gateReferenceScale: Double = 1.0
    var gatePrecision: String = "fp16"
    var gateSummary: String = ""
    var gateArmed: Bool = false
    var gateEnvOverride: String = ""
  }

  /// Call once per request, before the text encoder is created.
  public static func preparePipeline(generatorFilePaths: [String]) {
    let hint = PipelineHint.shared
    hint.generatorFilePaths = generatorFilePaths
    if ProcessInfo.processInfo.environment["DT_TRACE_RESIDENCY"] != nil {
      for p in generatorFilePaths { print("[RESIDENCY-PATH] in=\(p) bytes=\(checkpointBytes(p))") }
    }
    hint.generatorBytes = generatorFilePaths.reduce(UInt64(0)) { $0 + checkpointBytes($1) }
    if ProcessInfo.processInfo.environment["DT_TRACE_RESIDENCY"] != nil {
      print("[RESIDENCY-MK9F2] pipeline generator=\(hint.generatorBytes >> 20)MB")
    }
  }

  public static var plannedGeneratorBytes: UInt64 { PipelineHint.shared.generatorBytes }

  /// Record whether this request carries control hints. Called once per request from the
  /// generator entry point, before any stage decides its residency.
  /// Anything that inflates the generator beyond its on-disk footprint (control injection,
  /// LoRA merged into a quantized checkpoint) must not be judged by file size alone: merging
  /// a LoRA into q8p dequantizes it to f16 (13312MB declared for a 7045MB file) and the card
  /// ends up exactly full. Route those requests through the same forced-streaming path.
  public static func noteForceGeneratorStreaming(_ reason: String) {
    PipelineHint.shared.controlHintCount += 1
    if ProcessInfo.processInfo.environment["DT_TRACE_RESIDENCY"] != nil {
      print("[RESIDENCY] force generator stream (\(reason))")
    }
  }

  /// Call once at the very start of a request, before anything decides residency:
  /// preparePipeline used to clear these, which silently wiped the force-stream flag set
  /// by the request entry and left the DiT fully resident (11263MB used, guard abort).
  public static func beginRequest() {
    let hint = PipelineHint.shared
    hint.forceGeneratorStreaming = false
    hint.imageConditioned = false
    hint.controlHintCount = 0
    hint.kvPrecision = "int8"
    hint.ditBlockSwap = false
    hint.referenceScale = 1.0
    hint.layerWindowMB = 0
    hint.kvPlanSummary = ""
    hint.referenceCount = 0
    hint.requestedPrecision = ""
    hint.precisionFallback = ""
    hint.referenceScaleApply = false
    hint.kvLayerWindowLayers = 0
    hint.gateTier = ""
    hint.gateWindowLayers = 0
    hint.gateReferenceScale = 1.0
    hint.gatePrecision = "fp16"
    hint.gateSummary = ""
    hint.gateArmed = false
    hint.gateEnvOverride = ""
  }

  /// pass43a: 请求结束（含 throw/早退）时清理每请求驻留/KV 阶梯标量，防止持久化 gRPC
  /// 单例把上一轮的块换出/参考缩放决策带进下一轮。generatorBytes/filePaths 是静态模型集，保留。
  public static func endRequest() {
    let hint = PipelineHint.shared
    hint.forceGeneratorStreaming = false
    hint.imageConditioned = false
    hint.controlHintCount = 0
    hint.kvPrecision = "int8"
    hint.ditBlockSwap = false
    hint.referenceScale = 1.0
    hint.layerWindowMB = 0
    hint.kvPlanSummary = ""
    hint.referenceCount = 0
    hint.requestedPrecision = ""
    hint.precisionFallback = ""
    hint.referenceScaleApply = false
    hint.kvLayerWindowLayers = 0
    hint.gateTier = ""
    hint.gateWindowLayers = 0
    hint.gateReferenceScale = 1.0
    hint.gatePrecision = "fp16"
    hint.gateSummary = ""
    hint.gateArmed = false
    hint.gateEnvOverride = ""
  }

  public static func noteImageConditioning(_ on: Bool) {
    PipelineHint.shared.imageConditioned = on
    if on, ProcessInfo.processInfo.environment["DT_TRACE_RESIDENCY"] != nil {
      print("[RESIDENCY] image conditioned request -> encoder will stream")
    }
  }

  /// pass45-P0: 参考图数量（预取与 KV 预算的区分依据）。
  public static func noteReferenceCount(_ count: Int) {
    PipelineHint.shared.referenceCount = count
  }

  public static var referenceCount: Int { PipelineHint.shared.referenceCount }

  public static func noteControlHints(_ count: Int) {
    PipelineHint.shared.controlHintCount = count
    if count > 0, ProcessInfo.processInfo.environment["DT_TRACE_RESIDENCY"] != nil {
      print("[RESIDENCY] control hints=\(count) -> generator will stream")
    }
  }

  /// pass37-B: 记录本次请求的 KV/分层驻留阶梯决策，供 UNetProtocol 选择 offload 模式。
  public static func recordKVPlan(
    precision: String, ditBlockSwap: Bool, referenceScale: Double, layerWindowMB: Int,
    summary: String, layerWindowLayers: Int = 0, requestedPrecision: String = "",
    precisionFallback: String = "", referenceScaleApply: Bool = false
  ) {
    let h = PipelineHint.shared
    h.kvPrecision = precision
    h.ditBlockSwap = ditBlockSwap
    h.referenceScale = referenceScale
    h.layerWindowMB = layerWindowMB
    h.kvPlanSummary = summary
    h.kvLayerWindowLayers = layerWindowLayers
    h.requestedPrecision = requestedPrecision
    h.precisionFallback = precisionFallback
    h.referenceScaleApply = referenceScaleApply
  }

  public static var kvDitBlockSwap: Bool { PipelineHint.shared.ditBlockSwap }
  public static var kvLayerWindowMB: Int { PipelineHint.shared.layerWindowMB }
  public static var kvReferenceScale: Double { PipelineHint.shared.referenceScale }
  public static var kvPlanSummary: String { PipelineHint.shared.kvPlanSummary }
  /// pass47: KV 阶梯换算出的常驻 DiT block 层数（uniBlockSwap 时由调用方按 footprint 换算），
  /// 供 UNetProtocol 在 DT_DIT_LAYER_WINDOW 未显式设置时消费，消除"写了 layerWindowMB 没人读"。
  public static var kvLayerWindowLayers: Int { PipelineHint.shared.kvLayerWindowLayers }
  public static var kvRequestedPrecision: String { PipelineHint.shared.requestedPrecision }
  public static var kvPrecisionFallback: String { PipelineHint.shared.precisionFallback }
  public static var kvReferenceScaleApply: Bool { PipelineHint.shared.referenceScaleApply }

  // pass48: 记录统一 MemoryGate 决策（单一事实源），供 UNetProtocol 真实驱动 codec/offload/window。
  public static func recordGateDecision(_ d: MemoryGate.Decision) {
    let h = PipelineHint.shared
    h.gateTier = d.tier.rawValue
    h.gateWindowLayers = d.windowLayers
    h.gateReferenceScale = d.referenceScale
    h.gatePrecision = d.effectivePrecision
    h.gateSummary = d.reasons.joined(separator: " | ")
    h.gateArmed = d.referenceScaleArmed
    h.gateEnvOverride = d.envOverride
  }
  public static var gateTier: MemoryGate.Tier? {
    let raw = PipelineHint.shared.gateTier
    return raw.isEmpty ? nil : MemoryGate.Tier(rawValue: raw)
  }
  public static var gateWindowLayers: Int { PipelineHint.shared.gateWindowLayers }
  public static var gateReferenceScale: Double { PipelineHint.shared.gateReferenceScale }
  public static var gatePrecision: String { PipelineHint.shared.gatePrecision }
  public static var gateSummary: String { PipelineHint.shared.gateSummary }
  public static var gateArmed: Bool { PipelineHint.shared.gateArmed }
  public static var gateEnvOverride: String { PipelineHint.shared.gateEnvOverride }

  /// pass49-P0: gate 决策是否要求块级/全量换出（保守档）。env 显式优先由调用方先判；
  /// 无 gate 决策返回 nil，调用方回退旧 env/auto 链。resident/residentInt8 返回 false。
  public static var gatePrefersPartialOffload: Bool? {
    guard let tier = gateTier else { return nil }
    switch tier {
    case .blockSwap, .referenceScale, .fullOffload, .reject: return true
    case .resident, .residentInt8: return false
    }
  }

  /// pass49-P0: gate 建议热层窗口；resident 档为 0，保守档取 gateWindowLayers（fullOffload/reject 默认 4）。
  public static var gateEffectiveWindow: Int? {
    guard let tier = gateTier else { return nil }
    switch tier {
    case .resident, .residentInt8: return 0
    default: return max(0, gateWindowLayers)
    }
  }

  /// pass49-P0: gate 是否应在 UNet/ccv 初始化早期强制 partial 换出（对齐 env OFFLOAD_ALL 的早期副作用）。
  /// 仅在明确紧张（fullOffload/reject/referenceScale）或存在参考/图像条件 KV（blockSwap）时启用；
  /// 纯文生图小量化（i4x 运行时系数保守高估）被判 blockSwap 时不强制，保留 pass48 快速 mmap/resident 路径，
  /// 避免暖请求被逐层换出拖慢（pass49d 实测 512w 13.7s→24.2s 回归）。
  public static var gateForceEarlyPartial: Bool {
    guard let tier = gateTier else { return false }
    switch tier {
    case .fullOffload, .reject, .referenceScale:
      return true
    case .blockSwap:
      return PipelineHint.shared.referenceCount > 0 || PipelineHint.shared.imageConditioned
    case .resident, .residentInt8:
      return false
    }
  }

  /// pass43a: 热层（常驻 block）显存预算。仅在 KV 阶梯判定 uniBlockSwap（权重需块级换出）
  /// 时启用：保守取 2.5 GiB 与卡总量 22% 的较小值，给 KV/激活/workspace/分配器余量留足空间，
  /// 避免重蹈 pass42c 朴素跨请求保留导致的 DiT 阶段 VRAM-STOP。
  public static func hotWindowBudgetBytes() -> UInt64 {
    return min(UInt64(2_560) * 1_048_576, deviceMemoryBytes * 22 / 100)
  }

  /// pass43a: 把热层预算按 DiT 单 block 估算体积换算成常驻层数（clamp 0...12）。
  /// 显式 DT_DIT_LAYER_WINDOW 由调用方优先处理；这里只在 auto/未设置且处于块级换出时自适应。
  /// pass47: 不依赖 PipelineHint 的纯换算（recordKVPlan 写入前即可调用），与 adaptiveLayerWindowLayers 同口径：
  /// 热层预算 / 单 block 估算体积，clamp 0...12；footprint 不可信时返回 0。
  public static func layerWindowLayersForFootprint(filePath: String) -> Int {
    let footprint = checkpointFootprint(filePath)
    guard footprint > 0 else { return 0 }
    let perBlock = footprint / UInt64(KVLadder.layers)
    guard perBlock > 0 else { return 0 }
    let n = Int(hotWindowBudgetBytes() / perBlock)
    return max(0, min(n, 12))
  }

  public static func adaptiveLayerWindowLayers(filePath: String, fallbackLayers: Int = 4) -> Int {
    guard kvDitBlockSwap else { return fallbackLayers }
    let n = layerWindowLayersForFootprint(filePath: filePath)
    return n > 0 ? n : fallbackLayers
  }

  /// Bytes of weights one stage (text encoder or dit) may keep pinned on the GPU.
  /// 25% of the card stays free for activations, workspace growth and allocator slack.
  /// VRAM kept free for activations, workspace growth and allocator slack.
  public static let reservedFreeBytes: UInt64 = 1536 * 1_048_576

  /// Residency rule: a stage is read straight from the card whenever its weights plus
  /// the 1536 MB headroom still fit; otherwise it falls back to host-memory streaming.
  /// No percentage heuristics: the card either holds the whole stage or it does not.
  public static var residentWeightBudgetBytes: UInt64 {
    let total = deviceMemoryBytes
    return total > reservedFreeBytes ? total - reservedFreeBytes : total / 2
  }

  /// Directories the server actually has the models mounted in. A client names files with
  /// its *own* paths and the server maps them somewhere else, so a plain stat can come back
  /// empty; every stage then looks weightless and residency happily pins it. Sizes are the
  /// only input to the residency rules, so a missed resolve is not cosmetic.
  private static func resolveCheckpoint(_ path: String) -> String? {
    let fm = FileManager.default
    if fm.fileExists(atPath: path) { return path }
    let env = ProcessInfo.processInfo.environment["DT_MODEL_DIRS"] ?? ""
    var directories = env.split(separator: ":").map(String.init)
    directories.append("/grpc-models")
    directories.append("/models")
    let name = (path as NSString).lastPathComponent
    for directory in directories {
      let candidate = (directory as NSString).appendingPathComponent(name)
      if fm.fileExists(atPath: candidate) {
        if ProcessInfo.processInfo.environment["DT_TRACE_RESIDENCY"] != nil {
          print("[RESIDENCY-PATH] hit \(candidate)")
        }
        return candidate
      }
    }
    if ProcessInfo.processInfo.environment["DT_TRACE_RESIDENCY"] != nil {
      print("[RESIDENCY-PATH] miss path=\(path) name=\(name) dirs=\(directories)")
    }
    return nil
  }

  /// Footprint of one checkpoint (file + tensordata), resolved against the mounted dirs.
  public static func checkpointFootprint(_ path: String) -> UInt64 { checkpointBytes(path) }

  private static func checkpointBytes(_ path: String) -> UInt64 {
    let fm = FileManager.default
    var total: UInt64 = 0
    for suffix in ["", "-tensordata"] {
      guard let resolved = resolveCheckpoint(path + suffix) else { continue }
      if let attrs = try? fm.attributesOfItem(atPath: resolved),
        let size = attrs[.size] as? NSNumber
      {
        total += size.uint64Value
      }
    }
    return total
  }

  /// int8 形态的真实占用估算。pass46：q6p/i4x/q8p/i8x 在 sm75 上都以 int8 rowwise 参与
  /// GEMM（sm75 无 IMMA，走 dp4a/row-wise int8 路径），权重的 int8 展开约为文件大小的
  /// 1.3 倍：f16 展开约 2.6×文件（i4x 4.12GB→13.2GB、q6p 5.64GB→13.2GB 实测），int8 恰为
  /// f16 的一半。这个值只用来判断"能不能整块常驻"，不参与实际分配。
  public static func int8ResidentEstimateBytes(filePath: String) -> UInt64? {
    let bytes = checkpointBytes(filePath)
    guard bytes > 0 else { return nil }
    return bytes * 13 / 10
  }

  /// 该 DiT 能否以 int8 形态整块常驻：int8 权重 + 采样工作区仍需落在
  /// `residentWeightBudgetBytes`（卡总容量 - 1536MB 预留）之内。
  /// 判 false 时调用方保持原有逐层换入，判 true 才允许关掉全量 offload。
  public static func int8ResidentFits(filePath: String, workspaceBytes: UInt64 = 0) -> Bool {
    guard let int8 = int8ResidentEstimateBytes(filePath: filePath) else { return false }
    return int8 + workspaceBytes <= residentWeightBudgetBytes
  }

  /// Size-aware residency: a stage streams its weights from host memory only when
  /// they do not fit inside `residentWeightBudgetBytes`. The version/device-class
  /// heuristic cannot see the checkpoint and assumes unified memory, so it must not
  /// decide alone.
  public static func streamingPreferred(
    filePaths: [String], workspaceBytes: UInt64 = 0
  ) -> Bool {
    let bytes = filePaths.reduce(UInt64(0)) { $0 + checkpointBytes($1) }
    // 大模型（占位文件、外部路径、挂载抖动）解析不出可信大小时，绝不能回落到"可常驻"：
    // 一个 17 GiB 的 DiT 按常驻加载会在 10.2 GB 闸门上直接 abort。未知一律按流式处理，
    // 代价只是慢一点，判错的代价是整条请求失败。
    if bytes < UInt64(512) * 1_048_576, workspaceBytes > 0 {
      if ProcessInfo.processInfo.environment["DT_TRACE_RESIDENCY"] != nil {
        print("[RESIDENCY] weights=\(bytes) bytes unknown -> stream")
      }
      return true
    }
    guard bytes > 0 else { return false }
    let hint = PipelineHint.shared
    if hint.controlHintCount > 0, hint.generatorBytes > 0, bytes >= hint.generatorBytes / 2 {
      return true
    }
    if hint.forceGeneratorStreaming, hint.generatorBytes > 0,
      bytes >= hint.generatorBytes / 2
    {
      hint.forceGeneratorStreaming = false
      if ProcessInfo.processInfo.environment["DT_TRACE_RESIDENCY"] != nil {
        print("[RESIDENCY] generator weights=\(bytes >> 20)MB forced stream (encoder kept resident)")
      }
      return true
    }
    let total = bytes + workspaceBytes
    let stream = total > residentWeightBudgetBytes
    if ProcessInfo.processInfo.environment["DT_TRACE_RESIDENCY"] != nil {
      print("[RESIDENCY] weights=\(bytes >> 20)MB ws=\(workspaceBytes >> 20)MB total=\(total >> 20)MB budget=\(residentWeightBudgetBytes >> 20)MB stream=\(stream)")
    }
    return stream
  }

  public static func streamingPreferred(filePath: String, workspaceBytes: UInt64 = 0) -> Bool {
    streamingPreferred(filePaths: [filePath], workspaceBytes: workspaceBytes)
  }

  /// Budget for a *first* stage that will be followed by the DiT.
  ///
  /// The encoder is called once, its conditioning is then frozen, and the DiT that follows
  /// is usually the largest thing in the pipeline (the qwen-edit 2509 DiT is 17 GiB). Judging
  /// the encoder on the whole card therefore pins 8.6 GiB — the 7.3 GiB text tower plus the
  /// 1.3 GiB vision tower — and leaves ~0.5 GiB for the DiT, which is a guaranteed stop. Half
  /// the card keeps the encoder fast on small towers (zImage's 4.2 GiB still fits) while
  /// leaving room for the next stage on the big ones.
  public static var encoderResidentBudgetBytes: UInt64 {
    let hint = PipelineHint.shared
    if hint.generatorBytes > residentWeightBudgetBytes {
      // The generator (DiT) cannot fit next to a resident encoder, and the conditioning it
      // produces is frozen the moment text encoding ends: reserve a stream window for the
      // DiT and let the encoder stream its own weights back out instead of pinning 8.6 GiB.
      // Full-budget residency was measured at 25.9s encode (+15s saved) but the encoder
      // graph still holds VRAM when the DiT starts allocating, so 8750MB encoder +
      // activations hit [VRAM-STOP] at 10.79GB on a 10.2GB cap. The 15s is not worth an
      // abort: keep the windowed budget (streaming) until the encoder graph is torn down
      // explicitly before DiT allocation.
      let window = min(UInt64(4096) * 1_048_576, residentWeightBudgetBytes / 2)
      return residentWeightBudgetBytes > window ? residentWeightBudgetBytes - window : 0
    }
    return residentWeightBudgetBytes
  }


  /// 分段预取（pass45-P0）：`posix_fadvise(POSIX_FADV_WILLNEED)` 让内核把 checkpoint
  /// 的一段页异步拉进 page cache，本进程不占内存、不阻塞。
  ///
  /// 为什么不是整文件读：ccv 逐 tensor 读时实测 ~110 MB/s，8 MiB 块整文件读 ~425 MB/s，
  /// 但整文件读一个 17.58 GiB 的 DiT 要 41s 而且把 page cache 全冲掉，编码器同时在用盘时会
  /// 互相踩。分段预取只覆盖前 `windowMB` 的窗口（默认 1 GiB），把"第一层开始算之前必须到齐"
  /// 的那一段提前拉到内存，剩下的边走边取。
  static func prefetchSegments(filePaths: [String], windowMB: Int = 1_024, label: String = "generator") {
    #if canImport(Glibc)
    guard !filePaths.isEmpty else { return }
    let trace = ProcessInfo.processInfo.environment["DT_TRACE_RESIDENCY"] != nil
    let window = Int64(max(windowMB, 64)) << 20
    let segment: Int64 = 64 << 20
    for path in filePaths {
      let fm = FileManager.default
      let blobs = path + "-tensordata"
      let source = fm.fileExists(atPath: blobs) ? blobs : path
      guard let attrs = try? fm.attributesOfItem(atPath: source),
        let size = (attrs[.size] as? NSNumber)?.int64Value, size > Int64(1 << 30)
      else { continue }
      let start = Date()
      let fd = open(source, O_RDONLY)
      guard fd >= 0 else { continue }
      var off: Int64 = 0
      var advised: Int64 = 0
      while off < size, advised < window {
        let len = min(segment, min(size - off, window - advised))
        posix_fadvise(fd, off_t(off), off_t(len), POSIX_FADV_WILLNEED)
        off += len
        advised += len
      }
      close(fd)
      if trace {
        let ms = Int(Date().timeIntervalSince(start) * 1000)
        print(
          "[PREFETCH] \(label) \((source as NSString).lastPathComponent) ahead=\(advised >> 20)MB/\(size >> 20)MB in \(ms)ms (async)"
        )
      }
    }
    #endif
  }

  /// Warm the generator weights into page cache, sequentially.
  ///
  /// ccv pulls weights tensor by tensor, which measures ~110 MB/s on this disk; the same
  /// file read in 8 MiB blocks runs at ~425 MB/s. This runs at the exact moment text
  /// encoding finishes, when the GPU still has the conditioning to chew on and the disk
  /// has nothing else to do, so the following generator load finds its tensors in memory.
  /// DT_WEIGHT_PREFETCH=0 turns it off; DT_WEIGHT_PREFETCH=1 forces it for small models too.
  static func warmGeneratorWeights() {
    #if canImport(Glibc)
    let paths = PipelineHint.shared.generatorFilePaths
    guard !paths.isEmpty else { return }
    let forced = ProcessInfo.processInfo.environment["DT_WEIGHT_PREFETCH"] == "1"
    let disabled = ProcessInfo.processInfo.environment["DT_WEIGHT_PREFETCH"] == "0"
    if disabled && !forced { return }
    let trace = ProcessInfo.processInfo.environment["DT_TRACE_RESIDENCY"] != nil
    for path in paths {
      let fm = FileManager.default
      let blobs = path + "-tensordata"
      let source = fm.fileExists(atPath: blobs) ? blobs : path
      guard let attrs = try? fm.attributesOfItem(atPath: source),
        let size = (attrs[.size] as? NSNumber)?.int64Value, size > 0
      else { continue }
      // Small checkpoints are read in a handful of tensors anyway; do not pay for them.
      if size < 1 << 30 && !forced { continue }
      let start = Date()
      let fd = open(source, O_RDONLY)
      guard fd >= 0 else { continue }
      defer { close(fd) }
      let block = 8 << 20
      guard let buffer = malloc(block) else { continue }
      defer { free(buffer) }
      var total = 0
      while true {
        let n = read(fd, buffer, block)
        if n <= 0 { break }
        total += n
      }
      let seconds = Date().timeIntervalSince(start)
      if trace {
        let mb = total >> 20
        let mbps = seconds > 0 ? Int(Double(mb) / seconds) : mb
        print(
          "[PREFETCH] \((source as NSString).lastPathComponent) \(mb)MB in \(String(format: "%.1f", seconds))s (\(mbps)MB/s)"
        )
      }
    }
    #endif
  }

  /// 文本编码结束后的模型保留策略。
  /// 12 GB 卡上 12.5 GiB 的 qwen 文本塔一旦驻留就再也放不下 17 GiB 的 DiT，
  /// 而 conditioning 在 textEncoded 那一刻已经冻结，模型没有继续驻留的理由。
  /// DT_ENCODER_RELEASE=0 可退回旧行为（保留模型以便同一请求内复用）。
  public static func retainedTextModels<T>(_ models: [T]) -> [T] {
    if let env = ProcessInfo.processInfo.environment["DT_ENCODER_RELEASE"], env == "0" {
      return models
    }
    if ProcessInfo.processInfo.environment["DT_TRACE_RESIDENCY"] != nil {
      print("[RESIDENCY] release encoder models=\(models.count)")
    }
    // pass45-P0：默认改成非阻塞分段预取（fadvise WILLNEED），只在 DT_WEIGHT_PREFETCH=1
    // 时退回旧的整文件读（A/B 用）。整文件读 17.58 GiB 要 41s，且会把编码器刚用过的
    // page cache 冲掉；窗口预取只拉首段，DiT 首层不必等盘。
    if ProcessInfo.processInfo.environment["DT_WEIGHT_PREFETCH"] == "1" {
      warmGeneratorWeights()
    } else {
      let win = Int(ProcessInfo.processInfo.environment["DT_PREFETCH_WIN_MB"] ?? "") ?? 1_024
      prefetchSegments(filePaths: PipelineHint.shared.generatorFilePaths, windowMB: win)
    }
    return []
  }

  public static func streamingPreferredForEncoder(filePaths: [String]) -> Bool {
    let bytes = filePaths.reduce(UInt64(0)) { $0 + checkpointBytes($1) }
    guard bytes > 0 else { return false }
    let budget = encoderResidentBudgetBytes
    let stream = bytes > budget || PipelineHint.shared.imageConditioned
    // pass45-P0：编码器流式时的分段预取。**实测结论：默认关闭**——1024 双参考冷启动
    // 46.81s(vs 基线 41.52s)、暖 50.72s(vs 50.15s)，1024 档没有任何收益，冷启动时
    // 预取与编码器自身读盘争抢反而更慢。只在"单参考 + 明确要开"时启用（换脸单图形态
    // 值得在真机再验一轮）。DT_ENCODER_PREFETCH=1 打开，=0/未设关闭。
    let refs = PipelineHint.shared.referenceCount
    if stream, ProcessInfo.processInfo.environment["DT_ENCODER_PREFETCH"] == "1", refs <= 1 {
      let win = Int(ProcessInfo.processInfo.environment["DT_ENCODER_PREFETCH_WIN_MB"] ?? "") ?? 2_048
      prefetchSegments(filePaths: filePaths, windowMB: win, label: "encoder")
    }
    if ProcessInfo.processInfo.environment["DT_TRACE_RESIDENCY"] != nil {
      print("[RESIDENCY] encoder weights=\(bytes >> 20)MB budget=\(budget >> 20)MB stream=\(stream) paths=\(filePaths.map { ($0 as NSString).lastPathComponent })")
    }
    return stream
  }


  /// Rough activation + workspace footprint for a canvas: ~2 GiB base plus ~2 GiB per
  /// megapixel. Only used for residency, so it deliberately overshoots: overshooting
  /// makes a stage stream (slower but safe), undershooting would let the guard abort.
  public static func workspaceEstimateBytes(width: Int, height: Int) -> UInt64 {
    let megapixels = Double(max(width, 1) * max(height, 1)) / 1_048_576.0
    let gib = 1.5 + 1.5 * max(megapixels, 0.25)
    return UInt64(gib * 1_073_741_824.0)
  }
}
