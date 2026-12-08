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
    // pass37-B: KV 阶梯决策结果（由 LocalImageGenerator 写入，UNetProtocol 读取）
    var kvPrecision: String = "int8"
    var ditBlockSwap: Bool = false
    var referenceScale: Double = 1.0
    var layerWindowMB: Int = 0
    var kvPlanSummary: String = ""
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
  }

  public static func noteImageConditioning(_ on: Bool) {
    PipelineHint.shared.imageConditioned = on
    if on, ProcessInfo.processInfo.environment["DT_TRACE_RESIDENCY"] != nil {
      print("[RESIDENCY] image conditioned request -> encoder will stream")
    }
  }

  public static func noteControlHints(_ count: Int) {
    PipelineHint.shared.controlHintCount = count
    if count > 0, ProcessInfo.processInfo.environment["DT_TRACE_RESIDENCY"] != nil {
      print("[RESIDENCY] control hints=\(count) -> generator will stream")
    }
  }

  /// pass37-B: 记录本次请求的 KV/分层驻留阶梯决策，供 UNetProtocol 选择 offload 模式。
  public static func recordKVPlan(
    precision: String, ditBlockSwap: Bool, referenceScale: Double, layerWindowMB: Int,
    summary: String
  ) {
    let h = PipelineHint.shared
    h.kvPrecision = precision
    h.ditBlockSwap = ditBlockSwap
    h.referenceScale = referenceScale
    h.layerWindowMB = layerWindowMB
    h.kvPlanSummary = summary
  }

  public static var kvDitBlockSwap: Bool { PipelineHint.shared.ditBlockSwap }
  public static var kvLayerWindowMB: Int { PipelineHint.shared.layerWindowMB }
  public static var kvReferenceScale: Double { PipelineHint.shared.referenceScale }
  public static var kvPlanSummary: String { PipelineHint.shared.kvPlanSummary }

  /// pass43a: 热层（常驻 block）显存预算。仅在 KV 阶梯判定 uniBlockSwap（权重需块级换出）
  /// 时启用：保守取 2.5 GiB 与卡总量 22% 的较小值，给 KV/激活/workspace/分配器余量留足空间，
  /// 避免重蹈 pass42c 朴素跨请求保留导致的 DiT 阶段 VRAM-STOP。
  public static func hotWindowBudgetBytes() -> UInt64 {
    return min(UInt64(2_560) * 1_048_576, deviceMemoryBytes * 22 / 100)
  }

  /// pass43a: 把热层预算按 DiT 单 block 估算体积换算成常驻层数（clamp 0...12）。
  /// 显式 DT_DIT_LAYER_WINDOW 由调用方优先处理；这里只在 auto/未设置且处于块级换出时自适应。
  public static func adaptiveLayerWindowLayers(filePath: String, fallbackLayers: Int = 4) -> Int {
    guard kvDitBlockSwap else { return fallbackLayers }
    let footprint = checkpointFootprint(filePath)
    guard footprint > 0 else { return fallbackLayers }
    let perBlock = footprint / UInt64(KVLadder.layers)
    guard perBlock > 0 else { return fallbackLayers }
    let n = Int(hotWindowBudgetBytes() / perBlock)
    return max(0, min(n, 12))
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
    warmGeneratorWeights()
    return []
  }

  public static func streamingPreferredForEncoder(filePaths: [String]) -> Bool {
    let bytes = filePaths.reduce(UInt64(0)) { $0 + checkpointBytes($1) }
    guard bytes > 0 else { return false }
    let budget = encoderResidentBudgetBytes
    let stream = bytes > budget || PipelineHint.shared.imageConditioned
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
