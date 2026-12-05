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

  /// What the card looks like *right now*, split into "free" and "held by somebody else".
  ///
  /// `deviceMemoryBytes` is the card's total and says nothing about what else is on it. This
  /// box also runs games and photo editors, and a second server container can be started
  /// next to this one; either can own a few hundred MiB to several GiB. A residency decision
  /// made against the total then over-commits, and the failure mode is not a clean error --
  /// the request pins until free==0, cuDNN stops getting workspace, and decode drops to a
  /// fraction of peak (measured 1.7 TFLOPS against a 13.4 TFLOPS FP32 peak).
  ///
  /// Our own footprint is subtracted out via the compute-apps list so that growth of our own
  /// graph is never mistaken for contention. Sampled with a short TTL: nvidia-smi is a
  /// process spawn and this is consulted once per stage, not per op.
  public struct DeviceMemorySnapshot: Sendable {
    public var total: UInt64 = 0
    public var free: UInt64 = 0
    public var own: UInt64 = 0
    public var external: UInt64 { total > free + own ? total - free - own : 0 }
  }

  private final class MemoryProbe: @unchecked Sendable {
    static let shared = MemoryProbe()
    private let lock = NSLock()
    private var cached = DeviceMemorySnapshot()
    private var stamp: TimeInterval = 0
    func read() -> DeviceMemorySnapshot {
      lock.lock()
      defer { lock.unlock() }
      let now = Date().timeIntervalSince1970
      if stamp > 0, now - stamp < 2.0 { return cached }
      cached = ResidencyPolicy.queryMemorySnapshot()
      stamp = now
      return cached
    }
  }

  public static var deviceMemorySnapshot: DeviceMemorySnapshot { MemoryProbe.shared.read() }

  public static var freeDeviceMemoryBytes: UInt64 { deviceMemorySnapshot.free }

  /// Bytes currently held by other processes on the card; 0 when the driver cannot be asked.
  public static var externalDeviceUsageBytes: UInt64 { deviceMemorySnapshot.external }

  #if !canImport(Metal)
    private static func nvidiaSmi(_ arguments: [String]) -> [String] {
      for candidate in ["/usr/bin/nvidia-smi", "/usr/local/nvidia/bin/nvidia-smi"] {
        guard FileManager.default.isExecutableFile(atPath: candidate) else { continue }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: candidate)
        process.arguments = arguments
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = Pipe()
        guard (try? process.run()) != nil else { continue }
        process.waitUntilExit()
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        let text = String(data: data, encoding: .utf8) ?? ""
        return text.split(separator: "\n").map { $0.trimmingCharacters(in: .whitespaces) }
      }
      return []
    }

    private static func queryMemorySnapshot() -> DeviceMemorySnapshot {
      var snapshot = DeviceMemorySnapshot()
      guard
        let line = nvidiaSmi(["--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"])
          .first
      else { return snapshot }
      let fields = line.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
      guard fields.count >= 2, let total = UInt64(fields[0]), let free = UInt64(fields[1]) else {
        return snapshot
      }
      snapshot.total = total * 1_048_576
      snapshot.free = free * 1_048_576
      let pid = ProcessInfo.processInfo.processIdentifier
      var own: UInt64 = 0
      for row in nvidiaSmi(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]) {
        let cols = row.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
        guard cols.count >= 2, let appPid = Int32(cols[0]), let used = UInt64(cols[1]) else { continue }
        if appPid == pid { own += used * 1_048_576 }
      }
      snapshot.own = own
      return snapshot
    }
  #else
    private static func queryMemorySnapshot() -> DeviceMemorySnapshot { DeviceMemorySnapshot() }
  #endif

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

  /// Extra headroom kept free when the card is shared: the conv/decode workspace is the
  /// first thing to go without it, and a request without workspace does not slow down,
  /// it stops (measured: `[VRAM] workspace need=53MB used=11263MB free=0MB` on repeat,
  /// then no stage advance at all).
  public static let contendedReserveBytes: UInt64 = 2560 * 1_048_576

  /// The budget a stage is actually judged against: the static rule, capped by what is
  /// *free right now* minus headroom. An external process (a game, a photo editor, a
  /// second server) shrinks this without any other change.
  ///
  /// Free, not free+own. Own bytes are already spoken for by the stage that holds them, so
  /// adding them back double-books the card: with the DiT pinned at 3930 MB, free+own read
  /// 9728 MB and admitted an 8371 MB encoder next to it, which is exactly the
  /// used=11263MB / free=0MB / no-workspace state. A new stage may only claim what nobody
  /// is holding yet.
  public static var residentBudgetBytes: UInt64 {
    let rule = residentWeightBudgetBytes
    let snapshot = deviceMemorySnapshot
    guard snapshot.total > 0, snapshot.free > 0 else { return rule }
    let reserve = reservedFreeBytes + (isContended ? contendedReserveBytes : 0)
    let available = min(snapshot.total, snapshot.free)
    let usable = available > reserve ? available - reserve : 0
    if ProcessInfo.processInfo.environment["DT_TRACE_RESIDENCY"] != nil, usable < rule {
      print(
        "[RESIDENCY] contention: external=\(snapshot.external >> 20)MB free=\(snapshot.free >> 20)MB own=\(snapshot.own >> 20)MB reserve=\(reserve >> 20)MB budget=\(usable >> 20)MB (rule=\(rule >> 20)MB) -> degrade"
      )
    }
    return min(usable, rule)
  }

  /// True when another process is holding part of the card. Callers use this to pick the
  /// *cheap* way of shrinking their own footprint: block-level swapping of the weights
  /// (graph kept, weights copied in per use) instead of discarding the graph and re-reading
  /// the checkpoint on demand, which re-reads several GB per step and turns a 3 s step into
  /// minutes. Anything above 512 MiB counts: a browser with hardware acceleration, a photo
  /// editor, a game launcher or a second server all sit in that range.
  public static var isContended: Bool {
    deviceMemorySnapshot.external > 512 * 1_048_576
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
    // Contention-aware residency: when something else has taken part of the card, the
    // budget is whatever is actually free minus the headroom, not the card's total.
    // Degrading to block streaming here is the difference between "runs slower" and
    // "pins until free==0 and then decodes at ~1/10 of peak, or aborts".
    let budget = residentBudgetBytes
    let stream = total > budget
    if ProcessInfo.processInfo.environment["DT_TRACE_RESIDENCY"] != nil {
      print("[RESIDENCY] weights=\(bytes >> 20)MB ws=\(workspaceBytes >> 20)MB total=\(total >> 20)MB budget=\(budget >> 20)MB stream=\(stream)")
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
