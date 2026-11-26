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

  /// Bytes of weights one stage (text encoder or dit) may keep pinned on the GPU.
  /// 25% of the card stays free for activations, workspace growth and allocator slack.
  public static var residentWeightBudgetBytes: UInt64 { deviceMemoryBytes * 17 / 20 }

  private static func checkpointBytes(_ path: String) -> UInt64 {
    let fm = FileManager.default
    var total: UInt64 = 0
    for candidate in [path, path + "-tensordata"] {
      if let attrs = try? fm.attributesOfItem(atPath: candidate),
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
    guard bytes > 0 else { return false }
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
  public static var encoderResidentBudgetBytes: UInt64 { deviceMemoryBytes * 7 / 10 }

  public static func streamingPreferredForEncoder(filePaths: [String]) -> Bool {
    let bytes = filePaths.reduce(UInt64(0)) { $0 + checkpointBytes($1) }
    guard bytes > 0 else { return false }
    let stream = bytes > encoderResidentBudgetBytes
    if ProcessInfo.processInfo.environment["DT_TRACE_RESIDENCY"] != nil {
      print("[RESIDENCY] encoder weights=\(bytes >> 20)MB budget=\(encoderResidentBudgetBytes >> 20)MB stream=\(stream)")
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
