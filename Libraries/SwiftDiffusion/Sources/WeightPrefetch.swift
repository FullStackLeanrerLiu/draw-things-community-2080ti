import Foundation

#if canImport(Glibc)
  import Glibc
#elseif canImport(Darwin)
  import Darwin
#endif

/// Warms the kernel page cache for the weights that the *next* pipeline stage will need.
///
/// Why this exists: text encoding spends 2.6-6.4s on the encoder while the DiT (4-6GB) and
/// VAE (0.6GB) files sit untouched on disk. Issuing `posix_fadvise(WILLNEED)` right before
/// the encoder runs lets the kernel read those files ahead asynchronously, so the DiT /
/// VAE stages start from RAM instead of a cold disk read. The pages are intentionally
/// left in page cache afterwards (it is reclaimable, and the next model switch reuses it).
/// Page cache is only dropped on container teardown, never per request.
public enum WeightPrefetch {
  private static let queue = DispatchQueue(label: "dt.weight-prefetch", qos: .utility)

  private static var isEnabled: Bool {
    ProcessInfo.processInfo.environment["DT_WEIGHT_PREFETCH"] != "0"
  }

  public static func warm(_ paths: [String]) {
    guard isEnabled else { return }
    let candidates = Set(paths.filter { !$0.isEmpty && FileManager.default.fileExists(atPath: $0) })
    guard !candidates.isEmpty else { return }
    queue.async {
      for path in candidates {
        // DrawThings stores big tensors in a <ckpt>-tensordata sidecar; warm that too.
        var files = [path]
        let sidecar = path + "-tensordata"
        if FileManager.default.fileExists(atPath: sidecar) {
          files.append(sidecar)
        }
        for file in files {
          let fd = open(file, O_RDONLY)
          guard fd >= 0 else { continue }
          _ = posix_fadvise(fd, 0, 0, POSIX_FADV_WILLNEED)
          close(fd)
        }
      }
    }
  }
}
