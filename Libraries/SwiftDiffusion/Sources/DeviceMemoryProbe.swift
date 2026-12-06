import Foundation

/// 实时显存探针。
///
/// 为什么单独一个文件：`KVLadder` 的每一档判断都依赖"现在还剩多少空闲显存"，
/// 而这个值必须来自**卡上的真实读数**，不能来自我们自己的记账（之前在
/// `residentBudgetBytes` 里把 `free + own` 相加 = 双记账，导致把 8.3 GB 的文本塔
/// 也钉进只剩 3 GB 的卡里，请求直接停死）。
///
/// 老实现的另一个坑：只试了 `/usr/bin/nvidia-smi` 与 `/usr/local/nvidia/bin/nvidia-smi`
/// 两个绝对路径，实测运行容器里两者都不存在 → 快照全 0 → 所有调用方静默退回静态规则，
/// 争用判定从来没生效过一次。这里按 `PATH` 逐个目录找，并把镜像里常见的位置兜住。
///
/// 这个文件目前是**惰性**的：没有任何调用点，编进去只是为了先确认它在容器里能读到真值。
public enum DeviceMemoryProbe {

  public struct Snapshot: Sendable, Equatable {
    /// 卡的总显存（字节）。
    public var totalBytes: Int
    /// `nvidia-smi` 报的空闲显存（字节）。这是唯一可信的"还能分配多少"。
    public var freeBytes: Int
    /// 卡上所有 compute 进程占用之和（字节），包含我们自己和外部程序。
    public var computeBytes: Int
    /// 本次采样时间（单调时钟秒），用于 TTL。
    public var sampledAt: Double

    public static let empty = Snapshot(totalBytes: 0, freeBytes: 0, computeBytes: 0, sampledAt: 0)

    public var isValid: Bool { totalBytes > 0 }

    /// 外部程序（不属于本进程）的占用。调用方传入自己记账的占用量。
    public func externalBytes(ownBytes: Int) -> Int {
      max(0, computeBytes - ownBytes)
    }
  }

  private static let lock = NSLock()
  private static var cached = Snapshot.empty
  private static var resolvedPath: String?
  private static var resolveFailed = false
  private static let ttlSeconds: Double = 2.0
  /// 容器里 nvidia-smi 的常见落点，PATH 里找不到时兜底。
  private static let fallbackPaths = [
    "/usr/bin/nvidia-smi",
    "/usr/local/nvidia/bin/nvidia-smi",
    "/usr/local/bin/nvidia-smi",
    "/opt/nvidia/bin/nvidia-smi",
    "/bin/nvidia-smi",
  ]

  /// 按 PATH 找 nvidia-smi，找不到再试固定路径。找到一次就缓存，失败也缓存（避免每 2s 反复 stat）。
  public static func nvidiaSmiPath() -> String? {
    lock.lock()
    defer { lock.unlock() }
    if let resolvedPath { return resolvedPath }
    if resolveFailed { return nil }
    let fm = FileManager.default
    var candidates: [String] = []
    if let path = ProcessInfo.processInfo.environment["PATH"] {
      for dir in path.split(separator: ":") where !dir.isEmpty {
        candidates.append(String(dir) + "/nvidia-smi")
      }
    }
    candidates.append(contentsOf: fallbackPaths)
    for c in candidates where fm.isExecutableFile(atPath: c) {
      resolvedPath = c
      return c
    }
    resolveFailed = true
    return nil
  }

  /// 读一次快照（带 2 s TTL）。读不到就返回 `.empty`，调用方必须自己处理"没有真值"的情况，
  /// 不要把它当成"显存充足"。
  public static func snapshot(forceRefresh: Bool = false) -> Snapshot {
    let now = Date().timeIntervalSince1970
    lock.lock()
    if !forceRefresh && cached.isValid && (now - cached.sampledAt) < ttlSeconds {
      let hit = cached
      lock.unlock()
      return hit
    }
    lock.unlock()

    guard let bin = nvidiaSmiPath() else { return .empty }
    guard let memLine = run(bin, ["--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"]) else {
      return .empty
    }
    let parts = memLine.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
    guard parts.count >= 2,
          let totalMiB = Int(parts[0]), let freeMiB = Int(parts[1]) else { return .empty }

    // compute-apps 在某些驱动/WSL 下会回 "[Not Found]" / "[N/A]"，解析失败就记 0。
    var computeBytes = 0
    if let apps = run(bin, ["--query-compute-apps=used_memory", "--format=csv,noheader,nounits"]) {
      for line in apps.split(separator: "\n") {
        let v = line.trimmingCharacters(in: .whitespaces)
        if let mib = Int(v) { computeBytes += mib * 1024 * 1024 }
      }
    }

    let snap = Snapshot(
      totalBytes: totalMiB * 1024 * 1024,
      freeBytes: freeMiB * 1024 * 1024,
      computeBytes: computeBytes,
      sampledAt: now)
    lock.lock()
    cached = snap
    lock.unlock()
    return snap
  }

  private static func run(_ bin: String, _ args: [String]) -> String? {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: bin)
    p.arguments = args
    let out = Pipe()
    p.standardOutput = out
    p.standardError = Pipe()
    do { try p.run() } catch { return nil }
    let data = out.fileHandleForReading.readDataToEndOfFile()
    p.waitUntilExit()
    guard p.terminationStatus == 0 else { return nil }
    let s = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines)
    return (s?.isEmpty ?? true) ? nil : s
  }
}
