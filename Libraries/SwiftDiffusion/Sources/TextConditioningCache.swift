import Foundation
import NNC

/// 进程级的文本编码结果缓存。
///
/// 同模型 / 同 LoRA / 同提示词在 `DT_TEXT_CACHE_TTL`（默认 180 s）内重复请求时，直接复用上一次的
/// conditioning（host 内存里几 MB 的 fp16 张量），整条文本编码链路被跳过：不再读 8.4 GB 的编码器
/// ckpt，也不再跑编码器前向。键里带 encoder 文件、LoRA 文件名、modifier、batch、图像数与 padded
/// 长度，避免跨配置误命中。
///
/// 环境变量：
///   DT_TEXT_CACHE=0        关闭
///   DT_TEXT_CACHE_TTL=180  命中窗口（秒）
///   DT_TEXT_CACHE_SLOTS=4  LRU 槽位
public final class TextConditioningCache {
  public static let shared = TextConditioningCache()

  private struct Stored {
    let tensors: [Tensor<FloatType>]
    let tokenLengthUncond: Int
    let tokenLengthCond: Int
    let storedAt: Date
    let bytes: Int
  }

  private var entries: [String: Stored] = [:]
  private var order: [String] = []
  private let lock = NSLock()

  public var isEnabled: Bool {
    ProcessInfo.processInfo.environment["DT_TEXT_CACHE"] != "0"
  }

  private var ttl: TimeInterval {
    guard let raw = ProcessInfo.processInfo.environment["DT_TEXT_CACHE_TTL"],
      let value = TimeInterval(raw), value > 0
    else { return 180 }
    return value
  }

  private var slots: Int {
    guard let raw = ProcessInfo.processInfo.environment["DT_TEXT_CACHE_SLOTS"],
      let value = Int(raw), value > 0
    else { return 4 }
    return value
  }

  private var tracing: Bool {
    ProcessInfo.processInfo.environment["DT_TRACE_RESIDENCY"] != nil
      || ProcessInfo.processInfo.environment["DT_TEXT_CACHE_LOG"] != nil
  }

  /// 键 = 所有会改变 conditioning 的输入。提示词可能很长，但串行服务下字典查找足够快。
  public func key(
    version: String, encoder: [String], text: String, negativeText: String, loras: [String],
    modifier: String, guidanceEmbed: Float, batchSize: Int, images: Int, paddedLength: Int
  ) -> String {
    "\(version)|enc=\(encoder.joined(separator: ","))|lora=\(loras.joined(separator: ","))"
      + "|mod=\(modifier)|g=\(guidanceEmbed)|b=\(batchSize)|img=\(images)|len=\(paddedLength)"
      + "|pos=\(text)|neg=\(negativeText)"
  }

  public func lookup(
    _ key: String, graph: DynamicGraph
  ) -> (tensors: [DynamicGraph.Tensor<FloatType>], tokenLengthUncond: Int, tokenLengthCond: Int)? {
    guard isEnabled else { return nil }
    lock.lock()
    guard let hit = entries[key] else {
      lock.unlock()
      return nil
    }
    let age = Date().timeIntervalSince(hit.storedAt)
    if age > ttl {
      entries[key] = nil
      order.removeAll { $0 == key }
      lock.unlock()
      if tracing {
        print("[TEXT-CACHE] expired age=\(String(format: "%.1f", age))s > ttl=\(Int(ttl))s")
      }
      return nil
    }
    // LRU 提位。
    order.removeAll { $0 == key }
    order.append(key)
    lock.unlock()
    let tensors = hit.tensors.map { graph.variable($0) }
    if tracing {
      print(
        "[TEXT-CACHE] hit age=\(String(format: "%.1f", age))s bytes=\(hit.bytes >> 20)MB tensors=\(tensors.count) slots=\(order.count)"
      )
    }
    return (tensors, hit.tokenLengthUncond, hit.tokenLengthCond)
  }

  public func store(
    _ key: String, tensors: [DynamicGraph.Tensor<FloatType>], tokenLengthUncond: Int,
    tokenLengthCond: Int
  ) {
    guard isEnabled else { return }
    let hosts = tensors.map { $0.rawValue.toCPU() }
    let bytes = hosts.reduce(0) {
      $0 + $1.shape.reduce(1, *) * MemoryLayout<FloatType>.size
    }
    lock.lock()
    entries[key] = Stored(
      tensors: hosts, tokenLengthUncond: tokenLengthUncond, tokenLengthCond: tokenLengthCond,
      storedAt: Date(), bytes: bytes)
    order.removeAll { $0 == key }
    order.append(key)
    while order.count > slots {
      let oldest = order.removeFirst()
      entries[oldest] = nil
    }
    let count = order.count
    lock.unlock()
    if tracing {
      print(
        "[TEXT-CACHE] store bytes=\(bytes >> 20)MB tensors=\(tensors.count) ttl=\(Int(ttl))s slots=\(count)"
      )
    }
  }

  public func invalidateAll() {
    lock.lock()
    entries.removeAll()
    order.removeAll()
    lock.unlock()
  }
}
