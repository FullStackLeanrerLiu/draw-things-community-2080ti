import Foundation
import NNC

/// 进程级的文本编码结果缓存。
///
/// 同模型 / 同 LoRA / 同提示词 / 同尺寸在 `DT_TEXT_CACHE_TTL`（默认 180 s）内重复请求时，直接复用上一次的
/// conditioning（host 内存里几 MB 的 fp16 张量），整条文本编码链路被跳过。
///
/// 关键点：DynamicGraph 的 tensor 在采样跑完之前没有真实数据（`rawValue` 只是占位），
/// 因此这里用 `arm()` 先挂起，等 `flushPending()`（解码之后、图已执行）再真正拷到 CPU。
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
  private var pending:
    (key: String, tensors: [DynamicGraph.Tensor<FloatType>], uncond: Int, cond: Int)? = nil
  private var pendingAt: Date? = nil
  private var warnedEmpty = false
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

  /// 键 = 所有会改变 conditioning 的输入。尺寸必须进键：同 prompt 换分辨率条件形状不同。
  public func key(
    version: String, encoder: [String], text: String, negativeText: String, loras: [String],
    modifier: String, guidanceEmbed: Float, batchSize: Int, images: Int, paddedLength: Int,
    width: Int, height: Int, clipSkip: Int, textEncoderVersion: String, contentFingerprint: String
  ) -> String {
    "\(version)|enc=\(encoder.joined(separator: ","))|lora=\(loras.joined(separator: ","))"
      + "|mod=\(modifier)|g=\(guidanceEmbed)|b=\(batchSize)|img=\(images)|len=\(paddedLength)"
      + "|wh=\(width)x\(height)|clipSkip=\(clipSkip)|tev=\(textEncoderVersion)"
      + "|fp=\(contentFingerprint)|pos=\(text)|neg=\(negativeText)"
  }

  /// pass45-P1：图像条件请求的内容指纹。
  ///
  /// 参考图/视觉 token 决定 conditioning，旧键只记“有几张图 + 尺寸”，同数量不同图会错误命中，
  /// 表现就是 pass37-A 的“命中后 DiT 输出冻结”。这里对宿主张量做稀疏采样（12×12 网格 × 前 3 通道）
  /// 量化哈希：两张不同的参考图几乎不可能同哈希，而同图重复请求逐位一致。
  /// 采样只读 ~1e3 个元素，成本远低于一次 8.4GB 编码器流式加载（实测 25.6s）。
  public static func fingerprint(of tensors: [Tensor<FloatType>]) -> String {
    guard !tensors.isEmpty else { return "" }
    var hash: UInt64 = 0xcbf2_9ce4_8422_2325  // FNV-1a 64 初值
    func mix(_ value: FloatType) {
      // 张量元素是 Float16（FloatType），量化到 1/65536 精度足够区分参考图，且对 ±1 归一化输入无损。
      let q = Int64((Float(value) * 65536).rounded())
      hash = (hash ^ UInt64(bitPattern: q)) &* 0x100_0000_01b3
    }
    func mix(_ value: Int) {
      hash = (hash ^ UInt64(bitPattern: Int64(value))) &* 0x100_0000_01b3
    }
    let grid = 12
    for tensor in tensors {
      let shape = tensor.shape
      mix(shape.count)
      for d in shape { mix(d) }
      guard shape.count >= 3 else { continue }
      let h = shape[shape.count - 3]
      let w = shape[shape.count - 2]
      let c = shape[shape.count - 1]
      guard h > 0, w > 0, c > 0 else { continue }
      let channels = min(c, 3)
      for gy in 0 ..< grid {
        let y = min(h - 1, (h - 1) * gy / grid)
        for gx in 0 ..< grid {
          let x = min(w - 1, (w - 1) * gx / grid)
          for ch in 0 ..< channels {
            if shape.count == 4 {
              mix(tensor[0, y, x, ch])
            } else {
              mix(tensor[y, x, ch])
            }
          }
        }
      }
    }
    return String(format: "f%016llx", hash)
  }

  public func lookup(
    _ key: String, graph: DynamicGraph
  ) -> (tensors: [DynamicGraph.Tensor<FloatType>], tokenLengthUncond: Int, tokenLengthCond: Int)? {
    guard isEnabled else { return nil }
    lock.lock()
    // 走到这里说明一个新请求开始了：上一次的挂起快照若还在，就是没 flush 掉的残骸。
    dropPendingLocked("next request began")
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
    // 主机张量直接 variable() 注回图里，GPU 端会读到 CPU 指针 -> 灰糊图。
    // 必须先显式搬到 device，再由 graph 接管。
    let tensors = hit.tensors.map { graph.variable($0.toGPU(0)) }
    if tracing {
      print(
        "[TEXT-CACHE] hit age=\(String(format: "%.1f", age))s bytes=\(hit.bytes >> 10)KB tensors=\(tensors.count) slots=\(order.count)"
      )
    }
    return (tensors, hit.tokenLengthUncond, hit.tokenLengthCond)
  }

  /// 挂起的快照持有的是 `DynamicGraph.Tensor` 句柄，句柄会把文本塔那张编译图连同
  /// 7B-q8p 的权重一起钉在显存里（`[VRAM-STOP] site=workspace net=4MB reclaim=0MB
  /// used=11263MB free=0MB` 就是这么来的）。如果某条生成路径没走到 `flushPending()`
  /// （当前只有 txt2img 那一条接了缓存，img2img/inpaint 几条根本没接），这个句柄就
  /// 永远挂着，下一个请求空闲下来仍占着 8.7GB。所以下一个请求进来时必须主动丢掉。
  /// 调用前必须已持锁。
  @discardableResult
  private func dropPendingLocked(_ reason: String) -> Bool {
    guard pending != nil else { return false }
    pending = nil
    pendingAt = nil
    if tracing {
      print("[TEXT-CACHE] drop pending (\(reason))")
    }
    return true
  }

  /// 记下本次编码产物，等图执行后再落盘。
  public func arm(
    _ key: String, tensors: [DynamicGraph.Tensor<FloatType>], tokenLengthUncond: Int,
    tokenLengthCond: Int
  ) {
    guard isEnabled else { return }
    lock.lock()
    dropPendingLocked("re-arm without flush")
    pending = (key, tensors, tokenLengthUncond, tokenLengthCond)
    pendingAt = Date()
    lock.unlock()
  }

  /// pass42b: 每个 generate 请求入口无条件调用。image-conditioned / img2img / inpaint /
  /// 双参考等路径不经过 lookup()，其内部 dropPendingLocked 不会执行；这里在请求最开始
  /// 丢弃上一轮可能残留的 GPU 句柄快照（pending 会钉住文本塔编译图与权重，约 8.7GB，
  /// 历史上表现为 [VRAM-STOP] used=11263MB free=0 后 Signal 6 abort）。
  public func resetForNewRequest() {
    lock.lock()
    let dropped = dropPendingLocked("new request began (unconditional reset)")
    lock.unlock()
    if dropped, tracing {
      print("[TEXT-CACHE] resetForNewRequest dropped pending GPU snapshot")
    }
  }

  /// 在解码之后调用：此时图已执行，张量有真实数据，可以安全拷到 CPU。
  public func flushPending() {
    guard isEnabled else { return }
    lock.lock()
    guard let p = pending else {
      lock.unlock()
      return
    }
    pending = nil
    pendingAt = nil
    lock.unlock()
    let hosts = p.tensors.map { $0.rawValue.toCPU() }
    let shapes = hosts.map { $0.shape }
    let bytes = hosts.reduce(0) {
      $0 + $1.shape.reduce(1, *) * MemoryLayout<FloatType>.size
    }
    // 惰性图张量在这里可能已经被底层缓冲回收（shape 为空或只剩几个元素），
    // 这种快照存了就是毒药（命中后出灰糊图），必须拒存。
    // lengths/mask 这类伴生张量本来就很小，只要有一个主体张量是真材料化的就算数。
    let materialized = shapes.contains { $0.count >= 2 && $0.reduce(1, *) >= 1 << 16 }
    guard bytes >= 1 << 16, materialized else {
      if !warnedEmpty {
        warnedEmpty = true
        print(
          "[TEXT-CACHE] skip store: not materialized shapes=\(shapes.map { "\($0)" }.joined(separator: ",")) bytes=\(bytes)"
        )
      }
      return
    }
    insert(p.key, hosts: hosts, tokenLengthUncond: p.uncond, tokenLengthCond: p.cond, bytes: bytes)
  }

  private func insert(
    _ key: String, hosts: [Tensor<FloatType>], tokenLengthUncond: Int, tokenLengthCond: Int,
    bytes: Int
  ) {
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
        "[TEXT-CACHE] store bytes=\(bytes >> 10)KB tensors=\(hosts.count) ttl=\(Int(ttl))s slots=\(count)"
      )
    }
  }

  public func invalidateAll() {
    lock.lock()
    entries.removeAll()
    order.removeAll()
    pending = nil
    lock.unlock()
  }
}
