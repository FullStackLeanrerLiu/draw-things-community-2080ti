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
    /// 走过的档位说明，进日志用。
    public var steps: [String]

    public var totalBytes: UInt64 { kvBytes + ditResidentBytes + workspaceBytes }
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
