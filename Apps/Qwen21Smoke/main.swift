import DataModels
import Diffusion
import Foundation
import GRPCServer
import ImageGenerator
import ModelZoo
import NNC
import RemoteImageGenerator

func log(_ message: String) {
  print(message)
  fflush(stdout)
}

let host = ProcessInfo.processInfo.environment["DT_SMOKE_HOST"] ?? "127.0.0.1"
let port = Int(ProcessInfo.processInfo.environment["DT_SMOKE_PORT"] ?? "") ?? 7859
var outputPath = "/tmp/qwen21.ppm"

let client = ImageGenerationClientWrapper(deviceName: "qwen21-smoke")
try client.connect(host: host, port: port, TLS: false, hostnameVerification: false, sharedSecret: nil)
defer { try? client.disconnect() }

var serverIdentifier: UInt64 = 0
let semaphore = DispatchSemaphore(value: 0)
client.echo { success, authenticated, _, _, identifier in
  log("echo success=\(success) authenticated=\(authenticated) serverIdentifier=\(identifier)")
  serverIdentifier = identifier
  semaphore.signal()
}
guard semaphore.wait(timeout: .now() + 15) == .success else {
  log("FAIL: echo timed out")
  exit(2)
}
guard serverIdentifier != 0 else {
  log("FAIL: echo returned no serverIdentifier")
  exit(2)
}

var modelName = "qwen_image_2.1_turbo_i4x.ckpt"
var imageWidth = 1024
var imageHeight = 1024
var steps = 8
var cfg: Float = 1
var shift: Float = 6.5
var seed: Int64 = 42
var tiledDecode = false
var tileW: UInt16 = 10
var tileH: UInt16 = 10
var tileOverlap: UInt16 = 0
var tiledGen = false
var genTileW: UInt16 = 16
var genTileH: UInt16 = 16
var genTileOverlap: UInt16 = 2
var prompt = "a red cube on a table, studio lighting"
var negativePrompt = ""
var loraFile: String? = nil
var loraWeight: Float = 1.0
var imagePaths: [String] = []
var maskPath: String? = nil
var strength: Float = 1.0
var refsOnly = false
let args = CommandLine.arguments
var argIndex = 1
while argIndex < args.count {
  switch args[argIndex] {
  case "--model": argIndex += 1; if argIndex < args.count { modelName = args[argIndex] }
  case "--size": argIndex += 1; if argIndex < args.count { imageWidth = Int(args[argIndex]) ?? imageWidth; imageHeight = imageWidth }
  case "--width": argIndex += 1; if argIndex < args.count { imageWidth = Int(args[argIndex]) ?? imageWidth }
  case "--height": argIndex += 1; if argIndex < args.count { imageHeight = Int(args[argIndex]) ?? imageHeight }
  case "--prompt": argIndex += 1; if argIndex < args.count { prompt = args[argIndex] }
  case "--negative": argIndex += 1; if argIndex < args.count { negativePrompt = args[argIndex] }
  case "--lora":
    argIndex += 1; if argIndex < args.count { loraFile = args[argIndex] }
    argIndex += 1; if argIndex < args.count { loraWeight = Float(args[argIndex]) ?? loraWeight }
  case "--image":
    argIndex += 1; if argIndex < args.count { imagePaths.append(args[argIndex]) }
  case "--refs-only":
    refsOnly = true
  case "--mask": argIndex += 1; if argIndex < args.count { maskPath = args[argIndex] }
  case "--strength": argIndex += 1; if argIndex < args.count { strength = Float(args[argIndex]) ?? strength }
  case "--out": argIndex += 1; if argIndex < args.count { outputPath = args[argIndex] }
  case "--steps": argIndex += 1; if argIndex < args.count { steps = Int(args[argIndex]) ?? steps }
  case "--cfg": argIndex += 1; if argIndex < args.count { cfg = Float(args[argIndex]) ?? cfg }
  case "--shift": argIndex += 1; if argIndex < args.count { shift = Float(args[argIndex]) ?? shift }
  case "--seed": argIndex += 1; if argIndex < args.count { seed = Int64(args[argIndex]) ?? seed }
  case "--tiled-gen":
    tiledGen = true
    argIndex += 1; if argIndex < args.count { genTileW = UInt16((Int(args[argIndex]) ?? 1024) / 64) }
    argIndex += 1; if argIndex < args.count { genTileH = UInt16((Int(args[argIndex]) ?? 1024) / 64) }
    argIndex += 1; if argIndex < args.count { genTileOverlap = UInt16((Int(args[argIndex]) ?? 128) / 64) }
  case "--tile":
    tiledDecode = true
    argIndex += 1; if argIndex < args.count { tileW = UInt16(args[argIndex]) ?? tileW }
    argIndex += 1; if argIndex < args.count { tileH = UInt16(args[argIndex]) ?? tileH }
    argIndex += 1; if argIndex < args.count { tileOverlap = UInt16(args[argIndex]) ?? tileOverlap }
  default: break
  }
  argIndex += 1
}
var builder = GenerationConfigurationBuilder(from: GenerationConfiguration.default)
builder.model = modelName
guard imageWidth % 64 == 0, imageHeight % 64 == 0 else {
  log("FAIL: width/height must be multiples of 64, got \(imageWidth)x\(imageHeight)")
  exit(5)
}
builder.startWidth = UInt16(imageWidth / 64)
builder.startHeight = UInt16(imageHeight / 64)
builder.steps = UInt32(steps)
builder.guidanceScale = cfg
builder.sampler = .dDIMTrailing
builder.shift = shift
builder.resolutionDependentShift = false
builder.seed = UInt32(seed)
if tiledDecode {
  builder.tiledDecoding = true
  builder.decodingTileWidth = tileW
  builder.decodingTileHeight = tileH
  builder.decodingTileOverlap = tileOverlap
}
if tiledGen {
  builder.tiledDiffusion = true
  builder.diffusionTileWidth = genTileW
  builder.diffusionTileHeight = genTileH
  builder.diffusionTileOverlap = genTileOverlap
}
if let loraFile {
  builder.loras = [LoRA(file: loraFile, weight: loraWeight, mode: .all)]
}
builder.strength = Float32(strength)
let configuration = builder.build()
log("configuration: model=\(configuration.model ?? "nil") steps=\(configuration.steps) cfg=\(configuration.guidanceScale) sampler=\(configuration.sampler) shift=\(configuration.shift) rdShift=\(configuration.resolutionDependentShift) loras=\(configuration.loras.map { $0.file ?? "none" }) tiledGen=\(configuration.tiledDiffusion)(\(Int(configuration.diffusionTileWidth) * 64)x\(Int(configuration.diffusionTileHeight) * 64) ov\(Int(configuration.diffusionTileOverlap) * 64)) size=\(configuration.startWidth * 64)x\(configuration.startHeight * 64) seed=\(configuration.seed)")

func loadPPM(path: String) throws -> Tensor<FloatType> {
  let data = try Data(contentsOf: URL(fileURLWithPath: path))
  var bytes = [UInt8](data)
  var pos = 0
  func nextToken() -> [UInt8] {
    while pos < bytes.count {
      let b = bytes[pos]
      if b == 35 {
        while pos < bytes.count && bytes[pos] != 10 { pos += 1 }
        pos += 1
        continue
      }
      if b == 32 || b == 10 || b == 13 || b == 9 { pos += 1; continue }
      break
    }
    let start = pos
    while pos < bytes.count && bytes[pos] != 32 && bytes[pos] != 10 && bytes[pos] != 13 && bytes[pos] != 9 { pos += 1 }
    return Array(bytes[start..<pos])
  }
  let magic = String(bytes: nextToken(), encoding: .ascii) ?? ""
  guard magic == "P6" else {
    throw NSError(domain: "qwen21smoke", code: 1, userInfo: [NSLocalizedDescriptionKey: "only P6 PPM supported, got \(magic)"])
  }
  let w = Int(String(bytes: nextToken(), encoding: .ascii) ?? "0") ?? 0
  let h = Int(String(bytes: nextToken(), encoding: .ascii) ?? "0") ?? 0
  let maxval = Int(String(bytes: nextToken(), encoding: .ascii) ?? "255") ?? 255
  if pos < bytes.count { pos += 1 }
  guard w > 0, h > 0, maxval == 255 else {
    throw NSError(domain: "qwen21smoke", code: 2, userInfo: [NSLocalizedDescriptionKey: "bad PPM dims/maxval \(w)x\(h) \(maxval)"])
  }
  let need = w * h * 3
  guard pos + need <= bytes.count else {
    throw NSError(domain: "qwen21smoke", code: 3, userInfo: [NSLocalizedDescriptionKey: "truncated PPM data"])
  }
  var tensor = Tensor<FloatType>(.CPU, .NHWC(1, h, w, 3))
  for y in 0..<h {
    for x in 0..<w {
      let o = pos + (y * w + x) * 3
      for c in 0..<3 {
        tensor[0, y, x, c] = FloatType((Float(bytes[o + c]) / 255.0) * 2.0 - 1.0)
      }
    }
  }
  return tensor
}

/// 蒙版：PPM(P6) 读成单通道 UInt8 张量，取值严格 0/1（DT 侧 `mask == 1 ? 1 : 0`，255 会被当成 0）。
func loadMaskPPM(path: String) throws -> Tensor<UInt8> {
  let data = try Data(contentsOf: URL(fileURLWithPath: path))
  var bytes = [UInt8](data)
  var pos = 0
  func nextToken() -> [UInt8] {
    while pos < bytes.count {
      let b = bytes[pos]
      if b == 35 {
        while pos < bytes.count && bytes[pos] != 10 { pos += 1 }
        pos += 1
        continue
      }
      if b == 32 || b == 10 || b == 13 || b == 9 { pos += 1; continue }
      break
    }
    let start = pos
    while pos < bytes.count && bytes[pos] != 32 && bytes[pos] != 10 && bytes[pos] != 13
      && bytes[pos] != 9
    { pos += 1 }
    return Array(bytes[start..<pos])
  }
  let magic = String(bytes: nextToken(), encoding: .ascii) ?? ""
  guard magic == "P6" else {
    throw NSError(
      domain: "qwen21smoke", code: 11,
      userInfo: [NSLocalizedDescriptionKey: "mask: only P6 PPM supported, got \(magic)"])
  }
  let w = Int(String(bytes: nextToken(), encoding: .ascii) ?? "0") ?? 0
  let h = Int(String(bytes: nextToken(), encoding: .ascii) ?? "0") ?? 0
  let maxval = Int(String(bytes: nextToken(), encoding: .ascii) ?? "255") ?? 255
  if pos < bytes.count { pos += 1 }
  guard w > 0, h > 0, maxval == 255, pos + w * h * 3 <= bytes.count else {
    throw NSError(
      domain: "qwen21smoke", code: 12,
      userInfo: [NSLocalizedDescriptionKey: "mask: bad PPM \(w)x\(h) maxval=\(maxval)"])
  }
  // DT 的 binary mask 是 2D (height, width)，取值 0/1/2/3：
  //   2 = 显式蒙版（该区域保留 0 的区域，被蒙版区域重绘）；1 = 从纯噪声填充；0/3 = 保留。
  // 传 4D 会触发 isInpainting 的 binaryMask[y, x] 越界（SIGILL），必须 2D。
  var tensor = Tensor<UInt8>(.CPU, .NC(h, w))
  for y in 0..<h {
    for x in 0..<w {
      let o = pos + (y * w + x) * 3
      let luma = (Int(bytes[o]) + Int(bytes[o + 1]) + Int(bytes[o + 2])) / 3
      tensor[y, x] = luma > 127 ? 2 : 0
    }
  }
  return tensor
}

var inputImage: Tensor<FloatType>? = nil
var inputHints: [(ControlHintType, [(AnyTensor, Float)])] = []
let loadedImages = try imagePaths.map { try loadPPM(path: $0) }
var inputMask: Tensor<UInt8>? = nil
if let maskPath {
  inputMask = try loadMaskPPM(path: maskPath)
  let ms = inputMask!.shape
  log("mask loaded: \(ms[1])x\(ms[0]) dims=\(ms.count) (2=repaint)")
}
if refsOnly {
  if !loadedImages.isEmpty {
    inputHints.append((.shuffle, loadedImages.map { ($0 as AnyTensor, Float(1.0)) }))
  }
} else {
  if let first = loadedImages.first { inputImage = first }
  if loadedImages.count > 1 {
    inputHints.append((.shuffle, loadedImages.dropFirst().map { ($0 as AnyTensor, Float(1.0)) }))
  }
}
log("images loaded: \(loadedImages.count) refsOnly=\(refsOnly) main=\(inputImage != nil) shuffleTensors=\(inputHints.reduce(0) { $0 + $1.1.count })")

let generator = RemoteImageGenerator(
  name: "qwen21-smoke", deviceType: .laptop, client: client,
  serverIdentifier: serverIdentifier, authenticationHandler: nil,
  requestExceedLimitHandler: nil)

let start = Date()
let (tensors, _, _) = try generator.generate(
  trace: ImageGeneratorTrace(fromBridge: true),
  image: inputImage, scaleFactor: 1, mask: inputMask,
  hints: inputHints, text: prompt, negativeText: negativePrompt,
  configuration: configuration, fileMapping: [:], keywords: [],
  cancellation: { _ in },
  feedback: { signpost, signposts, _ in
    if case .sampling(let step) = signpost {
      log("sampling \(step + 1)")
    } else {
      log("signpost \(signpost.description)")
    }
    return true
  })
let elapsed = Date().timeIntervalSince(start)
log("generation took \(elapsed)s")

guard let tensor = tensors?.first else {
  log("FAIL: no tensor returned")
  exit(3)
}
let shape = tensor.shape
log("tensor shape: \(shape)")
let height: Int
let width: Int
let channels: Int
switch shape.count {
case 4:
  height = shape[1]
  width = shape[2]
  channels = shape[3]
case 3:
  height = shape[0]
  width = shape[1]
  channels = shape[2]
default:
  log("FAIL: unsupported tensor shape")
  exit(4)
}
guard width > 0, height > 0, channels >= 3 else {
  log("FAIL: invalid tensor dims")
  exit(4)
}

var pixels = [UInt8](repeating: 0, count: width * height * 3)
var channelMin = [Float](repeating: .greatestFiniteMagnitude, count: channels)
var channelMax = [Float](repeating: -.greatestFiniteMagnitude, count: channels)
var channelSum = [Double](repeating: 0, count: channels)
tensor.withUnsafeBytes { raw in
  guard let base = raw.baseAddress?.assumingMemoryBound(to: FloatType.self) else { return }
  for i in 0..<(width * height) {
    let baseOffset = i * channels
    for c in 0..<channels {
      let v = Float(base[baseOffset + c])
      channelMin[c] = min(channelMin[c], v)
      channelMax[c] = max(channelMax[c], v)
      channelSum[c] += Double(v)
    }
  }
}
let pixelCount = Double(width * height)
for c in 0..<channels {
  log("channel \(c): min=\(channelMin[c]) max=\(channelMax[c]) mean=\(channelSum[c] / pixelCount)")
}
// Some pipelines hand back premultiplied ARGB (alpha in channel 0): detect a
// saturated alpha plane and skip it, otherwise take the first three channels.
// DT hands back 4 channels with alpha first; alpha near 1.0 with visible
// variation after decode (min drops well below 0.5), so key off the channel
// count rather than assuming a perfectly constant alpha plane.
let colorOffset = (channels == 4 && channelMin[0] > 0.3) ? 1 : 0
log("using color offset \(colorOffset) of \(channels) channels")
tensor.withUnsafeBytes { raw in
  guard let base = raw.baseAddress?.assumingMemoryBound(to: FloatType.self) else { return }
  for i in 0..<(width * height) {
    let baseOffset = i * channels
    for c in 0..<3 {
      let value = min(max(Float(base[baseOffset + colorOffset + c]), -1), 1)
      pixels[i * 3 + c] = UInt8(((value + 1) * 127.5).rounded())
    }
  }
}

if channels == 4 {
  for (suffix, order) in [(".altBGR", [3, 2, 1]), (".alt012", [0, 1, 2]), (".alt123", [1, 2, 3])] {
    var alt = [UInt8](repeating: 0, count: width * height * 3)
    tensor.withUnsafeBytes { raw in
      guard let base = raw.baseAddress?.assumingMemoryBound(to: FloatType.self) else { return }
      for i in 0..<(width * height) {
        let baseOffset = i * channels
        for c in 0..<3 {
          let value = min(max(Float(base[baseOffset + order[c]]), -1), 1)
          alt[i * 3 + c] = UInt8(((value + 1) * 127.5).rounded())
        }
      }
    }
    var altPpm = Data("P6\n\(width) \(height)\n255\n".utf8)
    altPpm.append(contentsOf: alt)
    try? altPpm.write(to: URL(fileURLWithPath: outputPath + suffix))
  }
}
var ppm = Data("P6\n\(width) \(height)\n255\n".utf8)
ppm.append(contentsOf: pixels)
try ppm.write(to: URL(fileURLWithPath: outputPath))

var sum = 0.0
var sumSquared = 0.0
for value in pixels {
  let d = Double(value)
  sum += d
  sumSquared += d * d
}
let count = Double(pixels.count)
let mean = sum / count
let variance = sumSquared / count - mean * mean
log("wrote \(outputPath) bytes=\(ppm.count) size=\(width)x\(height) channels=\(channels)")
log("pixel mean=\(mean) variance=\(variance) min=\(pixels.min() ?? 0) max=\(pixels.max() ?? 0)")
