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
let configuration = builder.build()
log("configuration: model=\(configuration.model ?? "nil") steps=\(configuration.steps) cfg=\(configuration.guidanceScale) sampler=\(configuration.sampler) shift=\(configuration.shift) rdShift=\(configuration.resolutionDependentShift) loras=\(configuration.loras.map { $0.file ?? "none" }) tiledGen=\(configuration.tiledDiffusion)(\(Int(configuration.diffusionTileWidth) * 64)x\(Int(configuration.diffusionTileHeight) * 64) ov\(Int(configuration.diffusionTileOverlap) * 64)) size=\(configuration.startWidth * 64)x\(configuration.startHeight * 64) seed=\(configuration.seed)")

let generator = RemoteImageGenerator(
  name: "qwen21-smoke", deviceType: .laptop, client: client,
  serverIdentifier: serverIdentifier, authenticationHandler: nil,
  requestExceedLimitHandler: nil)

let start = Date()
let (tensors, _, _) = try generator.generate(
  trace: ImageGeneratorTrace(fromBridge: true),
  image: nil, scaleFactor: 1, mask: nil,
  hints: [], text: prompt, negativeText: negativePrompt,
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
