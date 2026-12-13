import AppKit
import CoreGraphics
import Foundation
import ImageIO
import SpineCatalog
import SpineCore
import SpineMatching
import SpinePerception

// Detect + isolate + read (no matching yet) macOS validation harness, per
// docs/BOOK_ID_IOS_PIPELINE.md's layered pipeline -- mirrors `bookspines`'
// shape but runs the real `SpinePerception` OCR orientation router (not
// `bookspines`' placeholder `ocrSpine`) plus the capture and OCR quality
// gates and the full-frame barcode fast path.
//
// Usage:
//   swift run spine-read <image> [--model path.mlpackage] [--conf 0.15] \
//       [--iou 0.45] [--max-det 500] [--json <path>] [--db <catalog.sqlite>] \
//       [--detections <manifest.json>] [--single-shot]
//
// Emits the production-parity Vision superset JSON (primary + orthogonal
// OCR lines with boxes, char heights, text direction, alternates) for the
// Gemini OCR lab. Detection defaults to `denseShelfDetect`; `--detections`
// pins an existing `spine-id` manifest, `--single-shot` uses one pass.

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

func log(_ message: String) {
    FileHandle.standardError.write(Data((message + "\n").utf8))
}

func nextArg(_ args: [String], _ i: inout Int) -> String {
    i += 1
    guard i < args.count else { fail("Missing value for \(args[i - 1])") }
    return args[i]
}

var imagePath: String?
var modelPath: String = defaultModelURL().path
var confThreshold: Float = 0.15
var iouThreshold: Double = 0.45
var maxDetections = 500
var jsonPath: String?
var dbPath: String?
var detectionsPath: String?
var singleShot = false

let cliArgs = CommandLine.arguments
var argIndex = 1
while argIndex < cliArgs.count {
    let arg = cliArgs[argIndex]
    switch arg {
    case "--model": modelPath = nextArg(cliArgs, &argIndex)
    case "--conf": confThreshold = Float(nextArg(cliArgs, &argIndex)) ?? confThreshold
    case "--iou": iouThreshold = Double(nextArg(cliArgs, &argIndex)) ?? iouThreshold
    case "--max-det": maxDetections = Int(nextArg(cliArgs, &argIndex)) ?? maxDetections
    case "--json": jsonPath = nextArg(cliArgs, &argIndex)
    case "--db": dbPath = nextArg(cliArgs, &argIndex)
    case "--detections": detectionsPath = nextArg(cliArgs, &argIndex)
    case "--single-shot": singleShot = true
    default:
        if imagePath == nil { imagePath = arg } else { fail("Unknown argument: \(arg)") }
    }
    argIndex += 1
}

guard let imagePath else {
    fail("""
        Usage: swift run spine-read <image> [--model path.mlpackage] [--conf 0.15] \
        [--iou 0.45] [--max-det 500] [--json <path>] [--db <catalog.sqlite>] \
        [--detections <manifest.json>] [--single-shot]
        """)
}

let imageURL = URL(fileURLWithPath: imagePath).standardizedFileURL
guard let nsImage = NSImage(contentsOf: imageURL),
      let cgImage = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    fail("Could not read image: \(imageURL.path)")
}
log("Image: \(cgImage.width)x\(cgImage.height)")

// MARK: - Capture quality gate

let captureGate = CaptureQualityGate.default
let captureScore = captureGate.score(cgImage)
log("Capture quality: sharpness=\(String(format: "%.3f", captureScore.sharpness)) exposure=\(String(format: "%.3f", captureScore.exposure)) passes=\(captureGate.passes(cgImage))")

// MARK: - Detect

let detectionOptions = DetectionOptions(confidenceThreshold: confThreshold, iouThreshold: iouThreshold, maxDetections: maxDetections)

/// Subset of the `spine-id` JSON shape needed to pin detections.
struct PinnedManifestJSON: Decodable {
    struct Spine: Decodable {
        let id: String
        let cx, cy, w, h, angleDeg: Double
        let detectionConfidence: Float
    }
    let spines: [Spine]
}

func loadPinnedDetections(_ path: String) -> [OBBDetection] {
    let manifest: PinnedManifestJSON
    do {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        manifest = try JSONDecoder().decode(PinnedManifestJSON.self, from: data)
    } catch {
        fail("Could not read detections manifest \(path): \(error)")
    }
    return manifest.spines.map { spine in
        guard let uuid = UUID(uuidString: spine.id) else { fail("Invalid spine id in manifest: \(spine.id)") }
        return OBBDetection(
            cx: spine.cx, cy: spine.cy, w: spine.w, h: spine.h,
            angle: spine.angleDeg * .pi / 180, conf: spine.detectionConfidence, id: uuid
        )
    }
}

func loadDetector() -> SpineDetector {
    do {
        return try SpineDetector(modelURL: URL(fileURLWithPath: modelPath), computeUnits: .all)
    } catch {
        fail("Could not load model: \(error)")
    }
}

var detections: [OBBDetection]
let detectionSource: String
if let detectionsPath {
    detections = loadPinnedDetections(detectionsPath)
    detectionSource = "pinned-manifest"
} else if singleShot {
    let detector = loadDetector()
    do {
        let result = try detector.predict(cgImage, options: detectionOptions)
        detections = result.alreadyNMSed
            ? Array(result.detections.prefix(maxDetections))
            : nmsRotated(result.detections, iouThreshold: iouThreshold, maxDetections: maxDetections)
    } catch {
        fail("Inference failed: \(error)")
    }
    detectionSource = "single-shot"
} else {
    let detector = loadDetector()
    do {
        detections = try denseShelfDetect(
            image: cgImage,
            predict: { img in try detector.predict(img, options: detectionOptions) },
            options: detectionOptions
        ).detections
    } catch {
        fail("Inference failed: \(error)")
    }
    detectionSource = "dense-shelf"
}
log("Detected \(detections.count) spines (\(detectionSource))")

// MARK: - Full-frame barcode fast path (never per-spine-crop -- see BarcodeReader.swift)

let barcodeReader = VisionBarcodeReader()
let barcodes = (try? barcodeReader.detectBarcodes(in: cgImage)) ?? []
if !barcodes.isEmpty {
    log("Barcodes: \(barcodes.map { "\($0.payload) (\($0.symbology), isbn=\($0.looksLikeISBN))" }.joined(separator: ", "))")
}

// MARK: - Isolate + read each spine

struct LineAlternateJSON: Codable {
    let text: String
    let confidence: Float
}

struct SpineLineJSON: Codable {
    let index: Int
    let text: String
    let confidence: Float
    let boxNorm: [Double]
    let charHeightFrac: Double
    let textDir: String
    let alternates: [LineAlternateJSON]
}

struct SpineReadJSON: Codable {
    let id: String
    let cx, cy, w, h, angleDeg: Double
    let detectionConfidence: Float
    let spineAspect: Double
    let orientation: String
    let winningOrientation: String
    let assembledText: String
    let qualityScore: Double
    let passedQualityGate: Bool
    let ranThirdPass: Bool
    let primaryLines: [SpineLineJSON]
    let orthogonalLines: [SpineLineJSON]
}

func orientationString(_ o: CGImagePropertyOrientation) -> String {
    switch o {
    case .up: return "up"
    case .right: return "right"
    case .down: return "down"
    case .left: return "left"
    default: return "\(o.rawValue)"
    }
}

func round4(_ v: Double) -> Double { (v * 10000).rounded() / 10000 }

func clamp01(_ v: Double) -> Double { min(max(v, 0), 1) }

func lineJSON(
    index: Int, line: SpineTextLine, orientation: CGImagePropertyOrientation, detection det: OBBDetection
) -> SpineLineJSON {
    let corners = [line.topLeft, line.topRight, line.bottomRight, line.bottomLeft]
    let xs = corners.map { Double($0.x) }
    let ys = corners.map { Double($0.y) }
    let dw = max(det.w, 1), dh = max(det.h, 1)
    let box = [
        round4(clamp01((xs.min() ?? 0) / dw)), round4(clamp01((ys.min() ?? 0) / dh)),
        round4(clamp01((xs.max() ?? 0) / dw)), round4(clamp01((ys.max() ?? 0) / dh)),
    ]
    let isHorizontal = orientation == .up || orientation == .down
    return SpineLineJSON(
        index: index, text: line.text, confidence: line.confidence, boxNorm: box,
        charHeightFrac: round4(SpineRoleScoring.relativeHeight(of: line)),
        textDir: isHorizontal ? "horizontal" : "vertical",
        alternates: line.alternates.map { LineAlternateJSON(text: $0.text, confidence: $0.confidence) }
    )
}

func linesJSON(
    _ lines: [SpineTextLine], orientation: CGImagePropertyOrientation, detection det: OBBDetection
) -> [SpineLineJSON] {
    lines.enumerated().map { lineJSON(index: $0.offset, line: $0.element, orientation: orientation, detection: det) }
}

func boxIoU(_ a: [Double], _ b: [Double]) -> Double {
    let ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    let iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    let inter = ix * iy
    let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return union > 0 ? inter / union : 0
}

func orthogonalLinesJSON(
    result: SpineOCRResult, primaryLines: [SpineLineJSON], detection det: OBBDetection
) -> [SpineLineJSON] {
    let winning = result.winningPass.orientation
    let orthoPass: OCRPassResult?
    switch winning {
    case .up, .down:
        orthoPass = result.allPasses.first { $0.orientation == .right }
            ?? result.allPasses.first { $0.orientation == .left }
    case .right, .left:
        orthoPass = result.allPasses.first { $0.orientation == .up }
    default:
        orthoPass = nil
    }
    guard let orthoPass else { return [] }
    let candidates = buildOrderedTextLines(
        observations: orthoPass.observations, orientation: orthoPass.orientation, detection: det
    )
    let kept = candidates
        .map { lineJSON(index: 0, line: $0, orientation: orthoPass.orientation, detection: det) }
        .filter { candidate in
            candidate.confidence >= 0.45
                && primaryLines.allSatisfy { boxIoU(candidate.boxNorm, $0.boxNorm) < 0.20 }
        }
    return kept.enumerated().map { offset, line in
        SpineLineJSON(
            index: offset, text: line.text, confidence: line.confidence, boxNorm: line.boxNorm,
            charHeightFrac: line.charHeightFrac, textDir: line.textDir, alternates: line.alternates
        )
    }
}

var customWords: [String] = []
if let dbPath {
    do {
        customWords = try BookCatalog(path: dbPath).customWords()
    } catch {
        fail("Could not load catalog \(dbPath): \(error)")
    }
    log("Loaded \(customWords.count) custom words from \(dbPath)")
}

let recognizer = VisionTextRecognizer(
    usesLanguageCorrection: true,
    recognitionLanguages: ["en-US"],
    customWords: customWords,
    alternateConfidenceFloor: 0.20,
    alternateMaxMargin: 1.0
)
let router = OCROrientationRouter(recognizer: recognizer)
var reads: [SpineReadJSON] = []
for det in detections {
    guard let crop = uprightWarp(of: det, in: cgImage) else {
        log("  warning: could not warp detection \(det.id)")
        continue
    }
    do {
        let result = try router.recognize(crop: crop, detection: det)
        let winning = orientationString(result.winningPass.orientation)
        log("  [\(det.id.uuidString.prefix(8))] \"\(result.assembledText)\" (orientation=\(winning), quality=\(String(format: "%.2f", result.qualityScore)), passed=\(result.passedQualityGate), thirdPass=\(result.ranThirdPass))")
        let primaryLines = linesJSON(result.lines, orientation: result.winningPass.orientation, detection: det)
        reads.append(SpineReadJSON(
            id: det.id.uuidString, cx: det.cx, cy: det.cy, w: det.w, h: det.h,
            angleDeg: det.angle * 180 / .pi, detectionConfidence: det.conf,
            spineAspect: round4(det.h / max(det.w, 1)),
            orientation: winning, winningOrientation: winning,
            assembledText: result.assembledText,
            qualityScore: result.qualityScore, passedQualityGate: result.passedQualityGate,
            ranThirdPass: result.ranThirdPass,
            primaryLines: primaryLines,
            orthogonalLines: orthogonalLinesJSON(result: result, primaryLines: primaryLines, detection: det)
        ))
    } catch {
        log("  warning: OCR failed for \(det.id): \(error)")
    }
}

// MARK: - JSON output

struct PayloadJSON: Codable {
    let image: String
    let imageWidth: Int
    let imageHeight: Int
    let captureSharpness: Double
    let captureExposure: Double
    let capturePassed: Bool
    let detectionSource: String
    let barcodes: [String]
    let spines: [SpineReadJSON]
}

let payload = PayloadJSON(
    image: imageURL.path, imageWidth: cgImage.width, imageHeight: cgImage.height,
    captureSharpness: captureScore.sharpness, captureExposure: captureScore.exposure,
    capturePassed: captureGate.passes(cgImage), detectionSource: detectionSource,
    barcodes: barcodes.map(\.payload), spines: reads
)
let encoder = JSONEncoder()
encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
let data: Data
do {
    data = try encoder.encode(payload)
} catch {
    fail("Could not encode JSON: \(error)")
}
if let jsonPath {
    do {
        try data.write(to: URL(fileURLWithPath: jsonPath))
    } catch {
        fail("Could not write \(jsonPath): \(error)")
    }
    log("Wrote \(jsonPath)")
} else {
    print(String(data: data, encoding: .utf8)!)
}
