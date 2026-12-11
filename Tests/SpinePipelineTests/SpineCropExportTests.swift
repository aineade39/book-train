import CoreGraphics
import Foundation
import ImageIO
import XCTest

@testable import SpineCore
@testable import SpinePipeline

final class SpineCropExportTests: XCTestCase {
    private var tmpDir: URL!

    override func setUpWithError() throws {
        tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("spine-crop-export-\(UUID().uuidString)")
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: tmpDir)
    }

    private func sceneImage(width: Int = 300, height: Int = 400) -> CGImage {
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                let i = (y * width + x) * 4
                pixels[i] = UInt8(x % 256)
                pixels[i + 1] = UInt8(y % 256)
                pixels[i + 2] = 128
                pixels[i + 3] = 255
            }
        }
        let provider = CGDataProvider(data: Data(pixels) as CFData)!
        return CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
        )!
    }

    private func spine(_ detection: OBBDetection) -> SpinePipelineSpine {
        SpinePipelineSpine(
            id: UUID(), detection: detection, assembledText: "", ocrQualityScore: 0,
            decision: .noMatch, source: .ocr, matchMargin: nil
        )
    }

    private func result(spines: [SpinePipelineSpine], detectRan: Bool) -> SpinePipelineResult {
        var timings: [String: Double] = [
            PipelinePhase.barcodeScan.rawValue: 1,
            PipelinePhase.total.rawValue: 2,
        ]
        if detectRan { timings[PipelinePhase.detect.rawValue] = 1 }
        return SpinePipelineResult(
            captureSharpness: 0, captureExposure: 0, capturePassed: true, isbnBarcodes: [],
            spines: spines, detectionMetadata: .notRun,
            phaseTimingsMs: timings, fmTrace: []
        )
    }

    func testWritesUprightJPEGCropsNamedByIndex() throws {
        let spines = [
            spine(OBBDetection(cx: 100, cy: 200, w: 40, h: 160, angle: 0, conf: 0.9)),
            spine(OBBDetection(cx: 200, cy: 200, w: 50, h: 180, angle: 0, conf: 0.9)),
        ]
        let names = try exportSpineCrops(
            result: result(spines: spines, detectRan: true), image: sceneImage(), directory: tmpDir
        )
        XCTAssertEqual(names, ["0000.jpg", "0001.jpg"])

        for (name, expected) in zip(names, [(40, 160), (50, 180)]) {
            let url = tmpDir.appendingPathComponent(try XCTUnwrap(name))
            let data = try Data(contentsOf: url)
            XCTAssertEqual(Array(data.prefix(3)), [0xFF, 0xD8, 0xFF], "\(name!) is not a JPEG")
            let source = try XCTUnwrap(CGImageSourceCreateWithURL(url as CFURL, nil))
            XCTAssertEqual(CGImageSourceGetType(source) as String?, "public.jpeg")
            let props = try XCTUnwrap(CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any])
            XCTAssertEqual(props[kCGImagePropertyPixelWidth] as? Int, expected.0)
            XCTAssertEqual(props[kCGImagePropertyPixelHeight] as? Int, expected.1)
        }
        let files = try FileManager.default.contentsOfDirectory(atPath: tmpDir.path).sorted()
        XCTAssertEqual(files, ["0000.jpg", "0001.jpg"])
    }

    func testDegenerateDetectionYieldsNilAndNoFile() throws {
        let spines = [
            spine(OBBDetection(cx: 100, cy: 200, w: 0, h: 0, angle: 0, conf: 0.9)),
            spine(OBBDetection(cx: 200, cy: 200, w: 50, h: 180, angle: 0, conf: 0.9)),
        ]
        let names = try exportSpineCrops(
            result: result(spines: spines, detectRan: true), image: sceneImage(), directory: tmpDir
        )
        XCTAssertEqual(names.count, 2)
        XCTAssertNil(names[0])
        XCTAssertEqual(names[1], "0001.jpg")
        XCTAssertFalse(FileManager.default.fileExists(atPath: tmpDir.appendingPathComponent("0000.jpg").path))
    }

    func testShortCircuitResultWritesZeroCropsAndReturnsNil() throws {
        let spines = [spine(OBBDetection(cx: 100, cy: 200, w: 40, h: 160, angle: 0, conf: 0.9))]
        let names = try exportSpineCrops(
            result: result(spines: spines, detectRan: false), image: sceneImage(), directory: tmpDir
        )
        XCTAssertEqual(names, [nil])
        XCTAssertFalse(FileManager.default.fileExists(atPath: tmpDir.path), "no directory or files on short circuit")
    }

    func testNilDirectoryWritesNothingAndReturnsNil() throws {
        let spines = [spine(OBBDetection(cx: 100, cy: 200, w: 40, h: 160, angle: 0, conf: 0.9))]
        let names = try exportSpineCrops(
            result: result(spines: spines, detectRan: true), image: sceneImage(), directory: nil
        )
        XCTAssertEqual(names, [nil])
    }

    // MARK: - JSON null encoding

    private struct Row: Encodable {
        let id: String
        let cropFile: String?
        enum CodingKeys: String, CodingKey { case id, cropFile }
        func encode(to encoder: Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            try c.encode(id, forKey: .id)
            try c.encodeAlwaysPresent(cropFile, forKey: .cropFile)
        }
    }

    func testCropFileEncodesAsJSONNullWhenNilAndStringWhenPresent() throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let nilJSON = String(data: try encoder.encode(Row(id: "a", cropFile: nil)), encoding: .utf8)
        XCTAssertEqual(nilJSON, #"{"cropFile":null,"id":"a"}"#)
        let setJSON = String(data: try encoder.encode(Row(id: "a", cropFile: "0000.jpg")), encoding: .utf8)
        XCTAssertEqual(setJSON, #"{"cropFile":"0000.jpg","id":"a"}"#)
    }
}
