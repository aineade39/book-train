import CoreGraphics
import ImageIO
import XCTest

@testable import SpineCore
@testable import SpinePerception

final class OCRAllPassesAndAlternateGateTests: XCTestCase {

    func testAllPassesHoldsTwoPassesWhenQualityGatePasses() throws {
        let det = OBBDetection(cx: 100, cy: 100, w: 40, h: 120, angle: 0, conf: 0.9)
        let (primary, secondary) = OCROrientationRouter.orientationOrder(width: det.w, height: det.h)
        let recognizer = FakeTextRecognizer(byOrientation: [
            primary: [fullCropObservation(text: "Dune Messiah", confidence: 0.9)],
            secondary: [fullCropObservation(text: "junk", confidence: 0.1)],
            .down: [fullCropObservation(text: "SHOULD NOT BE USED", confidence: 0.99)],
        ])
        let result = try OCROrientationRouter(recognizer: recognizer)
            .recognize(crop: makeSolidCGImage(width: 40, height: 120), detection: det)

        XCTAssertFalse(result.ranThirdPass)
        XCTAssertEqual(result.allPasses.map(\.orientation), [primary, secondary])
        XCTAssertEqual(result.allPasses[0].observations.map(\.text), ["Dune Messiah"])
        XCTAssertEqual(result.allPasses[1].observations.map(\.text), ["junk"])
    }

    func testAllPassesHoldsThreePassesWhenDownFallbackRuns() throws {
        let det = OBBDetection(cx: 100, cy: 100, w: 40, h: 120, angle: 0, conf: 0.9)
        let (primary, secondary) = OCROrientationRouter.orientationOrder(width: det.w, height: det.h)
        let recognizer = FakeTextRecognizer(byOrientation: [
            primary: [fullCropObservation(text: "x", confidence: 0.02)],
            secondary: [],
            .down: [fullCropObservation(text: "Dune Messiah", confidence: 0.95)],
        ])
        let result = try OCROrientationRouter(recognizer: recognizer)
            .recognize(crop: makeSolidCGImage(width: 40, height: 120), detection: det)

        XCTAssertTrue(result.ranThirdPass)
        XCTAssertEqual(result.allPasses.map(\.orientation), [primary, secondary, .down])
    }

    func testAllPassesHoldsThreePassesInEmptyFallback() throws {
        let det = OBBDetection(cx: 100, cy: 100, w: 40, h: 120, angle: 0, conf: 0.9)
        let (primary, secondary) = OCROrientationRouter.orientationOrder(width: det.w, height: det.h)
        let result = try OCROrientationRouter(recognizer: FakeTextRecognizer(byOrientation: [:]))
            .recognize(crop: makeSolidCGImage(width: 40, height: 120), detection: det)

        XCTAssertEqual(result.allPasses.map(\.orientation), [primary, secondary, .down])
    }

    func testSpineOCRResultInitDefaultsAllPassesToEmpty() {
        let result = SpineOCRResult(
            winningPass: OCRPassResult(orientation: .up, observations: []),
            assembledText: "", qualityScore: 0, passedQualityGate: false, ranThirdPass: false
        )
        XCTAssertTrue(result.allPasses.isEmpty)
    }

    func testVisionTextRecognizerDefaultAlternateGateMatchesProduction() {
        let recognizer = VisionTextRecognizer()
        XCTAssertEqual(recognizer.alternateConfidenceFloor, 0.65)
        XCTAssertEqual(recognizer.alternateMaxMargin, 0.15)
    }

    func testVisionTextRecognizerStoresCustomAlternateGate() {
        let recognizer = VisionTextRecognizer(alternateConfidenceFloor: 0.2, alternateMaxMargin: 1.0)
        XCTAssertEqual(recognizer.alternateConfidenceFloor, 0.2)
        XCTAssertEqual(recognizer.alternateMaxMargin, 1.0)
    }
}
