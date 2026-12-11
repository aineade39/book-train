import CoreGraphics
import Foundation
import ImageIO
import SpineCore
import UniformTypeIdentifiers

/// Writes one upright JPEG crop per spine in `result` to `directory` and
/// returns file names aligned 1-to-1 with `result.spines` (`"0000.jpg"`,
/// `"0001.jpg"`, ...). An entry is `nil` when `uprightWarp` returns `nil`
/// for that detection or the JPEG could not be written.
///
/// Writes nothing and returns all-`nil` when `directory` is `nil`, or when
/// detection never ran (`phaseTimingsMs["detect"] == nil`, i.e. the
/// unique-ISBN short-circuit path) -- in that case the spines are barcode
/// synthesized and have no meaningful OBB to crop.
public func exportSpineCrops(
    result: SpinePipelineResult,
    image: CGImage,
    directory: URL?
) throws -> [String?] {
    let none = [String?](repeating: nil, count: result.spines.count)
    guard let directory, result.phaseTimingsMs[PipelinePhase.detect.rawValue] != nil else {
        return none
    }

    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)

    var names: [String?] = []
    names.reserveCapacity(result.spines.count)
    for (index, spine) in result.spines.enumerated() {
        guard let crop = uprightWarp(of: spine.detection, in: image) else {
            names.append(nil)
            continue
        }
        let name = String(format: "%04d.jpg", index)
        let url = directory.appendingPathComponent(name)
        if writeJPEG(crop, to: url) {
            names.append(name)
        } else {
            names.append(nil)
        }
    }
    return names
}

private func writeJPEG(_ image: CGImage, to url: URL, quality: Double = 0.92) -> Bool {
    guard let destination = CGImageDestinationCreateWithURL(
        url as CFURL, UTType.jpeg.identifier as CFString, 1, nil
    ) else { return false }
    let options: [CFString: Any] = [kCGImageDestinationLossyCompressionQuality: quality]
    CGImageDestinationAddImage(destination, image, options as CFDictionary)
    return CGImageDestinationFinalize(destination)
}

extension KeyedEncodingContainer {
    /// Encodes `value` under `key`, writing an explicit JSON `null` when it
    /// is `nil` (synthesized `Codable` would omit the key). Used so
    /// `spine-id` output always carries `"cropFile"`.
    public mutating func encodeAlwaysPresent(_ value: String?, forKey key: Key) throws {
        if let value {
            try encode(value, forKey: key)
        } else {
            try encodeNil(forKey: key)
        }
    }
}
