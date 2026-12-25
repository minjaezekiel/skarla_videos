// SPDX-License-Identifier: AGPL-3.0-or-later
// Per-frame face analysis over a whole recording, in one process.
//
// Running the single-image matte helper once per frame costs about a second
// each, which is hopeless for a 300-frame take. AVFoundation decodes and
// Vision analyses inside one launch, so the per-frame cost drops to the tens
// of milliseconds it should be.
//
//   swift _face.swift <video.mov|frame_dir> <out.jsonl> [stride]
//
// Emits one JSON object per analysed frame: time, head pose, face box and the
// landmark regions, in Vision's normalised image coordinates (origin bottom
// left). A frame with no face still gets a line, so indices never shift.
import Foundation
import Vision
import AVFoundation
import CoreImage
import AppKit

let args = CommandLine.arguments
guard args.count >= 3 else {
    FileHandle.standardError.write("usage: _face <video|dir> <out.jsonl> [stride]\n".data(using: .utf8)!)
    exit(2)
}
let input = URL(fileURLWithPath: args[1])
let outURL = URL(fileURLWithPath: args[2])
let stride = args.count > 3 ? max(1, Int(args[3]) ?? 1) : 1

var lines: [String] = []
let encoder = JSONSerialization.self

func landmarkJSON(_ obs: VNFaceObservation) -> [String: Any] {
    var e: [String: Any] = [
        "bbox": [obs.boundingBox.origin.x, obs.boundingBox.origin.y,
                 obs.boundingBox.width, obs.boundingBox.height],
        "confidence": obs.confidence,
    ]
    if let r = obs.roll { e["roll"] = r.doubleValue }
    if let y = obs.yaw { e["yaw"] = y.doubleValue }
    if let p = obs.pitch { e["pitch"] = p.doubleValue }
    guard let lm = obs.landmarks else { return e }
    var pts: [String: [[Float]]] = [:]
    func add(_ n: String, _ reg: VNFaceLandmarkRegion2D?) {
        guard let reg = reg else { return }
        // pointsInImage gives us normalised coordinates relative to the whole
        // image rather than the face box, which is what we want for tracking
        // head movement as well as expression.
        pts[n] = reg.normalizedPoints.map { p in
            [Float(obs.boundingBox.origin.x + CGFloat(p.x) * obs.boundingBox.width),
             Float(obs.boundingBox.origin.y + CGFloat(p.y) * obs.boundingBox.height)]
        }
    }
    add("faceContour", lm.faceContour); add("leftEye", lm.leftEye)
    add("rightEye", lm.rightEye); add("outerLips", lm.outerLips)
    add("innerLips", lm.innerLips); add("nose", lm.nose)
    add("noseCrest", lm.noseCrest); add("medianLine", lm.medianLine)
    add("leftEyebrow", lm.leftEyebrow); add("rightEyebrow", lm.rightEyebrow)
    add("leftPupil", lm.leftPupil); add("rightPupil", lm.rightPupil)
    e["landmarks"] = pts
    return e
}

func analyse(_ handler: VNImageRequestHandler, index: Int, time: Double,
             width: Int, height: Int) {
    let req = VNDetectFaceLandmarksRequest()
    var row: [String: Any] = ["index": index, "time": time,
                              "width": width, "height": height, "faces": []]
    if (try? handler.perform([req])) != nil, let obs = req.results, !obs.isEmpty {
        row["faces"] = obs.map { landmarkJSON($0) }
    }
    if let d = try? encoder.data(withJSONObject: row, options: []),
       let s = String(data: d, encoding: .utf8) {
        lines.append(s)
    }
}

var isDir: ObjCBool = false
FileManager.default.fileExists(atPath: input.path, isDirectory: &isDir)

if isDir.boolValue {
    let files = ((try? FileManager.default.contentsOfDirectory(atPath: input.path)) ?? [])
        .filter { $0.lowercased().hasSuffix(".png") || $0.lowercased().hasSuffix(".jpg")
                  || $0.lowercased().hasSuffix(".jpeg") }
        .sorted()
    for (i, f) in files.enumerated() where i % stride == 0 {
        let u = input.appendingPathComponent(f)
        guard let img = NSImage(contentsOf: u),
              let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil)
        else { continue }
        analyse(VNImageRequestHandler(cgImage: cg, options: [:]), index: i,
                time: Double(i), width: cg.width, height: cg.height)
    }
} else {
    let asset = AVURLAsset(url: input)
    guard let track = asset.tracks(withMediaType: .video).first else {
        FileHandle.standardError.write("no video track\n".data(using: .utf8)!); exit(1)
    }
    let reader = try! AVAssetReader(asset: asset)
    let out = AVAssetReaderTrackOutput(
        track: track,
        outputSettings: [kCVPixelBufferPixelFormatTypeKey as String:
                            kCVPixelFormatType_32BGRA])
    out.alwaysCopiesSampleData = false
    reader.add(out)
    reader.startReading()
    var i = 0
    while let sample = out.copyNextSampleBuffer() {
        defer { i += 1 }
        guard i % stride == 0, let buf = CMSampleBufferGetImageBuffer(sample) else { continue }
        let t = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sample))
        analyse(VNImageRequestHandler(cvPixelBuffer: buf, options: [:]),
                index: i, time: t,
                width: CVPixelBufferGetWidth(buf), height: CVPixelBufferGetHeight(buf))
    }
}

try! lines.joined(separator: "\n").write(to: outURL, atomically: true, encoding: .utf8)
print("{\"frames\":\(lines.count)}")
