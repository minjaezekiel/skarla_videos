// SPDX-License-Identifier: AGPL-3.0-or-later
// Body pose from an image or a video, via Vision.
//
//   swift _pose.swift <image|video|dir> <out.jsonl> [stride]
//
// Emits one JSON object per frame with every detected person's joints in
// normalised image coordinates (origin bottom left) plus a confidence each.
// Joints are what let a still be rigged: they give limb lengths, proportions
// and the direction each bone points.
import Foundation
import Vision
import AVFoundation
import AppKit

let args = CommandLine.arguments
guard args.count >= 3 else {
    FileHandle.standardError.write("usage: _pose <input> <out.jsonl> [stride]\n".data(using: .utf8)!)
    exit(2)
}
let input = URL(fileURLWithPath: args[1])
let outURL = URL(fileURLWithPath: args[2])
let stride = args.count > 3 ? max(1, Int(args[3]) ?? 1) : 1
var lines: [String] = []

func poseJSON(_ obs: VNHumanBodyPoseObservation) -> [String: Any] {
    var joints: [String: [Double]] = [:]
    if let pts = try? obs.recognizedPoints(.all) {
        for (name, p) in pts where p.confidence > 0.01 {
            joints[name.rawValue.rawValue.replacingOccurrences(of: "_joint", with: "")] =
                [Double(p.location.x), Double(p.location.y), Double(p.confidence)]
        }
    }
    return ["confidence": obs.confidence, "joints": joints]
}

func analyse(_ handler: VNImageRequestHandler, index: Int, time: Double,
             width: Int, height: Int) {
    let body = VNDetectHumanBodyPoseRequest()
    var row: [String: Any] = ["index": index, "time": time,
                              "width": width, "height": height, "people": []]
    if (try? handler.perform([body])) != nil, let obs = body.results, !obs.isEmpty {
        row["people"] = obs.map { poseJSON($0) }
    }
    if let d = try? JSONSerialization.data(withJSONObject: row, options: []),
       let s = String(data: d, encoding: .utf8) { lines.append(s) }
}

var isDir: ObjCBool = false
FileManager.default.fileExists(atPath: input.path, isDirectory: &isDir)
let ext = input.pathExtension.lowercased()

if isDir.boolValue {
    let files = ((try? FileManager.default.contentsOfDirectory(atPath: input.path)) ?? [])
        .filter { ["png", "jpg", "jpeg"].contains(($0 as NSString).pathExtension.lowercased()) }
        .sorted()
    for (i, f) in files.enumerated() where i % stride == 0 {
        guard let img = NSImage(contentsOf: input.appendingPathComponent(f)),
              let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else { continue }
        analyse(VNImageRequestHandler(cgImage: cg, options: [:]), index: i,
                time: Double(i), width: cg.width, height: cg.height)
    }
} else if ["png", "jpg", "jpeg", "heic", "tiff"].contains(ext) {
    guard let img = NSImage(contentsOf: input),
          let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        FileHandle.standardError.write("cannot read image\n".data(using: .utf8)!); exit(1)
    }
    analyse(VNImageRequestHandler(cgImage: cg, options: [:]), index: 0, time: 0,
            width: cg.width, height: cg.height)
} else {
    let asset = AVURLAsset(url: input)
    guard let track = asset.tracks(withMediaType: .video).first else {
        FileHandle.standardError.write("no video track\n".data(using: .utf8)!); exit(1)
    }
    let reader = try! AVAssetReader(asset: asset)
    let out = AVAssetReaderTrackOutput(track: track, outputSettings:
        [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
    reader.add(out); reader.startReading()
    var i = 0
    while let sample = out.copyNextSampleBuffer() {
        defer { i += 1 }
        guard i % stride == 0, let buf = CMSampleBufferGetImageBuffer(sample) else { continue }
        analyse(VNImageRequestHandler(cvPixelBuffer: buf, options: [:]), index: i,
                time: CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sample)),
                width: CVPixelBufferGetWidth(buf), height: CVPixelBufferGetHeight(buf))
    }
}
try! lines.joined(separator: "\n").write(to: outURL, atomically: true, encoding: .utf8)
print("{\"frames\":\(lines.count)}")
