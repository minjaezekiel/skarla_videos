// SPDX-License-Identifier: AGPL-3.0-or-later
// Subject matting and face landmarks via the Vision framework.
//
// The focus/layout depth heuristic cannot separate a person from a background:
// it reads a patterned shirt as "sharp" and a cheek as "flat". macOS ships a
// trained segmenter that does exactly this job, locally and for free, so we
// use it when it is there and fall back to the heuristic when it is not.
//
//   swift _matte.swift <image> <outdir>
//
// Writes instance_<n>.f32 (uint32 w, uint32 h, then w*h float32 in 0..1) and
// prints JSON describing what it found.
import Foundation
import Vision
import CoreVideo

let args = CommandLine.arguments
guard args.count >= 3 else { FileHandle.standardError.write("usage: _matte <image> <outdir>\n".data(using: .utf8)!); exit(2) }
let inURL = URL(fileURLWithPath: args[1])
let outDir = URL(fileURLWithPath: args[2])

func esc(_ s: String) -> String { s.replacingOccurrences(of: "\"", with: "'") }

func dump(_ buf: CVPixelBuffer, _ name: String) -> [String: Any]? {
    CVPixelBufferLockBaseAddress(buf, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(buf, .readOnly) }
    let w = CVPixelBufferGetWidth(buf), h = CVPixelBufferGetHeight(buf)
    guard let base = CVPixelBufferGetBaseAddress(buf) else { return nil }
    let stride = CVPixelBufferGetBytesPerRow(buf)
    var out = Data(capacity: 8 + w * h * 4)
    var hdr = [UInt32(w), UInt32(h)]
    hdr.withUnsafeBytes { out.append($0.bindMemory(to: UInt8.self)) }
    var sum = 0.0
    for y in 0..<h {
        let row = base.advanced(by: y * stride)
        out.append(Data(bytes: row, count: w * 4))
        let f = row.bindMemory(to: Float.self, capacity: w)
        for x in 0..<w { sum += Double(f[x]) }
    }
    do { try out.write(to: outDir.appendingPathComponent(name)) } catch { return nil }
    return ["file": name, "w": w, "h": h, "coverage": sum / Double(w * h)]
}

let handler = VNImageRequestHandler(url: inURL, options: [:])
var report: [String: Any] = [:]
var instances: [[String: Any]] = []

// -- subject instances (macOS 14+): Apple's "lift subject from background" ----
let fg = VNGenerateForegroundInstanceMaskRequest()
do {
    try handler.perform([fg])
    if let obs = fg.results?.first {
        let all = obs.allInstances
        if let m = try? obs.generateScaledMaskForImage(forInstances: all, from: handler),
           var d = dump(m, "instance_all.f32") {
            d["index"] = -1
            instances.append(d)
        }
        for (k, idx) in all.enumerated() {
            if let m = try? obs.generateScaledMaskForImage(forInstances: IndexSet(integer: idx), from: handler),
               var d = dump(m, "instance_\(k).f32") {
                d["index"] = k
                instances.append(d)
            }
        }
        report["source"] = "foreground-instances"
    }
} catch { report["fg_error"] = esc("\(error)") }

// -- person segmentation fallback --------------------------------------------
if instances.isEmpty {
    let ps = VNGeneratePersonSegmentationRequest()
    ps.qualityLevel = .accurate
    ps.outputPixelFormat = kCVPixelFormatType_OneComponent32Float
    if (try? handler.perform([ps])) != nil,
       let obs = ps.results?.first,
       var d = dump(obs.pixelBuffer, "instance_all.f32") {
        d["index"] = -1
        instances.append(d)
        report["source"] = "person-segmentation"
    }
}

// -- faces: near-depth anchor now, rig anchor for the avatar stage later ------
var faces: [[String: Any]] = []
let fr = VNDetectFaceLandmarksRequest()
if (try? handler.perform([fr])) != nil, let fobs = fr.results {
    for f in fobs {
        var e: [String: Any] = [
            "bbox": [f.boundingBox.origin.x, f.boundingBox.origin.y,
                     f.boundingBox.width, f.boundingBox.height],
            "confidence": f.confidence,
        ]
        if let r = f.roll { e["roll"] = r.doubleValue }
        if let y = f.yaw { e["yaw"] = y.doubleValue }
        if let p = f.pitch { e["pitch"] = p.doubleValue }
        if let lm = f.landmarks {
            var pts: [String: [[Float]]] = [:]
            func add(_ n: String, _ reg: VNFaceLandmarkRegion2D?) {
                guard let reg = reg else { return }
                pts[n] = reg.normalizedPoints.map { [Float($0.x), Float($0.y)] }
            }
            add("faceContour", lm.faceContour); add("leftEye", lm.leftEye)
            add("rightEye", lm.rightEye); add("outerLips", lm.outerLips)
            add("innerLips", lm.innerLips); add("nose", lm.nose)
            add("leftEyebrow", lm.leftEyebrow); add("rightEyebrow", lm.rightEyebrow)
            add("leftPupil", lm.leftPupil); add("rightPupil", lm.rightPupil)
            e["landmarks"] = pts
        }
        faces.append(e)
    }
}

report["instances"] = instances
report["faces"] = faces
let data = try! JSONSerialization.data(withJSONObject: report, options: [])
FileHandle.standardOutput.write(data)
