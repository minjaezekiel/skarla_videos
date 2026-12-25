// SPDX-License-Identifier: AGPL-3.0-or-later
// Frame extractor for skarla on macOS: AVFoundation, no ffmpeg required.
// usage: swift _grab.swift <video> <outdir> <t0,t1,t2,...>
import AVFoundation
import AppKit
import Foundation

let a = CommandLine.arguments
guard a.count >= 4 else { print("SKARLA_ERR usage"); exit(2) }
let asset = AVURLAsset(url: URL(fileURLWithPath: a[1]))
let outDir = a[2]
let times = a[3].split(separator: ",").compactMap { Double($0) }

let sem = DispatchSemaphore(value: 0)
Task {
    if let tr = try? await asset.loadTracks(withMediaType: .video).first {
        let fps = try? await tr.load(.nominalFrameRate)
        let sz  = try? await tr.load(.naturalSize)
        let br  = try? await tr.load(.estimatedDataRate)
        let s = sz ?? .zero
        print("SKARLA_VIDEO width=\(Int(s.width)) height=\(Int(s.height)) fps=\(fps ?? 0) bitrate=\(Int(br ?? 0))")
    }
    if let tr = try? await asset.loadTracks(withMediaType: .audio).first {
        let br = try? await tr.load(.estimatedDataRate)
        print("SKARLA_AUDIO bitrate=\(Int(br ?? 0))")
    } else { print("SKARLA_AUDIO none") }
    let d = try? await asset.load(.duration)
    print("SKARLA_DURATION \(CMTimeGetSeconds(d ?? .zero))")
    sem.signal()
}
sem.wait()

let gen = AVAssetImageGenerator(asset: asset)
gen.appliesPreferredTrackTransform = true
gen.requestedTimeToleranceBefore = .zero
gen.requestedTimeToleranceAfter = .zero
for (i, t) in times.enumerated() {
    let cmt = CMTime(seconds: t, preferredTimescale: 600)
    guard let cg = try? gen.copyCGImage(at: cmt, actualTime: nil) else {
        print("SKARLA_FAIL \(t)"); continue
    }
    let rep = NSBitmapImageRep(cgImage: cg)
    if let data = rep.representation(using: .png, properties: [:]) {
        let u = URL(fileURLWithPath: outDir).appendingPathComponent(String(format: "f%05d.png", i))
        try? data.write(to: u)
        print("SKARLA_FRAME \(i) \(t)")
    }
}
print("SKARLA_DONE")
