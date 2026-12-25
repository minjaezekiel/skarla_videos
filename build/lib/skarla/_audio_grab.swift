// SPDX-License-Identifier: AGPL-3.0-or-later
// Extract a video's audio track to 16-bit WAV. macOS, no ffmpeg needed.
// usage: swift _audio_grab.swift <input> <out.wav> [startSeconds] [durationSeconds]
import AVFoundation
import Foundation

let a = CommandLine.arguments
guard a.count >= 3 else { print("SKARLA_ERR usage"); exit(2) }
let asset = AVURLAsset(url: URL(fileURLWithPath: a[1]))
let outPath = a[2]
let start = a.count > 3 ? Double(a[3]) ?? 0 : 0
let dur = a.count > 4 ? Double(a[4]) ?? 0 : 0

let sem = DispatchSemaphore(value: 0)
var track: AVAssetTrack?
Task {
    track = try? await asset.loadTracks(withMediaType: .audio).first
    sem.signal()
}
sem.wait()
guard let tr = track else { print("SKARLA_ERR no audio track"); exit(3) }

let reader = try! AVAssetReader(asset: asset)
if dur > 0 {
    reader.timeRange = CMTimeRange(start: CMTime(seconds: start, preferredTimescale: 600),
                                   duration: CMTime(seconds: dur, preferredTimescale: 600))
}
let sr = 44100.0
let settings: [String: Any] = [
    AVFormatIDKey: kAudioFormatLinearPCM,
    AVLinearPCMBitDepthKey: 16,
    AVLinearPCMIsBigEndianKey: false,
    AVLinearPCMIsFloatKey: false,
    AVLinearPCMIsNonInterleaved: false,
    AVSampleRateKey: sr,
    AVNumberOfChannelsKey: 1,
]
let output = AVAssetReaderTrackOutput(track: tr, outputSettings: settings)
reader.add(output)
reader.startReading()

var pcm = Data()
while let buf = output.copyNextSampleBuffer() {
    guard let bb = CMSampleBufferGetDataBuffer(buf) else { continue }
    var len = 0
    var ptr: UnsafeMutablePointer<Int8>?
    CMBlockBufferGetDataPointer(bb, atOffset: 0, lengthAtOffsetOut: nil,
                                totalLengthOut: &len, dataPointerOut: &ptr)
    if let p = ptr { pcm.append(Data(bytes: p, count: len)) }
}

func le32(_ v: Int) -> Data { var x = UInt32(v).littleEndian; return Data(bytes: &x, count: 4) }
func le16(_ v: Int) -> Data { var x = UInt16(v).littleEndian; return Data(bytes: &x, count: 2) }
var wav = Data("RIFF".utf8)
wav += le32(36 + pcm.count); wav += Data("WAVE".utf8)
wav += Data("fmt ".utf8); wav += le32(16); wav += le16(1); wav += le16(1)
wav += le32(Int(sr)); wav += le32(Int(sr) * 2); wav += le16(2); wav += le16(16)
wav += Data("data".utf8); wav += le32(pcm.count); wav += pcm
try! wav.write(to: URL(fileURLWithPath: outPath))
print("SKARLA_AUDIO_OK \(pcm.count / 2) samples, \(Double(pcm.count / 2) / sr) s")
