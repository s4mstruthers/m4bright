// Spectrogram images computed with Accelerate (vDSP FFT), once per file.
//
// The image uses a logarithmic frequency axis (60 Hz – Nyquist), which is how
// we hear, and an "inferno"-style colour map. Results are cached in memory so
// switching between variants is instant.

import Accelerate
import AVFoundation
import CoreGraphics

enum Spectrogram {
    private static let cache = NSCache<NSString, CGImage>()

    /// Compute (or fetch from cache) a spectrogram image for an audio file.
    ///
    /// - Parameters:
    ///   - path: Audio file (any format AVAudioFile reads).
    ///   - height: Number of frequency rows in the image.
    ///   - maxColumns: Upper bound on time columns (frames are pooled to fit).
    static func image(for path: String, height: Int = 256, maxColumns: Int = 1600) async -> CGImage? {
        let key = "\(path)|\(height)|\(maxColumns)" as NSString
        if let cached = cache.object(forKey: key) { return cached }
        let image = await Task.detached(priority: .userInitiated) {
            compute(path: path, height: height, maxColumns: maxColumns)
        }.value
        if let image { cache.setObject(image, forKey: key) }
        return image
    }

    private static func compute(path: String, height: Int, maxColumns: Int) -> CGImage? {
        guard let file = try? AVAudioFile(forReading: URL(fileURLWithPath: path)) else { return nil }
        let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: file.processingFormat.sampleRate,
                                   channels: 1, interleaved: false)!
        let frameCount = AVAudioFrameCount(file.length)
        guard frameCount > 0, let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: frameCount),
              (try? file.read(into: buffer)) != nil, let channel = buffer.floatChannelData?[0] else { return nil }
        _ = format
        let samples = UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength))
        let sampleRate = file.processingFormat.sampleRate

        // FFT setup: 2048-point frames (46 ms at 44.1 kHz), Hann window.
        let log2n = vDSP_Length(11)
        let n = 1 << 11
        let half = n / 2
        guard let fft = vDSP.FFT(log2n: log2n, radix: .radix2, ofType: DSPSplitComplex.self) else { return nil }
        let window = vDSP.window(ofType: Float.self, usingSequence: .hanningDenormalized, count: n, isHalfWindow: false)

        let totalFrames = max(1, (samples.count - n) / (n / 4) + 1)
        let columns = min(maxColumns, totalFrames)
        let hop = max(n / 4, (samples.count - n) / max(1, columns - 1))

        // Map each image row to a log-spaced frequency bin range.
        let fMin = 60.0, fMax = sampleRate / 2
        let binHz = sampleRate / Double(n)
        let rowBins: [(Int, Int)] = (0..<height).map { row in
            let lo = fMin * pow(fMax / fMin, Double(row) / Double(height))
            let hi = fMin * pow(fMax / fMin, Double(row + 1) / Double(height))
            let a = min(half - 1, max(1, Int(lo / binHz)))
            return (a, min(half, max(a + 1, Int(hi / binHz) + 1)))
        }

        var magnitudes = [Float](repeating: 0, count: half)
        var real = [Float](repeating: 0, count: half)
        var imag = [Float](repeating: 0, count: half)
        var frame = [Float](repeating: 0, count: n)
        var levels = [Float](repeating: -120, count: columns * height)

        for col in 0..<columns {
            let start = min(col * hop, max(0, samples.count - n))
            for i in 0..<n { frame[i] = start + i < samples.count ? samples[start + i] : 0 }
            vDSP.multiply(frame, window, result: &frame)
            real.withUnsafeMutableBufferPointer { rp in
                imag.withUnsafeMutableBufferPointer { ip in
                    var split = DSPSplitComplex(realp: rp.baseAddress!, imagp: ip.baseAddress!)
                    frame.withUnsafeBufferPointer { fp in
                        fp.baseAddress!.withMemoryRebound(to: DSPComplex.self, capacity: half) {
                            vDSP_ctoz($0, 2, &split, 1, vDSP_Length(half))
                        }
                    }
                    fft.forward(input: split, output: &split)
                    vDSP.squareMagnitudes(split, result: &magnitudes)
                }
            }
            for (row, (a, b)) in rowBins.enumerated() {
                var peak: Float = 0
                for k in a..<b { peak = max(peak, magnitudes[k]) }
                // Row 0 is the top of the image: highest frequency.
                levels[(height - 1 - row) * columns + col] = 10 * log10f(peak + 1e-12)
            }
        }

        // Normalise: map [max - 90 dB, max] onto the colour map.
        let top = levels.max() ?? 0
        let floor = top - 90
        var pixels = [UInt8](repeating: 0, count: columns * height * 4)
        for i in 0..<(columns * height) {
            let t = max(0, min(1, (levels[i] - floor) / 90))
            let (r, g, b) = Palette.inferno(Double(t))
            pixels[i * 4] = r; pixels[i * 4 + 1] = g; pixels[i * 4 + 2] = b; pixels[i * 4 + 3] = 255
        }
        let provider = CGDataProvider(data: Data(pixels) as CFData)!
        return CGImage(width: columns, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                       bytesPerRow: columns * 4, space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }
}

enum Palette {
    /// A compact approximation of matplotlib's "inferno" colour map.
    private static let stops: [(Double, Double, Double)] = [
        (0.001, 0.000, 0.014), (0.087, 0.044, 0.224), (0.258, 0.039, 0.406), (0.416, 0.090, 0.433),
        (0.578, 0.148, 0.404), (0.735, 0.216, 0.330), (0.865, 0.317, 0.226), (0.954, 0.469, 0.098),
        (0.988, 0.645, 0.040), (0.964, 0.837, 0.267), (0.988, 0.998, 0.645),
    ]

    static func inferno(_ t: Double) -> (UInt8, UInt8, UInt8) {
        let x = max(0, min(1, t)) * Double(stops.count - 1)
        let i = min(Int(x), stops.count - 2)
        let f = x - Double(i)
        let a = stops[i], b = stops[i + 1]
        func c(_ u: Double, _ v: Double) -> UInt8 { UInt8(max(0, min(255, (u + (v - u) * f) * 255))) }
        return (c(a.0, b.0), c(a.1, b.1), c(a.2, b.2))
    }
}
