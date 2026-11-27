// Colours for a book's ambient background, sampled from its cover art.

import AppKit
import SwiftUI

struct CoverPalette: Equatable {
    var colors: [Color]

    static let fallback = CoverPalette(colors: [
        Color(red: 0.98, green: 0.55, blue: 0.24), Color(red: 0.91, green: 0.28, blue: 0.45),
        Color(red: 0.42, green: 0.25, blue: 0.75), Color(red: 0.15, green: 0.35, blue: 0.85),
    ])

    private static var cache: [String: CoverPalette] = [:]

    /// Sample nine colours from a 3×3 grid of the cover (for a 3×3 mesh gradient).
    ///
    /// The cover is drawn into a 3×3 bitmap, so each pixel is the average of
    /// a ninth of the image. Colours are nudged towards more saturation and a
    /// mid lightness, so very dark or pale covers still give a lively glow.
    @MainActor
    static func from(imagePath: String?) -> CoverPalette {
        guard let imagePath else { return fallback }
        if let hit = cache[imagePath] { return hit }
        guard let image = NSImage(contentsOfFile: imagePath),
              let cg = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else { return fallback }
        var pixels = [UInt8](repeating: 0, count: 3 * 3 * 4)
        let ctx = CGContext(data: &pixels, width: 3, height: 3, bitsPerComponent: 8, bytesPerRow: 12,
                            space: CGColorSpaceCreateDeviceRGB(),
                            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        ctx?.interpolationQuality = .medium
        ctx?.draw(cg, in: CGRect(x: 0, y: 0, width: 3, height: 3))
        var colors: [Color] = []
        var totalSaturation: CGFloat = 0
        for i in 0..<9 {
            let ns = NSColor(srgbRed: CGFloat(pixels[i * 4]) / 255, green: CGFloat(pixels[i * 4 + 1]) / 255,
                             blue: CGFloat(pixels[i * 4 + 2]) / 255, alpha: 1)
            var h: CGFloat = 0, s: CGFloat = 0, b: CGFloat = 0, a: CGFloat = 0
            ns.usingColorSpace(.sRGB)?.getHue(&h, saturation: &s, brightness: &b, alpha: &a)
            totalSaturation += s
            colors.append(Color(hue: h, saturation: min(1, s * 1.25 + 0.1), brightness: 0.35 + b * 0.5))
        }
        // Mostly white, black or grey covers would give a dull glow: weave
        // the app's warm brand colours in, keeping the cover's own colours
        // where it has any.
        if totalSaturation / 9 < 0.25 {
            let brand = fallback.colors
            colors = colors.enumerated().map { i, c in i % 2 == 0 ? brand[(i / 2) % brand.count] : c }
        }
        let palette = CoverPalette(colors: colors)
        cache[imagePath] = palette
        return palette
    }
}
