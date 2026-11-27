// Draws the m4bright app icon (1024×1024 PNG) with Core Graphics.
//
//   swift scripts/make-icon.swift build/icon-1024.png
//
// A macOS-style rounded square with a deep indigo → magenta → amber
// gradient, an open book in white, and a waveform rising from its pages.

import AppKit
import CoreGraphics

let size: CGFloat = 1024
let output = CommandLine.arguments.dropFirst().first ?? "icon-1024.png"
let space = CGColorSpace(name: CGColorSpace.displayP3)!
guard let ctx = CGContext(data: nil, width: Int(size), height: Int(size), bitsPerComponent: 8, bytesPerRow: 0,
                          space: space, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { exit(1) }

func color(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat, _ a: CGFloat = 1) -> CGColor {
    CGColor(colorSpace: space, components: [r, g, b, a])!
}

// Big Sur icon grid: an 824-pt rounded square centred on the canvas.
let inset: CGFloat = 100
let tile = CGRect(x: inset, y: inset, width: size - 2 * inset, height: size - 2 * inset)
let tilePath = CGPath(roundedRect: tile, cornerWidth: 185, cornerHeight: 185, transform: nil)

// Drop shadow under the tile.
ctx.saveGState()
ctx.setShadow(offset: CGSize(width: 0, height: -14), blur: 34, color: color(0, 0, 0, 0.35))
ctx.addPath(tilePath)
ctx.setFillColor(color(0.2, 0.1, 0.3))
ctx.fillPath()
ctx.restoreGState()

// Gradient body.
ctx.saveGState()
ctx.addPath(tilePath)
ctx.clip()
let body = CGGradient(colorsSpace: space, colors: [
    color(0.16, 0.10, 0.42), color(0.62, 0.15, 0.62), color(0.98, 0.35, 0.42), color(1.0, 0.68, 0.28),
] as CFArray, locations: [0, 0.42, 0.75, 1])!
ctx.drawLinearGradient(body, start: CGPoint(x: tile.minX, y: tile.minY), end: CGPoint(x: tile.maxX, y: tile.maxY), options: [])
// A soft light from the top.
let glow = CGGradient(colorsSpace: space, colors: [color(1, 1, 1, 0.28), color(1, 1, 1, 0)] as CFArray, locations: [0, 1])!
ctx.drawRadialGradient(glow, startCenter: CGPoint(x: size / 2, y: tile.maxY), startRadius: 0,
                       endCenter: CGPoint(x: size / 2, y: tile.maxY), endRadius: 620, options: [])
ctx.restoreGState()

// Open book: two pages curving up from a spine.
let cx = size / 2, baseY: CGFloat = 235
func page(_ dir: CGFloat) -> CGPath {
    let p = CGMutablePath()
    p.move(to: CGPoint(x: cx, y: baseY))
    p.addCurve(to: CGPoint(x: cx + dir * 255, y: baseY + 40),
               control1: CGPoint(x: cx + dir * 70, y: baseY + 40), control2: CGPoint(x: cx + dir * 160, y: baseY - 10))
    p.addLine(to: CGPoint(x: cx + dir * 255, y: baseY + 250))
    p.addCurve(to: CGPoint(x: cx, y: baseY + 215),
               control1: CGPoint(x: cx + dir * 160, y: baseY + 200), control2: CGPoint(x: cx + dir * 70, y: baseY + 255))
    p.closeSubpath()
    return p
}
ctx.saveGState()
ctx.setShadow(offset: CGSize(width: 0, height: -8), blur: 20, color: color(0.15, 0.0, 0.25, 0.45))
for dir: CGFloat in [-1, 1] {
    ctx.addPath(page(dir))
    ctx.setFillColor(color(1, 1, 1, 0.96))
    ctx.fillPath()
}
ctx.restoreGState()
// Spine line.
ctx.setStrokeColor(color(0.55, 0.25, 0.55, 0.5))
ctx.setLineWidth(6)
ctx.move(to: CGPoint(x: cx, y: baseY + 4))
ctx.addLine(to: CGPoint(x: cx, y: baseY + 212))
ctx.strokePath()

// Waveform rising from the pages, brightest in the middle.
let heights: [CGFloat] = [56, 104, 168, 236, 196, 268, 196, 236, 168, 104, 56]
let barW: CGFloat = 30, gap: CGFloat = 16
let total = CGFloat(heights.count) * barW + CGFloat(heights.count - 1) * gap
ctx.saveGState()
ctx.setShadow(offset: .zero, blur: 28, color: color(1, 0.85, 0.6, 0.9))
for (i, h) in heights.enumerated() {
    let x = cx - total / 2 + CGFloat(i) * (barW + gap)
    // Bars are centred on a line above the book, like a level meter.
    let rect = CGRect(x: x, y: baseY + 430 - h / 2, width: barW, height: h)
    ctx.addPath(CGPath(roundedRect: rect, cornerWidth: barW / 2, cornerHeight: barW / 2, transform: nil))
}
ctx.setFillColor(color(1, 1, 1))
ctx.fillPath()
ctx.restoreGState()

guard let image = ctx.makeImage() else { exit(1) }
let rep = NSBitmapImageRep(cgImage: image)
try! rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: output))
print("Wrote \(output)")
