// Reusable visual components: cover art, ambient background, progress ring,
// info chips and the glassy card container.

import SwiftUI

/// A book cover loaded from disk, with a soft placeholder.
struct CoverArt: View {
    let path: String?
    var cornerRadius: CGFloat = 12

    var body: some View {
        Group {
            if let path, let image = NSImage(contentsOfFile: path) {
                Image(nsImage: image).resizable().aspectRatio(contentMode: .fill)
            } else {
                ZStack {
                    LinearGradient(colors: [.orange.opacity(0.7), .pink.opacity(0.7)],
                                   startPoint: .topLeading, endPoint: .bottomTrailing)
                    Image(systemName: "book.closed.fill")
                        .font(.system(size: 18, weight: .semibold))
                        .foregroundStyle(.white.opacity(0.85))
                }
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
            .strokeBorder(.white.opacity(0.12), lineWidth: 0.5))
    }
}

/// A slowly drifting 3×3 mesh gradient in the cover's colours.
///
/// Redraws at most 20 times a second, and not at all while the window is
/// hidden or the user has asked macOS to reduce motion.
struct AmbientBackground: View {
    let palette: CoverPalette
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.controlActiveState) private var activeState

    var body: some View {
        TimelineView(.animation(minimumInterval: 1 / 20, paused: reduceMotion || activeState == .inactive)) { context in
            let t = context.date.timeIntervalSinceReferenceDate
            MeshGradient(width: 3, height: 3, points: points(t), colors: colors)
        }
        .overlay(LinearGradient(colors: [.clear, Color(nsColor: .windowBackgroundColor)],
                                startPoint: .center, endPoint: .bottom))
        .ignoresSafeArea()
    }

    private var colors: [Color] {
        let c = palette.colors
        return (0..<9).map { c[$0 % c.count] }
    }

    /// The four edge midpoints and the centre wander gently; corners stay put.
    private func points(_ t: Double) -> [SIMD2<Float>] {
        func wobble(_ phase: Double, _ amount: Double) -> Float { Float(sin(t * 0.18 + phase) * amount) }
        return [
            [0, 0], [0.5 + wobble(0, 0.12), 0], [1, 0],
            [0, 0.5 + wobble(1.3, 0.12)], [0.5 + wobble(2.1, 0.1), 0.5 + wobble(0.7, 0.1)], [1, 0.5 + wobble(3.4, 0.12)],
            [0, 1], [0.5 + wobble(4.2, 0.12), 1], [1, 1],
        ]
    }
}

/// A circular progress indicator with a gradient stroke.
struct ProgressRing: View {
    var fraction: Double
    var lineWidth: CGFloat = 6

    var body: some View {
        ZStack {
            Circle().stroke(.quaternary, lineWidth: lineWidth)
            Circle()
                .trim(from: 0, to: max(0.001, fraction))
                .stroke(AngularGradient(colors: [.orange, .pink, .purple, .orange], center: .center),
                        style: StrokeStyle(lineWidth: lineWidth, lineCap: .round))
                .rotationEffect(.degrees(-90))
                .animation(.smooth(duration: 0.5), value: fraction)
        }
    }
}

/// A small rounded label such as "AAC · 32 kHz".
struct InfoChip: View {
    let text: String
    var systemImage: String?

    var body: some View {
        HStack(spacing: 4) {
            if let systemImage { Image(systemName: systemImage).imageScale(.small) }
            Text(text)
        }
        .font(.caption.weight(.medium))
        .padding(.horizontal, 9).padding(.vertical, 4)
        .background(.ultraThinMaterial, in: Capsule())
    }
}

/// A frosted card used to group controls.
struct Card<Content: View>: View {
    var title: String?
    var systemImage: String?
    @ViewBuilder var content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if let title {
                Label(title, systemImage: systemImage ?? "circle")
                    .labelStyle(.titleAndIcon)
                    .font(.headline)
                    .foregroundStyle(.secondary)
            }
            content
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).strokeBorder(.white.opacity(0.06)))
    }
}

/// A prominent gradient button style for primary actions.
struct GlowButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.body.weight(.semibold))
            .foregroundStyle(.white)
            .padding(.horizontal, 18).padding(.vertical, 9)
            .background(
                LinearGradient(colors: [.orange, .pink], startPoint: .leading, endPoint: .trailing)
                    .opacity(isEnabled ? 1 : 0.4),
                in: Capsule()
            )
            .shadow(color: .pink.opacity(isEnabled ? 0.45 : 0), radius: configuration.isPressed ? 4 : 10, y: 3)
            .scaleEffect(configuration.isPressed ? 0.97 : 1)
            .animation(.snappy(duration: 0.15), value: configuration.isPressed)
    }
}
