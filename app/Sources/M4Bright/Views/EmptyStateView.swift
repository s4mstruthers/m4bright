// The welcome screen: an inviting drop zone.

import SwiftUI
import UniformTypeIdentifiers

struct EmptyStateView: View {
    @Environment(LibraryStore.self) private var library
    @State private var phase = 0.0
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        ZStack {
            AmbientBackground(palette: .fallback).opacity(0.55)
            VStack(spacing: 22) {
                ZStack {
                    RoundedRectangle(cornerRadius: 28, style: .continuous)
                        .strokeBorder(
                            AngularGradient(colors: [.orange, .pink, .purple, .blue, .orange], center: .center,
                                            angle: .degrees(phase)),
                            style: StrokeStyle(lineWidth: 2.5, dash: [10, 8], dashPhase: phase / 4)
                        )
                        .frame(width: 300, height: 210)
                    VStack(spacing: 14) {
                        Image(systemName: "waveform.badge.magnifyingglass")
                            .font(.system(size: 54, weight: .light))
                            .symbolRenderingMode(.palette)
                            .foregroundStyle(.white, .pink)
                            .symbolEffect(.breathe, isActive: !reduceMotion)
                        Text("Drop an audiobook here")
                            .font(.title3.weight(.semibold))
                        Text("M4B, M4A, MP3, FLAC or WAV")
                            .font(.callout).foregroundStyle(.secondary)
                    }
                }
                Text("Chapters, tags and cover art are kept exactly as they are.\nEverything runs on your Mac. Nothing is uploaded.")
                    .multilineTextAlignment(.center)
                    .font(.callout)
                    .foregroundStyle(.secondary)
                Button("Choose Audiobook…") { choose() }
                    .buttonStyle(GlowButtonStyle())
                    .keyboardShortcut(.defaultAction)
            }
        }
        .onAppear {
            guard !reduceMotion else { return }
            withAnimation(.linear(duration: 14).repeatForever(autoreverses: false)) { phase = 360 }
        }
    }

    private func choose() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = true
        panel.allowedContentTypes = LibraryStore.supportedExtensions.compactMap { UTType(filenameExtension: $0) }
        if panel.runModal() == .OK { library.add(urls: panel.urls) }
    }
}
