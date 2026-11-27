// The tuning lab: pick a moment in the book, try settings on a short sample,
// compare variants by ear (A/B) and by eye (spectrogram), keep the best.

import SwiftUI

struct TuneView: View {
    let bookID: Book.ID
    @Environment(LibraryStore.self) private var library
    @Environment(ABPlayer.self) private var player

    var body: some View {
        if let book = library.binding(for: bookID) {
            VStack(alignment: .leading, spacing: 18) {
                Card(title: "Choose a moment", systemImage: "scope") {
                    OverviewScrubber(book: book) { library.setExcerpt(bookID, start: $0) }
                        .frame(height: 74)
                }
                HStack(alignment: .top, spacing: 18) {
                    SettingsCard(bookID: bookID, settings: book.settings)
                        .frame(width: 330)
                    VStack(alignment: .leading, spacing: 18) {
                        ABPlayerCard(book: book)
                        VariantStrip(book: book)
                    }
                }
            }
            .onChange(of: book.selectedVariantID, initial: true) { _, id in
                if let v = book.variants.first(where: { $0.id == id }), v.isReady, player.loadedVariant != v.id {
                    player.load(variant: v)
                }
            }
            .onChange(of: book.variants.first(where: { $0.id == book.selectedVariantID })?.isReady) { _, ready in
                if ready == true, let v = book.variants.first(where: { $0.id == book.selectedVariantID }) {
                    player.load(variant: v)
                }
            }
        }
    }
}

// MARK: - Overview scrubber

/// The whole book's loudness as bars, chapter ticks, and a draggable window
/// marking the excerpt that samples are rendered from.
struct OverviewScrubber: View {
    let book: Book
    let onMove: (Double) -> Void
    @State private var dragStart: Double?
    @State private var hoverX: CGFloat?

    var body: some View {
        GeometryReader { geo in
            let duration = book.info?.duration ?? 1
            let width = geo.size.width
            let x = { (t: Double) -> CGFloat in CGFloat(t / max(duration, 1)) * width }
            ZStack(alignment: .topLeading) {
                Canvas { ctx, size in
                    drawLevels(ctx, size)
                    drawChapters(ctx, size, duration: duration)
                }
                // The excerpt window (once the book's length is known).
                if book.info?.duration != nil {
                let w = max(6, x(book.excerptDuration))
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .fill(.pink.opacity(0.22))
                    .overlay(RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .strokeBorder(LinearGradient(colors: [.orange, .pink], startPoint: .leading, endPoint: .trailing),
                                      lineWidth: 2))
                    .frame(width: w, height: geo.size.height - 16)
                    .offset(x: x(book.excerptStart))
                    .shadow(color: .pink.opacity(0.5), radius: 6)
                    .animation(.snappy(duration: 0.2), value: book.excerptStart)
                Text("\(Format.clock(book.excerptStart)) – \(Format.clock(book.excerptStart + book.excerptDuration))")
                    .font(.caption2.monospacedDigit().weight(.semibold))
                    .padding(.horizontal, 6).padding(.vertical, 2)
                    .background(.thinMaterial, in: Capsule())
                    .offset(x: min(max(0, x(book.excerptStart) - 20), width - 110), y: geo.size.height - 14)
                }
                if let hoverX, let chapter = chapter(at: Double(hoverX / width) * duration) {
                    Text(chapter.title)
                        .font(.caption2).lineLimit(1)
                        .padding(.horizontal, 6).padding(.vertical, 2)
                        .background(.regularMaterial, in: Capsule())
                        .offset(x: min(max(0, hoverX - 60), width - 180), y: -4)
                        .allowsHitTesting(false)
                }
            }
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { value in
                        let t = Double(value.location.x / width) * duration - book.excerptDuration / 2
                        onMove(max(0, t))
                    }
            )
            .onContinuousHover { phase in
                if case .active(let p) = phase { hoverX = p.x } else { hoverX = nil }
            }
            .overlay {
                if book.overview == nil {
                    HStack(spacing: 6) {
                        ProgressView().controlSize(.small)
                        Text("Mapping the book…").font(.caption).foregroundStyle(.secondary)
                    }
                }
            }
        }
        .help("Drag to choose the excerpt used for samples")
    }

    private func chapter(at t: Double) -> ChapterInfo? {
        book.info?.chapters?.last(where: { $0.start <= t })
    }

    private func drawLevels(_ ctx: GraphicsContext, _ size: CGSize) {
        guard let levels = book.overview?.levelsDb, !levels.isEmpty else { return }
        let h = size.height - 16
        let barWidth = size.width / CGFloat(levels.count)
        var path = Path()
        for (i, db) in levels.enumerated() {
            // Narration lives between about -48 and -12 dB RMS; map that
            // range onto the bar height so pauses and loud passages show.
            let v = CGFloat(max(0, min(1, (db + 48) / 36)))
            let barH = max(1, v * h)
            path.addRect(CGRect(x: CGFloat(i) * barWidth, y: (h - barH) / 2, width: max(1, barWidth * 0.8), height: barH))
        }
        ctx.fill(path, with: .linearGradient(Gradient(colors: [.orange.opacity(0.85), .pink.opacity(0.85), .purple.opacity(0.85)]),
                                             startPoint: .zero, endPoint: CGPoint(x: size.width, y: 0)))
    }

    private func drawChapters(_ ctx: GraphicsContext, _ size: CGSize, duration: Double) {
        guard let chapters = book.info?.chapters else { return }
        var ticks = Path()
        for c in chapters.dropFirst() {
            let x = CGFloat(c.start / max(duration, 1)) * size.width
            ticks.move(to: CGPoint(x: x, y: 0))
            ticks.addLine(to: CGPoint(x: x, y: size.height - 16))
        }
        ctx.stroke(ticks, with: .color(.primary.opacity(0.25)), lineWidth: 1)
    }
}

// MARK: - Settings

private struct SettingsCard: View {
    let bookID: Book.ID
    let settings: TuningSettings
    @Environment(LibraryStore.self) private var library

    var body: some View {
        let binding = Binding(get: { settings }, set: { library.setSettings(bookID, $0) })
        Card(title: "Sound", systemImage: "dial.medium") {
            VStack(alignment: .leading, spacing: 16) {
                VStack(alignment: .leading, spacing: 6) {
                    Picker("Engine", selection: binding.engine) {
                        ForEach(TuningSettings.Engine.allCases) { engine in
                            Text(engine.label).tag(engine)
                                .selectionDisabled(!isInstalled(engine))
                        }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    Text(isInstalled(settings.engine) ? settings.engine.blurb
                         : "ClearVoice needs PyTorch and is available in the command-line version.")
                        .font(.caption).foregroundStyle(.secondary)
                        .contentTransition(.opacity)
                }

                if settings.engine == .resemble {
                    Picker("Mode", selection: binding.mode) {
                        ForEach(TuningSettings.Mode.allCases) { Text($0.label).tag($0) }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()

                    if settings.mode == .enhance {
                        LabeledSlider(title: "Noise removal", value: binding.strength,
                                      low: "Keep room sound", high: "Remove all noise")
                        LabeledSlider(title: "Creativity", value: binding.creativity,
                                      low: "Faithful", high: "Inventive")
                    }
                }

                VStack(alignment: .leading, spacing: 6) {
                    Text("Treble").font(.subheadline.weight(.medium))
                    Picker("Treble", selection: binding.treble) {
                        ForEach(TuningSettings.Treble.allCases) { Text($0.label).tag($0) }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    Text(trebleHelp).font(.caption).foregroundStyle(.secondary)
                }

                Button {
                    library.renderVariant(bookID)
                } label: {
                    Label("Render Sample", systemImage: "wand.and.stars")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(GlowButtonStyle())
                .keyboardShortcut("r")
                .disabled(library.binding(for: bookID)?.info == nil || !isInstalled(settings.engine))
            }
            .animation(.smooth(duration: 0.25), value: settings)
        }
    }

    /// Whether the bundled engine includes an AI engine (ClearVoice is CLI-only).
    private func isInstalled(_ engine: TuningSettings.Engine) -> Bool {
        library.engineHello?.engines[engine.rawValue]?.installed ?? (engine == .resemble)
    }

    private var trebleHelp: String {
        switch settings.treble {
        case .full: "High frequencies as the AI made them."
        case .soft: "Tames invented sibilance and “air” by 10 dB."
        case .off: "Removes everything above the original recording's bandwidth."
        }
    }
}

private struct LabeledSlider: View {
    let title: String
    @Binding var value: Double
    let low: String
    let high: String

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(title).font(.subheadline.weight(.medium))
                Spacer()
                Text("\(Int((value * 100).rounded()))%")
                    .font(.subheadline.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .contentTransition(.numericText(value: value))
                    .animation(.snappy, value: value)
            }
            Slider(value: $value, in: 0...1, step: 0.05)
                .tint(.pink)
            HStack {
                Text(low)
                Spacer()
                Text(high)
            }
            .font(.caption2).foregroundStyle(.tertiary)
        }
    }
}

// MARK: - A/B player

private struct ABPlayerCard: View {
    let book: Book
    @Environment(ABPlayer.self) private var player
    @Namespace private var sideNamespace
    @State private var beforeImage: CGImage?
    @State private var afterImage: CGImage?

    private var variant: Variant? { book.variants.first { $0.id == book.selectedVariantID } }

    var body: some View {
        Card(title: "Listen", systemImage: "headphones") {
            VStack(spacing: 12) {
                spectrogram
                    .frame(height: 190)
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                transport
            }
        }
        .task(id: variant?.afterPath) {
            beforeImage = nil
            afterImage = nil
            guard let v = variant, let before = v.beforePath, let after = v.afterPath else { return }
            async let a = Spectrogram.image(for: before)
            async let b = Spectrogram.image(for: after)
            let (imgA, imgB) = await (a, b)
            withAnimation(.easeOut(duration: 0.4)) {
                beforeImage = imgA
                afterImage = imgB
            }
        }
    }

    @ViewBuilder private var spectrogram: some View {
        GeometryReader { geo in
            ZStack(alignment: .leading) {
                Color.black
                if let beforeImage {
                    Image(decorative: beforeImage, scale: 1).resizable()
                        .opacity(player.side == .original ? 1 : 0)
                }
                if let afterImage {
                    Image(decorative: afterImage, scale: 1).resizable()
                        .opacity(player.side == .enhanced ? 1 : 0)
                }
                if beforeImage == nil {
                    VStack(spacing: 8) {
                        Image(systemName: variant == nil ? "waveform" : "hourglass")
                            .font(.title2).foregroundStyle(.white.opacity(0.5))
                            .symbolEffect(.pulse, isActive: variant != nil)
                        Text(variant == nil ? "Render a sample to hear the difference" : "Rendering…")
                            .font(.callout).foregroundStyle(.white.opacity(0.6))
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
                // Playhead.
                if player.duration > 0 {
                    let x = CGFloat(player.position / player.duration) * geo.size.width
                    Rectangle().fill(.white).frame(width: 2)
                        .shadow(color: .white, radius: 4)
                        .offset(x: x)
                }
                // Frequency guide.
                VStack(alignment: .leading) {
                    Text("20 kHz"); Spacer(); Text("1 kHz"); Spacer(); Text("60 Hz")
                }
                .font(.system(size: 9, weight: .medium, design: .monospaced))
                .foregroundStyle(.white.opacity(0.55))
                .padding(6)
            }
            .animation(.easeInOut(duration: 0.18), value: player.side)
            .contentShape(Rectangle())
            .onTapGesture { location in
                guard player.duration > 0 else { return }
                player.seek(to: Double(location.x / geo.size.width) * player.duration)
            }
        }
    }

    private var transport: some View {
        HStack(spacing: 14) {
            Button {
                player.toggle()
            } label: {
                Image(systemName: player.isPlaying ? "pause.fill" : "play.fill")
                    .font(.title3)
                    .frame(width: 38, height: 38)
                    .background(.thickMaterial, in: Circle())
                    .contentTransition(.symbolEffect(.replace))
            }
            .buttonStyle(.plain)
            .disabled(player.loadedVariant == nil)

            HStack(spacing: 2) {
                sideButton(.original, "Original")
                sideButton(.enhanced, "Enhanced")
            }
            .padding(3)
            .background(.ultraThinMaterial, in: Capsule())

            Text("\(Format.clock(player.position)) / \(Format.clock(player.duration))")
                .font(.callout.monospacedDigit())
                .foregroundStyle(.secondary)
            Spacer()
            Text("Space play · Tab switch")
                .font(.caption).foregroundStyle(.tertiary)
        }
    }

    private func sideButton(_ side: ABPlayer.Side, _ title: String) -> some View {
        Button {
            player.setSide(side)
        } label: {
            Text(title)
                .font(.callout.weight(.semibold))
                .padding(.horizontal, 12).padding(.vertical, 6)
                .foregroundStyle(player.side == side ? .white : .secondary)
                .background {
                    if player.side == side {
                        Capsule()
                            .fill(LinearGradient(colors: side == .enhanced ? [.orange, .pink] : [.gray, .gray.opacity(0.7)],
                                                 startPoint: .leading, endPoint: .trailing))
                            .matchedGeometryEffect(id: "side", in: sideNamespace)
                    }
                }
                .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .animation(.snappy(duration: 0.22), value: player.side)
    }
}

// MARK: - Variants

private struct VariantStrip: View {
    let book: Book
    @Environment(LibraryStore.self) private var library

    var body: some View {
        Card(title: "Samples", systemImage: "square.stack.3d.up") {
            if book.variants.isEmpty {
                Text("Each sample you render appears here. Try a few settings and keep the one that sounds best.")
                    .font(.callout).foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, minHeight: 80, alignment: .center)
            } else {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 12) {
                        ForEach(book.variants) { variant in
                            VariantCard(variant: variant,
                                        isSelected: variant.id == book.selectedVariantID,
                                        isCurrentSettings: variant.settings == book.settings)
                                .onTapGesture { library.selectVariant(book.id, variant.id) }
                                .contextMenu {
                                    Button("Use These Settings") { library.useVariant(book.id, variant.id) }
                                    Button("Delete Sample", role: .destructive) { library.deleteVariant(book.id, variant.id) }
                                }
                                .transition(.asymmetric(insertion: .scale(scale: 0.85).combined(with: .opacity),
                                                        removal: .opacity))
                        }
                    }
                    .padding(.vertical, 4)
                    .animation(.spring(duration: 0.4, bounce: 0.25), value: book.variants.map(\.id))
                }
                if let selected = book.variants.first(where: { $0.id == book.selectedVariantID }),
                   selected.settings != book.settings, selected.isReady {
                    Button("Use These Settings for the Whole Book") { library.useVariant(book.id, selected.id) }
                        .buttonStyle(.borderless)
                        .font(.callout.weight(.semibold))
                        .foregroundStyle(.pink)
                }
            }
        }
    }
}

private struct VariantCard: View {
    let variant: Variant
    let isSelected: Bool
    let isCurrentSettings: Bool
    @State private var thumbnail: CGImage?

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ZStack {
                Color.black
                if let thumbnail {
                    Image(decorative: thumbnail, scale: 1).resizable().transition(.opacity)
                }
                switch variant.state {
                case .rendering(let fraction):
                    ProgressRing(fraction: fraction, lineWidth: 4).frame(width: 34, height: 34)
                case .failed:
                    Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.yellow)
                case .ready:
                    EmptyView()
                }
            }
            .frame(width: 180, height: 70)
            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))

            Text(variant.settings.summary)
                .font(.caption.weight(.semibold)).lineLimit(2)
                .frame(width: 180, alignment: .leading)
            HStack(spacing: 6) {
                if case .failed(let message) = variant.state {
                    Text(message).font(.caption2).foregroundStyle(.red).lineLimit(2)
                } else if let rtf = variant.realtimeFactor {
                    Text(Format.speed(rtf)).font(.caption2).foregroundStyle(.secondary)
                } else {
                    Text("Rendering…").font(.caption2).foregroundStyle(.secondary)
                }
                Spacer()
                if isCurrentSettings {
                    Image(systemName: "checkmark.seal.fill").foregroundStyle(.pink).help("Current settings")
                }
            }
            .frame(width: 180)
        }
        .padding(10)
        .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous)
            .strokeBorder(isSelected ? AnyShapeStyle(LinearGradient(colors: [.orange, .pink], startPoint: .topLeading,
                                                                     endPoint: .bottomTrailing))
                                     : AnyShapeStyle(.white.opacity(0.06)),
                          lineWidth: isSelected ? 2 : 1))
        .shadow(color: isSelected ? .pink.opacity(0.35) : .clear, radius: 8)
        .scaleEffect(isSelected ? 1.0 : 0.98)
        .animation(.snappy(duration: 0.2), value: isSelected)
        .task(id: variant.afterPath) {
            guard let path = variant.afterPath else { return }
            let image = await Spectrogram.image(for: path, height: 64, maxColumns: 360)
            withAnimation(.easeOut(duration: 0.3)) { thumbnail = image }
        }
    }
}
