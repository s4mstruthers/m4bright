// Enhancing the whole book: settings summary, live chapter grid, results.

import SwiftUI

struct EnhanceView: View {
    let bookID: Book.ID
    @Environment(LibraryStore.self) private var library

    var body: some View {
        if let book = library.binding(for: bookID) {
            VStack(alignment: .leading, spacing: 18) {
                if let job = book.job, job.phase == .running {
                    RunningCard(book: book, job: job)
                } else {
                    StartCard(book: book)
                    if let job = book.job {
                        ResultCard(book: book, job: job)
                    }
                }
            }
            .animation(.smooth(duration: 0.35), value: book.job?.phase)
        }
    }
}

private struct StartCard: View {
    let book: Book
    @Environment(LibraryStore.self) private var library

    var body: some View {
        let binding = Binding(get: { book.settings }, set: { library.setSettings(book.id, $0) })
        Card(title: "Enhance the whole book", systemImage: "sparkles") {
            VStack(alignment: .leading, spacing: 14) {
                LabeledContent("Sound") {
                    Text(book.settings.summary).foregroundStyle(.primary)
                }
                LabeledContent("Loudness") {
                    Picker("Loudness", selection: binding.master) {
                        ForEach(TuningSettings.Master.allCases) { Text($0.label).tag($0) }
                    }
                    .labelsHidden()
                    .fixedSize()
                }
                LabeledContent("Save as") {
                    Text(library.outputURL(for: book).lastPathComponent)
                        .foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                }
                if let estimate {
                    LabeledContent("Estimated time") { Text(estimate).foregroundStyle(.secondary) }
                }
                HStack {
                    Text("Chapters, tags and cover art are carried over and verified. The original file is never changed.")
                        .font(.caption).foregroundStyle(.secondary)
                    Spacer()
                    Button {
                        library.startEnhance(book.id)
                    } label: {
                        Label(book.job?.phase == .cancelled ? "Resume" : "Enhance Book", systemImage: "sparkles")
                    }
                    .buttonStyle(GlowButtonStyle())
                    .disabled(book.info == nil)
                }
            }
        }
    }

    /// A rough estimate from measured speeds on Apple Silicon.
    private var estimate: String? {
        guard let duration = book.info?.duration else { return nil }
        let speed: Double = switch (book.settings.engine, book.settings.mode) {
        case (.resemble, .denoise): 11
        case (.resemble, .enhance): 1.7
        case (.clearvoice, _): 2.1
        }
        let measured = book.variants.first(where: { $0.settings == book.settings })?.realtimeFactor
        return "about " + Format.long(duration / (measured ?? speed))
    }
}

private struct RunningCard: View {
    let book: Book
    let job: EnhanceJob
    @Environment(LibraryStore.self) private var library

    var body: some View {
        Card(title: "Enhancing", systemImage: "waveform.badge.plus") {
            VStack(alignment: .leading, spacing: 18) {
                HStack(spacing: 22) {
                    ZStack {
                        ProgressRing(fraction: job.fraction, lineWidth: 10)
                        VStack(spacing: 0) {
                            Text("\(Int((job.fraction * 100).rounded(.down)))%")
                                .font(.system(size: 26, weight: .bold, design: .rounded).monospacedDigit())
                                .contentTransition(.numericText(value: job.fraction))
                            Text(stageLabel).font(.caption2).foregroundStyle(.secondary)
                        }
                    }
                    .frame(width: 112, height: 112)

                    VStack(alignment: .leading, spacing: 8) {
                        if job.chapterCount > 0, job.stage == "enhance" {
                            Text("Chapter \(job.currentChapter + 1) of \(job.chapterCount)")
                                .font(.title3.weight(.semibold))
                            if let title = book.info?.chapters?[safe: job.currentChapter]?.title {
                                Text(title).foregroundStyle(.secondary).lineLimit(1)
                            }
                        } else {
                            Text(stageLabel).font(.title3.weight(.semibold))
                        }
                        HStack(spacing: 16) {
                            Stat(label: "Remaining", value: job.remaining.map(Format.long) ?? "estimating…")
                            Stat(label: "Speed", value: job.speed.map(Format.speed) ?? "–")
                            Stat(label: "Elapsed", value: Format.clock(Date().timeIntervalSince(job.startedAt)))
                        }
                        .padding(.top, 4)
                    }
                    Spacer()
                    Button("Cancel", role: .cancel) { library.cancelEnhance(book.id) }
                        .help("Finished chapters are kept; enhancing again resumes where it stopped.")
                }
                ChapterGrid(job: job, chapters: book.info?.chapters ?? [])
            }
        }
    }

    private var stageLabel: String {
        switch job.stage {
        case "prepare": "Preparing"
        case "enhance": "Enhancing"
        case "master": "Measuring loudness"
        case "encode": "Encoding"
        case "verify": "Verifying"
        case "check": "Checking"
        default: "Working"
        }
    }
}

private struct Stat: View {
    let label: String
    let value: String
    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label).font(.caption).foregroundStyle(.secondary)
            Text(value).font(.callout.monospacedDigit().weight(.medium))
                .contentTransition(.numericText())
        }
    }
}

/// One tile per chapter; tiles fill as chapters complete.
private struct ChapterGrid: View {
    let job: EnhanceJob
    let chapters: [ChapterInfo]

    var body: some View {
        LazyVGrid(columns: [GridItem(.adaptive(minimum: 26, maximum: 34), spacing: 5)], spacing: 5) {
            ForEach(0..<max(job.chapterCount, chapters.count, 1), id: \.self) { i in
                ChapterTile(progress: job.chapterProgress[i] ?? 0,
                            isActive: i == job.currentChapter && job.stage == "enhance",
                            isCached: job.cachedChapters.contains(i))
                    .help(chapters[safe: i]?.title ?? "Chapter \(i + 1)")
            }
        }
    }
}

private struct ChapterTile: View {
    let progress: Double
    let isActive: Bool
    let isCached: Bool
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        GeometryReader { geo in
            ZStack(alignment: .bottom) {
                RoundedRectangle(cornerRadius: 5, style: .continuous).fill(.quaternary)
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .fill(LinearGradient(colors: isCached ? [.purple.opacity(0.7), .blue.opacity(0.7)] : [.pink, .orange],
                                         startPoint: .bottom, endPoint: .top))
                    .frame(height: geo.size.height * progress)
            }
            .overlay {
                if isActive {
                    RoundedRectangle(cornerRadius: 5, style: .continuous)
                        .strokeBorder(.white.opacity(0.9), lineWidth: 1.5)
                        .phaseAnimator([0.35, 1.0], content: { view, phase in
                            view.opacity(reduceMotion ? 1 : phase)
                        }, animation: { _ in .easeInOut(duration: 0.8) })
                }
            }
        }
        .aspectRatio(1, contentMode: .fit)
        .animation(.smooth(duration: 0.4), value: progress)
    }
}

private struct ResultCard: View {
    let book: Book
    let job: EnhanceJob
    @State private var revealed = false

    var body: some View {
        switch job.phase {
        case .finished:
            if let result = job.result {
                Card(title: "Done", systemImage: "checkmark.seal.fill") {
                    VStack(alignment: .leading, spacing: 14) {
                        Text("\(URL(fileURLWithPath: result.output).lastPathComponent)")
                            .font(.title3.weight(.semibold))
                        Text("\(Format.long(result.duration)) · \(result.chapters) chapters · verified against the original")
                            .foregroundStyle(.secondary)
                        if let compliance = result.compliance {
                            HStack(spacing: 10) {
                                ForEach(Array(compliance.checks.enumerated()), id: \.offset) { index, check in
                                    ComplianceBadge(check: check)
                                        .scaleEffect(revealed ? 1 : 0.6)
                                        .opacity(revealed ? 1 : 0)
                                        .animation(.spring(duration: 0.45, bounce: 0.4).delay(Double(index) * 0.12), value: revealed)
                                }
                            }
                        }
                        HStack {
                            Button("Show in Finder") {
                                NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: result.output)])
                            }
                            Button("Open in Books") { openInBooks(result.output) }
                                .buttonStyle(GlowButtonStyle())
                        }
                    }
                }
                .onAppear { revealed = true }
            }
        case .failed:
            Card(title: "Something went wrong", systemImage: "exclamationmark.triangle.fill") {
                Text(job.error ?? "Unknown error").font(.callout).textSelection(.enabled)
                Text("Finished chapters are kept. Enhancing again resumes where it stopped.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        case .cancelled:
            Card(title: "Paused", systemImage: "pause.circle") {
                Text("Finished chapters are kept. Press Resume to continue where it stopped.")
                    .font(.callout).foregroundStyle(.secondary)
            }
        case .running:
            EmptyView()
        }
    }

    private func openInBooks(_ path: String) {
        let url = URL(fileURLWithPath: path)
        if let books = NSWorkspace.shared.urlForApplication(withBundleIdentifier: "com.apple.iBooksX") {
            NSWorkspace.shared.open([url], withApplicationAt: books, configuration: NSWorkspace.OpenConfiguration())
        } else {
            NSWorkspace.shared.open(url)
        }
    }
}

private struct ComplianceBadge: View {
    let check: ComplianceCheck

    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: check.passed ? "checkmark.circle.fill" : "xmark.circle.fill")
                .foregroundStyle(check.passed ? .green : .orange)
                .symbolEffect(.bounce, value: check.passed)
            VStack(alignment: .leading, spacing: 0) {
                Text(check.name).font(.caption.weight(.semibold))
                Text(check.value.map { String(format: "%.1f %@", $0, check.unit) } ?? "–")
                    .font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, 10).padding(.vertical, 6)
        .background(.thinMaterial, in: Capsule())
        .help("Requirement: \(check.requirement)")
    }
}

extension Array {
    subscript(safe index: Int) -> Element? { indices.contains(index) ? self[index] : nil }
}
