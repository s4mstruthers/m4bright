// The app's data model: books, tuning settings, sample variants and jobs.

import Foundation

/// The knobs a user tunes. Maps one-to-one onto engine/pipeline options.
struct TuningSettings: Codable, Hashable, Sendable {
    enum Engine: String, Codable, CaseIterable, Identifiable, Sendable {
        case resemble, clearvoice
        var id: String { rawValue }
        var label: String { self == .resemble ? "Resemble" : "ClearVoice" }
        var blurb: String {
            self == .resemble
                ? "Rebuilds the voice with a generative model. Clearest result."
                : "MossFormer2 cleanup + super-resolution. Brighter, very clean."
        }
    }
    enum Mode: String, Codable, CaseIterable, Identifiable, Sendable {
        case enhance, denoise
        var id: String { rawValue }
        var label: String { self == .enhance ? "Enhance" : "Denoise only" }
    }
    enum Treble: String, Codable, CaseIterable, Identifiable, Sendable {
        case full, soft, off
        var id: String { rawValue }
        var label: String { ["full": "Full", "soft": "Soft", "off": "Original"][rawValue]! }
    }
    enum Master: String, Codable, CaseIterable, Identifiable, Sendable {
        case acx, podcast, none
        var id: String { rawValue }
        var label: String { ["acx": "Audible (ACX)", "podcast": "Podcast", "none": "Leave as is"][rawValue]! }
    }

    var engine: Engine = .resemble
    var mode: Mode = .enhance
    /// Noise removal before the generative stage (Resemble's lambd).
    var strength: Double = 0.5
    /// Generative "creativity" (Resemble's tau). 0.2 won the first listening test.
    var creativity: Double = 0.2
    var treble: Treble = .full
    var master: Master = .acx

    /// Options sent to the engine.
    var engineOptions: [String: Any] {
        switch engine {
        case .resemble:
            return mode == .denoise
                ? ["denoise_only": true]
                : ["strength": strength, "temperature": creativity]
        case .clearvoice:
            return [:]
        }
    }

    /// A short human description, e.g. "Resemble · noise 50% · creativity 20%".
    var summary: String {
        var parts = [engine.label]
        if engine == .resemble {
            if mode == .denoise { parts.append("denoise only") } else {
                parts.append("noise \(Int((strength * 100).rounded()))%")
                parts.append("creativity \(Int((creativity * 100).rounded()))%")
            }
        }
        if treble != .full { parts.append("treble \(treble.label.lowercased())") }
        return parts.joined(separator: " · ")
    }
}

/// One rendered sample in the tuning lab.
struct Variant: Codable, Identifiable, Hashable, Sendable {
    enum State: Codable, Hashable, Sendable {
        case rendering(Double)
        case ready
        case failed(String)
    }
    let id: UUID
    var settings: TuningSettings
    var start: Double
    var duration: Double
    var state: State = .rendering(0)
    var beforePath: String?
    var afterPath: String?
    var realtimeFactor: Double?
    var createdAt = Date()

    var isReady: Bool { if case .ready = state { return true } else { return false } }
}

/// Live state of a whole-book enhancement.
struct EnhanceJob: Codable, Hashable, Sendable {
    enum Phase: String, Codable, Sendable { case running, finished, failed, cancelled }
    var phase: Phase = .running
    var stage = "prepare"
    var chapterProgress: [Int: Double] = [:]   // 0-based chapter position → 0…1
    var cachedChapters: Set<Int> = []
    var currentChapter = 0
    var chapterCount = 0
    var doneSeconds = 0.0
    var totalSeconds = 0.0
    var reusedSeconds = 0.0
    var startedAt = Date()
    var settings: TuningSettings
    var result: EnhanceResult?
    var error: String?

    var fraction: Double {
        let work = totalSeconds - reusedSeconds
        guard work > 0 else { return stage == "done" ? 1 : 0 }
        return min(1, max(0, (doneSeconds - reusedSeconds) / work))
    }

    /// Seconds of audio processed per wall-clock second (excluding reused chapters).
    var speed: Double? {
        let elapsed = Date().timeIntervalSince(startedAt)
        let done = doneSeconds - reusedSeconds
        guard elapsed > 20, done > 0 else { return nil }
        return done / elapsed
    }

    var remaining: TimeInterval? {
        guard let speed, speed > 0 else { return nil }
        return (totalSeconds - doneSeconds) / speed
    }
}

/// A book in the library.
struct Book: Codable, Identifiable, Hashable, Sendable {
    let id: UUID
    var path: String
    var info: BookInfo?
    var overview: Overview?
    var excerptStart: Double = 0
    var excerptDuration: Double = 30
    var settings = TuningSettings()
    var variants: [Variant] = []
    var selectedVariantID: UUID?
    var job: EnhanceJob?
    var addedAt = Date()

    var url: URL { URL(fileURLWithPath: path) }
    var title: String { info?.title ?? url.deletingPathExtension().lastPathComponent }
}
