// Codable mirrors of the JSON the Python engine worker (`m4bright serve`)
// sends. Field names match the Python dataclasses (snake_case is converted
// automatically by the decoder).

import Foundation

struct EngineHello: Decodable, Sendable {
    struct EngineStatus: Decodable, Sendable {
        let installed: Bool
        let downloaded: Bool
        let downloadMb: Int
    }
    let version: String
    let ramGb: Double
    let windowSeconds: Double
    let engines: [String: EngineStatus]
}

struct AudioStreamInfo: Codable, Sendable, Hashable {
    let index: Int
    let codec: String
    let sampleRate: Int
    let channels: Int
    let bitRate: Int?
    let startTime: Double?
}

struct ChapterInfo: Codable, Sendable, Hashable, Identifiable {
    let index: Int
    let start: Double
    let end: Double
    let title: String
    var id: Int { index }
    var duration: Double { end - start }
}

struct CoverInfo: Codable, Sendable, Hashable {
    let codec: String
    let width: Int
    let height: Int
}

/// The result of the engine's `probe` method.
struct BookInfo: Codable, Sendable, Hashable {
    let path: String
    let dataless: Bool
    let formatName: String?
    let duration: Double?
    let bitRate: Int?
    let tags: [String: String]?
    let audio: AudioStreamInfo?
    let chapters: [ChapterInfo]?
    let cover: CoverInfo?
    let coverPath: String?

    var title: String {
        tags?["title"] ?? tags?["album"] ?? URL(fileURLWithPath: path).deletingPathExtension().lastPathComponent
    }
    var author: String? { tags?["artist"] ?? tags?["album_artist"] }
    var narrator: String? { tags?["composer"] }
    var audioBitRate: Int? { audio?.bitRate ?? bitRate }
}

struct Overview: Codable, Sendable, Hashable {
    let duration: Double
    let levelsDb: [Double]
}

struct PreviewResult: Decodable, Sendable {
    let before: String
    let after: String
    let start: Double
    let duration: Double
    let processingSeconds: Double
    let realtimeFactor: Double
}

/// A progress event from `enhance` (mirrors `m4bright.pipeline.Progress`)
/// or from `preview`/`download` (which use a subset of the fields).
struct ProgressEvent: Decodable, Sendable {
    let stage: String?
    let chapter: Int?
    let chapters: Int?
    let title: String?
    let chapterDone: Double?
    let doneSeconds: Double?
    let totalSeconds: Double?
    let cached: Bool?
    let chapterSeconds: Double?
    let done: Int?
    let total: Int?
    let fraction: Double?
    let message: String?
}

struct ComplianceCheck: Codable, Sendable, Hashable {
    let name: String
    let value: Double?
    let unit: String
    let requirement: String
    let passed: Bool
}

struct Compliance: Codable, Sendable, Hashable {
    let preset: String
    let checks: [ComplianceCheck]
}

struct EnhanceResult: Codable, Sendable, Hashable {
    let output: String
    let duration: Double
    let chapters: Int
    let compliance: Compliance?
}

struct EngineError: LocalizedError, Sendable {
    let type: String
    let message: String
    var errorDescription: String? { message }
    var isCancellation: Bool { type == "Cancelled" }
}
