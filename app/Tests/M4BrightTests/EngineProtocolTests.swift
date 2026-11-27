// Decodes real replies captured from the Python worker (`m4bright serve`),
// so a renamed field on either side fails CI instead of silently hiding data
// in the app. Regenerate the fixtures if the protocol changes on purpose.

import Foundation
import Testing
@testable import M4Bright

private func fixture(_ name: String) throws -> Data {
    let url = try #require(Bundle.module.url(forResource: name, withExtension: "json", subdirectory: "Fixtures"))
    return try Data(contentsOf: url)
}

@Suite("Engine protocol")
struct EngineProtocolTests {
    @Test func decodesHello() throws {
        let hello = try EngineClient.decoder.decode(EngineHello.self, from: fixture("hello"))
        #expect(hello.version.isEmpty == false)
        #expect(hello.engines["resemble"] != nil)
        #expect(hello.windowSeconds >= 8)
    }

    @Test func decodesProbe() throws {
        let info = try EngineClient.decoder.decode(BookInfo.self, from: fixture("probe"))
        #expect(info.title == "Synthetic Book")
        #expect(info.author == "Test Narrator")
        #expect(info.chapters?.count == 3)
        #expect(info.chapters?.last?.title == "Épilogue ✨")
        #expect(info.audio?.sampleRate == 44100)
        // Tag keys must keep their snake_case (they are data, not fields).
        #expect(info.tags?["sort_name"] != nil)
    }

    @Test func decodesProgressAndResult() throws {
        let progress = try EngineClient.decoder.decode(ProgressEvent.self, from: fixture("progress"))
        #expect(progress.stage != nil)
        let result = try EngineClient.decoder.decode(EnhanceResult.self, from: fixture("enhance"))
        #expect(result.chapters == 3)
        #expect(result.compliance?.checks.isEmpty == false)
    }
}

@Suite("Formatting and settings")
struct FormattingTests {
    @Test func clock() {
        #expect(Format.clock(5) == "0:05")
        #expect(Format.clock(750) == "12:30")
        #expect(Format.clock(24292.9) == "6:44:52")
    }

    @Test func engineOptions() {
        var s = TuningSettings()
        #expect(s.engineOptions["temperature"] as? Double == 0.2)
        s.mode = .denoise
        #expect(s.engineOptions["denoise_only"] as? Bool == true)
        #expect(s.summary.contains("denoise only"))
    }

    @Test func jobFractionIgnoresReusedChapters() {
        var job = EnhanceJob(settings: TuningSettings())
        job.totalSeconds = 100
        job.reusedSeconds = 40
        job.doneSeconds = 70
        #expect(abs(job.fraction - 0.5) < 1e-9)
    }
}
