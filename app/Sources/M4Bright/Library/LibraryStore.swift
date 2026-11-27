// The library: which books the user added, their tuning variants and jobs.
// Persisted as JSON in ~/Library/Application Support/m4bright/library.json.

import AppKit
import Foundation
import Observation

@MainActor
@Observable
final class LibraryStore {
    var books: [Book] = []
    var selection: Book.ID?
    var engineHello: EngineHello?
    var engineError: String?

    /// Running tasks, so they can be cancelled.
    @ObservationIgnored private var variantTasks: [UUID: Task<Void, Never>] = [:]
    @ObservationIgnored private var enhanceTasks: [UUID: Task<Void, Never>] = [:]
    @ObservationIgnored private var saveTask: Task<Void, Never>?

    static let supportedExtensions: Set<String> = ["m4b", "m4a", "mp3", "flac", "wav", "aac", "mp4"]

    private var fileURL: URL {
        let dir = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("m4bright", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent("library.json")
    }

    init() {
        UserDefaults.standard.register(defaults: ["keepCache": true])
        load()
    }

    // MARK: Persistence

    private func load() {
        guard let data = try? Data(contentsOf: fileURL),
              var saved = try? JSONDecoder().decode([Book].self, from: data) else { return }
        // Jobs or renders that were running when the app quit are not running now.
        for i in saved.indices {
            if saved[i].job?.phase == .running { saved[i].job?.phase = .cancelled }
            saved[i].variants.removeAll { if case .rendering = $0.state { return true } else { return false } }
            saved[i].variants.removeAll { v in
                v.isReady && !FileManager.default.fileExists(atPath: v.afterPath ?? "")
            }
        }
        books = saved
        selection = books.first?.id
    }

    /// Save soon (coalesces rapid changes such as progress updates).
    func scheduleSave() {
        saveTask?.cancel()
        saveTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(1))
            guard let self, !Task.isCancelled else { return }
            if let data = try? JSONEncoder().encode(self.books) {
                try? data.write(to: self.fileURL, options: .atomic)
            }
        }
    }

    // MARK: Lookup helpers

    func index(of id: Book.ID?) -> Int? { books.firstIndex { $0.id == id } }

    func binding(for id: Book.ID) -> Book? { books.first { $0.id == id } }

    private func update(_ id: Book.ID, _ change: (inout Book) -> Void) {
        guard let i = index(of: id) else { return }
        change(&books[i])
        scheduleSave()
    }

    // MARK: Engine

    func warmUpEngine() {
        Task {
            do {
                engineHello = try await EngineClient.shared.start()
                engineError = nil
                // Books restored from disk whose details were never read
                // (e.g. the app quit while probing) are read now.
                for book in books where book.info == nil || book.overview == nil {
                    refresh(book.id)
                }
            } catch {
                engineError = error.localizedDescription
            }
        }
    }

    // MARK: Adding books

    func add(urls: [URL]) {
        var firstNew: Book.ID?
        for url in urls where Self.supportedExtensions.contains(url.pathExtension.lowercased()) {
            if let existing = books.first(where: { $0.path == url.path }) {
                firstNew = firstNew ?? existing.id
                continue
            }
            let book = Book(id: UUID(), path: url.path)
            books.insert(book, at: 0)
            firstNew = firstNew ?? book.id
            refresh(book.id)
        }
        if let firstNew { selection = firstNew }
        scheduleSave()
    }

    func remove(_ id: Book.ID) {
        variantTasks.values.forEach { $0.cancel() }
        enhanceTasks[id]?.cancel()
        books.removeAll { $0.id == id }
        if selection == id { selection = books.first?.id }
        scheduleSave()
    }

    /// (Re)read a book's details and loudness overview from the engine.
    func refresh(_ id: Book.ID) {
        guard let book = binding(for: id) else { return }
        Task {
            do {
                var info = try await EngineClient.shared.call("probe", ["path": book.path], as: BookInfo.self)
                if info.dataless {
                    // The file lives in iCloud Drive only: download it first.
                    _ = try await EngineClient.shared.call("download", ["path": book.path], as: [String: Bool].self)
                    info = try await EngineClient.shared.call("probe", ["path": book.path], as: BookInfo.self)
                }
                update(id) {
                    $0.info = info
                    if $0.excerptStart == 0, let d = info.duration {
                        // Default excerpt: a spot a fifth of the way in, past
                        // opening credits, where narration is usually under way.
                        $0.excerptStart = (d * 0.2).rounded()
                    }
                }
                let overview = try await EngineClient.shared.call("overview", ["path": book.path, "points": 1400],
                                                                  as: Overview.self)
                update(id) { $0.overview = overview }
            } catch {
                engineError = error.localizedDescription
            }
        }
    }

    // MARK: Tuning lab

    func setSettings(_ id: Book.ID, _ settings: TuningSettings) {
        update(id) { $0.settings = settings }
    }

    func setExcerpt(_ id: Book.ID, start: Double) {
        update(id) { book in
            let duration = book.info?.duration ?? start
            book.excerptStart = max(0, min(start, duration - book.excerptDuration))
        }
    }

    /// Render a sample with the book's current settings and add it as a variant.
    func renderVariant(_ id: Book.ID) {
        guard let book = binding(for: id) else { return }
        let variant = Variant(id: UUID(), settings: book.settings, start: book.excerptStart,
                              duration: book.excerptDuration)
        update(id) {
            $0.variants.insert(variant, at: 0)
            $0.selectedVariantID = variant.id
        }
        var params: [String: Any] = [
            "path": book.path, "start": variant.start, "duration": variant.duration,
            "engine": variant.settings.engine.rawValue, "options": variant.settings.engineOptions,
            "treble": variant.settings.treble.rawValue,
        ]
        params["output_dir"] = Self.previewDirectory(for: id).path
        let task = Task { [weak self] in
            do {
                let result = try await EngineClient.shared.call("preview", params, as: PreviewResult.self) { event in
                    guard let done = event.done, let total = event.total, total > 0 else { return }
                    Task { @MainActor in
                        self?.setVariant(id, variant.id) { $0.state = .rendering(Double(done) / Double(total)) }
                    }
                }
                self?.setVariant(id, variant.id) {
                    $0.state = .ready
                    $0.beforePath = result.before
                    $0.afterPath = result.after
                    $0.realtimeFactor = result.realtimeFactor
                }
            } catch let error as EngineError where error.isCancellation {
                self?.deleteVariant(id, variant.id)
            } catch {
                self?.setVariant(id, variant.id) { $0.state = .failed(error.localizedDescription) }
            }
            self?.variantTasks[variant.id] = nil
        }
        variantTasks[variant.id] = task
    }

    private func setVariant(_ bookID: Book.ID, _ variantID: UUID, _ change: (inout Variant) -> Void) {
        update(bookID) { book in
            if let i = book.variants.firstIndex(where: { $0.id == variantID }) { change(&book.variants[i]) }
        }
    }

    func selectVariant(_ bookID: Book.ID, _ variantID: UUID) {
        update(bookID) { $0.selectedVariantID = variantID }
    }

    func deleteVariant(_ bookID: Book.ID, _ variantID: UUID) {
        variantTasks[variantID]?.cancel()
        update(bookID) { book in
            if let v = book.variants.first(where: { $0.id == variantID }) {
                // Remove the sample files (the "before" file may be shared, so
                // only the variant's own "after" file is deleted).
                if let after = v.afterPath { try? FileManager.default.removeItem(atPath: after) }
            }
            book.variants.removeAll { $0.id == variantID }
            if book.selectedVariantID == variantID { book.selectedVariantID = book.variants.first?.id }
        }
    }

    /// Adopt a variant's settings as the book's settings.
    func useVariant(_ bookID: Book.ID, _ variantID: UUID) {
        update(bookID) { book in
            if let v = book.variants.first(where: { $0.id == variantID }) { book.settings = v.settings }
        }
    }

    static func previewDirectory(for id: Book.ID) -> URL {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("m4bright/app/previews/\(id.uuidString)", isDirectory: true)
    }

    // MARK: Whole-book enhancement

    func outputURL(for book: Book) -> URL {
        let url = book.url
        let ext = url.pathExtension.lowercased()
        // MP3 books are saved as M4A (AAC): better quality at the same size,
        // and the app's LGPL FFmpeg has no MP3 encoder.
        let outExt = ["m4b", "m4a", "flac", "wav"].contains(ext) ? ext : (ext == "mp3" ? "m4a" : "m4b")
        let custom = UserDefaults.standard.string(forKey: "outputFolder")
        let folder = custom.map { URL(fileURLWithPath: $0) } ?? url.deletingLastPathComponent()
        return folder.appendingPathComponent("\(url.deletingPathExtension().lastPathComponent).enhanced.\(outExt)")
    }

    func startEnhance(_ id: Book.ID) {
        guard let book = binding(for: id), enhanceTasks[id] == nil else { return }
        let settings = book.settings
        update(id) { $0.job = EnhanceJob(settings: settings) }
        let params: [String: Any] = [
            "path": book.path, "output": outputURL(for: book).path,
            "engine": settings.engine.rawValue, "options": settings.engineOptions,
            "treble": settings.treble.rawValue, "master": settings.master.rawValue,
            // Keeping the cache lets a later re-run with different treble or
            // mastering skip the AI step entirely.
            "keep_temp": UserDefaults.standard.bool(forKey: "keepCache"),
        ]
        ProcessInfo.processInfo.disableAutomaticTermination("Enhancing an audiobook")
        let activity = ProcessInfo.processInfo.beginActivity(
            options: [.userInitiated, .idleSystemSleepDisabled], reason: "Enhancing an audiobook")
        let task = Task { [weak self] in
            defer {
                ProcessInfo.processInfo.endActivity(activity)
                ProcessInfo.processInfo.enableAutomaticTermination("Enhancing an audiobook")
            }
            do {
                let result = try await EngineClient.shared.call("enhance", params, as: EnhanceResult.self) { event in
                    Task { @MainActor in self?.apply(event, to: id) }
                }
                self?.update(id) {
                    $0.job?.phase = .finished
                    $0.job?.stage = "done"
                    $0.job?.result = result
                }
                self?.notifyFinished(title: book.title)
            } catch let error as EngineError where error.isCancellation {
                self?.update(id) { $0.job?.phase = .cancelled }
            } catch {
                self?.update(id) {
                    $0.job?.phase = .failed
                    $0.job?.error = error.localizedDescription
                }
            }
            self?.enhanceTasks[id] = nil
        }
        enhanceTasks[id] = task
    }

    func cancelEnhance(_ id: Book.ID) {
        enhanceTasks[id]?.cancel()
    }

    func isEnhancing(_ id: Book.ID) -> Bool { enhanceTasks[id] != nil }

    private func apply(_ event: ProgressEvent, to id: Book.ID) {
        update(id) { book in
            guard var job = book.job else { return }
            if let stage = event.stage { job.stage = stage }
            if let total = event.totalSeconds { job.totalSeconds = total }
            if let done = event.doneSeconds { job.doneSeconds = done }
            if let count = event.chapters { job.chapterCount = count }
            if let chapter = event.chapter, chapter > 0 {
                let position = chapter - 1
                job.currentChapter = position
                // Chapters before the current one are complete.
                for earlier in 0..<position where (job.chapterProgress[earlier] ?? 0) < 1 {
                    job.chapterProgress[earlier] = 1
                }
                job.chapterProgress[position] = event.chapterDone ?? 0
                if event.cached == true, !job.cachedChapters.contains(position) {
                    job.cachedChapters.insert(position)
                    job.reusedSeconds += event.chapterSeconds ?? 0
                }
            }
            if ["encode", "master", "verify", "check", "done"].contains(job.stage) {
                for i in 0..<max(job.chapterCount, 0) { job.chapterProgress[i] = 1 }
            }
            book.job = job
        }
    }

    private func notifyFinished(title: String) {
        // A gentle bounce in the Dock if the user is elsewhere.
        if !NSApp.isActive { NSApp.requestUserAttention(.informationalRequest) }
        NSSound(named: "Glass")?.play()
    }
}
