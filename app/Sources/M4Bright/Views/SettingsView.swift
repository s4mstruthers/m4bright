// Preferences: where enhanced books go, caching, and engine status.

import SwiftUI

struct SettingsView: View {
    @Environment(LibraryStore.self) private var library
    @AppStorage("outputFolder") private var outputFolder: String = ""
    @AppStorage("keepCache") private var keepCache = true
    @State private var cacheSize: String = "…"

    var body: some View {
        Form {
            Section("Output") {
                LabeledContent("Save enhanced books") {
                    HStack {
                        Text(outputFolder.isEmpty ? "Next to the original" : outputFolder)
                            .lineLimit(1).truncationMode(.middle).foregroundStyle(.secondary)
                        Button("Choose…") { chooseFolder() }
                        if !outputFolder.isEmpty { Button("Reset") { outputFolder = "" } }
                    }
                }
            }
            Section("Speed") {
                Toggle("Keep enhanced chapters after finishing", isOn: $keepCache)
                Text("Lets you change treble or loudness later without re-running the AI. Uses about 1 GB per 6 hours of audio.")
                    .font(.caption).foregroundStyle(.secondary)
                LabeledContent("Samples and previews") {
                    HStack {
                        Text(cacheSize).foregroundStyle(.secondary)
                        Button("Clear") { clearCache() }
                    }
                }
            }
            Section("Engine") {
                if let hello = library.engineHello {
                    LabeledContent("Version", value: hello.version)
                    LabeledContent("Memory", value: "\(Int(hello.ramGb)) GB → \(Int(hello.windowSeconds)) s windows")
                    ForEach(hello.engines.keys.sorted(), id: \.self) { name in
                        let status = hello.engines[name]!
                        LabeledContent(name.capitalized,
                                       value: !status.installed ? "not installed"
                                           : (status.downloaded ? "ready" : "downloads \(status.downloadMb) MB on first use"))
                    }
                } else {
                    Text(library.engineError ?? "Starting…").foregroundStyle(.secondary)
                }
            }
        }
        .formStyle(.grouped)
        .frame(width: 520)
        .task { cacheSize = Self.size(of: Self.cacheURL) }
    }

    /// Only the app's own samples, covers and overviews. Enhancement work
    /// folders live beside this one and are never touched here: one may
    /// belong to a job that is running right now.
    private static var cacheURL: URL {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0].appendingPathComponent("m4bright/app")
    }

    private static func size(of url: URL) -> String {
        let keys: [URLResourceKey] = [.totalFileAllocatedSizeKey]
        var total: Int64 = 0
        if let e = FileManager.default.enumerator(at: url, includingPropertiesForKeys: keys) {
            for case let file as URL in e {
                total += Int64((try? file.resourceValues(forKeys: Set(keys)))?.totalFileAllocatedSize ?? 0)
            }
        }
        return ByteCountFormatter.string(fromByteCount: total, countStyle: .file)
    }

    private func chooseFolder() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        if panel.runModal() == .OK, let url = panel.url { outputFolder = url.path }
    }

    private func clearCache() {
        try? FileManager.default.removeItem(at: Self.cacheURL)
        cacheSize = Self.size(of: Self.cacheURL)
    }
}
