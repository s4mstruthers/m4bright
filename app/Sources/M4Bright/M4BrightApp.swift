// m4bright for macOS: studio-quality audiobooks with local AI.

import AppKit
import SwiftUI
import UniformTypeIdentifiers

@main
struct M4BrightApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @State private var library = LibraryStore()
    @State private var player = ABPlayer()

    var body: some Scene {
        Window("m4bright", id: "main") {
            ContentView()
                .environment(library)
                .environment(player)
                .frame(minWidth: 980, minHeight: 680)
                .onAppear {
                    library.warmUpEngine()
                    appDelegate.onOpen = { urls in library.add(urls: urls) }
                    DebugHooks.install(library: library, player: player)
                }
        }
        .windowStyle(.hiddenTitleBar)
        .windowToolbarStyle(.unified)
        .defaultSize(width: 1240, height: 820)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Add Audiobook…") { openPanel() }
                    .keyboardShortcut("o")
            }
            CommandMenu("Playback") {
                Button("Play / Pause") { player.toggle() }
                    .keyboardShortcut(.space, modifiers: [])
                Button("Switch Original / Enhanced") { player.switchSide() }
                    .keyboardShortcut(.tab, modifiers: [])
            }
        }

        Settings {
            SettingsView()
                .environment(library)
        }
    }

    @MainActor
    private func openPanel() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = false
        panel.allowedContentTypes = LibraryStore.supportedExtensions.compactMap { UTType(filenameExtension: $0) }
        panel.message = "Choose audiobooks to enhance"
        if panel.runModal() == .OK { library.add(urls: panel.urls) }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    /// Files opened from Finder ("Open With m4bright", or dropped on the Dock
    /// icon). Files that arrive before the window is ready are held until then.
    var onOpen: (([URL]) -> Void)? {
        didSet {
            if let onOpen, !pendingURLs.isEmpty {
                onOpen(pendingURLs)
                pendingURLs.removeAll()
            }
        }
    }
    private var pendingURLs: [URL] = []

    func application(_ application: NSApplication, open urls: [URL]) {
        if let onOpen { onOpen(urls) } else { pendingURLs += urls }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        // When run straight from `swift run` there is no bundle; make sure we
        // still behave as a regular foreground app with a Dock icon.
        NSApp.setActivationPolicy(.regular)
        NSApp.activate()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    func applicationWillTerminate(_ notification: Notification) {
        let done = DispatchSemaphore(value: 0)
        Task.detached {
            await EngineClient.shared.stop()
            done.signal()
        }
        _ = done.wait(timeout: .now() + 1)
    }
}
