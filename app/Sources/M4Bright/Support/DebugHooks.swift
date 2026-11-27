// Developer hooks for automated UI checks. Inactive unless the app is
// launched with M4BRIGHT_DEBUG_DIR set, e.g.
//
//   open -a m4bright.app --env M4BRIGHT_DEBUG_DIR=/tmp/shots
//
// Other processes then post distributed notifications named
// "app.m4bright.debug" whose object is a command:
//   "snapshot:<name>"  write the main window to <dir>/<name>.png
//   "tab:<tune|enhance|chapters>"  switch the book tab
//   "render"           render a sample with the current settings
//   "mode:<enhance|denoise>"  change the selected book's mode
//   "enhance"          start enhancing the selected book
//   "side"             toggle the A/B player's side
//   "resize:WxH"       resize the main window
// The window is rendered by the app itself, so no screen-recording
// permission is involved.

import AppKit
import SwiftUI

extension Notification.Name {
    static let debugTab = Notification.Name("m4bright.debug.tab")
}

@MainActor
enum DebugHooks {
    static var directory: URL? {
        ProcessInfo.processInfo.environment["M4BRIGHT_DEBUG_DIR"].map { URL(fileURLWithPath: $0) }
    }

    static func install(library: LibraryStore, player: ABPlayer) {
        guard let directory else { return }
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        DistributedNotificationCenter.default().addObserver(
            forName: Notification.Name("app.m4bright.debug"), object: nil, queue: .main
        ) { note in
            let command = note.object as? String ?? ""
            MainActor.assumeIsolated {
                handle(command, directory: directory, library: library, player: player)
            }
        }
    }

    private static func handle(_ command: String, directory: URL, library: LibraryStore, player: ABPlayer) {
        let parts = command.split(separator: ":", maxSplits: 1).map(String.init)
        switch parts.first {
        case "snapshot":
            snapshot(to: directory.appendingPathComponent((parts.dropFirst().first ?? "window") + ".png"))
        case "tab":
            NotificationCenter.default.post(name: .debugTab, object: parts.dropFirst().first)
        case "render":
            if let id = library.selection { library.renderVariant(id) }
        case "mode":
            // "mode:denoise" / "mode:enhance"
            if let id = library.selection, var settings = library.binding(for: id)?.settings,
               let mode = TuningSettings.Mode(rawValue: parts.dropFirst().first ?? "") {
                settings.mode = mode
                library.setSettings(id, settings)
            }
        case "enhance":
            if let id = library.selection { library.startEnhance(id) }
        case "side":
            player.switchSide()
        case "resize":
            // "resize:1400x1500" (points); lets a snapshot show a whole page.
            let dims = (parts.dropFirst().first ?? "").split(separator: "x").compactMap { Double($0) }
            if dims.count == 2, let window = NSApp.windows.first(where: { $0.isVisible }) {
                var frame = window.frame
                frame.size = CGSize(width: dims[0], height: dims[1])
                window.setFrame(frame, display: true)
            }
        default:
            break
        }
    }

    private static func snapshot(to url: URL) {
        guard let window = NSApp.windows.first(where: { $0.isVisible && $0.contentView != nil }),
              let view = window.contentView,
              let rep = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { return }
        view.cacheDisplay(in: view.bounds, to: rep)
        try? rep.representation(using: .png, properties: [:])?.write(to: url)
    }
}
