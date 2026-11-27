// Root layout: library sidebar + the selected book, with drag and drop
// anywhere in the window.

import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @Environment(LibraryStore.self) private var library
    @State private var isDropTargeted = false

    var body: some View {
        @Bindable var library = library
        NavigationSplitView {
            LibrarySidebar()
                .navigationSplitViewColumnWidth(min: 230, ideal: 260, max: 340)
        } detail: {
            ZStack {
                if let id = library.selection, library.binding(for: id) != nil {
                    BookDetailView(bookID: id)
                        .id(id)
                        .transition(.opacity.combined(with: .scale(scale: 0.98)))
                } else {
                    EmptyStateView()
                        .transition(.opacity)
                }
            }
            .animation(.smooth(duration: 0.35), value: library.selection)
        }
        .overlay {
            if isDropTargeted {
                DropHighlight().transition(.opacity)
            }
        }
        .animation(.easeOut(duration: 0.2), value: isDropTargeted)
        .onDrop(of: [.fileURL], isTargeted: $isDropTargeted) { providers in
            Task { @MainActor in
                var urls: [URL] = []
                for provider in providers {
                    if let url = try? await provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier) as? URL {
                        urls.append(url)
                    } else if let data = try? await provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier) as? Data,
                              let url = URL(dataRepresentation: data, relativeTo: nil) {
                        urls.append(url)
                    }
                }
                library.add(urls: urls)
            }
            return true
        }
        .alert("Engine problem", isPresented: Binding(
            get: { library.engineError != nil }, set: { if !$0 { library.engineError = nil } }
        )) {
            Button("OK", role: .cancel) {}
        } message: {
            Text(library.engineError ?? "")
        }
    }
}

/// The glowing frame shown while a file is dragged over the window.
private struct DropHighlight: View {
    var body: some View {
        RoundedRectangle(cornerRadius: 18, style: .continuous)
            .strokeBorder(
                AngularGradient(colors: [.orange, .pink, .purple, .blue, .orange], center: .center),
                lineWidth: 4
            )
            .padding(8)
            .allowsHitTesting(false)
            .shadow(color: .pink.opacity(0.5), radius: 18)
    }
}
