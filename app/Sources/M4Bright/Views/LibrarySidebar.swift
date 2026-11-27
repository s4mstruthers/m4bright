// The library list: cover, title, author and live job status for each book.

import SwiftUI

struct LibrarySidebar: View {
    @Environment(LibraryStore.self) private var library

    var body: some View {
        @Bindable var library = library
        List(selection: $library.selection) {
            Section("Library") {
                ForEach(library.books) { book in
                    LibraryRow(book: book)
                        .tag(book.id)
                        .contextMenu {
                            Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([book.url]) }
                            if let output = book.job?.result?.output {
                                Button("Show Enhanced Book in Finder") {
                                    NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: output)])
                                }
                            }
                            Divider()
                            Button("Remove from Library", role: .destructive) { library.remove(book.id) }
                        }
                }
            }
        }
        .listStyle(.sidebar)
        .overlay {
            if library.books.isEmpty {
                ContentUnavailableView("No audiobooks yet", systemImage: "books.vertical",
                                       description: Text("Drop an M4B anywhere in the window."))
            }
        }
        .safeAreaInset(edge: .bottom) {
            EngineStatusFooter()
        }
    }
}

private struct LibraryRow: View {
    let book: Book

    var body: some View {
        HStack(spacing: 10) {
            CoverArt(path: book.info?.coverPath, cornerRadius: 5)
                .frame(width: 40, height: 40)
            VStack(alignment: .leading, spacing: 2) {
                Text(book.title).lineLimit(1).font(.body.weight(.medium))
                Text(book.info?.author ?? (book.info == nil ? "Reading…" : " "))
                    .lineLimit(1).font(.caption).foregroundStyle(.secondary)
            }
            Spacer(minLength: 4)
            StatusBadge(job: book.job)
        }
        .padding(.vertical, 3)
    }
}

private struct StatusBadge: View {
    let job: EnhanceJob?

    var body: some View {
        switch job?.phase {
        case .running:
            ProgressRing(fraction: job?.fraction ?? 0, lineWidth: 2.5)
                .frame(width: 16, height: 16)
                .help("Enhancing… \(Int((job?.fraction ?? 0) * 100))%")
        case .finished:
            Image(systemName: "sparkles")
                .foregroundStyle(.linearGradient(colors: [.orange, .pink], startPoint: .top, endPoint: .bottom))
                .help("Enhanced")
        case .failed:
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.yellow)
        default:
            EmptyView()
        }
    }
}

/// Shows whether the AI engine is ready, at the foot of the sidebar.
private struct EngineStatusFooter: View {
    @Environment(LibraryStore.self) private var library

    var body: some View {
        HStack(spacing: 6) {
            Circle()
                .fill(library.engineHello != nil ? Color.green : (library.engineError != nil ? .red : .orange))
                .frame(width: 7, height: 7)
                .shadow(color: library.engineHello != nil ? .green : .orange, radius: 3)
            Text(statusText).font(.caption).foregroundStyle(.secondary)
            Spacer()
        }
        .padding(.horizontal, 14).padding(.vertical, 10)
    }

    private var statusText: String {
        if let hello = library.engineHello {
            return "Engine \(hello.version) · \(Int(hello.ramGb)) GB Mac"
        }
        return library.engineError == nil ? "Starting engine…" : "Engine unavailable"
    }
}
