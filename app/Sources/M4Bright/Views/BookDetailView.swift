// One book: an ambient header with the cover, then Tune / Enhance / Chapters.

import SwiftUI

struct BookDetailView: View {
    let bookID: Book.ID
    @Environment(LibraryStore.self) private var library
    @State private var tab: Tab = .tune
    @Namespace private var tabNamespace

    enum Tab: String, CaseIterable, Identifiable {
        case tune = "Tune", enhance = "Enhance", chapters = "Chapters"
        var id: String { rawValue }
        var icon: String {
            switch self {
            case .tune: "slider.horizontal.3"
            case .enhance: "sparkles"
            case .chapters: "list.bullet.rectangle"
            }
        }
    }

    var body: some View {
        if let book = library.binding(for: bookID) {
            ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    Header(book: book)
                    tabBar
                    Group {
                        switch tab {
                        case .tune: TuneView(bookID: bookID)
                        case .enhance: EnhanceView(bookID: bookID)
                        case .chapters: ChaptersView(book: book)
                        }
                    }
                    .transition(.asymmetric(insertion: .opacity.combined(with: .offset(y: 8)), removal: .opacity))
                }
                .padding(.horizontal, 28)
                .padding(.bottom, 28)
                .animation(.smooth(duration: 0.3), value: tab)
            }
            .background(alignment: .top) {
                AmbientBackground(palette: CoverPalette.from(imagePath: book.info?.coverPath))
                    .frame(height: 420)
                    .mask(LinearGradient(colors: [.black, .black.opacity(0)], startPoint: .top, endPoint: .bottom))
            }
            .background(Color(nsColor: .windowBackgroundColor).ignoresSafeArea())
            .onChange(of: book.job?.phase) { _, phase in
                if phase == .running { tab = .enhance }
            }
            .onReceive(NotificationCenter.default.publisher(for: .debugTab)) { note in
                if let name = note.object as? String, let t = Tab.allCases.first(where: { $0.rawValue.lowercased() == name }) {
                    tab = t
                }
            }
        }
    }

    private var tabBar: some View {
        HStack(spacing: 4) {
            ForEach(Tab.allCases) { t in
                Button {
                    tab = t
                } label: {
                    Label(t.rawValue, systemImage: t.icon)
                        .font(.callout.weight(.semibold))
                        .padding(.horizontal, 14).padding(.vertical, 7)
                        .foregroundStyle(tab == t ? .primary : .secondary)
                        .background {
                            if tab == t {
                                Capsule().fill(.thickMaterial)
                                    .matchedGeometryEffect(id: "tab", in: tabNamespace)
                                    .shadow(color: .black.opacity(0.15), radius: 4, y: 1)
                            }
                        }
                        .contentShape(Capsule())
                }
                .buttonStyle(.plain)
            }
        }
        .padding(4)
        .background(.ultraThinMaterial, in: Capsule())
        .animation(.snappy(duration: 0.28), value: tab)
    }
}

/// Cover, title, author and format chips.
private struct Header: View {
    let book: Book
    @State private var appeared = false

    var body: some View {
        HStack(alignment: .bottom, spacing: 24) {
            CoverArt(path: book.info?.coverPath, cornerRadius: 14)
                .frame(width: 170, height: 170)
                .shadow(color: .black.opacity(0.35), radius: 22, y: 12)
                .scaleEffect(appeared ? 1 : 0.92)
                .opacity(appeared ? 1 : 0)
            VStack(alignment: .leading, spacing: 8) {
                Text(book.title)
                    .font(.system(size: 30, weight: .bold, design: .rounded))
                    .lineLimit(2)
                if let author = book.info?.author {
                    Text(author).font(.title3).foregroundStyle(.secondary)
                }
                if let narrator = book.info?.narrator, narrator != book.info?.author {
                    Text("Narrated by \(narrator)").font(.callout).foregroundStyle(.secondary)
                }
                chips.padding(.top, 6)
            }
            .offset(y: appeared ? 0 : 6)
            .opacity(appeared ? 1 : 0)
            Spacer()
        }
        .padding(.top, 36)
        .onAppear { withAnimation(.smooth(duration: 0.5)) { appeared = true } }
    }

    @ViewBuilder private var chips: some View {
        if let info = book.info, let audio = info.audio {
            HStack(spacing: 6) {
                if let d = info.duration { InfoChip(text: Format.long(d), systemImage: "clock") }
                InfoChip(text: "\(info.chapters?.count ?? 0) chapters", systemImage: "list.number")
                InfoChip(text: [audio.codec.uppercased(), Format.kHz(audio.sampleRate),
                                audio.channels == 1 ? "mono" : "stereo", Format.kbps(info.audioBitRate)]
                    .compactMap { $0 }.joined(separator: " · "),
                         systemImage: "waveform")
                if info.cover != nil { InfoChip(text: "Cover", systemImage: "photo") }
            }
        } else {
            HStack(spacing: 8) {
                ProgressView().controlSize(.small)
                Text("Reading book…").font(.callout).foregroundStyle(.secondary)
            }
        }
    }
}
