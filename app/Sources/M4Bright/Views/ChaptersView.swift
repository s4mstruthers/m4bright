// The chapter list, with each chapter's share of the book drawn as a bar.

import SwiftUI

struct ChaptersView: View {
    let book: Book

    var body: some View {
        Card(title: "\(book.info?.chapters?.count ?? 0) chapters", systemImage: "list.bullet.rectangle") {
            if let chapters = book.info?.chapters, !chapters.isEmpty {
                let longest = chapters.map(\.duration).max() ?? 1
                LazyVStack(alignment: .leading, spacing: 0) {
                    ForEach(chapters) { chapter in
                        HStack(spacing: 12) {
                            Text("\(chapter.index + 1)")
                                .font(.caption.monospacedDigit()).foregroundStyle(.tertiary)
                                .frame(width: 28, alignment: .trailing)
                            Text(chapter.title).lineLimit(1)
                            Spacer(minLength: 12)
                            Capsule()
                                .fill(LinearGradient(colors: [.orange, .pink], startPoint: .leading, endPoint: .trailing))
                                .frame(width: max(3, 120 * chapter.duration / longest), height: 4)
                                .opacity(0.7)
                            Text(Format.clock(chapter.start))
                                .font(.callout.monospacedDigit()).foregroundStyle(.secondary)
                                .frame(width: 72, alignment: .trailing)
                            Text(Format.clock(chapter.duration))
                                .font(.callout.monospacedDigit()).foregroundStyle(.tertiary)
                                .frame(width: 64, alignment: .trailing)
                        }
                        .padding(.vertical, 7)
                        if chapter.index < chapters.count - 1 { Divider().opacity(0.5) }
                    }
                }
            } else {
                Text("This file has no chapters. It will be enhanced as one continuous recording.")
                    .foregroundStyle(.secondary)
            }
        }
    }
}
