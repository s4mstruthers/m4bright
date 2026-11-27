// Small formatting helpers shared by the views.

import Foundation

enum Format {
    /// "6:44:52" / "12:30" / "0:05".
    static func clock(_ seconds: Double) -> String {
        guard seconds.isFinite else { return "–" }
        let s = Int(seconds.rounded(.down))
        let (h, m, sec) = (s / 3600, (s % 3600) / 60, s % 60)
        return h > 0 ? String(format: "%d:%02d:%02d", h, m, sec) : String(format: "%d:%02d", m, sec)
    }

    /// "6 h 45 min" / "12 min" / "45 s".
    static func long(_ seconds: Double) -> String {
        guard seconds.isFinite, seconds > 0 else { return "–" }
        let s = Int(seconds.rounded())
        if s >= 3600 { return "\(s / 3600) h \((s % 3600) / 60) min" }
        if s >= 60 { return "\(s / 60) min" }
        return "\(s) s"
    }

    static func kbps(_ bitsPerSecond: Int?) -> String? {
        bitsPerSecond.map { "\(Int((Double($0) / 1000).rounded())) kbps" }
    }

    static func kHz(_ hertz: Int) -> String {
        let k = Double(hertz) / 1000
        return k == k.rounded() ? "\(Int(k)) kHz" : String(format: "%.1f kHz", k)
    }

    static func speed(_ factor: Double) -> String { String(format: "%.1f× real time", factor) }
}
