import AppKit
import SwiftUI

/// Selectable text of any length, sized to its content like `Text`. SwiftUI's own `Text` takes
/// time that grows with the square of the length (200 KB: 21 s on the main thread), and lays
/// all of it out again when a word is added; this appends.
struct LongText: NSViewRepresentable {
    enum Style: CaseIterable {
        case body, code, smallCode

        /// The fonts `Text` uses for `.body`, monospaced `.callout` and monospaced `.caption`.
        var font: NSFont {
            func monospaced(_ style: NSFont.TextStyle) -> NSFont {
                .monospacedSystemFont(ofSize: NSFont.preferredFont(forTextStyle: style).pointSize, weight: .regular)
            }
            switch self {
            case .body: return .preferredFont(forTextStyle: .body)
            case .code: return monospaced(.callout)
            case .smallCode: return monospaced(.caption1)
            }
        }

        /// AppKit rounds the caption's lines down to 12 pt where `Text` has 13.
        var minimumLineHeight: CGFloat { self == .smallCode ? 13 : 0 }
    }

    let text: String
    var style = Style.body
    var wraps = true

    func makeNSView(context: Context) -> NSTextView {
        let view = NSTextView(usingTextLayoutManager: false)
        view.isEditable = false
        view.isRichText = false
        view.drawsBackground = false
        view.textContainerInset = .zero
        view.isVerticallyResizable = false
        view.isHorizontallyResizable = false
        view.textContainer?.lineFragmentPadding = 0
        view.textContainer?.widthTracksTextView = wraps
        view.textContainer?.size = NSSize(width: Self.unlimited, height: Self.unlimited)
        return view
    }

    func updateNSView(_ view: NSTextView, context: Context) {
        let shown = view.string
        guard shown != text, let storage = view.textStorage else { return }
        let paragraph = NSMutableParagraphStyle()
        paragraph.minimumLineHeight = style.minimumLineHeight
        let attributes: [NSAttributedString.Key: Any] = [
            .font: style.font, .foregroundColor: NSColor.labelColor, .paragraphStyle: paragraph,
        ]
        view.typingAttributes = attributes  // also the font of the empty line after a last newline
        if !shown.isEmpty, text.hasPrefix(shown) {
            storage.append(NSAttributedString(string: String(text.dropFirst(shown.count)), attributes: attributes))
        } else {
            storage.setAttributedString(NSAttributedString(string: text, attributes: attributes))
        }
    }

    func sizeThatFits(_ proposal: ProposedViewSize, nsView view: NSTextView, context: Context) -> CGSize? {
        guard let layout = view.layoutManager, let container = view.textContainer else { return nil }
        if wraps {
            // Stacks also ask for the smallest and the largest size; wrapping a whole file to a
            // width of zero to answer that would take longer than showing it.
            guard let width = proposal.width, width >= Self.narrowest, width < Self.unlimited else {
                return CGSize(width: proposal.width == nil || proposal.width! > Self.narrowest ? Self.unlimited : Self.narrowest,
                              height: 1)
            }
            container.size = NSSize(width: width, height: Self.unlimited)
        }
        layout.ensureLayout(for: container)
        let height = ceil(layout.usedRect(for: container).height)
        if wraps { return CGSize(width: container.size.width, height: height) }
        // Not the used width: after a last newline that includes an empty line as wide as the container.
        var width: CGFloat = 0
        layout.enumerateLineFragments(forGlyphRange: layout.glyphRange(for: container)) { _, line, _, _, _ in
            width = max(width, line.maxX)
        }
        return CGSize(width: ceil(width), height: height)
    }

    private static let unlimited = CGFloat.greatestFiniteMagnitude
    private static let narrowest: CGFloat = 50
}
