import AppKit
import SwiftUI
import Testing

@testable import assistant_mac

/// `LongText` replaces `Text` wherever the length is up to a file, a command or a model.
@MainActor
struct LongTextTests {
    private static func document(_ size: Int) -> String {
        let line = "One line of a skill, with 中文 and `code` in it.\n"
        return String(repeating: line, count: size / line.utf8.count)
    }

    private func layOut(_ view: some View, width: CGFloat = 700) -> NSHostingView<AnyView> {
        let host = NSHostingView(rootView: AnyView(view.frame(width: width)))
        host.frame.size = host.fittingSize
        host.layoutSubtreeIfNeeded()
        return host
    }

    private func textView(in view: NSView) -> NSTextView? {
        (view as? NSTextView) ?? view.subviews.lazy.compactMap { textView(in: $0) }.first
    }

    /// Opening a 200 KB skill froze the window for 21 seconds: SwiftUI's `Text` slows down with
    /// the square of the length.
    @Test func fb20261224f_aLongSkillOpensWithoutFreezingTheWindow() throws {
        let text = Self.document(200_000)
        var host: NSHostingView<AnyView>?
        let took = ContinuousClock().measure { host = layOut(LongText(text: text)) }
        #expect(took < .seconds(3))
        let lines = CGFloat(text.split(separator: "\n").count)
        #expect(try #require(host).frame.height > lines * 13, "all of it has to be reachable by scrolling")
    }

    @Test func theSameTextTakesTheSameSpaceAsInText() {
        let lines = (1...20).map { "line \($0) of some code { }" }.joined(separator: "\n")
        let fonts: [(Font, LongText.Style)] = [
            (.body, .body),
            (.system(.callout, design: .monospaced), .code),
            (.system(.caption, design: .monospaced), .smallCode),
        ]
        for (font, style) in fonts {
          for text in [lines, lines + "\n"] {
            let expected = NSHostingView(rootView: Text(text).font(font).fixedSize()).fittingSize
            let size = NSHostingView(rootView: LongText(text: text, style: style, wraps: false).fixedSize()).fittingSize
            #expect(abs(size.height - expected.height) <= 1, "\(style)")
            #expect(abs(size.width - expected.width) <= 1, "a wrong width adds a scroll bar to every code block")
          }
        }
    }

    @Test func streamedTextIsAppendedAndReplacedTextIsReplaced() throws {
        let host = layOut(LongText(text: "let a = 1\n"))
        let view = try #require(textView(in: host))
        view.setSelectedRange(NSRange(location: 0, length: 3))
        for text in ["let a = 1\nlet b = 2\n", "other"] {
            host.rootView = AnyView(LongText(text: text).frame(width: 700))
            host.layoutSubtreeIfNeeded()
            #expect(view.string == text)
            if text != "other" { #expect(view.selectedRange().length == 3, "a selection survives new tokens") }
        }
    }
}
