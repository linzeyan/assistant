import AppKit
import SwiftUI
import Testing

@testable import assistant_mac

/// `MessageField` stands in for a `TextField`; these hold it to what the `TextField` did.
@MainActor
struct MessageFieldTests {
    private final class Box { var text = ""; var sent = 0 }

    private func host(_ box: Box, enabled: Bool = true) -> (NSHostingView<AnyView>, MessageFieldView) {
        let view = MessageField(
            placeholder: "Message…", text: Binding { box.text } set: { box.text = $0 }, onSubmit: { box.sent += 1 })
        let host = NSHostingView(rootView: AnyView(view.disabled(!enabled).frame(width: 300)))
        host.frame.size = host.fittingSize
        host.layoutSubtreeIfNeeded()
        func find(_ view: NSView) -> MessageFieldView? {
            (view as? MessageFieldView) ?? view.subviews.lazy.compactMap(find).first
        }
        return (host, find(host)!)
    }

    @Test func itGrowsFromOneToSixLinesLikeATextField() {
        for text in ["", "one", "1\n2", "1\n2\n3\n4\n5\n6", "1\n2\n3\n4\n5\n6\n7\n8", String(repeating: "wrapped ", count: 12)] {
            let box = Box()
            box.text = text
            let field = TextField("Message…", text: .constant(text), axis: .vertical)
                .textFieldStyle(.roundedBorder).lineLimit(1...6).frame(width: 300)
            #expect(host(box).0.fittingSize == NSHostingView(rootView: field).fittingSize, "\(text)")
        }
    }

    @Test func returnSendsAndOptionReturnStartsALine() {
        let box = Box()
        let editor = host(box).1.editor
        editor.insertText("a", replacementRange: NSRange(location: NSNotFound, length: 0))
        editor.doCommand(by: #selector(NSResponder.insertNewlineIgnoringFieldEditor(_:)))
        #expect(box.text == "a\n")
        #expect(box.sent == 0)
        editor.doCommand(by: #selector(NSResponder.insertNewline(_:)))
        #expect(box.text == "a\n")
        #expect(box.sent == 1)
    }

    @Test func aPasteOfAFewLinesShowsAllOfThem() {
        let box = Box()
        let (host, view) = host(box)
        view.editor.insertText("1\n2\n3\n4", replacementRange: NSRange(location: NSNotFound, length: 0))
        view.editor.scrollRangeToVisible(view.editor.selectedRange())
        host.frame.size = host.fittingSize
        host.layoutSubtreeIfNeeded()
        #expect(host.frame.height == 72)
        #expect(view.editor.visibleRect.minY == 0, "the first line was left scrolled out of sight")
    }

    @Test func textBeingComposedReplacesThePlaceholderAndSurvivesARedraw() {
        let box = Box()
        box.text = ""
        let (host, view) = host(box)
        #expect(view.border.placeholderString == "Message…")
        view.editor.setMarkedText("你好", selectedRange: NSRange(location: 2, length: 0), replacementRange: NSRange(location: NSNotFound, length: 0))
        #expect(view.border.placeholderString == nil, "the placeholder shows through what is being composed")
        host.rootView = AnyView(
            MessageField(placeholder: "Message…", text: Binding { box.text } set: { box.text = $0 }, onSubmit: {})
                .disabled(false).frame(width: 300))
        host.layoutSubtreeIfNeeded()
        #expect(view.editor.string == "你好")
        #expect(view.editor.hasMarkedText())
    }

    @Test func itCannotBeEditedWhileATurnRuns() {
        #expect(host(Box(), enabled: false).1.editor.isEditable == false)
    }

    /// Every letter typed after pasting a 20 KB log took 0.35 s.
    @Test func fb20261224g_typingAfterALongPasteDoesNotLag() {
        let box = Box()
        box.text = String(repeating: "2026-12-24 12:00:00 INFO request handled in 12 ms\n", count: 2_000)
        let (host, view) = host(box)
        let took = ContinuousClock().measure {
            for _ in 0..<10 {
                view.editor.insertText("a", replacementRange: NSRange(location: NSNotFound, length: 0))
                _ = host.fittingSize
            }
        }
        #expect(took < .seconds(1))
        #expect(box.text.hasSuffix("aaaaaaaaaa"))
    }
}
