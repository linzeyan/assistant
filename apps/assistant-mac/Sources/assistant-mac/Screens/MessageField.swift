import AppKit
import SwiftUI

/// The message box: looks and behaves like a rounded `TextField(axis: .vertical)` of one to six
/// lines. `TextField` measures its whole text again on every change (after a 20 KB paste, 0.35 s
/// for each letter typed), so the text is edited in an `NSTextView`, which lays out only what
/// changed. An empty `NSTextField` behind it draws the border and the placeholder.
struct MessageField: View {
    let placeholder: String
    @Binding var text: String
    let onSubmit: () -> Void
    @State private var focused = false
    @Environment(\.controlActiveState) private var window

    var body: some View {
        MessageEditor(placeholder: placeholder, text: $text, focused: $focused, onSubmit: onSubmit)
            .overlay {
                // The system draws the ring around the text and cuts it off at the scroll view.
                if focused, window == .key {
                    RoundedRectangle(cornerRadius: 8)
                        .strokeBorder(Color(nsColor: .keyboardFocusIndicatorColor), lineWidth: 3)
                        .padding(-3)
                        .allowsHitTesting(false)
                }
            }
    }
}

private struct MessageEditor: NSViewRepresentable {
    let placeholder: String
    @Binding var text: String
    @Binding var focused: Bool
    let onSubmit: () -> Void

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    func makeNSView(context: Context) -> MessageFieldView {
        let view = MessageFieldView(placeholder: placeholder)
        view.editor.delegate = context.coordinator
        view.onFocus = { focused in
            DispatchQueue.main.async { context.coordinator.field.focused = focused }
        }
        return view
    }

    func updateNSView(_ view: MessageFieldView, context: Context) {
        context.coordinator.field = self
        // Not compared with the editor: it is ahead of `text` while an input method is composing.
        if context.coordinator.text != text {
            context.coordinator.text = text
            view.editor.string = text
            context.coordinator.undo.removeAllActions()
        }
        view.isEnabled = context.environment.isEnabled
        view.showPlaceholder()
    }

    func sizeThatFits(_ proposal: ProposedViewSize, nsView view: MessageFieldView, context: Context) -> CGSize? {
        let width = proposal.replacingUnspecifiedDimensions().width
        return CGSize(width: width, height: view.height(forWidth: width))
    }

    @MainActor final class Coordinator: NSObject, NSTextViewDelegate {
        var field: MessageEditor
        var text = ""
        /// Its own, so that Undo never reaches back past a text that was sent or replaced.
        let undo = UndoManager()

        init(_ field: MessageEditor) { self.field = field }

        func undoManager(for view: NSTextView) -> UndoManager? { undo }

        func textDidChange(_ notification: Notification) {
            guard let editor = notification.object as? NSTextView else { return }
            text = editor.string
            field.text = text
        }

        func textView(_ editor: NSTextView, doCommandBy command: Selector) -> Bool {
            switch command {
            case #selector(NSResponder.insertNewline(_:)): field.onSubmit()
            case #selector(NSResponder.insertTab(_:)): editor.window?.selectNextKeyView(editor)
            case #selector(NSResponder.insertBacktab(_:)): editor.window?.selectPreviousKeyView(editor)
            default: return false
            }
            return true
        }
    }
}

final class MessageFieldView: NSView {
    var onFocus: (Bool) -> Void = { _ in }
    let editor: NSTextView = Editor(usingTextLayoutManager: false)
    let border = NSTextField(string: "")
    private let tallBorder = TallBorder()
    private let scroll = NSScrollView()
    private let placeholder: String
    /// Lays the text out a second time, in a box six lines high, to answer how tall the field
    /// should be: asking the text view's own layout resizes the view, in the middle of a layout.
    private let ruler = NSLayoutManager()
    private let box = NSTextContainer()
    private static let maximumLines: CGFloat = 6

    init(placeholder: String) {
        self.placeholder = placeholder
        super.init(frame: .zero)
        border.bezelStyle = .roundedBezel
        border.isEditable = false
        border.isSelectable = false
        border.font = .systemFont(ofSize: NSFont.systemFontSize)
        border.setAccessibilityElement(false)
        editor.font = border.font
        editor.textColor = .controlTextColor
        editor.isRichText = false
        editor.allowsUndo = true
        editor.isAutomaticQuoteSubstitutionEnabled = false
        editor.isAutomaticDashSubstitutionEnabled = false
        editor.drawsBackground = false
        editor.textContainer?.lineFragmentPadding = 2
        editor.textContainer?.widthTracksTextView = true
        box.lineFragmentPadding = 2
        ruler.addTextContainer(box)
        editor.textStorage?.addLayoutManager(ruler)
        editor.isVerticallyResizable = true
        editor.maxSize = NSSize(width: CGFloat.greatestFiniteMagnitude, height: CGFloat.greatestFiniteMagnitude)
        editor.setAccessibilityLabel(placeholder)
        scroll.drawsBackground = false
        scroll.verticalScrollElasticity = .none
        scroll.documentView = editor
        addSubview(border)
        addSubview(tallBorder)
        addSubview(scroll)
    }

    required init?(coder: NSCoder) { fatalError("not used") }

    override var isFlipped: Bool { true }

    var isEnabled = true {
        didSet {
            guard isEnabled != oldValue else { return }
            border.isEnabled = isEnabled
            editor.isEditable = isEnabled
            if !isEnabled, window?.firstResponder === editor { window?.makeFirstResponder(nil) }
        }
    }

    func showPlaceholder() {
        let wanted = editor.string.isEmpty ? placeholder : nil
        if border.placeholderString != wanted { border.placeholderString = wanted }
    }

    override func layout() {
        super.layout()
        border.frame = bounds
        tallBorder.frame = bounds
        let (inside, oneLine) = firstLine(forWidth: bounds.width)
        scroll.frame = inside
        scroll.frame.size.height += bounds.height - oneLine
        // macOS 26 draws this bezel for one line only: around more, it is a stretched picture.
        let fits = (border.cell?.drawingRect(forBounds: bounds).height ?? 0) >= scroll.frame.height
        border.isHidden = !fits
        tallBorder.isHidden = fits
        let visible = scroll.contentSize
        editor.minSize = visible
        if editor.frame.width != visible.width || editor.frame.height < visible.height {
            editor.setFrameSize(NSSize(width: visible.width, height: max(editor.frame.height, visible.height)))
        }
    }

    /// Where the text goes in a field of one line, and how tall that field is.
    private func firstLine(forWidth width: CGFloat) -> (inside: NSRect, height: CGFloat) {
        let height = border.fittingSize.height
        let bounds = NSRect(x: 0, y: 0, width: width, height: height)
        return (border.cell?.drawingRect(forBounds: bounds) ?? bounds, height)
    }

    func height(forWidth width: CGFloat) -> CGFloat {
        let (inside, oneLine) = firstLine(forWidth: width)
        guard inside.width > 0 else { return oneLine }
        let size = NSSize(width: inside.width, height: inside.height * Self.maximumLines + 1)
        if box.size != size { box.size = size }
        ruler.ensureLayout(for: box)
        let text = min(max(ruler.usedRect(for: box).height, inside.height), inside.height * Self.maximumLines)
        return oneLine - inside.height + text
    }

    private final class TallBorder: NSView {
        override func draw(_ dirtyRect: NSRect) {
            let dark = effectiveAppearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
            let shape = NSBezierPath(roundedRect: bounds.insetBy(dx: 0.25, dy: 0.25), xRadius: 6, yRadius: 6)
            shape.lineWidth = 0.5
            (dark ? NSColor.tertiarySystemFill : .textBackgroundColor).setFill()
            shape.fill()
            NSColor.separatorColor.setStroke()
            shape.stroke()
        }
    }

    private final class Editor: NSTextView {
        private var field: MessageFieldView? { enclosingScrollView?.superview as? MessageFieldView }

        override func becomeFirstResponder() -> Bool {
            let accepted = super.becomeFirstResponder()
            if accepted { field?.onFocus(true) }
            return accepted
        }

        override func resignFirstResponder() -> Bool {
            let resigned = super.resignFirstResponder()
            if resigned { field?.onFocus(false) }
            return resigned
        }

        override func setMarkedText(_ string: Any, selectedRange: NSRange, replacementRange: NSRange) {
            super.setMarkedText(string, selectedRange: selectedRange, replacementRange: replacementRange)
            field?.showPlaceholder()
            field?.invalidateIntrinsicContentSize()
        }
    }
}
