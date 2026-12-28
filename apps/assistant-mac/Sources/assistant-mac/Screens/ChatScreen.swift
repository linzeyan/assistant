import AVKit
import AppKit
import SwiftUI

struct ChatMessage: Identifiable {
    let id = UUID()
    let role: String  // "user" | "assistant" | "tool" | "media" | "diff" | "plan"
    var text: String
    var mediaKind: String? = nil  // "image" | "video"
    var mediaPath: String? = nil
    var diff: String? = nil  // role "diff": the unified diff body, shown collapsible
    var planSteps: [PlanStep]? = nil  // role "plan": the agent's per-turn checklist (SA.3)
}

/// A tool call paused awaiting the user's Approve/Deny. `arguments` is what the call will
/// actually do — the approval means nothing if the user can't read it.
struct PendingApproval: Identifiable {
    let id = UUID()
    let token: String
    let name: String
    var arguments: String = ""
}

struct ChatScreen: View {
    @EnvironmentObject var controller: BackendController
    @Environment(ChatModel.self) private var chat
    @State private var showSessions = false
    /// Reasoning knobs the *selected* model's chat template understands. Refetched on every model
    /// switch, because the answer is per-checkpoint: Qwen3.8 takes low/medium/xhigh, gpt-oss takes
    /// low/medium/high, and most models take neither.
    @State private var reasoning: ModelSettingsDTO.TemplateCapabilities?

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            Transcript()
            if let pending = chat.pendingApprovals.first {
                Divider()
                approvalBar(pending, waiting: chat.pendingApprovals.count - 1)
            }
            Divider()
            Composer()
        }
    }

    private var header: some View {
        HStack {
            Picker("Model", selection: Binding(
                get: { controller.selectedModel ?? "" },
                set: { controller.selectedModel = $0 }
            )) {
                if controller.chatModels.isEmpty {
                    Text("no models").tag("")
                }
                // chatModels, not models: image / video / embedding / ASR checkpoints are
                // listed on the Models screen but can't serve a chat turn.
                ForEach(controller.chatModels) { model in
                    // ⚠️ marks models weak at tool calls (parity with the Telegram /models picker),
                    // so the user doesn't pick a thinking model for coding.
                    Text(model.weakAtTools == true ? "⚠️ \(model.id)" : model.id).tag(model.id)
                }
            }
            .frame(maxWidth: 320)
            .help("⚠️ = weak at tool calls; for coding pick a *-Coder model")

            if showsReasoningMenu { reasoningMenu }

            Spacer()

            if let ctx = chat.contextTokens {
                Text(Self.formatContext(ctx))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .monospacedDigit()
                    .help("Estimated context sent to the model last turn (tokens). "
                        + "Long sessions auto-compact before they exceed the model's window.")
                    .accessibilityLabel("Context \(ctx) tokens")
            }

            Button { showSessions.toggle() } label: { Image(systemName: "clock.arrow.circlepath") }
                .help("Conversations")
                .popover(isPresented: $showSessions, arrowEdge: .bottom) { sessionList }
            Button { chat.newChat() } label: { Image(systemName: "square.and.pencil") }
                .help("New chat")
                .disabled(chat.messages.isEmpty && chat.currentSessionId == nil)

            if !controller.modelBackendReady {
                Label(controller.reachable ? "no model backend" : "backend offline",
                      systemImage: "exclamationmark.triangle")
                    .foregroundStyle(.orange)
                    .font(.caption)
            }
        }
        .padding(8)
        // Model switches are the only thing that changes the answer, so refetch on exactly those.
        .task(id: controller.selectedModel) { await loadReasoningCapabilities() }
    }

    /// Hidden entirely for models whose template reads neither knob — a control that provably
    /// does nothing is worse than no control.
    private var showsReasoningMenu: Bool {
        reasoning?.thinking == true || !(reasoning?.effort.isEmpty ?? true)
    }

    /// Per-conversation reasoning overrides. Lives next to the model picker because it's the same
    /// kind of decision — how this conversation should be answered — and resets with the chat.
    private var reasoningMenu: some View {
        Menu {
            if reasoning?.thinking == true {
                Picker("Thinking", selection: thinkingBinding) {
                    Text("Model default").tag("auto")
                    Text("On").tag("on")
                    Text("Off").tag("off")
                }
                .pickerStyle(.inline)
            }
            if let values = reasoning?.effort, !values.isEmpty {
                Picker("Effort", selection: effortBinding) {
                    Text("Model default").tag("auto")
                    ForEach(values, id: \.self) { Text($0).tag($0) }
                }
                .pickerStyle(.inline)
                // Effort is read only while the model is thinking; leaving it selectable here
                // would promise an influence this turn won't have.
                .disabled(chat.thinkingOverride == false)
            }
        } label: {
            Image(systemName: "brain")
        }
        .menuStyle(.borderlessButton)
        .fixedSize()
        .foregroundStyle(overridesActive ? Color.accentColor : Color.secondary)
        .help(overridesActive
              ? "Reasoning for this conversation: \(overrideSummary)"
              : "Reasoning for this conversation (defaults to the model's own setting)")
    }

    private var overridesActive: Bool {
        chat.thinkingOverride != nil || chat.effortOverride != nil
    }

    private var overrideSummary: String {
        var parts: [String] = []
        if let t = chat.thinkingOverride { parts.append(t ? "thinking on" : "thinking off") }
        if let e = chat.effortOverride { parts.append("effort \(e)") }
        return parts.joined(separator: ", ")
    }

    private var thinkingBinding: Binding<String> {
        Binding(
            get: {
                switch chat.thinkingOverride {
                case .some(true): return "on"
                case .some(false): return "off"
                case .none: return "auto"
                }
            },
            set: { chat.thinkingOverride = $0 == "auto" ? nil : $0 == "on" }
        )
    }

    private var effortBinding: Binding<String> {
        Binding(
            get: { chat.effortOverride ?? "auto" },
            set: { chat.effortOverride = $0 == "auto" ? nil : $0 }
        )
    }

    private func loadReasoningCapabilities() async {
        guard let model = controller.selectedModel else { reasoning = nil; return }
        reasoning = try? await controller.client.modelSettings(model).capabilities
        // A value the new model wouldn't accept must not survive the switch: sending an unknown
        // reasoning_effort makes some templates raise mid-render and takes the turn down.
        if let e = chat.effortOverride, !(reasoning?.effort.contains(e) ?? false) {
            chat.effortOverride = nil
        }
        if reasoning?.thinking != true { chat.thinkingOverride = nil }
    }

    /// Saved-conversation list shown from the header. Loads on appearance; tap to resume,
    /// trash to delete, "New" to start fresh. Sessions persist on the backend (S1).
    private var sessionList: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text("Conversations").font(.headline)
                Spacer()
                Button { chat.newChat(); showSessions = false } label: {
                    Label("New", systemImage: "square.and.pencil")
                }
                .buttonStyle(.borderless)
            }
            .padding(10)
            Divider()
            if chat.sessions.isEmpty {
                Text("No saved conversations yet.")
                    .font(.caption).foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding()
            } else {
                List {
                    ForEach(chat.sessions) { session in
                        Button {
                            Task { await chat.openSession(session.id, client: controller.client) }
                            showSessions = false
                        } label: {
                            HStack {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(session.title).lineLimit(1)
                                    Text(session.model ?? "—")
                                        .font(.caption2).foregroundStyle(.secondary)
                                }
                                Spacer()
                                if session.id == chat.currentSessionId {
                                    Image(systemName: "checkmark.circle.fill")
                                        .foregroundStyle(.blue)
                                }
                                Button(role: .destructive) {
                                    Task { await chat.deleteSession(session.id, client: controller.client) }
                                } label: { Image(systemName: "trash") }
                                    .buttonStyle(.borderless).foregroundStyle(.red)
                            }
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                    }
                }
                .listStyle(.plain)
                .frame(height: 320)
            }
        }
        .frame(width: 340)
        .task { await chat.loadSessions(client: controller.client) }
    }

    private func approvalBar(_ pending: PendingApproval, waiting: Int) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Image(systemName: "lock.shield")
                Text("Approve **\(pending.name)**?")
                // Subagents can ask in parallel; they are answered one at a time, in order.
                if waiting > 0 {
                    Text("\(waiting) more waiting").foregroundStyle(.secondary)
                }
                Spacer()
                Button("Deny") { chat.respond(pending, false, client: controller.client) }
                Button("Approve") { chat.respond(pending, true, client: controller.client) }
                    .keyboardShortcut(.defaultAction)
            }
            if !pending.arguments.isEmpty {
                ScrollView {
                    LongText(text: pending.arguments, style: .smallCode)
                }
                .frame(maxHeight: 160)
            }
        }
        .padding(8)
        .background(Color.orange.opacity(0.15))
    }

    /// Compact token count for the header badge: "~1.2k ctx" past a thousand, else "~840 ctx".
    static func formatContext(_ n: Int) -> String {
        n >= 1000 ? String(format: "~%.1fk ctx", Double(n) / 1000) : "~\(n) ctx"
    }
}

private struct Transcript: View {
    @Environment(ChatModel.self) private var chat

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 12) {
                    ForEach(chat.messages) { message in
                        MessageRow(
                            message: message,
                            isStreaming: chat.streaming && message.id == chat.messages.last?.id
                        )
                    }
                    if chat.awaitingAnswer { WaitingRow().id(WaitingRow.id) }
                }
                .padding()
            }
            .onChange(of: chat.messages.count) { _, _ in
                if chat.awaitingAnswer {
                    withAnimation { proxy.scrollTo(WaitingRow.id, anchor: .bottom) }
                } else if let last = chat.messages.last {
                    withAnimation { proxy.scrollTo(last.id, anchor: .bottom) }
                }
            }
        }
    }
}

/// Holds the answer's place until its first words. Reading a large model from disk takes up to
/// a minute, so that wait is named; the others are short and only show the dots.
private struct WaitingRow: View {
    static let id = "waiting"
    @EnvironmentObject var controller: BackendController

    var body: some View {
        HStack(spacing: 8) {
            TypingIndicator()
            if let model = controller.progress.loadBlocking(controller.selectedModel) {
                Text("Loading \(model)…")
                    .font(.callout).foregroundStyle(.secondary)
                    .lineLimit(1).truncationMode(.middle)
            }
        }
        .padding(10)
        .background(Color.gray.opacity(0.12))
        .clipShape(RoundedRectangle(cornerRadius: 10))
        .accessibilityElement(children: .combine)
    }
}

private struct Composer: View {
    @EnvironmentObject var controller: BackendController
    @Environment(ChatModel.self) private var chat

    var body: some View {
        @Bindable var chat = chat
        HStack(alignment: .bottom) {
            MessageField(placeholder: "Message…", text: $chat.input, onSubmit: send)
                .disabled(chat.streaming)
            if chat.streaming {
                Button(action: { chat.stop() }) {
                    Image(systemName: "stop.fill")
                }
                .keyboardShortcut(".", modifiers: .command)
                .help("Stop generating")
            } else {
                Button(action: send) {
                    Image(systemName: "paperplane.fill")
                }
                .keyboardShortcut(.return, modifiers: [])
                .disabled(!canSend)
            }
        }
        .padding(8)
    }

    private var canSend: Bool {
        !chat.streaming
            && controller.selectedModel != nil
            && !chat.input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private func send() {
        guard let model = controller.selectedModel else { return }
        chat.send(model: model, client: controller.client) {
            await controller.refresh()
        }
    }
}

private struct MessageRow: View {
    let message: ChatMessage
    var isStreaming: Bool = false

    var body: some View {
        HStack {
            if message.role == "user" { Spacer(minLength: 60) }
            content
            if message.role != "user" { Spacer(minLength: 60) }
        }
    }

    @ViewBuilder private var content: some View {
        if message.role == "media", let kind = message.mediaKind, let path = message.mediaPath {
            MediaView(kind: kind, path: path)
        } else if message.role == "diff" {
            DiffBubble(summary: message.text, diff: message.diff ?? "", background: background)
        } else if message.role == "plan" {
            PlanBubble(steps: message.planSteps ?? [], background: background)
        } else if message.role == "assistant" {
            AssistantBubble(text: message.text, background: background, isStreaming: isStreaming)
        } else {
            words
                .padding(10)
                .background(background)
                .clipShape(RoundedRectangle(cornerRadius: 10))
        }
    }

    @ViewBuilder private var words: some View {
        if message.text.utf8.count > 4_000 {
            LongText(text: message.text)
        } else {
            Text(message.text.isEmpty ? "…" : message.text).textSelection(.enabled)
        }
    }

    private var background: Color {
        switch message.role {
        case "user": return Color.accentColor.opacity(0.18)
        case "tool", "diff", "plan": return Color.secondary.opacity(0.12)
        default: return Color.gray.opacity(0.12)
        }
    }
}

/// The agent's per-turn checklist (the `plan` event), updated in place as the agent ticks steps
/// off. A completed step is struck through; the one in progress is bold.
private struct PlanBubble: View {
    let steps: [PlanStep]
    let background: Color

    private func icon(_ status: String) -> String {
        switch status {
        case "completed": return "checkmark.circle.fill"
        case "in_progress": return "arrow.triangle.2.circlepath"
        default: return "circle"
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("📋 Plan").font(.callout.weight(.semibold))
            ForEach(steps) { step in
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    Image(systemName: icon(step.status))
                        .foregroundStyle(step.status == "completed" ? .green : .secondary)
                        .font(.caption)
                    Text(step.title)
                        .font(.callout)
                        .strikethrough(step.status == "completed")
                        .fontWeight(step.status == "in_progress" ? .semibold : .regular)
                        .foregroundStyle(step.status == "completed" ? .secondary : .primary)
                }
            }
        }
        .padding(10)
        .background(background)
        .clipShape(RoundedRectangle(cornerRadius: 10))
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// A turn's file changes: a summary line that expands to the unified diff (monospaced,
/// scrollable, selectable). Collapsible so a large diff doesn't dominate the transcript.
private struct DiffBubble: View {
    let summary: String
    let diff: String
    let background: Color
    @State private var expanded = true

    var body: some View {
        Group {
            if diff.isEmpty {
                Text(summary)
            } else {
                DisclosureGroup(isExpanded: $expanded) {
                    ScrollView([.horizontal, .vertical]) {
                        LongText(text: diff, style: .smallCode, wraps: false)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.top, 4)
                    }
                    .frame(maxHeight: 320)
                } label: {
                    Text(summary).font(.callout)
                }
            }
        }
        .padding(10)
        .background(background)
        .clipShape(RoundedRectangle(cornerRadius: 10))
    }
}

/// One piece of an assistant message: the visible answer (`prose`) or a collapsible
/// internal block — model reasoning (`think`) or tool-call markup (`toolCall`) — that
/// shouldn't pollute the answer or be copied.
/// Internal (not private) + Equatable so the parser is unit-testable.
enum MessageSegment: Equatable {
    case prose(String)
    case think(String)
    case toolCall(String)
}

/// Split assistant text into prose and the collapsible `<think>` / `<tool_call>` blocks.
/// An unterminated block (still streaming, or a truncated generation) collapses its
/// remainder rather than leaking raw markup into the answer.
func parseSegments(_ text: String) -> [MessageSegment] {
    let kinds: [(open: String, close: String, make: (String) -> MessageSegment)] = [
        ("<think>", "</think>", MessageSegment.think),
        ("<tool_call>", "</tool_call>", MessageSegment.toolCall),
    ]
    var out: [MessageSegment] = []
    var rest = text[...]
    // Some reasoning models (Qwen3.x) close their reasoning with </think> but never emit an
    // opening <think> — the chat template injects the opener into the generation prompt, so
    // the model only streams "<reasoning></think><answer>". Treat a </think> that precedes
    // any <think> as an implicit leading think block; otherwise its raw markup leaks into the
    // visible answer (the orphaned-</think> bug).
    if let close = rest.range(of: "</think>") {
        let open = rest.range(of: "<think>")
        if open == nil || close.lowerBound < open!.lowerBound {
            out.append(.think(String(rest[rest.startIndex..<close.lowerBound])))
            rest = rest[close.upperBound...]
        }
    }
    while !rest.isEmpty {
        var hit: (start: Substring.Index,
                  kind: (open: String, close: String, make: (String) -> MessageSegment))?
        for kind in kinds {
            if let r = rest.range(of: kind.open), hit == nil || r.lowerBound < hit!.start {
                hit = (r.lowerBound, kind)
            }
        }
        guard let hit else {
            out.append(.prose(String(rest)))
            break
        }
        if hit.start > rest.startIndex {
            out.append(.prose(String(rest[rest.startIndex..<hit.start])))
        }
        let afterOpen = rest.index(hit.start, offsetBy: hit.kind.open.count)
        let body = rest[afterOpen...]
        if let close = body.range(of: hit.kind.close) {
            out.append(hit.kind.make(String(body[body.startIndex..<close.lowerBound])))
            rest = body[close.upperBound...]
        } else {
            out.append(hit.kind.make(String(body)))
            break
        }
    }
    return out
}

/// Assistant bubble: collapsible think/tool blocks + prose, with a copy button that
/// copies only the prose answer (never reasoning or tool markup).
private struct AssistantBubble: View {
    let text: String
    let background: Color
    var isStreaming: Bool = false
    @State private var copied = false

    private func proseText(_ segments: [MessageSegment]) -> String {
        segments
            .compactMap { if case .prose(let p) = $0 { return p } else { return nil } }
            .joined()
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    var body: some View {
        let segments = parseSegments(text)
        let proseText = proseText(segments)
        VStack(alignment: .leading, spacing: 6) {
            ForEach(Array(segments.enumerated()), id: \.offset) { _, segment in
                switch segment {
                case .prose(let p):
                    let trimmed = p.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !trimmed.isEmpty {
                        // Rendered as markdown: models answer in it whether or not we render
                        // it, and raw ``` fences / ## headings read terribly. Copy still
                        // takes the raw prose (proseText), so the clipboard stays markdown.
                        MarkdownText(text: trimmed)
                    }
                case .think(let inner):
                    CollapsibleBlock(title: "Thinking", systemImage: "brain", text: inner)
                case .toolCall(let inner):
                    CollapsibleBlock(title: "Tool call",
                                     systemImage: "wrench.and.screwdriver", text: inner)
                }
            }
            // Until prose streams in, show a working indicator (the model may be emitting a
            // hidden <think> block) so the turn never looks frozen.
            if isStreaming && proseText.isEmpty {
                TypingIndicator()
            } else if segments.isEmpty {
                Text("…").foregroundStyle(.secondary)
            }
            if !proseText.isEmpty {
                Button {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(proseText, forType: .string)
                    copied = true
                    Task {
                        try? await Task.sleep(nanoseconds: 1_200_000_000)
                        copied = false
                    }
                } label: {
                    Label(copied ? "Copied!" : "Copy",
                          systemImage: copied ? "checkmark.circle.fill" : "doc.on.doc")
                        .labelStyle(.iconOnly)
                        .font(.callout)
                }
                .buttonStyle(.borderless)
                .foregroundStyle(copied ? Color.green : Color.secondary)
                .help(copied ? "Copied!" : "Copy")
            }
        }
        .padding(10)
        .background(background)
        .clipShape(RoundedRectangle(cornerRadius: 10))
    }
}

/// A `<think>` / `<tool_call>` block, collapsed by default; tap to expand.
private struct CollapsibleBlock: View {
    let title: String
    let systemImage: String
    let text: String
    @State private var expanded = false

    var body: some View {
        DisclosureGroup(isExpanded: $expanded) {
            LongText(text: text.trimmingCharacters(in: .whitespacesAndNewlines), style: .smallCode)
                .padding(.top, 4)
        } label: {
            Label(title, systemImage: systemImage)
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }
}

/// Animated "the model is working" indicator shown before any prose has streamed in.
private struct TypingIndicator: View {
    @State private var animating = false

    var body: some View {
        HStack(spacing: 4) {
            ForEach(0..<3, id: \.self) { index in
                Circle()
                    .frame(width: 6, height: 6)
                    .opacity(animating ? 1 : 0.25)
                    .animation(
                        .easeInOut(duration: 0.6).repeatForever().delay(Double(index) * 0.2),
                        value: animating
                    )
            }
        }
        .foregroundStyle(.secondary)
        .padding(.vertical, 2)
        .onAppear { animating = true }
        .accessibilityLabel("Generating")
    }
}

/// Inline preview of a generated image or video. Files are local (same machine as
/// the backend), so they're loaded straight off disk.
private struct MediaView: View {
    let kind: String
    let path: String
    @State private var thumbnail: CGImage?
    @State private var player: AVPlayer?

    private nonisolated static let side: CGFloat = 360

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            if kind == "image", let thumbnail {
                Image(thumbnail, scale: 1, label: Text("Generated image"))
                    .resizable()
                    .scaledToFit()
                    .frame(maxWidth: Self.side, maxHeight: Self.side)
                    .clipShape(RoundedRectangle(cornerRadius: 10))
            } else if kind == "image", let size = Self.pixelSize(path) {
                Color.clear
                    .aspectRatio(size, contentMode: .fit)
                    .frame(maxWidth: Self.side, maxHeight: Self.side)
                    .task { thumbnail = await Self.decode(path) }
            } else if kind == "video" {
                VideoPlayer(player: player)
                    .onAppear { if player == nil { player = AVPlayer(url: URL(fileURLWithPath: path)) } }
                    .frame(width: 360, height: 220)
                    .clipShape(RoundedRectangle(cornerRadius: 10))
            } else {
                Label("media unavailable", systemImage: "questionmark.square.dashed")
                    .foregroundStyle(.secondary)
            }
            Text(path)
                .font(.caption2)
                .foregroundStyle(.secondary)
                .textSelection(.enabled)
        }
    }

    private static func pixelSize(_ path: String) -> CGSize? {
        guard let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
            let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
            let width = properties[kCGImagePropertyPixelWidth] as? CGFloat,
            let height = properties[kCGImagePropertyPixelHeight] as? CGFloat
        else { return nil }
        return CGSize(width: width, height: height)
    }

    /// The image at the size it is shown (2x), decoded off the main thread.
    private nonisolated static func decode(_ path: String) async -> CGImage? {
        guard let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil) else { return nil }
        return CGImageSourceCreateThumbnailAtIndex(source, 0, [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: side * 2,
        ] as CFDictionary)
    }
}
