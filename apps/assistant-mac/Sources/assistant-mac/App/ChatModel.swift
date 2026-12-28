import Foundation
import Observation

/// Chat state lives here (not in `ChatScreen`'s `@State`) so it survives navigating
/// away to another tab and back — a `View`'s `@State` is torn down when the view leaves
/// the hierarchy, which previously wiped the transcript. Hosted once at the app root.
/// `@Observable`, so a view is redrawn only for the properties it reads: streamed text must not
/// rebuild the model picker, nor a typed letter the transcript.
@MainActor
@Observable
final class ChatModel {
    var messages: [ChatMessage] = []
    var input: String = ""
    var streaming = false
    /// Approval requests in arrival order; the bar shows the first. More than one is normal
    /// while subagents run, and each child is blocked until its own request is answered.
    var pendingApprovals: [PendingApproval] = []

    /// The turn is running and no answer is being written: the model hasn't started yet, or a
    /// tool is at work, or the model is reading what the tool returned.
    var awaitingAnswer: Bool {
        streaming && pendingApprovals.isEmpty && messages.last?.role != "assistant"
    }

    /// This conversation's reasoning overrides (the Chat header menu), sent with every turn and
    /// beating the model's saved defaults. nil = use those defaults. Conversation-scoped rather
    /// than global: "think hard about this one" is a property of the task at hand, not of the
    /// model — so it resets whenever the transcript does, and isn't persisted with the session.
    var thinkingOverride: Bool?
    var effortOverride: String?

    private(set) var currentSessionId: String?
    var sessions: [SessionSummaryDTO] = []
    /// Estimated context size (tokens) of the last completed turn, from the `done` event.
    /// Shown in the Chat header so the user can watch the window fill before compaction.
    private(set) var contextTokens: Int?
    private var streamTask: Task<Void, Never>?
    /// Index of this turn's plan bubble, so repeated `plan` events update it in place rather
    /// than appending a new checklist each time. Reset at the start of every turn (SA.3).
    private var planBubbleIndex: Int?

    /// Answer text that has arrived but isn't on screen yet, the bubble it goes into, and the
    /// timer that puts it there: tokens come faster than a long answer can be laid out.
    @ObservationIgnored private var heldText = ""
    private var openBubble: Int?
    private var showTask: Task<Void, Never>?
    private static let showInterval: Duration = .milliseconds(50)

    func send(model: String, client: AssistantClient,
              onFinish: @escaping @MainActor () async -> Void = {}) {
        let text = input.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, !streaming else { return }
        input = ""
        messages.append(ChatMessage(role: "user", text: text))
        streaming = true
        streamTask = Task { @MainActor in
            await stream(text: text, model: model, client: client)
            streaming = false
            streamTask = nil
            // A chat turn loads its model on demand in the backend pool; let the caller
            // refresh so the Models tab reflects the now-loaded state (and offers Unload)
            // instead of showing a stale "Load".
            // Only on a turn that actually finished: Stop cancels this task, and running
            // onFinish in a cancelled context fires client calls that fail with
            // URLError.cancelled (-999) — which refresh() would misread as "backend offline".
            if !Task.isCancelled {
                await onFinish()
            }
        }
    }

    /// Cancel an in-flight turn. The streamed token task is cancelled and the SSE
    /// connection is torn down via the stream's `onTermination`.
    func stop() {
        guard streaming else { return }
        showHeldText()
        streamTask?.cancel()
        streamTask = nil
        streaming = false
        pendingApprovals = []
        messages.append(ChatMessage(role: "tool", text: "⏹ stopped"))
    }

    func respond(_ pending: PendingApproval, _ decision: Bool, client: AssistantClient) {
        pendingApprovals.removeAll { $0.token == pending.token }
        Task { try? await client.approveTool(token: pending.token, decision: decision) }
    }

    func clear() {
        stop()
        messages.removeAll()
        currentSessionId = nil
        contextTokens = nil
        thinkingOverride = nil
        effortOverride = nil
    }

    /// Start a fresh conversation; the backend assigns a new session id on the next turn.
    func newChat() { clear() }

    func loadSessions(client: AssistantClient) async {
        sessions = ((try? await client.listSessions())?.sessions) ?? []
    }

    /// Open a saved conversation: replace the transcript with its persisted messages and
    /// continue it (the backend appends to the same session file).
    func openSession(_ id: String, client: AssistantClient) async {
        guard let detail = try? await client.sessionDetail(id) else { return }
        stop()
        currentSessionId = detail.id
        contextTokens = nil  // unknown until this conversation's next turn reports usage
        // The overrides aren't persisted with the session, so a resumed conversation starts
        // from the model's defaults rather than inheriting the previous one's.
        thinkingOverride = nil
        effortOverride = nil
        messages = detail.messages.compactMap { m in
            guard m.role == "user" || m.role == "assistant" else { return nil }
            return ChatMessage(role: m.role, text: m.content ?? "")
        }
    }

    func deleteSession(_ id: String, client: AssistantClient) async {
        try? await client.deleteSession(id)
        if currentSessionId == id { newChat() }
        await loadSessions(client: client)
    }

    private func stream(text: String, model: String, client: AssistantClient) async {
        openBubble = nil
        planBubbleIndex = nil  // a fresh turn starts a fresh plan bubble
        do {
            for try await event in client.chat(
                message: text, model: model, sessionId: currentSessionId,
                thinking: thinkingOverride, reasoningEffort: effortOverride
            ) {
                try Task.checkCancellation()
                if event.type == "assistant_delta" {
                    hold(event.content ?? "")
                } else {
                    showHeldText()
                    reduce(event, currentAssistant: &openBubble)
                }
            }
            showHeldText()
        } catch is CancellationError {
            // User pressed Stop — the transcript already shows the stop marker.
        } catch {
            showHeldText()
            messages.append(ChatMessage(role: "tool", text: "⚠️ \(error)"))
        }
        pendingApprovals = []  // turn ended; drop any stale prompts
    }

    /// Adds streamed text to what is waiting, and shows it at the next tick. A tick that comes
    /// late means the main thread was busy drawing the last one, so the next waits that much
    /// longer: drawing never takes more than about half the thread, however long the answer.
    private func hold(_ text: String) {
        heldText += text
        guard showTask == nil else { return }
        showHeldText()
        showTask = Task { [weak self] in
            while !Task.isCancelled {
                let start = ContinuousClock.now
                try? await Task.sleep(for: Self.showInterval)
                let elapsed = ContinuousClock.now - start
                if elapsed > Self.showInterval * 1.2 { try? await Task.sleep(for: elapsed) }
                guard let self, !Task.isCancelled else { return }
                guard !self.heldText.isEmpty else { self.showTask = nil; return }
                self.showHeldText(keepTicking: true)
            }
        }
    }

    private func showHeldText(keepTicking: Bool = false) {
        if !keepTicking {
            showTask?.cancel()
            showTask = nil
        }
        guard !heldText.isEmpty else { return }
        append(heldText, to: &openBubble)
        heldText = ""
    }

    private func append(_ text: String, to bubble: inout Int?) {
        if let bubble {
            messages[bubble].text += text
        } else {
            messages.append(ChatMessage(role: "assistant", text: text))
            bubble = messages.count - 1
        }
    }

    /// Apply one streamed SSE event to the transcript. Factored out of `stream(...)` so
    /// the reducer is unit-testable without a live backend. `currentAssistant` tracks the
    /// index of the in-progress assistant bubble across consecutive `assistant_delta`s.
    func reduce(_ event: ChatEvent, currentAssistant: inout Int?) {
        switch event.type {
        case "session":
            currentSessionId = event.sessionId
        case "assistant_delta":
            append(event.content ?? "", to: &currentAssistant)
        case "tool_call":
            currentAssistant = nil
            if let name = event.name {
                messages.append(ChatMessage(role: "tool", text: "⚙️ \(name)…"))
            }
        case "approval_request":
            currentAssistant = nil
            if let token = event.token, let name = event.name {
                pendingApprovals.append(
                    PendingApproval(token: token, name: name, arguments: event.argumentsText ?? ""))
            }
        case "tool_result":
            currentAssistant = nil
            if event.ok == true, let path = event.content {
                switch event.name {
                case "generate_image":
                    messages.append(ChatMessage(role: "media", text: "", mediaKind: "image", mediaPath: path))
                case "generate_video":
                    messages.append(ChatMessage(role: "media", text: "", mediaKind: "video", mediaPath: path))
                default:
                    break
                }
            }
        case "turn_diff":
            currentAssistant = nil
            messages.append(ChatMessage(
                role: "diff",
                text: "✏️ \(event.summary ?? "files changed")",
                diff: event.diff))
        case "plan":
            // Update this turn's checklist in place (one bubble, ticked off live) rather than
            // appending a new one per update_plan call.
            currentAssistant = nil
            let steps = event.steps ?? []
            if let idx = planBubbleIndex, messages.indices.contains(idx) {
                messages[idx].planSteps = steps
            } else {
                messages.append(ChatMessage(role: "plan", text: "", planSteps: steps))
                planBubbleIndex = messages.count - 1
            }
        case "error":
            messages.append(ChatMessage(role: "tool", text: "⚠️ \(event.detail ?? "error")"))
        case "done":
            currentAssistant = nil
            if let ctx = event.usage?.contextTokens { contextTokens = ctx }
        default:
            break
        }
    }
}
