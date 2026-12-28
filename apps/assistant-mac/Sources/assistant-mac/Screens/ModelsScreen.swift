import AppKit
import SwiftUI

struct ModelsScreen: View {
    @EnvironmentObject var controller: BackendController
    @State private var pendingDelete: ModelDTO?
    // The id whose copy icon currently shows the "copied" checkmark; cleared after a
    // short delay so a click registers as visible feedback (the copy is otherwise silent).
    @State private var copiedID: String?
    @State private var kindTab: ModelKindTab = .all
    // Model ids whose inline "Generation settings" panel is open. A DisclosureGroup inside a
    // List row doesn't toggle reliably on tap, so we drive expansion ourselves from an explicit
    // chevron (oMLX-style), which also matches the row's other affordances.
    @State private var expandedSettings: Set<String> = []

    /// Models tab sub-filters by capability. "Chat" mirrors the Chat picker exactly (the
    /// backend's `chattable` verdict); the other tabs are the non-chat kinds the backend
    /// classifies — image / video / audio (ASR) / embedding.
    private enum ModelKindTab: String, CaseIterable, Identifiable {
        case all = "All", chat = "Chat", image = "Image", video = "Video"
        case audio = "Audio", embedding = "Embedding", draft = "Draft"
        var id: String { rawValue }
    }

    private var filteredModels: [ModelDTO] {
        controller.models.filter { matches(kindTab, $0) }
    }

    private func matches(_ tab: ModelKindTab, _ model: ModelDTO) -> Bool {
        switch tab {
        case .all: return true
        case .image: return model.type == "image"
        case .video: return model.type == "video"
        case .audio: return model.type == "audio"
        case .embedding: return model.type == "embedding"
        case .draft: return model.type == "draft"
        // The Chat tab is exactly what the Chat picker offers — the backend's own `chattable`
        // verdict, not a locally-maintained type list that drifts from it (this tab used to say
        // "anything but embedding", which let video and ASR checkpoints in).
        case .chat: return isChatLoadable(model)
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text("Models").font(.title2).bold()
                Spacer()
                Button { Task { await controller.refresh() } } label: {
                    Image(systemName: "arrow.clockwise")
                }
            }
            .padding()

            if let err = controller.modelActionError {
                HStack(alignment: .top, spacing: 8) {
                    Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.yellow)
                    Text(err).font(.callout)
                    Spacer()
                    Button("Dismiss") { controller.modelActionError = nil }
                        .buttonStyle(.plain).foregroundStyle(.secondary)
                }
                .padding(10)
                .background(Color.yellow.opacity(0.12))
                .clipShape(RoundedRectangle(cornerRadius: 8))
                .padding(.horizontal).padding(.bottom, 8)
            }

            if !controller.reachable {
                ContentUnavailableView(
                    "Backend not reachable",
                    systemImage: "bolt.slash",
                    description: Text(controller.status?.omlx.detail ?? "Start the backend (make run).")
                )
            } else if controller.models.isEmpty {
                ContentUnavailableView(
                    "No models",
                    systemImage: "tray",
                    description: Text("Fetch one from the Downloads tab, or drop weights in the models dir.")
                )
            } else {
                // Sub-tabs by capability (S3.2d). "Chat" is llm+vlm+unknown (anything
                // loadable in the Chat picker); image/video/embedding are their own tabs.
                Picker("", selection: $kindTab) {
                    ForEach(ModelKindTab.allCases) { Text($0.rawValue).tag($0) }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .padding(.horizontal).padding(.bottom, 8)

                List(filteredModels) { model in
                  VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(spacing: 6) {
                                Text(model.id)
                                Button {
                                    NSPasteboard.general.clearContents()
                                    NSPasteboard.general.setString(model.id, forType: .string)
                                    copiedID = model.id
                                    Task {
                                        try? await Task.sleep(nanoseconds: 1_200_000_000)
                                        if copiedID == model.id { copiedID = nil }
                                    }
                                } label: {
                                    Image(systemName: copiedID == model.id
                                        ? "checkmark.circle.fill" : "doc.on.doc")
                                }
                                    .buttonStyle(.borderless)
                                    .foregroundStyle(copiedID == model.id ? Color.green : Color.secondary)
                                    .help(copiedID == model.id ? "Copied!" : "Copy model name")
                            }
                            // kind + on-disk size (the actionable facts). Provenance is
                            // shown only for cached models, where it explains the origin.
                            Text(subtitle(model)).font(.caption).foregroundStyle(.secondary)
                        }
                        Spacer()
                        if model.id == controller.defaultModel {
                            Label("default", systemImage: "star.fill")
                                .labelStyle(.titleAndIcon)
                                .font(.caption2).foregroundStyle(.yellow)
                        }
                        if model.loaded {
                            badge("loaded", .green)
                        } else if controller.progress.loading == model.id {
                            badge("loading", .orange)
                        }
                        if model.id == controller.selectedModel {
                            Image(systemName: "checkmark.circle.fill").foregroundStyle(.blue)
                                .help("Active in Chat")
                        }
                        // Load only chat-capable models, but a loaded model is always
                        // unloadable so its memory can be freed regardless of kind.
                        if controller.busyModel == model.id || controller.progress.loading == model.id {
                            ProgressView().controlSize(.small)
                        } else {
                            Button(model.loaded ? "Unload" : "Load") {
                                Task {
                                    if model.loaded {
                                        await controller.unload(model.id)
                                    } else {
                                        await controller.load(model.id)
                                    }
                                }
                            }
                            .disabled(!isChatLoadable(model) && !model.loaded)
                        }
                        // "Default" persists the model the Chat tab starts on, and switches
                        // the current session to it too. The reverse never happens: the Chat
                        // picker only changes the session, never the persisted default. The
                        // default now lives on the backend so Telegram uses it as well.
                        Button("Default") {
                            Task { await controller.setDefaultModel(model.id) }
                        }
                        .disabled(!isChatLoadable(model) || model.id == controller.defaultModel)
                        // Expand the per-model generation settings (oMLX-style chevron). Chat
                        // models only — sampler settings don't apply to image/video/embedding.
                        if isChatLoadable(model) {
                            Button {
                                if expandedSettings.contains(model.id) {
                                    expandedSettings.remove(model.id)
                                } else {
                                    expandedSettings.insert(model.id)
                                }
                            } label: {
                                Image(systemName: expandedSettings.contains(model.id)
                                    ? "chevron.down" : "chevron.right")
                            }
                            .buttonStyle(.borderless).foregroundStyle(.secondary)
                            .help("Generation settings")
                        }
                        // Delete from disk (local models only; cached entries are shared).
                        Button(role: .destructive) { pendingDelete = model } label: {
                            Image(systemName: "trash")
                        }
                        .buttonStyle(.borderless).foregroundStyle(.red)
                        .disabled(model.source == "hf_cache")
                        .help(model.source == "hf_cache"
                            ? "Cached models are shared — remove with hf cache tools"
                            : "Delete this model from disk")
                    }
                    if isChatLoadable(model) && expandedSettings.contains(model.id) {
                        ModelSettingsView(modelID: model.id).padding(.top, 4)
                    }
                  }
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        .confirmationDialog(
            "Delete \(pendingDelete?.id ?? "")?",
            isPresented: Binding(get: { pendingDelete != nil },
                                 set: { if !$0 { pendingDelete = nil } }),
            presenting: pendingDelete
        ) { model in
            Button("Delete from disk", role: .destructive) {
                Task { await controller.delete(model.id) }
            }
            Button("Cancel", role: .cancel) {}
        } message: { model in
            Text("Removes \(model.id) and its files from your model directory. "
                + "This can't be undone.")
        }
        // Loads announce themselves, but a checkpoint that appeared on disk doesn't.
        .task { await controller.refresh() }
    }

    private func badge(_ text: String, _ color: Color) -> some View {
        Text(text)
            .font(.caption)
            .padding(.horizontal, 6).padding(.vertical, 2)
            .background(color.opacity(0.2))
            .clipShape(Capsule())
    }

    /// Chat works for text LLMs (mlx-lm) and vision-language / omni models (mlx-vlm).
    /// Embedding / text-encoder models aren't generative, so Load/Use are disabled for
    /// them. Unknown types (e.g. an omlx model_type) are allowed — the backend stays the
    /// source of truth and reports any real error.
    /// Whether this model can be loaded as a chat model — the backend's verdict, shared with the
    /// Chat picker and the Telegram picker. nil (older backend) fails open.
    private func isChatLoadable(_ model: ModelDTO) -> Bool {
        model.chattable != false
    }

    /// Kind + on-disk size, e.g. "llm · 31.7 GB". Provenance is appended only for cached
    /// models ("HuggingFace cache"), where it explains why a model the user didn't place
    /// in their dir shows up; "models directory" was noise on every local row.
    private func subtitle(_ model: ModelDTO) -> String {
        var parts: [String] = []
        if let type = model.type {
            parts.append(isChatLoadable(model) ? type : "\(type) · not a chat model")
        }
        if let bytes = model.sizeBytes, bytes > 0 {
            parts.append(ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .file))
        }
        if model.source == "hf_cache" { parts.append("HuggingFace cache") }
        return parts.joined(separator: " · ")
    }
}

/// A small editor for one model's saved generation overrides (temperature/top_p/top_k/
/// max_tokens). Empty fields = unset (the global default applies). Save sends the full set as
/// a replace, so blanking a field and saving clears it. Loaded lazily when the row expands.
struct ModelSettingsView: View {
    @EnvironmentObject var controller: BackendController
    let modelID: String
    @State private var temperature = ""
    @State private var topP = ""
    @State private var topK = ""
    @State private var maxTokens = ""
    @State private var type = "auto"
    @State private var thinking = "auto"
    @State private var effort = "auto"
    @State private var draft = "none"
    @State private var saving = false
    @State private var error: String?
    /// What this model's chat template understands (backend-read). nil until loaded, and on an
    /// older backend that can't tell — see `showThinking` / `effortChoices` for the fallback.
    @State private var capabilities: ModelSettingsDTO.TemplateCapabilities?

    // "auto" = trust detection; the rest force the loader (fixes a misdetected checkpoint, e.g. a
    // model wrongly seen as VLM that crashes the mlx-vlm loader — force it to load as a plain LLM).
    private static let typeChoices = ["auto", "llm", "vlm", "image", "video", "embedding", "audio", "draft"]
    // Maps to the chat template's enable_thinking variable (Qwen3.x): "off" makes the model
    // answer directly instead of streaming untagged reasoning; "auto" leaves the template's
    // default.
    private static let thinkingChoices = ["auto", "on", "off"]

    /// Shown only for templates that read `enable_thinking`. A backend too old to report
    /// capabilities still gets the picker: the variable is inert on templates that ignore it,
    /// so the old always-on behaviour is the safe fallback.
    private var showThinking: Bool { capabilities?.thinking ?? true }

    /// The values this model's template accepts, straight from the checkpoint — empty hides the
    /// picker. Never guessed locally: Qwen3.8 takes low/medium/xhigh and *raises* on "high",
    /// which would kill the turn mid-render, and gpt-oss takes low/medium/high.
    private var effortChoices: [String] { capabilities?.effort ?? [] }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            WrapRow(spacing: 8, rowSpacing: 8) {
                VStack(alignment: .leading, spacing: 1) {
                    Text("Type").font(.caption2).foregroundStyle(.secondary)
                    Picker("", selection: $type) {
                        ForEach(Self.typeChoices, id: \.self) { Text($0).tag($0) }
                    }
                    .labelsHidden().frame(width: 96)
                    .help("Force how this model loads instead of auto-detecting its kind")
                }
                if showThinking {
                    VStack(alignment: .leading, spacing: 1) {
                        Text("Thinking").font(.caption2).foregroundStyle(.secondary)
                        Picker("", selection: $thinking) {
                            ForEach(Self.thinkingChoices, id: \.self) { Text($0).tag($0) }
                        }
                        .labelsHidden().frame(width: 82)
                        .help("Enable/disable the model's reasoning via its chat template "
                              + "(enable_thinking)")
                    }
                }
                if !effortChoices.isEmpty {
                    VStack(alignment: .leading, spacing: 1) {
                        Text("Effort").font(.caption2).foregroundStyle(.secondary)
                        Picker("", selection: $effort) {
                            Text("auto").tag("auto")
                            ForEach(effortChoices, id: \.self) { Text($0).tag($0) }
                        }
                        .labelsHidden().frame(width: 90)
                        // Greyed out rather than hidden when thinking is off: the setting is
                        // still saved, it just has nothing to act on until reasoning is back on.
                        .disabled(thinking == "off")
                        .help("How hard this model thinks before answering (reasoning_effort). "
                              + "Only applies while thinking is on.")
                    }
                }
                field("Temperature", $temperature)
                field("Top-p", $topP)
                field("Top-k", $topK)
                field("Max tokens", $maxTokens)
                // Speculative decoding: pair this model with a drafter checkpoint (kind "draft",
                // e.g. an …-MTP repo split off the same base model). Shown only when one exists.
                if !draftChoices.isEmpty {
                    VStack(alignment: .leading, spacing: 1) {
                        Text("Draft").font(.caption2).foregroundStyle(.secondary)
                        Picker("", selection: $draft) {
                            Text("none").tag("none")
                            ForEach(draftChoices, id: \.self) { Text($0).tag($0) }
                        }
                        // Fixed, not maxWidth: in a wrapping row a flexible width would still be
                        // the first thing squeezed; the picker truncates long repo ids anyway.
                        .labelsHidden().frame(width: 220)
                        .help("Decode with this speculative drafter (MTP) — faster output, "
                              + "same quality. Reload the model after changing it.")
                    }
                }
            }
            // Actions pinned to the trailing edge (macOS convention) so they stay put no matter
            // how the fields above wrap; status reads from the left, away from the buttons.
            HStack(spacing: 8) {
                if let error { Text(error).foregroundStyle(.red) }
                if saving { ProgressView().controlSize(.small) }
                Spacer(minLength: 8)
                Button("Clear") {
                    // Clears the sampler overrides; the type override is left as-is (set it to
                    // "auto" in the picker to drop it).
                    temperature = ""; topP = ""; topK = ""; maxTokens = ""
                    Task { await save() }
                }.disabled(saving)
                Button("Save") { Task { await save() } }.disabled(saving)
            }
        }
        .textFieldStyle(.roundedBorder)
        .task { await load() }
    }

    /// Discovered drafter checkpoints (kind "draft") — the only valid Draft picker entries.
    private var draftChoices: [String] {
        controller.models.filter { $0.type == "draft" }.map(\.id)
    }

    private func field(_ label: String, _ binding: Binding<String>) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(label).font(.caption2).foregroundStyle(.secondary)
            TextField("—", text: binding).frame(width: 78)
        }
    }

    private func load() async {
        guard let dto = try? await controller.client.modelSettings(modelID) else { return }
        capabilities = dto.capabilities
        let s = dto.settings
        temperature = s.temperature.map { String($0) } ?? ""
        topP = s.topP.map { String($0) } ?? ""
        topK = s.topK.map { String($0) } ?? ""
        maxTokens = s.maxTokens.map { String($0) } ?? ""
        type = s.type ?? "auto"
        draft = s.draft ?? "none"
        switch s.chatTemplateKwargs?.enableThinking {
        case .some(true): thinking = "on"
        case .some(false): thinking = "off"
        case .none: thinking = "auto"
        }
        effort = s.chatTemplateKwargs?.reasoningEffort ?? "auto"
    }

    private func save() async {
        saving = true
        defer { saving = false }
        var body: [String: Any] = [:]
        if let v = Double(temperature) { body["temperature"] = v }
        if let v = Double(topP) { body["top_p"] = v }
        if let v = Int(topK) { body["top_k"] = v }
        if let v = Int(maxTokens) { body["max_tokens"] = v }
        if type != "auto" { body["type"] = type }  // "auto" omits it → clears the override
        if draft != "none" { body["draft"] = draft }  // "none" omits it → plain decoding
        // Both reasoning knobs live in one dict the backend replaces wholesale, so they're
        // assembled together: "auto" omits a key → that template default applies again.
        var templateKwargs: [String: Any] = [:]
        if thinking != "auto" { templateKwargs["enable_thinking"] = thinking == "on" }
        if effort != "auto" { templateKwargs["reasoning_effort"] = effort }
        if !templateKwargs.isEmpty { body["chat_template_kwargs"] = templateKwargs }
        do {
            try await controller.client.setModelSettings(modelID, body)
            error = nil
        } catch {
            self.error = "save failed"
        }
    }
}

/// Lays children out left-to-right, wrapping to a new line when the next one doesn't fit.
///
/// The settings row is up to eight controls wide (~800pt) but the default window leaves it ~580pt,
/// and an HStack resolves that by squeezing whichever child is flexible — the Draft picker collapsed
/// to a sliver of vertical letters. Wrapping keeps every control at its readable width and still
/// uses the full row when the window is wide.
private struct WrapRow: Layout {
    var spacing: CGFloat
    var rowSpacing: CGFloat

    private struct Row {
        var indices: [Int] = []
        var width: CGFloat = 0
        var height: CGFloat = 0
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout Void) -> CGSize {
        let rows = rows(in: proposal.width ?? .infinity, subviews: subviews)
        let height = rows.reduce(0) { $0 + $1.height }
            + rowSpacing * CGFloat(max(0, rows.count - 1))
        return CGSize(width: rows.map(\.width).max() ?? 0, height: height)
    }

    func placeSubviews(
        in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout Void
    ) {
        var y = bounds.minY
        for row in rows(in: bounds.width, subviews: subviews) {
            var x = bounds.minX
            for index in row.indices {
                let size = subviews[index].sizeThatFits(.unspecified)
                subviews[index].place(
                    at: CGPoint(x: x, y: y), anchor: .topLeading, proposal: ProposedViewSize(size))
                x += size.width + spacing
            }
            y += row.height + rowSpacing
        }
    }

    private func rows(in maxWidth: CGFloat, subviews: Subviews) -> [Row] {
        var rows: [Row] = []
        var row = Row()
        for index in subviews.indices {
            let size = subviews[index].sizeThatFits(.unspecified)
            let width = row.indices.isEmpty ? size.width : row.width + spacing + size.width
            if !row.indices.isEmpty, width > maxWidth {
                rows.append(row)
                row = Row(indices: [index], width: size.width, height: size.height)
            } else {
                row.indices.append(index)
                row.width = width
                row.height = max(row.height, size.height)
            }
        }
        if !row.indices.isEmpty { rows.append(row) }
        return rows
    }
}
