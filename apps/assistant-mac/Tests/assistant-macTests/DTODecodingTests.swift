import Foundation
import Testing

@testable import assistant_mac

/// The DTOs are the app↔backend contract. These lock the snake_case→camelCase mapping
/// and the tolerant decoders so a backend field rename is caught here, not at runtime.
struct DTODecodingTests {
    private func decode<T: Decodable>(_ type: T.Type, _ json: String) throws -> T {
        try JSONDecoder().decode(T.self, from: Data(json.utf8))
    }

    @Test func modelsDTOMapsSnakeCase() throws {
        let dto = try decode(
            ModelsDTO.self,
            """
            {"models":[{"id":"org/m","type":"llm","loaded":true,"source":"hf_cache",
             "size_bytes":1024,"weak_at_tools":true}],
             "reachable":true}
            """)
        #expect(dto.reachable)
        #expect(dto.models.count == 1)
        #expect(dto.models[0].id == "org/m")
        #expect(dto.models[0].source == "hf_cache")
        #expect(dto.models[0].sizeBytes == 1024)
        #expect(dto.models[0].weakAtTools == true)  // ⚠️ flag drives the picker marker
    }

    @Test func modelDTOToleratesMissingOptionals() throws {
        let dto = try decode(ModelDTO.self, #"{"id":"m","loaded":false}"#)
        #expect(dto.type == nil)
        #expect(dto.sizeBytes == nil)
        #expect(dto.loaded == false)
        #expect(dto.weakAtTools == nil)  // older backend without the field still decodes
    }

    @Test func configDTOMapsAllSnakeCaseKeys() throws {
        let dto = try decode(
            ConfigDTO.self,
            """
            {"models_dir":"/m","download_dir":"/d","extra_model_dirs":["/e"],"hf_cache":true,
             "backend_host":"127.0.0.1","backend_port":9981,"model_backend":"mlx",
             "max_output_tokens":8192,"max_tool_iters":16,"turn_timeout_s":300,"mem_ceiling_gb":110,
             "hf_hub_disable_xet":true,"hf_hub_download_timeout":120,"hf_download_max_workers":4,
             "config_path":"/c",
             "telegram_configured":true,"telegram_token_masked":"1234…wxyz",
             "telegram_allowed_users":[7,8],"telegram_running":true,"telegram_error":null,
             "anthropic_configured":true,"anthropic_api_key_masked":"sk-a…mnop",
             "anthropic_effort":"xhigh","anthropic_max_output_tokens":64000,"anthropic_installed":false}
            """)
        #expect(dto.modelsDir == "/m")
        #expect(dto.downloadDir == "/d")
        #expect(dto.extraModelDirs == ["/e"])
        #expect(dto.hfCache)
        #expect(dto.backendPort == 9981)
        #expect(dto.modelBackend == "mlx")
        #expect(dto.maxOutputTokens == 8192)
        #expect(dto.maxToolIters == 16)
        #expect(dto.turnTimeoutS == 300)
        #expect(dto.memCeilingGb == 110)
        #expect(dto.hfHubDisableXet)
        #expect(dto.hfHubDownloadTimeout == 120)
        #expect(dto.hfDownloadMaxWorkers == 4)
        #expect(dto.telegramConfigured)
        #expect(dto.telegramTokenMasked == "1234…wxyz")
        #expect(dto.telegramAllowedUsers == [7, 8])
        #expect(dto.telegramRunning)
        #expect(dto.telegramError == nil)
        #expect(dto.anthropicConfigured)
        #expect(dto.anthropicApiKeyMasked == "sk-a…mnop")
        #expect(dto.anthropicEffort == "xhigh")
        #expect(dto.anthropicMaxOutputTokens == 64000)
        #expect(!dto.anthropicInstalled)
    }

    @Test func gatewayAllowlistParsesCommaSeparatedIds() throws {
        #expect(SettingsScreen.parseAllowlist("12345, 67890") == [12345, 67890])
        #expect(SettingsScreen.parseAllowlist(" 7 ,bad, 9 ") == [7, 9])  // skips non-numeric
        #expect(SettingsScreen.parseAllowlist("") == [])
    }

    @Test func downloadDTOMapsProgressFields() throws {
        let dto = try decode(
            DownloadDTO.self,
            """
            {"repo_id":"org/m","status":"downloading","total_bytes":1000,
             "downloaded_bytes":250,"eta_seconds":12,"rate_bps":125.0,"error":null}
            """)
        #expect(dto.repoId == "org/m")
        #expect(dto.status == "downloading")
        #expect(dto.totalBytes == 1000)
        #expect(dto.downloadedBytes == 250)
        #expect(dto.etaSeconds == 12)
        #expect(dto.rateBps == 125.0)
        #expect(dto.fraction == 0.25)
        #expect(dto.isActive)
        #expect(!dto.isResumable)
    }

    @Test func downloadFractionTracksKnownTotalAndCapsAtOne() throws {
        // The screen shows a bar only while "downloading" (a queued item has no progress to show);
        // the bar tracks fraction, which must cap at 1 even if the backend ever over-reports.
        let active = try decode(
            DownloadDTO.self,
            #"{"repo_id":"org/m","status":"downloading","total_bytes":1000,"downloaded_bytes":250}"#)
        #expect(active.fraction == 0.25)

        let over = try decode(
            DownloadDTO.self,
            #"{"repo_id":"org/m","status":"downloading","total_bytes":1000,"downloaded_bytes":1100}"#)
        #expect(over.fraction == 1)
    }

    @Test func downloadDTOToleratesOverflowingETA() throws {
        // A stalled download's remaining/rate can overflow Int64. The backend now clamps it, but
        // the decoder must ALSO tolerate it so one bad number never corrupts the whole downloads
        // list (observed crash: "Number 61148359896027136000 is not representable in Swift").
        let dto = try decode(
            DownloadDTO.self,
            """
            {"repo_id":"org/m","status":"downloading","total_bytes":70000000000,
             "downloaded_bytes":59000000000,"eta_seconds":61148359896027136000,"error":null}
            """)
        #expect(dto.etaSeconds == nil)  // out-of-range → unknown, not a thrown decode error
        #expect(dto.downloadedBytes == 59000000000)
        #expect(dto.rateBps == nil)  // absent field tolerated
    }

    @Test func progressTextKeepsTailStableWhileDownloadingWithoutRate() throws {
        // A slow download's 10s-average rate dips to 0 while a shard is finalised. The line must NOT
        // collapse to a bare "… · 36%" (which reads as stalled/broken) — it keeps a steady marker.
        let noRate = try decode(
            DownloadDTO.self,
            #"{"repo_id":"m","status":"downloading","total_bytes":1000,"downloaded_bytes":360}"#)
        let line = DownloadsScreen.progressText(noRate)
        #expect(line.contains("36%"))
        #expect(line.hasSuffix("…"))  // steady liveness marker, no invented speed/ETA
        #expect(!line.contains("/s"))

        // With a real rate, speed + ETA show and the placeholder is gone.
        let withRate = try decode(
            DownloadDTO.self,
            """
            {"repo_id":"m","status":"downloading","total_bytes":1000,"downloaded_bytes":360,
             "rate_bps":1600000.0,"eta_seconds":400}
            """)
        let full = DownloadsScreen.progressText(withRate)
        #expect(full.contains("/s"))
        #expect(full.contains("ETA"))
        #expect(!full.contains("…"))
    }

    @Test func progressTextHasNoLivenessMarkerWhenNotDownloading() throws {
        // A queued/finished row never shows the downloading placeholder.
        let queued = try decode(
            DownloadDTO.self,
            #"{"repo_id":"m","status":"queued","total_bytes":1000,"downloaded_bytes":0}"#)
        #expect(!DownloadsScreen.progressText(queued).contains("…"))
    }

    @Test func chatEventMapsSessionId() throws {
        let event = try decode(ChatEvent.self, #"{"type":"session","session_id":"abc"}"#)
        #expect(event.type == "session")
        #expect(event.sessionId == "abc")
        #expect(event.content == nil)
    }

    @Test func statusDTONestedOmlx() throws {
        let dto = try decode(
            StatusDTO.self,
            """
            {"backend":"ok","model_backend":"mlx",
             "omlx":{"state":"local","detail":"ready","base_url":null,"reachable":true}}
            """)
        #expect(dto.modelBackend == "mlx")
        #expect(dto.omlx.state == "local")
        #expect(dto.omlx.baseURL == nil)
        #expect(dto.omlx.reachable)
    }

    @Test func sessionDetailTolerantMessageDecode() throws {
        // tool/system messages may carry non-string content; those become nil content
        // (role preserved) rather than failing the whole session load.
        let dto = try decode(
            SessionDetailDTO.self,
            """
            {"id":"s1","model":"m","title":"t","messages":[
              {"role":"user","content":"hi"},
              {"role":"assistant","content":"yo"},
              {"role":"tool","content":{"nested":1}}
            ]}
            """)
        #expect(dto.messages.count == 3)
        #expect(dto.messages[0].content == "hi")
        #expect(dto.messages[2].role == "tool")
        #expect(dto.messages[2].content == nil)  // non-string content tolerated → nil
    }

    @Test func modelSettingsDecodesTypeOverride() throws {
        // The per-model settings carry an optional forced-kind override alongside sampler params.
        let dto = try decode(
            ModelSettingsDTO.self,
            #"{"model":"m","settings":{"temperature":0.5,"top_k":40,"type":"llm"}}"#)
        #expect(dto.settings.type == "llm")
        #expect(dto.settings.temperature == 0.5)
        #expect(dto.settings.topK == 40)
    }

    @Test func modelSettingsTypeOverrideDefaultsNilWhenAbsent() throws {
        // No override saved → type is nil → the picker shows "auto" (detection).
        let dto = try decode(
            ModelSettingsDTO.self, #"{"model":"m","settings":{"temperature":0.2}}"#)
        #expect(dto.settings.type == nil)
    }

    @Test func modelSettingsDecodesThinkingTemplateKwarg() throws {
        // 2-B: chat_template_kwargs is a free dict on the backend; the GUI decodes only
        // enable_thinking (the Thinking picker). Unknown sibling keys must not break decoding.
        let dto = try decode(
            ModelSettingsDTO.self,
            #"{"model":"m","settings":{"chat_template_kwargs":{"enable_thinking":false,"custom":"x"}}}"#)
        #expect(dto.settings.chatTemplateKwargs?.enableThinking == false)
    }

    @Test func modelSettingsThinkingDefaultsNilWhenAbsent() throws {
        // Nothing saved → nil → the Thinking picker shows "auto" (template default).
        let dto = try decode(
            ModelSettingsDTO.self, #"{"model":"m","settings":{"temperature":0.2}}"#)
        #expect(dto.settings.chatTemplateKwargs == nil)
    }

    @Test func modelSettingsDecodesTemplateCapabilities() throws {
        // The pickers render from the backend's read of the checkpoint's chat template: Qwen3.8
        // accepts low/medium/xhigh and *raises* on anything else, so the value list can never be
        // a local guess.
        let dto = try decode(
            ModelSettingsDTO.self,
            #"{"model":"m","settings":{},"capabilities":{"thinking":true,"effort":["low","medium","xhigh"]}}"#)
        #expect(dto.capabilities?.thinking == true)
        #expect(dto.capabilities?.effort == ["low", "medium", "xhigh"])
    }

    @Test func modelSettingsCapabilitiesAbsentMeansUnknown() throws {
        // An older backend omits the field: nil ≠ "no knobs", so the Thinking picker still shows
        // (inert on templates that ignore it) while Effort — which can raise — stays hidden.
        let dto = try decode(ModelSettingsDTO.self, #"{"model":"m","settings":{}}"#)
        #expect(dto.capabilities == nil)
    }

    @Test func modelSettingsDecodesReasoningEffortTemplateKwarg() throws {
        let dto = try decode(
            ModelSettingsDTO.self,
            #"{"model":"m","settings":{"chat_template_kwargs":{"reasoning_effort":"xhigh"}}}"#)
        #expect(dto.settings.chatTemplateKwargs?.reasoningEffort == "xhigh")
        #expect(dto.settings.chatTemplateKwargs?.enableThinking == nil)
    }

    @Test func sessionSummaryMapsCountAndTimestamp() throws {
        let dto = try decode(
            SessionSummaryDTO.self,
            #"{"id":"s","title":"hello","model":"m","message_count":4,"last_accessed_at":1.5}"#)
        #expect(dto.messageCount == 4)
        #expect(abs(dto.lastAccessedAt - 1.5) < 0.0001)
    }
}
