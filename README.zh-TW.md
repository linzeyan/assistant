# Assistant

[English](README.md) | 正體中文

**你自己的 AI 助理，整個跑在你的 Mac 上。**

Assistant 把 Apple Silicon Mac 變成一台私人、功能完整的 AI 工作站：原生 macOS app，回覆即時串流；
agent 能在你的電腦上真的*動手做事*（經過你核准）；有長期記憶、skill，還能產生圖片、看圖、處理語音和產生影片——
全部用本機的 [MLX](https://github.com/ml-explore/mlx) 模型。
**不用雲端、不用帳號、不用 API key。你的對話不會離開你的 Mac。**

```
   macOS app    ─┐
   Telegram     ─┼─▶  local backend  ─▶  local models (MLX, on-device)
   Claude Code  ─┘
```

---

## 跟別的有什麼不同

- **真正在本機** — 推論透過 MLX 在裝置上跑；後端預設只聽 loopback。在飛機上也能用。
- **是 agent，不只是聊天機器人** — 一個「思考 → 工具 → 觀察」的迴圈，會讀、寫、編輯檔案，執行 shell
  指令，搜尋程式碼和網路，呼叫媒體工具。每個會改變東西的動作執行前都會跳出**核准／拒絕**列——主控權在你，
  也可以用 allow／deny／ask 規則預先放行安全的工具、擋掉危險的工具。
- **能當 Claude Code 的後端** — 後端提供 Anthropic `/v1/messages` 和 OpenAI `/v1/chat/completions`
  API，Claude Code 和其他寫程式的 agent 可以拿你的本機模型當後端。見[下方](#當-claude-code-的後端)。
- **記得你** — 以檔案為基礎的長期記憶，agent 每一輪都會寫入和回想；裝了 embeddings 擴充後可以語意搜尋。
- **教得會** — 放進 `SKILL.md` 就是一個 skill，agent 會找到、使用，甚至自己寫新的（要經過核准）。
- **多模態** — 產生圖片（FLUX）和影片（Wan／LTX）、看圖、語音轉文字和文字轉語音。每一種都是選配，
  沒裝也不會壞。
- **放進口袋** — 選配的 Telegram gateway 把同一個 agent 帶到手機上（包括語音訊息：說話進、語音回）。
- **耐用** — 長對話自動壓縮，prompt 前綴做 KV cache 讓下一輪更快，對話重開也還在，app 會監看後端、掛了就重啟。

---

## 開始使用

你需要一台 **Apple Silicon（M 系列）、macOS 14 以上的 Mac**。

**方法 A — 安裝 app**：`brew install --cask linzeyan/tools/assistant`，或從 [Releases](../../releases) 下載 `Assistant.app`。第一次開啟會出現
**Setup** 畫面，把後端需要的東西裝進一個獨立環境——不用自己設定 Python。

**方法 B — 從原始碼建置**（需要 [uv](https://docs.astral.sh/uv/) 和 Xcode Command Line Tools）：

```sh
make setup-mlx     # backend + native MLX inference — enough to chat
make app-run       # build + launch the macOS app (auto-starts the backend)
```

接著下載模型：打開 app 的 **Downloads** 分頁，從 Hugging Face 抓一個 MLX 模型（例如
`mlx-community/Qwen3-Coder-30B-A3B-Instruct-8bit`），在 **Chat** 分頁選它。就這樣。

---

## 使用 app

| 分頁 | 做什麼 |
|-----|--------------|
| **Chat** | 選模型、開始聊。回覆即時串流；推理過程和工具呼叫預設收合。產生的圖片、影片直接在對話裡預覽。會改變東西的工具會跳出**核准／拒絕**。對話會保存——從 **Conversations** 彈出視窗重新打開。 |
| **Models** | 看找到的模型，載入／卸載／切換目前使用的模型（LRU 池控制記憶體），調整每個模型的取樣參數，刪除權重。 |
| **Downloads** | 用 repo id 從 Hugging Face 下載模型，即時顯示進度。 |
| **Skills** | 瀏覽、建立、編輯、匯入、重新載入 `SKILL.md` skill。內建的唯讀；你自己的可以編輯。 |
| **Memory** | 檢視、搜尋、新增、刪除長期記憶。 |
| **Settings** | 依用途分組——**Backend**（路徑、模型後端）、**Agent**（核准、工作目錄）、**Gateways**（Telegram token 與允許名單，存檔後就地重啟）、**Advanced**。 |
| **Status** | 後端連不連得到、目前的模型後端、執行環境檢查摘要。 |

後端連不到時，會出現離線橫幅和「重試」按鈕，直到恢復為止。

---

## 當 Claude Code 的後端

後端提供相容 Anthropic 的 `POST /v1/messages`（串流、非串流、工具都支援），所以 Claude Code
可以跑在你的本機模型上：

```sh
export ANTHROPIC_BASE_URL=http://127.0.0.1:9981
export ANTHROPIC_API_KEY=local          # any value; the local backend ignores it
export ANTHROPIC_MODEL=Qwen3-Coder-30B-A3B-Instruct-8bit
claude
```

模型名稱會模糊比對你的本機模型（短 id、檔名或子字串都行，不用加 `mlx-community/` 前綴）。
OpenAI 風格的用戶端也能用，走 `GET /v1/models` 和 `POST /v1/chat/completions`。

Claude Code 不認得本機模型的名稱，會假設 context 有 1M token，對話很長時還沒壓縮就先超過模型的上限。
請設成模型真正的上限，也就是模型 `config.json` 裡的 `max_position_embeddings`：

```sh
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=262144
```

提示：挑擅長呼叫工具的模型（Coder／Instruct 版本）。Models 分頁會用 ⚠️ 標出已知不擅長工具的模型。

---

## 讓它在 codebase 上自己做事（無人看管）

`drive/` 是一組小工具，讓 agent 在真正的 repository 上當你的手：每一行改動由你決定、寫進一份 *brief*，
模型負責放到正確位置、跑建置和測試，再回報結果。

```sh
cd drive
./check-anchors.py brief.md ~/git/project        # every anchor unique?
./drive.py --brief brief.md --workspace ~/git/project --thinking off --effort low
```

裡面有 driver、anchor 預檢、brief 範本、一支證明新測試在你弄壞程式時真的會失敗的腳本——更有用的是實測出來、
讓本機模型做這件事做得可靠的規則：brief 裡要寫什麼、為什麼 `--thinking off` 才是關鍵設定，以及一輪
看起來有進展、其實走錯的三種情況。`run-claude.sh` 改用 Anthropic API 上的 Claude，在 macOS 沙箱裡跑，並設花費上限。
見 **[drive/README.md](drive/README.md)**。

---

## 從手機跟它說話（Telegram）

在 **Settings → Gateways** 貼上 bot token 和允許的使用者名單（**預設拒絕**），按 *Save & (re)start*
——不用改設定檔。每個聊天有自己保存的 session；回覆用編輯同一則訊息的方式串流；需要核准的工具用內嵌按鈕詢問；
裝了 audio 擴充後，語音訊息會被轉成文字、回答，再用語音回覆。

---

## 選配擴充（多模態）

每一種都很大，只能在 Apple Silicon 上用，要自己選裝。打包好的 app：需要時從 **Setup** 畫面安裝。
從原始碼：

| 功能 | Make target | 底層 |
|---------|-------------|-----------|
| 產生圖片 | `make setup-images` | mflux (FLUX) |
| 文字產生影片 | `make setup-video` | mlx-video (Wan / LTX) |
| 看圖（vision） | `make setup-vlm` | mlx-vlm |
| 語音轉文字＋文字轉語音 | `make setup-audio` | mlx-audio |
| 語意記憶搜尋 | `make setup-embeddings` | mlx-embeddings |

`make install` 全部裝。沒裝的擴充會回報 *unavailable*——不會讓後端當掉。app 和 `make` 裝的都是
`uv.lock` 裡的版本，也就是發版前測過的那一組。

預設的聲音（Kokoro）只會說英文，需要 Python 3.11 或 3.12；app 預設用 3.12。要說別的語言，把 `tts_model`
設成會說那種語言的模型。

---

## 設定

日常設定在 app 的 **Settings** 分頁。底層的設定檔是 `~/.config/assistant/config.toml`；每個欄位也可以用
`ASSISTANT_` 開頭的環境變數設定（例如 `ASSISTANT_BACKEND_PORT=9000`）。

主要預設值：

| 欄位 | 預設 | 說明 |
|-------|---------|-------|
| `backend_host` / `backend_port` | `127.0.0.1` / `9981` | host 設成 `0.0.0.0` 會開放到區網；這需要 `ssl_certfile` 和 `ssl_keyfile`（沒有的話後端拒絕啟動），遠端用戶端還要 `api_token`。 |
| `model_backend` | `mlx` | 在同一個 process 裡原生推論；用 `omlx` 接外部伺服器；或用 `anthropic` 經 Anthropic API 跑 Claude（key 在 Settings ▸ Backend 設，或 `ASSISTANT_ANTHROPIC_API_KEY`）。 |
| `models_dir` / `download_dir` | `~/.local/share/assistant/models` | 下載的模型放在會被找到的地方。 |
| `approval_required` | `true` | 會改變東西的工具、寫入記憶、讀取工作目錄以外的檔案，以及打開不是你給的、也不是搜尋結果或讀過的網頁給的網址，都要人工核准。 |
| `approval_rules` | （無） | 依工具與資源設定 allow／deny／ask 萬用字元規則。符合的 deny 一定優先，其餘由最後一條符合的生效。含萬用字元的 allow 不適用於含有 `;`、`&`、`\|`、`<`、`>`、反引號、`$(` 或換行的 `bash` 指令，這種會改成詢問。像 `make *` 這樣的規則，等於讓 make 執行 Makefile 和參數裡寫的任何指令。 |
| `workspace_dir` | `~/.local/share/assistant/workspace` | 檔案與 shell 工具操作的地方（Telegram：`/cd`）。設成 `/` 或家目錄時拒絕寫入。 |

App 資料照 XDG 規範放在 `~/.local/share/assistant/`（`models/`、`skills/`、`memory/`、`sessions/`、
`images/`、`videos/`、`audio/`）。模型權重也會從 Hugging Face 快取找。

---

## 給開發者

```sh
make setup     # venv + dev deps only (light)
make test      # Python test suite — all model backends faked, no MLX install needed
make app-test  # Swift unit tests (swift-testing; local)
make app-package   # build + bundle + ad-hoc sign → dist/Assistant.app
make help      # every target
```

```
assistant/             Python backend (FastAPI)
  api/                 REST + SSE routes, OpenAI/Anthropic compat shims
  agent/               think→tool→observe loop, sessions, compaction, prompts
  models/              ModelService seam (mlx / omlx), engine pool, tool-call parsing
  tools/               self-registering agent tools + approval
  memory/              file-based / semantic memory providers
  gateway/             Telegram gateway
  setup/               preflight + managed-tool install
apps/assistant-mac/    native SwiftUI app (SwiftPM)
drive/                 drive the agent through a coding brief, unattended
tests/                 Python tests (faked backends)
```

`.app` 很薄——裡面沒有 Python。`make app-package` 會把後端 wheel 一起打包；第一次開啟時建立受管理的 venv
並安裝。ad-hoc 簽章不需要 Apple 帳號（第一次開啟：右鍵 → 打開）；要可散布的版本需要 Developer ID
（`CODESIGN_IDENTITY=… make app-package`，再 `make app-notarize`）。CI 會跑測試、建置 app，並在 `v*` tag
把 `Assistant.app.zip` 附到 Releases。

後端跑著時快速檢查 API。除了 `/v1/*` 以外，每個路由都需要後端啟動時寫出（只有擁有者可讀）的 client token：

```sh
AUTH="Authorization: Bearer $(cat ~/.local/share/assistant/client-token)"
curl -s http://127.0.0.1:9981/status -H "$AUTH" | python3 -m json.tool
curl -sN http://127.0.0.1:9981/chat -H "$AUTH" -H 'content-type: application/json' \
  -d '{"model":"<model-id>","message":"hello"}'      # SSE stream
```

## 贊助

贊助完全自願，不會解鎖任何功能。除了 Ko-fi，也可以用 [USDT 或 BTC](https://linzeyan.github.io/zh-tw/support/)。

<a href="https://ko-fi.com/C7A32D2NFU"><img height="36" src="https://storage.ko-fi.com/cdn/kofi6.png?v=6" alt="Buy Me a Coffee at ko-fi.com"></a>
