import asyncio
from unittest.mock import AsyncMock, Mock

from assistant.gateway.approval import TelegramApprover, pending_key
from assistant.gateway.telegram import (
    TelegramGateway,
    _StreamEditor,
    _clip_caption,
    _clip_error,
    _progress_bar,
    _render_telegram_html,
    _weak_at_tools,
)
from assistant.models.types import ModelInfo
from assistant.tools.base import Tool


async def _noop(args, ctx):
    return None


_APPROVAL_TOOL = Tool("write_file", "", {}, _noop, needs_approval=True)
_SAFE_TOOL = Tool("read_file", "", {}, _noop, needs_approval=False)


class _FakeModels:
    def __init__(self, models):
        self._models = models

    async def list_models(self):
        return self._models


class _FakeAudio:
    def __init__(self, available=True, transcript="hello there"):
        self._available = available
        self._transcript = transcript
        self.spoken: list[str] = []

    def available(self):
        return self._available

    async def transcribe(self, path):
        return self._transcript

    async def speak(self, text):
        self.spoken.append(text)
        import pathlib
        import tempfile

        p = pathlib.Path(tempfile.gettempdir()) / "fake_tts.wav"
        p.write_bytes(b"RIFF")  # a real file so _send_voice_reply can open() it
        return p


class _FakeVideo:
    def __init__(self, available=True, checkpoint=None):
        self._available = available
        self._checkpoint = checkpoint
        self.set_to = "UNSET"
        self.resolution = "360p"
        self.steps = None

    def available(self):
        return self._available

    @property
    def checkpoint(self):
        return self._checkpoint

    def set_checkpoint(self, p):
        self._checkpoint = p
        self.set_to = p

    def set_resolution(self, name):
        self.resolution = name

    def set_steps(self, steps):
        self.steps = steps


class _FakeImages:
    def __init__(self, available=True):
        self._available = available
        self.model = "schnell"
        self._w, self._h = 1024, 1024
        self.steps = None

    def available(self):
        return self._available

    def set_model(self, name):
        self.model = name

    @property
    def size(self):
        return (self._w, self._h)

    def set_size(self, name):
        if name in ("512", "768", "1024"):
            self._w = self._h = int(name)

    def set_steps(self, steps):
        self.steps = steps


class _FakeFusion:
    def __init__(self):
        self._enabled = False
        self._panel: list[str] = []
        self._judge = None

    @property
    def config(self):
        return {"enabled": self._enabled, "panel": list(self._panel), "judge": self._judge}

    def configure(self, *, enabled=None, panel=None, judge=None):
        if enabled is not None:
            self._enabled = enabled
        if panel is not None:
            self._panel = list(panel)
        if judge is not None:
            self._judge = judge or None  # "" clears
        return self.config


def _gateway(
    allowed=None, models=None, default=None, audio=None, video=None, images=None,
    fusion=None, model_dirs=None, download_manager=None, media_inbox=None
) -> TelegramGateway:
    return TelegramGateway(
        token="x",
        allowed_users=allowed or [],
        agent=None,
        sessions=None,
        model_service=_FakeModels(models or []),
        default_model=default,
        audio=audio,
        video=video,
        images=images,
        fusion=fusion,
        model_dirs=model_dirs,
        download_manager=download_manager,
        media_inbox=media_inbox,
    )


def _make_mlx_video_ckpt(d):
    import json

    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({"model_type": "ti2v"}))
    for f in ("vae.safetensors", "t5_encoder.safetensors", "model.safetensors"):
        (d / f).write_bytes(b"\x00")
    return d


# --- allowlist (deny by default) ---


def test_is_allowed_deny_by_default():
    assert _gateway(allowed=[]).is_allowed(123) is False


def test_is_allowed_member():
    assert _gateway(allowed=[123]).is_allowed(123) is True


# --- model selection ---


async def test_pick_model_none_when_no_models():
    assert await _gateway(models=[]).pick_model() is None


async def test_pick_model_prefers_default():
    models = [ModelInfo("a", type="llm"), ModelInfo("b", type="llm")]
    assert await _gateway(models=models, default="b").pick_model() == "b"


async def test_pick_model_prefers_loaded():
    models = [ModelInfo("a", type="llm", loaded=False), ModelInfo("b", type="llm", loaded=True)]
    assert await _gateway(models=models).pick_model() == "b"


async def test_pick_model_first_fallback():
    models = [ModelInfo("a", type="llm"), ModelInfo("b", type="llm")]
    assert await _gateway(models=models).pick_model() == "a"


async def test_pick_model_skips_non_chat_models():
    # A video model in the catalog must never be auto-selected — loading it as a chat
    # model dies with "No safetensors found". This was the real Telegram failure: a Wan
    # video model fail-classified as "llm" got picked, so even "test" crashed.
    models = [ModelInfo("Wan2.2-S2V-14B", type="video"), ModelInfo("qwen", type="llm")]
    assert await _gateway(models=models).pick_model() == "qwen"


async def test_pick_model_none_when_only_non_chat_models():
    models = [ModelInfo("Wan2.2-S2V-14B", type="video"), ModelInfo("bge", type="embedding")]
    assert await _gateway(models=models).pick_model() is None


# --- per-chat model picker (/models inline keyboard) ---


async def test_pick_model_selected_overrides_default():
    models = [ModelInfo("a", type="llm"), ModelInfo("b", type="llm")]
    gw = _gateway(models=models, default="a")
    gw._selected_model[42] = "b"
    assert await gw.pick_model(42) == "b"  # this chat's pick wins over the default
    assert await gw.pick_model(99) == "a"  # a different chat still gets the default


async def test_pick_model_prefers_backend_default_store(tmp_path):
    # WHY: the GUI "Default" now persists to a backend store; Telegram must read THAT (not the
    # construction-time config snapshot) so both entries agree on the default model.
    from assistant.models.default_store import DefaultModelStore

    models = [ModelInfo("a", type="llm"), ModelInfo("b", type="llm")]
    gw = _gateway(models=models, default="a")  # config default = "a"
    store = DefaultModelStore(tmp_path / "d.json", seed=None)
    store.set("b")
    gw._default_store = store
    assert await gw.pick_model() == "b"  # backend store wins over config "a"


async def test_pick_model_stale_selection_falls_back():
    # A pick that's since been deleted must not be returned — fall back to normal order.
    gw = _gateway(models=[ModelInfo("a", type="llm")], default="a")
    gw._selected_model[42] = "gone"
    assert await gw.pick_model(42) == "a"


async def test_models_tap_picks_the_model_shown_even_after_the_catalog_changes():
    # A model loaded/unloaded between opening /models and tapping shifts the list; the tap must
    # still pick the model whose button was tapped, and a long local-path id must still fit
    # Telegram's 64-byte callback_data cap.
    long_id = "/Users/someone/models/" + "x" * 80
    gw = _gateway(allowed=[1], models=[ModelInfo("a", type="llm"), ModelInfo(long_id, type="llm")])
    update = Mock()
    update.effective_user.id = 1
    update.effective_chat.id = 42
    update.message.reply_text = AsyncMock()
    await gw._on_models(update, Mock())
    markup = update.message.reply_text.await_args.kwargs["reply_markup"]
    buttons = [b for row in markup.inline_keyboard for b in row]
    assert all(len(b.callback_data.encode()) <= 64 for b in buttons)
    tapped = next(b for b in buttons if long_id in b.text)

    gw._models = _FakeModels(  # a newly loaded model lands ahead of it: every position shifts
        [ModelInfo("new", type="llm"), ModelInfo("a", type="llm"), ModelInfo(long_id, type="llm")]
    )
    query = Mock()
    query.data = tapped.callback_data
    query.message.chat.id = 42
    query.edit_message_text = AsyncMock()
    await gw._apply_model_choice(query)
    assert gw._selected_model[42] == long_id


async def test_apply_model_choice_handles_a_model_that_went_away():
    gw = _gateway(models=[ModelInfo("a", type="llm")])
    query = Mock()
    query.data = "model:0123456789abcdef"  # digest of a model no longer in the catalog
    query.message.chat.id = 42
    query.edit_message_text = AsyncMock()
    await gw._apply_model_choice(query)
    assert 42 not in gw._selected_model  # nothing recorded
    assert "no longer available" in query.edit_message_text.await_args.args[0]


# --- Telegram HTML rendering (think collapse + markdown subset, N30) ---


def test_render_collapses_think_into_blockquote():
    out = _render_telegram_html("<think>reasoning here</think>the answer")
    assert "<blockquote expandable>reasoning here</blockquote>" in out
    assert out.rstrip().endswith("the answer")


def test_render_handles_orphan_think():
    # Qwen3.x templates inject the opener, so the stream often starts mid-think.
    out = _render_telegram_html("just reasoning</think>final answer")
    assert out.startswith("<blockquote expandable>just reasoning</blockquote>")
    assert "final answer" in out


def test_render_code_fence_becomes_pre_and_escapes():
    out = _render_telegram_html("```go\nif a < b && c > d {}\n```")
    assert "<pre>" in out and "</pre>" in out
    assert "&lt;" in out and "&gt;" in out and "&amp;" in out  # escaped inside <pre>


def test_render_headings_and_bold():
    out = _render_telegram_html("### Title\nsome **bold** text")
    assert "<b>Title</b>" in out and "<b>bold</b>" in out


def test_render_escapes_stray_angle_brackets():
    # A bare < in prose must be escaped or Telegram rejects the whole message.
    out = _render_telegram_html("compare a < b")
    assert "&lt;" in out and "<blockquote" not in out


def test_video_catalog_lists_only_loadable_checkpoints(tmp_path):
    # The /video picker offers a converted-MLX checkpoint but NOT a raw HF Wan dir (model_type
    # ti2v yet no vae/t5_encoder) — that would classify as video but fail at generation time.
    import json

    _make_mlx_video_ckpt(tmp_path / "Wan2.2-TI2V-5B-mlx")
    raw = tmp_path / "Wan2.2-TI2V-5B"
    raw.mkdir()
    (raw / "config.json").write_text(json.dumps({"model_type": "ti2v"}))
    (raw / "diffusion_pytorch_model-00001.safetensors").write_bytes(b"\x00")
    gw = _gateway(video=_FakeVideo(), model_dirs=[tmp_path])
    assert [m.id for m in gw._video_catalog()] == ["Wan2.2-TI2V-5B-mlx"]


async def test_apply_video_choice_points_backend_at_checkpoint(tmp_path):
    ckpt = _make_mlx_video_ckpt(tmp_path / "Wan-mlx")
    video = _FakeVideo()
    gw = _gateway(video=video, model_dirs=[tmp_path])
    query = Mock()
    query.data = "vchk:0"
    query.edit_message_text = AsyncMock()
    await gw._apply_video_choice(query)
    assert video.set_to == ckpt  # backend now points at the chosen checkpoint
    query.edit_message_text.assert_awaited()


async def test_apply_video_choice_handles_stale_index(tmp_path):
    video = _FakeVideo()
    gw = _gateway(video=video, model_dirs=[tmp_path])  # empty dir → no checkpoints
    query = Mock()
    query.data = "vchk:0"
    query.edit_message_text = AsyncMock()
    await gw._apply_video_choice(query)
    assert video.set_to == "UNSET"  # nothing applied
    query.edit_message_text.assert_awaited_with("That video model is no longer available.")


async def test_apply_image_choice_sets_backend_model():
    images = _FakeImages()
    gw = _gateway(images=images)
    query = Mock()
    query.data = "imodel:dev"
    query.edit_message_reply_markup = AsyncMock()
    await gw._apply_image_choice(query)
    assert images.model == "dev"  # /image picker switched the alias
    query.edit_message_reply_markup.assert_awaited()


async def test_image_choices_include_disk_models_and_select_path(tmp_path):
    # A component-layout mlx-gen checkpoint under a scanned model dir is offered alongside the
    # mflux aliases; picking it points the backend at the on-disk path (which routes to mlxgen).
    model = tmp_path / "z-image-turbo-8bit"
    for comp in ("transformer", "vae"):
        (model / comp).mkdir(parents=True)
        (model / comp / "0.safetensors").write_bytes(b"\x00" * 16)
    images = _FakeImages()
    gw = _gateway(images=images, model_dirs=[str(tmp_path)])
    tokens = {t: v for t, _, v in gw._image_choices()}
    assert "schnell" not in tokens and "dev" not in tokens  # mflux aliases removed
    assert tokens["z-image-turbo-8bit"] == str(model)  # only on-disk checkpoints are offered

    query = Mock()
    query.data = "imodel:z-image-turbo-8bit"
    query.edit_message_reply_markup = AsyncMock()
    await gw._apply_image_choice(query)
    assert images.model == str(model)  # backend now points at the disk path


async def test_apply_imageset_choice_sets_size_and_steps():
    images = _FakeImages()
    gw = _gateway(images=images)
    query = Mock()
    query.edit_message_reply_markup = AsyncMock()
    query.data = "isize:768"
    await gw._apply_imageset_choice(query)
    assert images.size == (768, 768)
    query.data = "isteps:8"
    await gw._apply_imageset_choice(query)
    assert images.steps == 8
    query.data = "isteps:0"  # "Default steps" → clear
    await gw._apply_imageset_choice(query)
    assert images.steps is None


def test_help_html_lists_commands_and_escapes():
    out = _gateway()._help_html("mlx/Qwen-7B", "/home/<x>")
    for cmd in ("/models", "/fusion", "/image", "/imageset", "/video", "/videoset", "/cd"):
        assert cmd in out
    assert "mlx/Qwen-7B" in out  # current model is shown
    # Interpolated values are HTML-escaped (parse_mode=HTML), so a "<" in a path can't break it.
    assert "&lt;x&gt;" in out and "/home/<x>" not in out


async def test_fusion_toggle_panel_and_judge():
    fusion = _FakeFusion()
    gw = _gateway(models=[ModelInfo("a", type="llm"), ModelInfo("b", type="llm")], fusion=fusion)
    q = Mock()
    q.edit_message_reply_markup = AsyncMock()

    async def tap(data):
        q.data = data
        await gw._apply_fusion_choice(q)

    await tap("fus:toggle")
    assert fusion.config["enabled"] is True
    await tap("fus:panel:0")
    await tap("fus:panel:1")
    assert fusion.config["panel"] == ["a", "b"]
    await tap("fus:panel:0")  # re-tap toggles membership off
    assert fusion.config["panel"] == ["b"]
    await tap("fus:judge:1")
    assert fusion.config["judge"] == "b"
    await tap("fus:judge:1")  # re-tap the judge clears it
    assert fusion.config["judge"] is None


async def test_videoset_taps_set_backend_defaults(tmp_path):
    # WHY: /videoset buttons set the shared backend's default resolution/steps (a request
    # still overrides per clip); the menu refreshes so ● tracks the new state.
    video = _FakeVideo()
    gw = _gateway(video=video, model_dirs=[tmp_path])
    query = Mock()
    query.edit_message_reply_markup = AsyncMock()

    query.data = "vres:720p"
    await gw._apply_videoset_choice(query)
    assert video.resolution == "720p"

    query.data = "vsteps:20"
    await gw._apply_videoset_choice(query)
    assert video.steps == 20

    query.data = "vsteps:0"  # "Default steps" → back to config default (None)
    await gw._apply_videoset_choice(query)
    assert video.steps is None
    query.edit_message_reply_markup.assert_awaited()


def test_videoset_markup_marks_current_resolution(tmp_path):
    video = _FakeVideo()
    video.resolution = "480p"
    gw = _gateway(video=video, model_dirs=[tmp_path])
    labels = [b.text for row in gw._videoset_markup().inline_keyboard for b in row]
    assert "● 480p" in labels and "○ 360p" in labels


async def test_send_diff_small_goes_inline_as_pre():
    bot = Mock()
    bot.send_message = AsyncMock()
    bot.send_document = AsyncMock()
    await _gateway()._send_diff(
        bot, 42, {"summary": "1 file changed (+1/-0)", "files": [{"path": "a"}], "diff": "+hi\n"}
    )
    bot.send_message.assert_awaited_once()
    args, kwargs = bot.send_message.await_args
    assert kwargs.get("parse_mode") == "HTML" and "<pre>" in args[1]
    bot.send_document.assert_not_awaited()


async def test_send_diff_large_goes_as_document():
    bot = Mock()
    bot.send_message = AsyncMock()
    bot.send_document = AsyncMock()
    big = "+x\n" * 2000  # well over the inline limit → must be sent as a .diff file
    await _gateway()._send_diff(bot, 42, {"summary": "big", "files": [{"path": "a"}], "diff": big})
    bot.send_document.assert_awaited_once()
    assert bot.send_document.await_args.kwargs["filename"] == "changes.diff"
    bot.send_message.assert_not_awaited()


async def test_render_plan_sends_once_then_edits_in_place():
    # SA.3: a turn calls update_plan repeatedly; the checklist must edit one message in place
    # (not spam a new message per update). plan_state carries the message id between calls.
    bot = Mock()
    bot.send_message = AsyncMock(return_value=Mock(message_id=777))
    bot.edit_message_text = AsyncMock()
    gw = _gateway()
    plan_state: dict = {}
    await gw._render_plan(bot, 42, [{"title": "read", "status": "in_progress"}], plan_state)
    bot.send_message.assert_awaited_once()
    assert plan_state["message_id"] == 777
    assert "⬜" not in bot.send_message.await_args.args[1]  # in_progress, not pending icon
    # Second update edits the same message rather than posting a new one.
    await gw._render_plan(bot, 42, [{"title": "read", "status": "completed"}], plan_state)
    bot.send_message.assert_awaited_once()  # still just the one send
    bot.edit_message_text.assert_awaited_once()
    assert bot.edit_message_text.await_args.kwargs["message_id"] == 777
    assert "✅" in bot.edit_message_text.await_args.args[0]


async def test_on_whoami_is_open_to_everyone_and_reports_id():
    # /whoami must work for a user who is NOT in the allowlist — that's its whole purpose
    # (find your id so it can be added). gw has an empty allowlist, so user 999 is not allowed.
    gw = _gateway(allowed=[7])
    assert not gw.is_allowed(999)
    update = Mock()
    update.effective_user.id = 361923174
    update.effective_user.full_name = "Ricky"
    update.effective_user.username = None  # no @handle → shown as "None"
    update.message.reply_text = AsyncMock()
    await gw._on_whoami(update, Mock())
    update.message.reply_text.assert_awaited_once()
    text = update.message.reply_text.await_args.args[0]
    assert "Ricky" in text
    assert "361923174" in text
    assert "None" in text  # username absent


async def test_on_whoami_renders_username_when_present():
    gw = _gateway()
    update = Mock()
    update.effective_user.id = 7
    update.effective_user.full_name = "Sam"
    update.effective_user.username = "samhandle"
    update.message.reply_text = AsyncMock()
    await gw._on_whoami(update, Mock())
    text = update.message.reply_text.await_args.args[0]
    assert "@samhandle" in text


async def test_on_stop_cancels_the_running_turn():
    # B1: /stop cancels this chat's in-flight turn task (Telegram has no SSE-disconnect channel
    # like the desktop Stop button, so we track and cancel the task directly).
    gw = _gateway(allowed=[7])
    task = Mock()
    task.done.return_value = False
    gw._active_turns[42] = task
    update = Mock()
    update.effective_user.id = 7
    update.effective_chat.id = 42
    update.message.reply_text = AsyncMock()
    await gw._on_stop(update, Mock())
    task.cancel.assert_called_once()
    assert "Stopping" in update.message.reply_text.await_args.args[0]


async def test_on_stop_when_nothing_running():
    gw = _gateway(allowed=[7])
    update = Mock()
    update.effective_user.id = 7
    update.effective_chat.id = 42  # no entry in _active_turns
    update.message.reply_text = AsyncMock()
    await gw._on_stop(update, Mock())
    assert "Nothing" in update.message.reply_text.await_args.args[0]


async def test_on_cd_sets_per_chat_workspace(tmp_path):
    gw = _gateway(allowed=[7])
    update = Mock()
    update.effective_user.id = 7
    update.effective_chat.id = 42
    update.message.reply_text = AsyncMock()
    context = Mock()
    context.args = [str(tmp_path)]
    await gw._on_cd(update, context)
    assert gw._workspace[42] == str(tmp_path.resolve())


async def test_on_cd_from_a_non_allowlisted_user_changes_nothing(tmp_path):
    # The workspace decides where the next turn's file and shell tools run, so only an
    # allowlisted user may move it (a group member otherwise could, and probe paths too).
    gw = _gateway(allowed=[7])
    update = Mock()
    update.effective_user.id = 99
    update.effective_chat.id = 42
    update.message.reply_text = AsyncMock()
    context = Mock()
    context.args = [str(tmp_path)]
    await gw._on_cd(update, context)
    assert 42 not in gw._workspace
    assert "Not authorized" in update.message.reply_text.await_args.args[0]


async def test_on_cd_rejects_non_directory():
    gw = _gateway(allowed=[7])
    update = Mock()
    update.effective_user.id = 7
    update.effective_chat.id = 42
    update.message.reply_text = AsyncMock()
    context = Mock()
    context.args = ["/no/such/dir/zzz"]
    await gw._on_cd(update, context)
    assert 42 not in gw._workspace  # nothing recorded
    assert "Not a directory" in update.message.reply_text.call_args.args[0]


def test_effective_workspace_prefers_per_chat_over_default():
    gw = _gateway()
    gw._default_workspace = "/srv/default"
    assert gw._effective_workspace(42) == "/srv/default"  # falls back to server default
    gw._workspace[42] = "/home/proj"
    assert gw._effective_workspace(42) == "/home/proj"  # this chat's /cd wins


def test_weak_at_tools_flags_thinking_models_but_not_coder():
    # The two models that fabricated "git diff" live must be flagged...
    assert _weak_at_tools("mlx-community/DeepSeek-R1-Distill-Qwen-32B-MLX-8Bit")
    assert _weak_at_tools("mlx-community/Qwen3-30B-A3B-8bit")
    # ...but the tool-caller to prefer must NOT be (it's also -30B-A3B).
    assert not _weak_at_tools("mlx-community/Qwen3-Coder-30B-A3B-Instruct-8bit")
    assert not _weak_at_tools("mlx-community/Qwen2.5-7B-Instruct")


async def test_models_picker_marks_weak_models(tmp_path):
    models = [ModelInfo("Qwen3-Coder-30B-A3B-Instruct", type="llm"),
              ModelInfo("DeepSeek-R1-Distill-Qwen-32B", type="llm")]
    gw = _gateway(models=models)
    update = Mock()
    update.effective_chat.id = 42
    update.effective_user.id = 7
    update.message.reply_text = AsyncMock()
    gw._allowed = {7}
    await gw._on_models(update, Mock())
    kwargs = update.message.reply_text.await_args.kwargs
    labels = [b.text for row in kwargs["reply_markup"].inline_keyboard for b in row]
    assert any("⚠️" in lbl and "DeepSeek-R1" in lbl for lbl in labels)
    assert not any("⚠️" in lbl and "Coder" in lbl for lbl in labels)


def test_clip_error_caps_runaway_dump():
    # A model-load ValueError can list hundreds of weight names (Lance-3B-Video dumped
    # 1606); the reply must stay short, not become a multi-KB key dump.
    short = "model failed to load: bad arch"
    assert _clip_error(short) == short  # normal errors pass through untouched
    runaway = "Received 1606 parameters not in model: " + ", ".join(
        f"blocks.{i}.attn.qkv.weight" for i in range(400)
    )
    clipped = _clip_error(runaway)
    assert len(clipped) <= 510 and clipped.endswith("[…]")
    assert clipped.startswith("Received 1606 parameters")


# --- interactive approver ---


async def test_approver_passes_safe_tool_without_prompting():
    bot = Mock()
    bot.send_message = AsyncMock()
    approver = TelegramApprover({}, 1, bot, approval_required=True)
    assert await approver.approve(_SAFE_TOOL, {}) is True
    bot.send_message.assert_not_awaited()


async def test_approver_auto_approves_when_not_required():
    bot = Mock()
    bot.send_message = AsyncMock()
    approver = TelegramApprover({}, 1, bot, approval_required=False)
    assert await approver.approve(_APPROVAL_TOOL, {}) is True
    bot.send_message.assert_not_awaited()


async def test_on_callback_approve_resolves_pending_future():
    # WHY: the live deadlock (approval taps did nothing) hid that _on_callback's ok:/no:
    # routing was never unit-tested. Pin it: an "ok:<token>" tap resolves that token's
    # waiting future to True so the agent loop proceeds.
    gw = _gateway(allowed=[7])
    fut = asyncio.get_event_loop().create_future()
    gw._pending[pending_key(1, "abc123")] = fut
    query = Mock()
    query.data = "ok:abc123"
    query.from_user.id = 7
    query.message.chat.id = 1
    query.answer = AsyncMock()
    query.edit_message_text = AsyncMock()
    update = Mock()
    update.callback_query = query
    await gw._on_callback(update, Mock())
    assert fut.result() is True


async def test_on_callback_deny_resolves_future_false():
    gw = _gateway(allowed=[7])
    fut = asyncio.get_event_loop().create_future()
    gw._pending[pending_key(1, "abc123")] = fut
    query = Mock()
    query.data = "no:abc123"
    query.from_user.id = 7
    query.message.chat.id = 1
    query.answer = AsyncMock()
    query.edit_message_text = AsyncMock()
    update = Mock()
    update.callback_query = query
    await gw._on_callback(update, Mock())
    assert fut.result() is False


async def test_on_callback_from_a_non_allowlisted_member_changes_nothing():
    # In a group chat every member sees the Approve button. A tap from someone outside the
    # allowlist must neither approve the pending shell call nor act on any other picker.
    gw = _gateway(allowed=[7], models=[ModelInfo("a", type="llm")])
    fut = asyncio.get_event_loop().create_future()
    gw._pending[pending_key(1, "abc123")] = fut
    for data in ("ok:abc123", "model:0123456789abcdef", "sess:tg:42"):
        query = Mock()
        query.data = data
        query.from_user.id = 99
        query.message.chat.id = 42
        query.answer = AsyncMock()
        query.edit_message_text = AsyncMock()
        update = Mock()
        update.callback_query = query
        await gw._on_callback(update, Mock())
        query.edit_message_text.assert_not_awaited()
    assert not fut.done()
    assert 42 not in gw._selected_model and 42 not in gw._session_ids


async def test_approver_resolves_on_user_tap():
    pending: dict = {}
    bot = Mock()
    bot.send_message = AsyncMock()
    approver = TelegramApprover(pending, 1, bot, approval_required=True, timeout=5)

    task = asyncio.create_task(approver.approve(_APPROVAL_TOOL, {"path": "x"}))
    await asyncio.sleep(0.02)  # let approve() register its future
    assert len(pending) == 1
    pending[next(iter(pending))].set_result(True)
    assert await task is True
    bot.send_message.assert_awaited_once()


async def test_approver_denies_on_timeout():
    bot = Mock()
    bot.send_message = AsyncMock()
    approver = TelegramApprover({}, 1, bot, approval_required=True, timeout=0.05)
    assert await approver.approve(_APPROVAL_TOOL, {}) is False


# --- voice in (STT) / voice out (TTS) ---


# --- image in (photo upload / reply-to-image) ---


def test_image_file_ref_picks_largest_photo_and_image_document():
    gw = _gateway()
    small, large = Mock(file_id="s", file_unique_id="su"), Mock(file_id="l", file_unique_id="lu")
    assert gw._image_file_ref(Mock(photo=[small, large], document=None)) == ("l", "lu", "jpg")
    doc = Mock(file_id="d", file_unique_id="du", mime_type="image/png", file_name="x.png")
    assert gw._image_file_ref(Mock(photo=[], document=doc)) == ("d", "du", "png")
    assert gw._image_file_ref(Mock(photo=[], document=Mock(mime_type="application/pdf"))) is None
    assert gw._image_file_ref(None) is None


def test_with_image_context_injects_path_and_tool_hint():
    out = _gateway()._with_image_context("make this a sketch", "/tmp/x.jpg")
    assert "make this a sketch" in out and "/tmp/x.jpg" in out
    assert "edit_image" in out and "view_image" in out  # tells the model what to call


async def test_reply_to_image_rides_path_into_turn(tmp_path):
    # The user's exact failure: replying to a (bot or uploaded) image with "make this a sketch"
    # must hand the model the image path, not leave it asking for one it can't see.
    gw = _gateway(allowed=[7], media_inbox=tmp_path)
    captured = {}

    async def fake_run_turn(update, context, text, *, voice_reply):
        captured["text"] = text

    gw._run_turn = fake_run_turn
    update = Mock()
    update.effective_user.id = 7
    update.message.text = "make this a sketch"
    update.message.reply_to_message = Mock(
        photo=[Mock(file_id="fid", file_unique_id="ruq")], document=None
    )
    context = Mock()
    context.bot.get_file = AsyncMock(return_value=Mock(download_to_drive=AsyncMock()))

    await gw._on_message(update, context)
    assert "make this a sketch" in captured["text"]
    assert "tg_img_ruq.jpg" in captured["text"] and "edit_image" in captured["text"]


async def test_photo_upload_rides_caption_and_path_into_turn(tmp_path):
    gw = _gateway(allowed=[7], media_inbox=tmp_path)
    captured = {}

    async def fake_run_turn(update, context, text, *, voice_reply):
        captured["text"] = text

    gw._run_turn = fake_run_turn
    update = Mock()
    update.effective_user.id = 7
    update.message.caption = "describe this"
    update.message.photo = [Mock(file_id="fid", file_unique_id="puq")]
    update.message.document = None
    context = Mock()
    context.bot.get_file = AsyncMock(return_value=Mock(download_to_drive=AsyncMock()))

    await gw._on_photo(update, context)
    assert "describe this" in captured["text"] and "tg_img_puq.jpg" in captured["text"]


async def test_transcribe_message_returns_text():
    gw = _gateway(audio=_FakeAudio(transcript="turn on the lights"))
    update = Mock()
    update.message.voice = Mock(file_id="f", file_unique_id="u")
    update.message.audio = None
    context = Mock()
    context.bot.get_file = AsyncMock(return_value=Mock(download_to_drive=AsyncMock()))

    text = await gw._transcribe_message(update, context)
    assert text == "turn on the lights"
    context.bot.get_file.assert_awaited_once_with("f")


async def test_transcribe_message_none_without_media():
    gw = _gateway(audio=_FakeAudio())
    update = Mock()
    update.message.voice = None
    update.message.audio = None
    assert await gw._transcribe_message(update, Mock()) is None


async def test_send_voice_reply_synthesizes_and_sends():
    audio = _FakeAudio()
    gw = _gateway(audio=audio)
    bot = Mock()
    bot.send_voice = AsyncMock()
    await gw._send_voice_reply(bot, 42, "here is your answer")
    assert audio.spoken == ["here is your answer"]
    bot.send_voice.assert_awaited_once()


async def test_send_voice_reply_skips_empty_or_unavailable():
    bot = Mock()
    bot.send_voice = AsyncMock()
    # empty text
    audio = _FakeAudio()
    await _gateway(audio=audio)._send_voice_reply(bot, 42, "")
    # backend unavailable
    await _gateway(audio=_FakeAudio(available=False))._send_voice_reply(bot, 42, "x")
    bot.send_voice.assert_not_awaited()
    assert audio.spoken == []


async def test_on_voice_without_audio_backend_tells_user():
    gw = _gateway(allowed=[7], audio=None)  # audio not configured
    update = Mock()
    update.effective_user.id = 7
    update.message.reply_text = AsyncMock()
    await gw._on_voice(update, Mock())
    update.message.reply_text.assert_awaited_once()
    assert "mlx-audio" in update.message.reply_text.call_args.args[0]


# --- media result routing (P2: play modalities back into the chat) ---


def _media_result(name, ok=True, content="/x"):
    return {"type": "tool_result", "name": name, "ok": ok, "content": content}


async def test_handle_event_sends_generated_video(tmp_path):
    clip = tmp_path / "out.mp4"
    clip.write_bytes(b"\x00\x00")  # a real file so _send_video can open() it
    bot = Mock()
    bot.send_video = AsyncMock()
    bot.send_photo = AsyncMock()
    await _gateway()._handle_event(
        _media_result("generate_video", content=str(clip)), Mock(), bot, 42, {}, {}
    )
    bot.send_video.assert_awaited_once()
    bot.send_photo.assert_not_awaited()  # routed as video, never as an image


async def test_handle_event_sends_text_to_speech_as_voice(tmp_path):
    clip = tmp_path / "out.wav"
    clip.write_bytes(b"RIFF")  # a real file so _send_audio can open() it
    bot = Mock()
    bot.send_voice = AsyncMock()
    bot.send_photo = AsyncMock()
    await _gateway()._handle_event(
        _media_result("text_to_speech", content=str(clip)), Mock(), bot, 42, {}, {}
    )
    bot.send_voice.assert_awaited_once()  # routed as a voice message
    bot.send_photo.assert_not_awaited()


async def test_handle_event_image_routing_unchanged(tmp_path):
    img = tmp_path / "out.png"
    img.write_bytes(b"\x89PNG")
    bot = Mock()
    bot.send_photo = AsyncMock()
    await _gateway()._handle_event(
        _media_result("generate_image", content=str(img)), Mock(), bot, 42, {}, {}
    )
    bot.send_photo.assert_awaited_once()  # the video addition didn't break images


async def test_handle_event_skips_nonmedia_and_failed_results():
    # WHY: only a *successful media* result is a file to play back. A text tool result
    # (folded into the streamed answer) or a failed media call must not try to open a path.
    bot = Mock()
    bot.send_video = AsyncMock()
    bot.send_photo = AsyncMock()
    gw = _gateway()
    await gw._handle_event(
        _media_result("web_search", content="snippets"), Mock(), bot, 42, {}, {}
    )
    await gw._handle_event(
        _media_result("generate_video", ok=False, content="/nope"), Mock(), bot, 42, {}, {}
    )
    bot.send_video.assert_not_awaited()
    bot.send_photo.assert_not_awaited()


async def test_handle_event_captions_video_with_its_prompt(tmp_path):
    # WHY: a clip can arrive minutes later (after other turns), so the user can't tell which
    # request it answers. The tool_call's prompt is remembered and sent as the video caption.
    clip = tmp_path / "out.mp4"
    clip.write_bytes(b"\x00\x00")
    bot = Mock()
    bot.send_video = AsyncMock()
    gw = _gateway()
    tool_args: dict = {}
    await gw._handle_event(
        {"type": "tool_call", "id": "c1", "name": "generate_video",
         "arguments": {"prompt": "a pikachu surfing"}},
        AsyncMock(), bot, 42, tool_args, {},
    )
    await gw._handle_event(
        {"type": "tool_result", "id": "c1", "name": "generate_video",
         "ok": True, "content": str(clip)},
        AsyncMock(), bot, 42, tool_args, {},
    )
    assert bot.send_video.await_args.kwargs["caption"] == "a pikachu surfing"


async def test_handle_event_heartbeat_renders_generic_working_line():
    # A heartbeat tick (fraction < 0) must render as a plain "working…" line, NOT the video bar.
    editor = AsyncMock()
    await _gateway()._handle_event(
        {"type": "tool_progress", "name": "bash", "fraction": -1.0, "label": "1:05"},
        editor, Mock(), 42, {}, {},
    )
    line = editor.progress.await_args.args[0]
    assert "🛠️" in line and "bash" in line and "1:05" in line
    assert "Generating video" not in line


def test_progress_bar_renders_fraction_and_clamps():
    vid = {"name": "generate_video"}
    assert _progress_bar(0.0, "0/40", **vid) == "🎬 Generating video ░░░░░░░░░░░░ 0% (0/40)"
    assert _progress_bar(0.5, "20/40", **vid).startswith("🎬 Generating video ██████░░░░░░ 50%")
    # out-of-range fractions must clamp, never overrun the bar or show >100%
    assert _progress_bar(1.5, **vid).startswith("🎬 Generating video ████████████ 100%")
    assert "-" not in _progress_bar(-0.2, **vid)
    # Fusion renders with its own label, not the video one (it was mislabelled "Generating video").
    assert _progress_bar(0.2, "panel 1/4", name="fusion").startswith("🔀 Fusion")


def test_clip_caption_caps_at_telegram_limit():
    assert _clip_caption(None) is None
    assert _clip_caption("  hi  ") == "hi"
    long = "x" * 2000
    out = _clip_caption(long)
    assert len(out) <= 1024 and out.endswith("…")


# --- /download (submit a model download from Telegram, N51) ---------------------------------

class _FakeDownloads:
    def __init__(self, snap):
        self._snap = snap
        self.started = []

    def start(self, repo_id):
        self.started.append(repo_id)
        return {"repo_id": repo_id, "status": "queued"}

    def snapshot(self):
        return self._snap


def _dl_update(uid=7):
    update = Mock()
    update.effective_user.id = uid
    update.message.reply_text = AsyncMock(return_value=Mock(chat_id=42, message_id=99))
    return update


async def test_on_download_starts_and_reports_done():
    # The happy path: /download <repo> submits to the shared manager and streams to a terminal
    # state — here already "done", so the watch loop edits the final message on the first tick.
    dl = _FakeDownloads([{
        "repo_id": "org/m", "status": "done",
        "total_bytes": 1_000_000, "downloaded_bytes": 1_000_000,
        "eta_seconds": None, "error": None,
    }])
    gw = _gateway(allowed=[7], download_manager=dl)
    update = _dl_update()
    context = Mock()
    context.args = ["org/m"]
    context.bot.edit_message_text = AsyncMock()

    await gw._on_download(update, context)

    assert dl.started == ["org/m"]
    final = context.bot.edit_message_text.await_args.args[0]
    assert "✅" in final and "/models" in final


async def test_on_download_rejects_missing_repo_id():
    dl = _FakeDownloads([])
    gw = _gateway(allowed=[7], download_manager=dl)
    update = _dl_update()
    context = Mock()
    context.args = []  # no repo id
    await gw._on_download(update, context)
    assert dl.started == []  # nothing submitted
    assert "Usage" in update.message.reply_text.await_args.args[0]


async def test_on_download_unavailable_without_manager():
    gw = _gateway(allowed=[7], download_manager=None)
    update = _dl_update()
    context = Mock()
    context.args = ["org/m"]
    await gw._on_download(update, context)
    assert "unavailable" in update.message.reply_text.await_args.args[0].lower()


def test_download_queued_line_says_waiting_not_downloaded():
    line = TelegramGateway._download_queued_line("org/m")
    assert "Queued" in line and "org/m" in line
    assert "downloaded" not in line.lower()  # a queued item isn't transferring yet


async def test_watch_download_shows_queued_before_progress(monkeypatch):
    # N56: a queued download must show "Queued …", not a "0 B downloaded…" progress line that looks
    # like it's already transferring. Progress appears only once it flips to downloading.
    import assistant.gateway.telegram as tg

    monkeypatch.setattr(tg.asyncio, "sleep", AsyncMock())  # don't actually wait between ticks
    snaps = [
        [{"repo_id": "org/m", "status": "queued", "total_bytes": 0, "downloaded_bytes": 0,
          "eta_seconds": None, "error": None}],
        [{"repo_id": "org/m", "status": "downloading", "total_bytes": 1000, "downloaded_bytes": 500,
          "eta_seconds": None, "error": None}],
        [{"repo_id": "org/m", "status": "done", "total_bytes": 1000, "downloaded_bytes": 1000,
          "eta_seconds": None, "error": None}],
    ]

    class _Seq:
        def __init__(self):
            self.i = 0

        def snapshot(self):
            s = snaps[min(self.i, len(snaps) - 1)]
            self.i += 1
            return s

    gw = _gateway(allowed=[7], download_manager=_Seq())
    bot = Mock()
    bot.edit_message_text = AsyncMock()
    await gw._watch_download(bot, 42, 99, "org/m")

    edits = [c.args[0] for c in bot.edit_message_text.await_args_list]
    assert any("Queued" in e for e in edits)  # queued tick
    assert any("50%" in e for e in edits)  # progress only after it starts downloading
    assert any("✅" in e for e in edits)  # terminal
    # The queued tick never claimed transfer had begun.
    queued_edits = [e for e in edits if "Queued" in e]
    assert all("downloaded" not in e.lower() for e in queued_edits)


def test_download_progress_line_has_bar_bytes_and_eta():
    line = TelegramGateway._download_progress_line("org/m", {
        "status": "downloading", "total_bytes": 2_000_000_000,
        "downloaded_bytes": 1_000_000_000, "eta_seconds": 125, "error": None,
    })
    assert "org/m" in line and "50%" in line
    assert "█" in line and "░" in line  # a half-filled bar
    assert "GB" in line and "ETA 2m05s" in line


def test_download_progress_line_without_size_shows_bytes_only():
    # HfApi sizing can fail; the bar is omitted and we show bytes downloaded so far.
    line = TelegramGateway._download_progress_line("org/m", {
        "status": "downloading", "total_bytes": 0,
        "downloaded_bytes": 5_000_000, "eta_seconds": None, "error": None,
    })
    assert "█" not in line and "MB" in line


# --- conversations: /new + /sessions (N103) ---


def test_session_id_defaults_to_legacy_per_chat_id():
    # A chat that never used /new must keep its original `tg:<chat>` session — upgrading the
    # backend can't orphan an ongoing conversation.
    gw = _gateway()
    assert gw._session_id(42) == "tg:42"


def test_new_conversation_switches_id_without_losing_the_old_one():
    gw = _gateway()
    first = gw._session_id(42)
    gw._session_ids[42] = "tg:42:abc12345"  # what _on_new installs
    assert gw._session_id(42) != first
    # Both ids still belong to this chat, so /sessions can offer the earlier one back.
    assert gw._owns_session(42, first) and gw._owns_session(42, "tg:42:abc12345")


def test_owns_session_does_not_leak_between_chats():
    # The trailing ":" matters: without it chat 4 would claim chat 42's conversations.
    gw = _gateway()
    assert gw._owns_session(4, "tg:4") and gw._owns_session(4, "tg:4:xyz")
    assert not gw._owns_session(4, "tg:42")
    assert not gw._owns_session(4, "tg:42:xyz")
    assert not gw._owns_session(4, "gui-session-id")


async def test_chat_sessions_lists_only_this_chats_conversations(tmp_path):
    from assistant.agent.session import SessionStore

    store = SessionStore(tmp_path)
    for sid in ("tg:7", "tg:7:aaa", "tg:70:bbb", "desktop-1"):
        s = store.get_or_create(sid, model="m")
        s.add_user("hi")
        store.checkpoint(s)
    gw = _gateway()
    gw._sessions = store
    assert {s["id"] for s in await gw._chat_sessions(7)} == {"tg:7", "tg:7:aaa"}


async def test_sessions_tap_opens_the_conversation_shown_even_after_a_reorder(tmp_path):
    # The list is most-recently-used first, so a message sent between opening /sessions and
    # tapping reorders it. The tap must still open the conversation whose button was tapped —
    # an index-keyed button would silently switch to its neighbour.
    from assistant.agent.session import SessionStore

    store = SessionStore(tmp_path)
    for sid, text in (("tg:7", "older chat"), ("tg:7:aaa", "newer chat")):
        s = store.get_or_create(sid, model="m")
        s.add_user(text)
        store.checkpoint(s)
    gw = _gateway(allowed=[1])
    gw._sessions = store
    update = Mock()
    update.effective_user.id = 1
    update.effective_chat.id = 7
    update.message.reply_text = AsyncMock()
    await gw._on_sessions(update, Mock())
    markup = update.message.reply_text.await_args.kwargs["reply_markup"]
    tapped = next(b for row in markup.inline_keyboard for b in row if "newer chat" in b.text)

    store.checkpoint(store.get("tg:7"))  # a message in the current chat moves it to the top
    assert store.list_sessions()[0]["id"] == "tg:7"  # the order really did flip
    query = Mock()
    query.data = tapped.callback_data
    query.message.chat.id = 7
    query.edit_message_text = AsyncMock()
    await gw._apply_session_choice(query)
    assert gw._session_ids[7] == "tg:7:aaa"
    assert len(tapped.callback_data.encode()) <= 64  # Telegram's callback_data cap


async def test_sessions_tap_rejects_another_chats_conversation(tmp_path):
    from assistant.agent.session import SessionStore

    store = SessionStore(tmp_path)
    store.checkpoint(store.get_or_create("tg:8:bbb", model="m"))
    gw = _gateway()
    gw._sessions = store
    query = Mock()
    query.data = "sess:tg:8:bbb"
    query.message.chat.id = 7
    query.edit_message_text = AsyncMock()
    await gw._apply_session_choice(query)
    assert 7 not in gw._session_ids
    assert "no longer available" in query.edit_message_text.await_args.args[0]


async def test_error_stays_on_screen_after_the_final_flush():
    # loop.py ends a turn on purpose with an "error" event (output budget, repetition, reasoning
    # only); the turn's closing flush(final=True) must not replace that reason with the partial
    # reply or "(no response)".
    bot = Mock()
    bot.edit_message_text = AsyncMock()
    editor = _StreamEditor(bot, chat_id=7, message_id=1)
    editor.add("half a rep")
    await editor.set_error("the model ran out of output budget")
    await editor.flush(final=True)
    shown = bot.edit_message_text.await_args.args[0]
    assert shown.startswith("⚠️") and "output budget" in shown
