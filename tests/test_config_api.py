"""GET/PUT /config: whitelisted path editing, persisted to config.toml."""

from __future__ import annotations

import tomllib

import pytest

import assistant.api.routes_config as routes_config
from assistant.config import Settings
from assistant.main import create_app
from tests._http import local_client


def _client(tmp_path, monkeypatch):
    # Redirect the module-level config path into the test's tmp dir.
    cfg = tmp_path / "config.toml"
    monkeypatch.setattr(routes_config, "_CONFIG_PATH", cfg)
    app = create_app(Settings(models_dir=tmp_path / "models"))
    return local_client(app), cfg


def test_get_config_reports_paths(tmp_path, monkeypatch):
    client, _ = _client(tmp_path, monkeypatch)
    with client:
        body = client.get("/config").json()
    assert body["models_dir"].endswith("/models")
    assert "download_dir" in body
    assert body["backend_host"] == "127.0.0.1"
    assert body["backend_port"] == 9981
    assert body["model_backend"] == "mlx"
    assert body["extra_model_dirs"] == []
    assert body["hf_cache"] is False
    assert body["max_output_tokens"] == 4096
    # Gateways (S9): status is surfaced here; the token is masked (None when unset).
    assert body["telegram_configured"] is False
    assert body["telegram_token_masked"] is None
    assert body["telegram_allowed_users"] == []


def test_put_config_sets_telegram_allowlist_live(tmp_path, monkeypatch):
    client, cfg = _client(tmp_path, monkeypatch)
    with client:
        resp = client.put("/config", json={"telegram_allowed_users": [111, 222]})
        body = client.get("/config").json()
    assert resp.status_code == 200 and resp.json()["restart_required"] is False
    assert body["telegram_allowed_users"] == [111, 222]
    assert tomllib.loads(cfg.read_text())["telegram_allowed_users"] == [111, 222]


def test_put_config_rejects_whitespace_telegram_token(tmp_path, monkeypatch):
    client, _ = _client(tmp_path, monkeypatch)
    with client:
        resp = client.put("/config", json={"telegram_token": "bad token"})
    assert resp.status_code == 400


def test_put_config_sets_max_output_tokens_live(tmp_path, monkeypatch):
    # The generation ceiling applies live (next turn reads the loop's value), so it persists
    # to config.toml AND updates the running AgentLoop without a restart.
    client, cfg = _client(tmp_path, monkeypatch)
    with client:
        resp = client.put("/config", json={"max_output_tokens": 8192})
        live = client.app.state.agent._max_output_tokens
        live_settings = client.app.state.settings.max_output_tokens
    assert resp.status_code == 200 and resp.json()["restart_required"] is False
    assert live == 8192 and live_settings == 8192
    assert tomllib.loads(cfg.read_text())["max_output_tokens"] == 8192


def test_put_config_rejects_out_of_range_max_output_tokens(tmp_path, monkeypatch):
    client, _ = _client(tmp_path, monkeypatch)
    with client:
        too_low = client.put("/config", json={"max_output_tokens": 16})
        too_high = client.put("/config", json={"max_output_tokens": 999999})
    assert too_low.status_code == 400 and too_high.status_code == 400


def test_put_config_sets_max_tool_iters_live(tmp_path, monkeypatch):
    # The per-turn tool-iteration budget applies live (next turn's loop reads it), so it persists
    # to config.toml AND updates the running AgentLoop without a restart — same path as the
    # generation ceiling above.
    client, cfg = _client(tmp_path, monkeypatch)
    with client:
        assert client.get("/config").json()["max_tool_iters"] == 16  # default surfaced to the GUI
        resp = client.put("/config", json={"max_tool_iters": 24})
        live = client.app.state.agent._max_iters
        live_settings = client.app.state.settings.max_tool_iters
    assert resp.status_code == 200 and resp.json()["restart_required"] is False
    assert live == 24 and live_settings == 24
    assert tomllib.loads(cfg.read_text())["max_tool_iters"] == 24


def test_put_config_rejects_out_of_range_max_tool_iters(tmp_path, monkeypatch):
    client, _ = _client(tmp_path, monkeypatch)
    with client:
        too_low = client.put("/config", json={"max_tool_iters": 0})
        too_high = client.put("/config", json={"max_tool_iters": 9999})
    assert too_low.status_code == 400 and too_high.status_code == 400


def test_put_config_sets_turn_timeout_live(tmp_path, monkeypatch):
    # B1: the per-turn wall-clock budget applies live (next turn reads it), persists to
    # config.toml, and updates the running AgentLoop with no restart. 0 disables it (→ None).
    client, cfg = _client(tmp_path, monkeypatch)
    with client:
        assert client.get("/config").json()["turn_timeout_s"] is None  # default: unlimited
        resp = client.put("/config", json={"turn_timeout_s": 120})
        live = client.app.state.agent._turn_timeout_s
        live_settings = client.app.state.settings.turn_timeout_s
        toml_after_set = tomllib.loads(cfg.read_text())["turn_timeout_s"]
        client.put("/config", json={"turn_timeout_s": 0})  # disable
        disabled = client.app.state.agent._turn_timeout_s
    assert resp.status_code == 200 and resp.json()["restart_required"] is False
    assert live == 120 and live_settings == 120 and toml_after_set == 120
    assert disabled is None  # 0 disables the limit on the running loop


def test_put_config_rejects_out_of_range_turn_timeout(tmp_path, monkeypatch):
    client, _ = _client(tmp_path, monkeypatch)
    with client:
        negative = client.put("/config", json={"turn_timeout_s": -1})
        too_high = client.put("/config", json={"turn_timeout_s": 99999})
    assert negative.status_code == 400 and too_high.status_code == 400


def test_put_config_sets_mem_ceiling_live(tmp_path, monkeypatch):
    # The memory-admission ceiling applies live to the running pool (the next model load enforces
    # it), persists to config.toml, and needs no restart. 0 disables it (→ None on the pool). This
    # is why mem_ceiling_gb is in the GUI and not config.toml-only.
    client, cfg = _client(tmp_path, monkeypatch)
    with client:
        assert client.get("/config").json()["mem_ceiling_gb"] is None  # default: no ceiling
        resp = client.put("/config", json={"mem_ceiling_gb": 100})
        live = client.app.state.model_service._pool._ceiling
        live_settings = client.app.state.settings.mem_ceiling_gb
        toml_after_set = tomllib.loads(cfg.read_text())["mem_ceiling_gb"]
        client.put("/config", json={"mem_ceiling_gb": 0})  # disable
        disabled = client.app.state.model_service._pool._ceiling
    assert resp.status_code == 200 and resp.json()["restart_required"] is False
    assert live == 100_000_000_000 and live_settings == 100 and toml_after_set == 100
    assert disabled is None  # 0 disables byte-admission on the running pool


def test_put_config_rejects_out_of_range_mem_ceiling(tmp_path, monkeypatch):
    client, _ = _client(tmp_path, monkeypatch)
    with client:
        negative = client.put("/config", json={"mem_ceiling_gb": -1})
        too_high = client.put("/config", json={"mem_ceiling_gb": 99999})
    assert negative.status_code == 400 and too_high.status_code == 400


def test_put_config_writes_extra_model_dirs_and_hf_cache(tmp_path, monkeypatch):
    client, cfg = _client(tmp_path, monkeypatch)
    extra = str(tmp_path / "more-models")
    with client:
        ok = client.put("/config", json={"extra_model_dirs": [extra], "hf_cache": True})
        bad = client.put("/config", json={"extra_model_dirs": ["relative/dir"]})
    assert ok.status_code == 200
    assert bad.status_code == 400
    written = tomllib.loads(cfg.read_text())
    assert written["extra_model_dirs"] == [extra]
    assert written["hf_cache"] is True


def test_put_config_switches_model_backend(tmp_path, monkeypatch):
    client, cfg = _client(tmp_path, monkeypatch)
    with client:
        ok = client.put("/config", json={"model_backend": "omlx"})
        bad = client.put("/config", json={"model_backend": "bogus"})
    assert ok.status_code == 200
    assert bad.status_code == 400
    assert tomllib.loads(cfg.read_text())["model_backend"] == "omlx"


def test_put_config_writes_host_and_port(tmp_path, monkeypatch):
    client, cfg = _client(tmp_path, monkeypatch)
    with client:
        resp = client.put("/config", json={"backend_host": "0.0.0.0", "backend_port": 9000})
    assert resp.status_code == 200
    written = tomllib.loads(cfg.read_text())
    assert written["backend_host"] == "0.0.0.0"
    assert written["backend_port"] == 9000


def test_put_config_rejects_bad_port(tmp_path, monkeypatch):
    client, _ = _client(tmp_path, monkeypatch)
    with client:
        resp = client.put("/config", json={"backend_port": 70000})
    assert resp.status_code == 400


def test_put_config_writes_toml_and_applies_live(tmp_path, monkeypatch):
    # Model-dir changes are discovery-only: applied to the running service immediately,
    # so they persist to config.toml AND don't require a restart.
    client, cfg = _client(tmp_path, monkeypatch)
    new_dir = str(tmp_path / "weights")
    with client:
        resp = client.put("/config", json={"models_dir": new_dir})
        live = client.app.state.model_service._models_dir
        live_settings = client.app.state.settings.models_dir
    body = resp.json()
    assert body["restart_required"] is False
    assert body["updated"]["models_dir"] == new_dir
    assert str(live) == new_dir  # service re-pointed without a restart
    assert str(live_settings) == new_dir
    written = tomllib.loads(cfg.read_text())
    assert written["models_dir"] == new_dir


def test_put_config_host_change_requires_restart(tmp_path, monkeypatch):
    # Rebinding the socket can't happen in place, so host/port stay restart-gated.
    client, _ = _client(tmp_path, monkeypatch)
    with client:
        resp = client.put("/config", json={"backend_port": 9000})
    assert resp.json()["restart_required"] is True


def test_put_config_rejects_relative_path(tmp_path, monkeypatch):
    client, _ = _client(tmp_path, monkeypatch)
    with client:
        resp = client.put("/config", json={"models_dir": "relative/dir"})
    assert resp.status_code == 400


def test_put_config_merges_existing_keys(tmp_path, monkeypatch):
    client, cfg = _client(tmp_path, monkeypatch)
    cfg.write_text('approval_required = false\n')
    with client:
        client.put("/config", json={"download_dir": str(tmp_path / "dl")})
    written = tomllib.loads(cfg.read_text())
    assert written["approval_required"] is False  # preserved
    assert written["download_dir"].endswith("/dl")


def test_get_config_reports_download_tunables(tmp_path, monkeypatch):
    client, _ = _client(tmp_path, monkeypatch)
    with client:
        body = client.get("/config").json()
    assert body["hf_hub_disable_xet"] is True  # default: Xet off (measured throttling fix)
    assert body["hf_hub_download_timeout"] == 120
    assert body["hf_download_max_workers"] == 8  # matches the huggingface-cli default


def test_put_config_sets_download_tunables_live(tmp_path, monkeypatch):
    # The download tunables apply live to the manager (next download uses them), persist to
    # config.toml, and need no restart — so the GUI, not a hand-edited config, controls them.
    client, cfg = _client(tmp_path, monkeypatch)
    with client:
        resp = client.put("/config", json={
            "hf_hub_disable_xet": False,
            "hf_hub_download_timeout": 300,
            "hf_download_max_workers": 2,
        })
        kw = client.app.state.download_manager._runner.keywords  # runner rebuilt from settings
        s = client.app.state.settings
        toml_after = tomllib.loads(cfg.read_text())
    assert resp.status_code == 200 and resp.json()["restart_required"] is False
    assert kw["max_workers"] == 2
    # xet not disabled → no XET key. (HF_HUB_ENABLE_HF_TRANSFER is env-dependent — see its own test.)
    assert kw["env"]["HF_HUB_DOWNLOAD_TIMEOUT"] == "300"
    assert "HF_HUB_DISABLE_XET" not in kw["env"]
    assert s.hf_hub_disable_xet is False and s.hf_hub_download_timeout == 300
    assert toml_after["hf_download_max_workers"] == 2


def test_put_config_partial_download_update_keeps_other_fields(tmp_path, monkeypatch):
    # Changing only max_workers must not drop the xet/timeout env — it's rebuilt from the merged
    # settings, not just the patch.
    client, _ = _client(tmp_path, monkeypatch)
    with client:
        client.put("/config", json={"hf_download_max_workers": 8})
        kw = client.app.state.download_manager._runner.keywords
    assert kw["max_workers"] == 8
    # defaults kept (timeout + xet); the env-dependent hf_transfer key is asserted in its own test.
    assert kw["env"]["HF_HUB_DOWNLOAD_TIMEOUT"] == "120"
    assert kw["env"]["HF_HUB_DISABLE_XET"] == "1"


def test_put_config_rejects_out_of_range_download_tunables(tmp_path, monkeypatch):
    client, _ = _client(tmp_path, monkeypatch)
    with client:
        bad_timeout = client.put("/config", json={"hf_hub_download_timeout": 0})
        bad_workers = client.put("/config", json={"hf_download_max_workers": 99})
    assert bad_timeout.status_code == 400 and bad_workers.status_code == 400


def _claude_client(tmp_path, monkeypatch, *, sdk=True):
    cfg = tmp_path / "config.toml"
    monkeypatch.setattr(routes_config, "_CONFIG_PATH", cfg)
    monkeypatch.setattr(routes_config, "_anthropic_installed", lambda: sdk)
    app = create_app(Settings(models_dir=tmp_path / "models", anthropic_api_key=None))
    return local_client(app), cfg


def test_claude_key_set_from_settings_is_persisted_but_never_echoed(tmp_path, monkeypatch):
    # The GUI must be able to switch to Claude with a pasted key; the key reaches config.toml
    # (what the restarted backend boots from) but GET only ever shows a masked form.
    client, cfg = _claude_client(tmp_path, monkeypatch)
    key = "sk-ant-api03-abcdefghijklmnop"
    with client:
        resp = client.put(
            "/config",
            json={"model_backend": "anthropic", "anthropic_api_key": key, "anthropic_effort": "max"},
        )
        body = client.get("/config").json()
    assert resp.status_code == 200 and resp.json()["restart_required"] is True
    written = tomllib.loads(cfg.read_text())
    assert written["anthropic_api_key"] == key
    assert written["model_backend"] == "anthropic"
    assert body["anthropic_configured"] is True
    assert body["anthropic_api_key_masked"] == "sk-a…mnop"
    assert key not in str(body)
    assert body["anthropic_effort"] == "max"


def test_claude_backend_refused_without_key(tmp_path, monkeypatch):
    # Saving it anyway would leave a backend that raises at boot, so the GUI could no longer
    # reach /config to fix it.
    client, cfg = _claude_client(tmp_path, monkeypatch)
    with client:
        resp = client.put("/config", json={"model_backend": "anthropic"})
    assert resp.status_code == 400
    assert not cfg.exists()


def test_claude_backend_refused_without_sdk(tmp_path, monkeypatch):
    client, cfg = _claude_client(tmp_path, monkeypatch, sdk=False)
    with client:
        resp = client.put(
            "/config", json={"model_backend": "anthropic", "anthropic_api_key": "sk-ant-x"}
        )
        body = client.get("/config").json()
    assert resp.status_code == 400
    assert "Managed tools" in resp.json()["detail"]
    assert body["anthropic_installed"] is False


def test_clearing_claude_key_refused_while_claude_is_selected(tmp_path, monkeypatch):
    client, cfg = _claude_client(tmp_path, monkeypatch)
    with client:
        client.put("/config", json={"model_backend": "anthropic", "anthropic_api_key": "sk-ant-x"})
        cleared = client.put("/config", json={"anthropic_api_key": ""})
    assert cleared.status_code == 400
    assert tomllib.loads(cfg.read_text())["anthropic_api_key"] == "sk-ant-x"


def test_claude_settings_need_no_restart_on_a_local_backend(tmp_path, monkeypatch):
    # Staging a key while still on MLX changes nothing that's running.
    client, _ = _claude_client(tmp_path, monkeypatch)
    with client:
        resp = client.put("/config", json={"anthropic_api_key": "sk-ant-x"})
    assert resp.status_code == 200 and resp.json()["restart_required"] is False


def test_claude_settings_validated(tmp_path, monkeypatch):
    client, _ = _claude_client(tmp_path, monkeypatch)
    with client:
        effort = client.put("/config", json={"anthropic_effort": "extreme"})
        cap = client.put("/config", json={"anthropic_context_cap": 100})
        out = client.put("/config", json={"anthropic_max_output_tokens": 200_000})
        spaced = client.put("/config", json={"anthropic_api_key": "sk ant"})
    assert effort.status_code == 400
    assert cap.status_code == 400
    assert out.status_code == 400
    assert spaced.status_code == 400


def test_claude_keeps_its_own_output_limit(tmp_path, monkeypatch):
    # Claude's thinking counts against the cap, so inheriting the local models' small one cuts
    # turns off mid-thought. Editing the local limit must not lower Claude's either.
    pytest.importorskip("anthropic")
    monkeypatch.setattr(routes_config, "_CONFIG_PATH", tmp_path / "config.toml")
    app = create_app(Settings(
        models_dir=tmp_path / "models", model_backend="anthropic", anthropic_api_key="sk-ant-x",
        max_output_tokens=8192, anthropic_max_output_tokens=64_000,
    ))
    with local_client(app) as client:
        agent = client.app.state.agent
        assert agent._max_output_tokens == 64_000
        client.put("/config", json={"max_output_tokens": 4096})
        assert agent._max_output_tokens == 64_000
        resp = client.put("/config", json={"anthropic_max_output_tokens": 32_000})
        assert agent._max_output_tokens == 32_000
    assert resp.json()["restart_required"] is False


def test_claude_output_limit_does_not_touch_a_local_backend(tmp_path, monkeypatch):
    client, _ = _claude_client(tmp_path, monkeypatch)
    with client:
        before = client.app.state.agent._max_output_tokens
        client.put("/config", json={"anthropic_max_output_tokens": 32_000})
        assert client.app.state.agent._max_output_tokens == before
