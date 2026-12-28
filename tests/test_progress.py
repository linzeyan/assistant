"""``GET /progress``: the desktop app shows background work from this stream and no longer asks
for it on a timer, so a change that doesn't reach the stream is a frozen screen."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from pathlib import Path

import httpx
import pytest

from assistant.config import Settings
from assistant.downloads import DownloadManager
from assistant.main import _server, create_app
from assistant.models.mlx_engine import MlxEnginePool
from assistant.models.mlx_service import MlxModelService
from assistant.progress import ProgressBus
from assistant.setup.manage import perform_install

# --- the bus -----------------------------------------------------------------------------------


async def test_a_listener_that_falls_behind_gets_one_wake_up_for_everything_it_missed():
    bus = ProgressBus()
    watch = bus.watch()
    await anext(watch)
    for _ in range(50):
        bus.changed()
    await anext(watch)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(anext(watch), 0.05)


async def test_a_change_while_the_listener_is_reading_is_not_lost():
    bus = ProgressBus()
    watch = bus.watch()
    await anext(watch)
    bus.changed()
    await anext(watch)
    bus.changed()  # the listener is still busy with the snapshot of the previous wake-up
    await asyncio.wait_for(anext(watch), 1)


async def test_closing_ends_the_open_streams_and_the_ones_that_arrive_later():
    bus = ProgressBus()

    async def count() -> int:
        return len([None async for _ in bus.watch()])

    listener = asyncio.create_task(count())
    await asyncio.sleep(0)
    bus.close()
    assert await asyncio.wait_for(listener, 1) == 1
    assert await asyncio.wait_for(count(), 1) == 0
    assert bus._listeners == set()


# --- what announces a change -------------------------------------------------------------------


async def test_a_model_load_is_announced_when_it_starts_ends_and_fails():
    seen: list[tuple] = []

    def loader(path: Path, _kind=None):
        if path.name == "broken":
            raise ValueError("no such weights")
        return object()

    pool = MlxEnginePool(
        max_loaded=1,
        loader=loader,
        on_change=lambda: seen.append((pool.loading, tuple(pool.loaded_ids()))),
    )
    await pool.acquire("a", Path("/m/a"))
    assert seen == [("a", ()), (None, ("a",))]

    seen.clear()
    with pytest.raises(ValueError):
        await pool.acquire("broken", Path("/m/broken"))
    assert seen[-1][0] is None  # or the app would say "Loading…" for ever

    seen.clear()
    await pool.acquire("a", Path("/m/a"))
    seen.clear()
    await pool.unload("a")
    assert seen == [(None, ())]


async def test_the_model_service_reports_what_its_pool_is_doing(tmp_path):
    pool = MlxEnginePool(max_loaded=1, loader=lambda _p, _k=None: object())
    service = MlxModelService(models_dir=tmp_path, pool=pool)
    await pool.acquire("a", Path("/m/a"))
    pool.loading = "b"
    assert service.residency() == {"loading": "b", "loaded": ["a"]}


async def test_an_install_is_announced_when_it_starts_and_when_it_ends():
    installs: dict = {}
    seen: list[str] = []

    def failing(_feature):
        raise RuntimeError("no network")

    for runner in (lambda _f: None, failing):
        await perform_install(installs, "audio", runner, lambda: seen.append(installs["audio"]["status"]))
    assert seen == ["installing", "done", "installing", "error"]


async def test_every_download_status_is_announced(tmp_path):
    seen: list[str] = []

    async def runner(repo_id, target, state, cancel):
        state.downloaded_bytes = 1000

    manager = DownloadManager(
        target_dir=tmp_path / "models",
        state_path=tmp_path / "downloads.json",
        size_fn=lambda _r: 1000,
        runner=runner,
        on_change=lambda: seen.append(manager.snapshot()[0]["status"]),
    )
    manager.start("org/model")
    await manager._tasks["org/model"]
    assert seen == ["queued", "downloading", "done"]


# --- the stream --------------------------------------------------------------------------------


@contextlib.asynccontextmanager
async def _running(tmp_path):
    """The app on a real socket: TestClient reads a response to its end, and this one has none."""
    app = create_app(
        Settings(home_dir=tmp_path / "data", sessions_dir=tmp_path / "s", models_dir=tmp_path / "m")
    )
    server = _server(app, host="127.0.0.1", port=0, log_config=None)
    serving = asyncio.create_task(server.serve())
    try:
        while not server.started:
            assert not serving.done(), "the server did not start"
            await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        token = {"Authorization": f"Bearer {app.state.client_token}"}
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}", headers=token, timeout=10
        ) as client:
            yield app, client, server, serving
    finally:
        server.should_exit = True
        await asyncio.wait_for(serving, 10)


async def _snapshots(response):
    async for line in response.aiter_lines():
        if line.startswith("data: "):
            yield json.loads(line.removeprefix("data: "))


async def test_the_stream_starts_with_the_whole_state_and_follows_a_download(tmp_path):
    async with _running(tmp_path) as (app, client, _server_, _serving):
        gate = asyncio.Event()

        async def runner(repo_id, target, state, cancel):
            await gate.wait()

        manager = app.state.download_manager
        manager._runner, manager._size_fn = runner, lambda _r: 1000
        async with client.stream("GET", "/progress") as response:
            assert response.headers["content-type"].startswith("text/event-stream")
            events = _snapshots(response)
            assert await anext(events) == {
                "downloads": [], "installs": [], "loading": None, "loaded": [],
                "versions_revision": 0,
            }
            await client.post("/models/download", json={"repo_id": "org/model"})
            async for event in events:
                if event["downloads"][0]["status"] == "downloading":
                    break
            gate.set()
            async for event in events:
                if event["downloads"][0]["status"] == "done":
                    break


async def test_an_unchanged_state_is_not_sent_again(tmp_path):
    async with _running(tmp_path) as (app, client, _server_, _serving):
        async with client.stream("GET", "/progress") as response:
            events = _snapshots(response)
            await anext(events)
            app.state.progress.changed()
            await asyncio.sleep(0.05)
            app.state.versions_revision += 1
            app.state.progress.changed()
            assert (await anext(events))["versions_revision"] == 1


async def test_the_stream_needs_the_client_token(tmp_path):
    async with _running(tmp_path) as (_app, client, _server_, _serving):
        del client.headers["Authorization"]
        assert (await client.get("/progress")).status_code in (401, 403)


async def test_an_open_stream_does_not_hold_up_the_shutdown(tmp_path):
    # The desktop app sends SIGTERM and, two seconds later, SIGKILL. A server still waiting for
    # this stream at that point never reaches the clean-up of its engines and MCP servers.
    async with _running(tmp_path) as (_app, client, server, serving):
        async with client.stream("GET", "/progress") as response:
            events = _snapshots(response)
            await anext(events)
            started = time.monotonic()
            server.should_exit = True
            await asyncio.wait_for(asyncio.shield(serving), 5)
            assert time.monotonic() - started < 2


@pytest.mark.parametrize("online", [True, False])
async def test_a_version_check_is_announced_only_when_it_found_something(tmp_path, monkeypatch, online):
    # Offline, the check fails and stays due. The app answers an announcement with GET /preflight,
    # which starts the next check: announcing a failed one would make the two loop.
    import assistant.api.routes_setup as routes_setup

    found: dict = {}
    monkeypatch.setattr(
        routes_setup, "fetch_latest_versions",
        lambda _settings: found.update({"mlx-lm": "9.9"} if online else {}),
    )
    monkeypatch.setattr(routes_setup, "cached_latest_versions", lambda _settings: dict(found))
    monkeypatch.setattr(routes_setup, "latest_versions_fresh", lambda _settings: False)
    async with _running(tmp_path) as (app, client, _server_, _serving):
        await client.get("/preflight")
        await app.state.pypi_refresh_task
        assert app.state.versions_revision == (1 if online else 0)
