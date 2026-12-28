"""``GET /progress``: background work as it happens, over SSE.

Every event is a full snapshot, so a client needs no other request to catch up after a
reconnect:

    {"downloads": [...], "installs": [...], "loading": "model id" or null,
     "loaded": ["model id", ...], "versions_revision": 0}

``downloads`` and ``installs`` have the shape of ``GET /downloads`` and ``GET /setup/installs``.
``versions_revision`` moves when a look-up of the newest tool versions found something new:
``GET /preflight`` then has other "update available" flags.
"""

from __future__ import annotations

import json

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from assistant.api.sse import with_keepalive

router = APIRouter(tags=["progress"])


def _snapshot(state) -> dict:
    return {
        "downloads": state.download_manager.snapshot(),
        "installs": list(state.installs.values()),
        **state.model_service.residency(),
        "versions_revision": state.versions_revision,
    }


@router.get("/progress")
async def progress(request: Request):
    state = request.app.state

    async def events():
        sent = None
        async for _ in state.progress.watch():
            payload = json.dumps(_snapshot(state), ensure_ascii=False)
            if payload != sent:
                sent = payload
                yield f"data: {payload}\n\n"

    return StreamingResponse(with_keepalive(events()), media_type="text/event-stream")
