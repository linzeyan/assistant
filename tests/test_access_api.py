"""Who may call the HTTP API (assistant/api/access.py).

The API runs shell commands through the agent. Loopback-only binding doesn't stop a web page:
DNS rebinding lets it reach 127.0.0.1 under its own domain name. So the Host header must name
loopback too, and anything off-machine needs the api token.
"""

from __future__ import annotations

from assistant.config import Settings
from assistant.main import create_app
from fastapi.testclient import TestClient
from starlette.datastructures import URL
from starlette.requests import HTTPConnection


def _client(tmp_path, client_ip="127.0.0.1", host="127.0.0.1:9981", token=None, app_token=True):
    # Used as a context manager so the lifespan runs and the routes have their state.
    # app_token: send the per-process client token the desktop app reads from its file.
    app = create_app(Settings(sessions_dir=tmp_path / "s", models_dir=tmp_path / "m", api_token=token))
    headers = {"Authorization": f"Bearer {app.state.client_token}"} if app_token else {}
    return TestClient(app, base_url=f"http://{host}", client=(client_ip, 50000), headers=headers)


def test_local_client_addressing_loopback_is_allowed(tmp_path):
    for host in ("127.0.0.1:9981", "localhost:9981", "[::1]:9981"):
        with _client(tmp_path, host=host) as c:
            assert c.get("/sessions").status_code == 200


def test_dns_rebinding_page_is_refused(tmp_path):
    # Same loopback connection a rebinding page would make, but under the attacker's name —
    # refused even if it somehow held the client token.
    with _client(tmp_path, host="attacker.example:9981") as c:
        assert c.get("/sessions").status_code == 403


def test_client_token_does_not_work_from_off_the_machine(tmp_path):
    with _client(tmp_path, client_ip="192.168.1.20", host="192.168.1.5:9981") as c:
        assert c.get("/sessions").status_code == 403


def test_remote_client_needs_the_token(tmp_path):
    remote = dict(client_ip="192.168.1.20", host="192.168.1.5:9981", app_token=False)
    with _client(tmp_path, **remote) as c:
        assert c.get("/sessions").status_code == 403  # no token configured
    with _client(tmp_path, token="s3cret", **remote) as c:
        assert c.get("/sessions").status_code == 403
        assert c.get("/sessions", headers={"Authorization": "Bearer wrong"}).status_code == 403
        # Both header shapes real clients send: OpenAI SDKs (Bearer) and Claude Code (x-api-key).
        assert c.get("/sessions", headers={"Authorization": "Bearer s3cret"}).status_code == 200
        assert c.get("/sessions", headers={"x-api-key": "s3cret"}).status_code == 200


def test_the_host_header_does_not_decide_the_path(tmp_path, monkeypatch):
    # request.url begins with whatever Host says. Starlette checks Host since 1.0.1; this is the
    # address it built before that.
    monkeypatch.setattr(HTTPConnection, "url", property(
        lambda self: URL(f"http://{self.headers['host']}{self.scope['path']}")
    ))
    with _client(tmp_path, app_token=False) as c:
        # Another account on this Mac, with no token, dressing a private route up as /v1/.
        assert c.get("/sessions", headers={"Host": "127.0.0.1:9981/v1/?"}).status_code == 403
        # The other way round: /v1/ must stay /v1/, which takes only JSON.
        r = c.post("/v1/messages", headers={"Host": "127.0.0.1:9981/x?", "Content-Type": "text/plain"})
        assert r.status_code == 415
