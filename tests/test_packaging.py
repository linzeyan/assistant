"""The packaging script, run for real in a throwaway repo; the compiler, uv and codesign are stubs."""

import os
import plistlib
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
APP = Path("apps/assistant-mac")


def _stub(path: Path, body: str = "") -> None:
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)


def _package(tmp_path) -> Path:
    """The Contents folder of an app packaged at the tag v9.8.7."""
    repo, bin_dir = tmp_path / "repo", tmp_path / "bin"
    bin_dir.mkdir()
    shutil.copytree(ROOT / APP / "Resources", repo / APP / "Resources")
    shutil.copytree(ROOT / APP / "scripts", repo / APP / "scripts")
    _stub(bin_dir / "swift", "mkdir -p .build/release && touch .build/release/assistant-mac")
    for name in ("pyproject.toml", "uv.lock"):
        shutil.copy(ROOT / name, repo / name)
    _stub(bin_dir / "uv", f'[ "$1" = build ] || exec {shutil.which("uv")} "$@"')
    _stub(bin_dir / "codesign")
    # conftest.py moves the XDG folders, where a version manager looks for the uv behind its shim.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "XDG_"))}
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    for args in (
        ["init", "-q"],
        ["commit", "-q", "--no-gpg-sign", "--no-verify", "--allow-empty", "-m", "x"],
        ["-c", "tag.gpgSign=false", "tag", "v9.8.7"],
    ):
        subprocess.run([*git, *args], check=True, env=env)

    subprocess.run(["bash", str(repo / APP / "scripts/package.sh")], check=True, env=env, capture_output=True)

    return repo / "dist/Assistant.app/Contents"


needs_macos = pytest.mark.skipif(
    shutil.which("plutil") is None, reason="package.sh needs macOS; CI runs this in the package job"
)


@needs_macos
def test_fb20261225a_the_app_reports_the_version_it_was_released_as(tmp_path):
    """v0.5.0 and v0.6.0 both said 0.1.0 in Finder and About, so nobody could tell which one they had."""
    info = plistlib.loads((_package(tmp_path) / "Info.plist").read_bytes())
    assert info["CFBundleShortVersionString"] == "9.8.7"


@needs_macos
def test_the_app_carries_the_versions_of_uv_lock(tmp_path):
    """bootstrap.sh installs what this file says, so nothing in it may move after the release."""
    text = (_package(tmp_path) / "Resources/backend/requirements.txt").read_text()
    lines = [line for line in text.splitlines() if re.match(r"[a-z0-9]", line)]
    commit = r"@ git\+https://\S+@[0-9a-f]{40}"
    loose = [line for line in lines if not re.search(rf"==|{commit}|@ https://\S+", line)]
    assert len(lines) > 100 and loose == []
    names = {re.split(r"[ =]", line, maxsplit=1)[0] for line in lines}
    assert {"starlette", "mlx-lm", "mlx-vlm", "mlx-audio", "mlx-video", "anthropic"} <= names
    assert text.count("--hash=sha256:") > len(lines)
