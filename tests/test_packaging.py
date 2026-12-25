"""The packaging script, run for real in a throwaway repo; the compiler, uv and codesign are stubs."""

import os
import plistlib
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
APP = Path("apps/assistant-mac")


def _stub(path: Path, body: str = "") -> None:
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)


@pytest.mark.skipif(shutil.which("plutil") is None, reason="package.sh needs macOS; CI runs this in the package job")
def test_fb20261225a_the_app_reports_the_version_it_was_released_as(tmp_path):
    """v0.5.0 and v0.6.0 both said 0.1.0 in Finder and About, so nobody could tell which one they had."""
    repo, bin_dir = tmp_path / "repo", tmp_path / "bin"
    bin_dir.mkdir()
    shutil.copytree(ROOT / APP / "Resources", repo / APP / "Resources")
    shutil.copytree(ROOT / APP / "scripts", repo / APP / "scripts")
    _stub(bin_dir / "swift", "mkdir -p .build/release && touch .build/release/assistant-mac")
    _stub(bin_dir / "uv")
    _stub(bin_dir / "codesign")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    for args in (
        ["init", "-q"],
        ["commit", "-q", "--no-gpg-sign", "--no-verify", "--allow-empty", "-m", "x"],
        ["-c", "tag.gpgSign=false", "tag", "v9.8.7"],
    ):
        subprocess.run([*git, *args], check=True, env=env)

    subprocess.run(["bash", str(repo / APP / "scripts/package.sh")], check=True, env=env, capture_output=True)

    info = plistlib.loads((repo / "dist/Assistant.app/Contents/Info.plist").read_bytes())
    assert info["CFBundleShortVersionString"] == "9.8.7"
