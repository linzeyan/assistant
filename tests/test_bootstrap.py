"""bootstrap.sh, run for real with uv; the packages are empty wheels in a local folder."""

import hashlib
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

BOOTSTRAP = Path(__file__).resolve().parent.parent / "apps/assistant-mac/scripts/bootstrap.sh"


def _wheel(folder: Path, name: str, version: str, *, metadata: str = "", scripts: str = "") -> Path:
    folder.mkdir(exist_ok=True)
    path, info = folder / f"{name}-{version}-py3-none-any.whl", f"{name}-{version}.dist-info"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"{name}.py", "def run(): pass\n")
        z.writestr(f"{info}/METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n{metadata}")
        z.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        if scripts:
            z.writestr(f"{info}/entry_points.txt", f"[console_scripts]\n{scripts}\n")
        z.writestr(f"{info}/RECORD", "")
    return path


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")
def test_the_app_installs_and_updates_to_the_locked_versions(tmp_path):
    """Users got whatever was newest on the day they installed, a set nobody had tested."""
    index = tmp_path / "index"
    old = _wheel(index, "dep", "1.0")
    _wheel(index, "dep", "2.0")
    wheel = _wheel(
        tmp_path / "app", "assistant", "0.1.0", scripts="assistant-server = assistant:run",
        metadata="Provides-Extra: all\nRequires-Dist: dep>=1.0; extra == 'all'\n",
    )
    lock = tmp_path / "app/requirements.txt"
    lock.write_text(f"dep==1.0 \\\n    --hash=sha256:{hashlib.sha256(old.read_bytes()).hexdigest()}\n")
    # Everything but the download of an interpreter is uv itself.
    uv = tmp_path / "uv"
    uv.write_text(f'#!/bin/sh\n[ "$1" = python ] || exec {shutil.which("uv")} "$@"\n')
    uv.chmod(0o755)
    venv = tmp_path / "venv"
    # conftest.py moves the XDG folders, where a version manager looks for the uv behind its shim.
    env = {k: v for k, v in os.environ.items() if not k.startswith("XDG_")} | {
        "UV": str(uv), "VENV_DIR": str(venv), "WHEEL": str(wheel), "LOCK": str(lock),
        "PYTHON_VERSION": f"{sys.version_info.major}.{sys.version_info.minor}",
        "UV_NO_INDEX": "1", "UV_OFFLINE": "1", "UV_FIND_LINKS": str(index),
        "UV_CACHE_DIR": str(tmp_path / "cache"),
    }
    pip = [str(uv), "pip"]
    python = ["--python", str(venv / "bin/python")]

    def bootstrap():
        return subprocess.run(["bash", str(BOOTSTRAP)], env=env, capture_output=True, text=True)

    def installed():
        out = subprocess.run([*pip, "freeze", *python], env=env, check=True, capture_output=True, text=True)
        return [line for line in out.stdout.splitlines() if line.startswith("dep")]

    first = bootstrap()
    assert first.returncode == 0, first.stderr
    assert installed() == ["dep==1.0"]
    # What the app compares with its own files to know that it brought something new.
    marker = (venv / ".assistant-wheel-sha").read_text().strip()
    assert marker == hashlib.sha256(wheel.read_bytes() + lock.read_bytes()).hexdigest()

    # A venv from before the lock counted.
    subprocess.run([*pip, "install", *python, "dep==2.0"], env=env, check=True, capture_output=True)
    assert bootstrap().returncode == 0
    assert installed() == ["dep==1.0"]

    # A package that is not the one that was locked stops the install.
    lock.write_text(f"dep==2.0 --hash=sha256:{'0' * 64}\n")
    assert bootstrap().returncode != 0
    assert installed() == ["dep==1.0"]
