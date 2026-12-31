"""Native audio backend via mlx-audio (speech-to-text + text-to-speech).

Two capabilities the agent can use as tools: ``transcribe`` (STT, e.g. for Telegram
voice notes) and ``speak`` (TTS, to voice a reply). Speech-to-speech is left for
later behind the same seam. Optional and defensive; generation runs in a worker
thread because MLX is blocking.
"""

from __future__ import annotations

import asyncio
import importlib.util
import subprocess
import tempfile
import uuid
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .mlx_engine import no_bundled_code


class AudioService(ABC):
    @abstractmethod
    def available(self) -> bool: ...

    @abstractmethod
    async def transcribe(self, audio_path: str) -> str:
        """Transcribe an audio file to text (STT)."""

    @abstractmethod
    async def speak(self, text: str) -> Path:
        """Synthesise speech for ``text`` and return the saved audio path (TTS)."""


class MlxAudioBackend(AudioService):
    def __init__(
        self,
        audio_dir: Path,
        stt_model: str = "mlx-community/whisper-tiny-asr-fp16",
        tts_model: str = "mlx-community/Kokoro-82M-bf16",
    ):
        self._dir = Path(audio_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._stt_model = stt_model
        self._tts_model = tts_model

    def available(self) -> bool:
        return importlib.util.find_spec("mlx_audio") is not None

    async def transcribe(self, audio_path: str) -> str:
        if not self.available():
            raise RuntimeError(
                'audio requires mlx-audio. Install with: uv pip install -e ".[audio]"'
            )
        return await asyncio.to_thread(self._transcribe_sync, audio_path)

    async def speak(self, text: str) -> Path:
        if not self.available():
            raise RuntimeError(
                'audio requires mlx-audio. Install with: uv pip install -e ".[audio]"'
            )
        return await asyncio.to_thread(self._speak_sync, text)

    def _transcribe_sync(self, audio_path: str) -> str:
        from mlx_audio.stt import load
        from mlx_audio.stt.models.whisper.whisper import Model as Whisper

        with no_bundled_code(), _decodable(audio_path) as path:
            model = load(self._stt_model)
            if isinstance(model, Whisper):
                # "unknown" is the same token as the end of the text, which mlx-audio would forbid.
                model.get_tokenizer().hf_tokenizer.unk_token = None
            return model.generate(path).text

    def _speak_sync(self, text: str) -> Path:
        import mlx.core as mx
        from mlx_audio.audio_io import write
        from mlx_audio.tts import load

        with no_bundled_code():
            parts = list(load(self._tts_model).generate(text=text))
        if not parts:
            raise RuntimeError(f"{self._tts_model} found nothing to say in this text")
        out = self._dir / f"tts_{uuid.uuid4().hex[:8]}.wav"
        write(out, mx.concatenate([part.audio for part in parts]), parts[0].sample_rate)
        return out


@contextmanager
def _decodable(audio_path: str) -> Iterator[str]:
    """The path of a file mlx-audio can read by itself. It hands every other format to an ffmpeg
    and ffprobe on PATH, which the app's backend doesn't have, and it goes by the extension."""
    if Path(audio_path).suffix.lower() in (".wav", ".mp3", ".flac"):
        yield audio_path
        return
    import imageio_ffmpeg

    with tempfile.TemporaryDirectory(prefix="assistant-stt-") as folder:
        wav = f"{folder}/audio.wav"
        done = subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", f"file:{audio_path}", wav],
            stdin=subprocess.DEVNULL, capture_output=True, text=True,
        )
        if done.returncode != 0:
            raise RuntimeError(f"could not read this audio file: {done.stderr.strip()[-300:]}")
        yield wav
