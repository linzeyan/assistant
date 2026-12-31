"""Speech through the installed mlx-audio, with a stand-in for the model, so nothing is downloaded.

Everything the backend calls is the package's own or is checked against its signature: the tests
that replaced the whole package stayed green while neither direction worked."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import fields
from unittest.mock import create_autospec

import pytest
from assistant.config import Settings
from assistant.models.mlx_audio import MlxAudioBackend
from assistant.models.mlx_engine import ModelLoadError

pytest.importorskip("mlx_audio", exc_type=ImportError)

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from mlx_audio import stt, tts  # noqa: E402
from mlx_audio.audio_io import read, write  # noqa: E402


def _model(monkeypatch, package, generate, result):
    """What ``package.load`` returns; ``generate`` is the real method whose arguments count."""
    model = type("Model", (), {})()
    model.generate = create_autospec(generate.__get__(object()), side_effect=result)
    monkeypatch.setattr(package, "load", create_autospec(package.load, return_value=model))


def test_fb20261231h_speech_to_text_answers_with_the_text(tmp_path, monkeypatch):
    from mlx_audio.stt.models.base import STTOutput
    from mlx_audio.stt.models.whisper.whisper import Model

    _model(monkeypatch, stt, Model.generate, lambda path: STTOutput(text=f"heard {path}"))
    assert MlxAudioBackend(tmp_path)._transcribe_sync("a.wav") == "heard a.wav"


def test_fb20261231h_the_default_speech_to_text_model_has_its_tokenizer():
    # whisper-tiny holds only weights; mlx-audio reads the tokenizer from the model's own folder.
    # The repos it can use are the ones named -asr-.
    assert "-asr-" in Settings().stt_model
    assert MlxAudioBackend.__init__.__defaults__ == (Settings().stt_model, Settings().tts_model)


def _whisper(folder):
    """A Whisper checkpoint of a few numbers with the vocabulary of every version before large-v3.
    Its weights make it say one word and stop."""
    from mlx.utils import tree_flatten, tree_map
    from mlx_audio.stt.models.whisper.whisper import Model, ModelDimensions
    from transformers import WhisperFeatureExtractor, WhisperTokenizer

    special = [
        "<|endoftext|>", "<|startoftranscript|>", "<|en|>", "<|translate|>", "<|transcribe|>",
        "<|startoflm|>", "<|startofprev|>", "<|nocaptions|>", "<|notimestamps|>",
        *(f"<|{i * 0.02:.2f}|>" for i in range(1501)),
    ]
    letters = [chr(c) for c in [*range(33, 127), *range(161, 173), *range(174, 512)]]
    vocab = {token: i for i, token in enumerate([*letters, *special])}
    folder.mkdir()
    WhisperTokenizer(
        vocab=vocab, merges=[], extra_special_tokens=special[1:]
    ).save_pretrained(folder)
    WhisperFeatureExtractor().save_pretrained(folder)

    size = dict(
        n_mels=80, n_audio_ctx=1500, n_audio_state=8, n_audio_head=1, n_audio_layer=1,
        n_vocab=len(vocab), n_text_ctx=448, n_text_state=8, n_text_head=1, n_text_layer=1,
    )
    (folder / "config.json").write_text(json.dumps(size | {"model_type": "whisper"}))
    model = Model(ModelDimensions(**size))
    decoder = tree_map(mx.zeros_like, model.decoder.parameters())
    decoder["ln"]["weight"] = mx.ones(8)
    # What it says after 0, 1, 2 and more tokens.
    says = np.array([vocab["<|0.00|>"], vocab["b"], *[vocab["<|endoftext|>"]] * 446])
    directions = {token: 9 * np.array([1, -1] * 4).repeat(n)[:8] for token, n in zip(says, (1, 2, 4))}
    embedding = np.zeros((len(vocab), 8))
    for token, direction in directions.items():
        embedding[token] = direction
    decoder["token_embedding"]["weight"] = mx.array(embedding)
    decoder["positional_embedding"] = mx.array(9 * embedding[says])
    model.decoder.update(decoder)
    mx.save_safetensors(
        str(folder / "model.safetensors"),
        {k: v.astype(mx.float32) for k, v in tree_flatten(model.parameters())},
    )
    return str(folder)


def test_fb20261231h_speech_to_text_stops_where_the_model_stops(tmp_path):
    # Whisper names one token differently before large-v3. Not knowing the name, mlx-audio took the
    # end mark for it and forbade that, so every transcript went on with made-up words.
    write(tmp_path / "a.wav", np.zeros(16000), 16000)
    backend = MlxAudioBackend(tmp_path, stt_model=_whisper(tmp_path / "model"))
    assert backend._transcribe_sync(str(tmp_path / "a.wav")) == "b"


def _speech(audio, sample_rate=24000):
    from mlx_audio.tts.models.base import GenerationResult

    rest = {f.name: None for f in fields(GenerationResult)}
    return GenerationResult(**rest | {"audio": audio, "sample_rate": sample_rate})


def test_fb20261231i_text_to_speech_leaves_one_file_with_all_of_it(tmp_path, monkeypatch):
    from mlx_audio.tts.models.kokoro.kokoro import Model

    # A model speaks a long text in pieces.
    _model(monkeypatch, tts, Model.generate, lambda text: iter(
        [_speech(mx.zeros(2400)), _speech(mx.ones(1200))]
    ))
    samples, rate = read(MlxAudioBackend(tmp_path)._speak_sync("One.\nTwo."))
    assert (len(samples), rate) == (3600, 24000)
    assert abs(samples[0]) < 0.01 and samples[-1] > 0.99


def test_fb20261231i_a_text_with_nothing_to_say_is_an_error(tmp_path, monkeypatch):
    from mlx_audio.tts.models.kokoro.kokoro import Model

    _model(monkeypatch, tts, Model.generate, lambda text: iter([]))
    with pytest.raises(RuntimeError, match="nothing to say"):
        MlxAudioBackend(tmp_path)._speak_sync("…")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(sys.version_info >= (3, 13), reason="misaki has no release for Python 3.13+")
def test_fb20261231i_the_default_voice_can_read_english(monkeypatch):
    # mlx-audio leaves the packages this voice needs to whoever installs it, and one of them
    # downloads its language data with pip at the first word unless it is already there.
    import spacy.cli
    from mlx_audio.tts.models.kokoro.pipeline import KokoroPipeline

    def download(name):
        raise AssertionError(f"would download {name}")

    monkeypatch.setattr(spacy.cli, "download", download)
    pipeline = KokoroPipeline("a", model=False, repo_id="nobody/nothing")
    [(_, phonemes, _)] = pipeline("Hello there, Zyxgorth.", voice="af_heart")
    assert "h" in phonemes and len(phonemes) > 10
    # A second copy of the code in sentencepiece, which chat models load: with both of them in one
    # process it crashes on exit. spaCy imports it whenever spacy-curated-transformers is there.
    assert "curated_tokenizers" not in sys.modules


@pytest.mark.parametrize("name, codec", [("note.oga", "libopus"), ("memo.m4a", "aac")])
def test_fb20261231j_a_voice_note_is_read_without_ffmpeg_on_the_path(
    tmp_path, monkeypatch, name, codec
):
    # Telegram's voice notes are Opus in an .oga file, which mlx-audio does not know, and the app
    # starts the backend with a PATH that has no ffmpeg.
    import imageio_ffmpeg
    from mlx_audio.stt.models.base import STTOutput
    from mlx_audio.stt.models.whisper.whisper import Model

    write(tmp_path / "tone.wav", np.sin(np.arange(16000) / 10), 16000)
    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", tmp_path / "tone.wav",
         "-c:a", codec, tmp_path / name], check=True,
    )
    monkeypatch.setenv("PATH", "/usr/bin:/bin")

    def listen(path):
        samples, rate = read(path, always_2d=True)
        return STTOutput(text=f"{len(samples) / rate:.1f} s")

    _model(monkeypatch, stt, Model.generate, listen)
    assert MlxAudioBackend(tmp_path)._transcribe_sync(str(tmp_path / name)) in ("1.0 s", "1.1 s")


def test_a_file_that_is_no_audio_is_an_error(tmp_path, monkeypatch):
    from mlx_audio.stt.models.whisper.whisper import Model

    _model(monkeypatch, stt, Model.generate, lambda path: pytest.fail("reached the model"))
    (tmp_path / "note.oga").write_text("hello")
    with pytest.raises(RuntimeError, match="could not read this audio file"):
        MlxAudioBackend(tmp_path)._transcribe_sync(str(tmp_path / "note.oga"))


def test_fb20261231f_a_real_speech_model_does_not_run_its_own_code(tmp_path, monkeypatch):
    # mlx-audio itself loads this one, a Qwen3-ASR checkpoint of a few numbers, and tells
    # transformers to trust it.
    from transformers import dynamic_module_utils

    from tests.test_mlx_engine import _auto_map_model

    monkeypatch.setattr(dynamic_module_utils, "HF_MODULES_CACHE", str(tmp_path / "modules"))
    folder = tmp_path / "model"
    ran = _auto_map_model(folder)
    (folder / "config.json").write_text(json.dumps({
        "model_type": "qwen3_asr",
        "audio_config": {
            "encoder_layers": 1, "encoder_attention_heads": 1, "encoder_ffn_dim": 8, "d_model": 8,
            "output_dim": 8, "downsample_hidden_size": 8, "num_mel_bins": 8,
        },
        "text_config": {
            "vocab_size": 8, "hidden_size": 8, "intermediate_size": 8, "num_hidden_layers": 1,
            "num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": 8,
        },
    }))
    mx.save_safetensors(str(folder / "model.safetensors"), {})
    with pytest.raises(ModelLoadError, match="contains its own program code"):
        MlxAudioBackend(tmp_path, stt_model=str(folder))._transcribe_sync("a.wav")
    assert not ran.exists()
    # The model does bring code that would run: outside the guard, mlx-audio runs it.
    with pytest.raises(Exception):
        stt.load(str(folder))
    assert ran.exists()
