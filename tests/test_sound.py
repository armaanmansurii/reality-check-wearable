"""Sound check: WAV reading, Silero VAD, the decision rules, the own-voice filter, and the endpoints."""
import io
import wave

import numpy as np
import pytest

from reality_check.config import Settings
from reality_check.fakes import FakeEmbedder
from reality_check.sound import (SR, PlaceholderSoundChecker, SoundChecker, decide, decode_wav, group_scores,
                                 load_sound_checker, speech_segments, to_16k, to_wav_bytes)
from reality_check.voiceprint import OwnVoice, cosine

S = Settings()


def tone(freq, seconds=3.0, amp=0.3, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def wav(x, sr=SR, width=2, channels=1):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(sr)
        data = np.repeat(x, channels)
        if width == 1:
            w.writeframes(((data * 127) + 128).astype(np.uint8).tobytes())
        elif width == 2:
            w.writeframes((data * 32767).astype("<i2").tobytes())
        elif width == 3:
            v = (data * 8388607).astype(np.int32)
            w.writeframes(np.stack([v & 255, (v >> 8) & 255, (v >> 16) & 255], 1).astype(np.uint8).tobytes())
        else:
            w.writeframes((data * 2147483647).astype("<i4").tobytes())
    return buf.getvalue()


# ---------- reading audio ----------

@pytest.mark.parametrize("width", [1, 2, 3, 4])
@pytest.mark.parametrize("channels", [1, 2])
def test_decode_wav_formats(width, channels):
    x = tone(440, 0.5)
    y, sr = decode_wav(wav(x, width=width, channels=channels))
    assert sr == SR and len(y) == len(x)
    assert np.max(np.abs(y - x)) < (0.02 if width == 1 else 1e-3)


def test_resample_and_roundtrip():
    x = tone(300, 1.0, sr=44100)
    y = to_16k(x, 44100)
    assert abs(len(y) - SR) <= 1
    z, sr = decode_wav(to_wav_bytes(y))
    assert sr == SR and np.max(np.abs(z - y)) < 1e-3


# ---------- Silero VAD ----------

def test_silero_vad_hears_no_speech_in_silence_or_a_tone():
    pytest.importorskip("onnxruntime")
    from reality_check.sound import SileroVAD
    vad = SileroVAD()
    for x in [np.zeros(SR * 2, np.float32), tone(440, 2.0)]:
        probs = vad.frame_probs(x)
        assert len(probs) == (len(x) - 512) // 512 + 1
        assert speech_segments(probs, S.vad_threshold) == []


def test_speech_segments_merge_and_drop():
    probs = np.array([0.9] * 10 + [0.1] * 2 + [0.9] * 10 + [0.1] * 20 + [0.9] * 3, np.float32)
    segs = speech_segments(probs, 0.5, min_speech_s=0.25, min_gap_s=0.1)
    assert len(segs) == 1 and segs[0][0] == 0.0       # short gap merged, 3-frame blip dropped


# ---------- the decision ----------

def test_decide_rules():
    quiet = {"speech": 0.0, "tv": 0.0, "music": 0.0}
    assert decide(3.0, None, S)[0] == "yes"
    assert decide(3.0, quiet, S)[0] == "yes"
    assert decide(3.0, {**quiet, "tv": 0.5}, S)[0] == "tv_or_music"
    assert decide(0.0, {**quiet, "music": 0.8}, S)[0] == "tv_or_music"
    assert decide(0.0, quiet, S)[0] == "no"
    assert decide(S.unsure_speech_seconds + 0.1, quiet, S)[0] == "cant_tell"
    assert decide(0.0, quiet, S, own_voice_s=5.0) == ("no", "only your own voice")


def test_group_scores():
    g = group_scores({"Speech": 0.9, "Television": 0.2, "Music": 0.1, "Pop music": 0.4, "Dog": 0.9})
    assert g == {"speech": 0.9, "tv": 0.2, "music": 0.4}


class FakeVAD:
    """Calls any frame louder than 0.05 'speech'."""

    def frame_probs(self, x):
        n = (len(x) - 512) // 512 + 1
        return np.array([float(np.sqrt(np.mean(x[i * 512:(i + 1) * 512] ** 2)) > 0.05) for i in range(n)], np.float32)


class FakeTagger:
    def __init__(self, tags):
        self.tags = tags

    def scores(self, x):
        return self.tags


def test_checker_end_to_end_with_fakes():
    c = SoundChecker(S, vad=FakeVAD())
    assert c.check(to_wav_bytes(np.zeros(SR * 3, np.float32)))["answer"] == "no"          # silence
    loud = to_wav_bytes(tone(200, 4.0))
    assert c.check(loud)["answer"] == "yes"
    assert SoundChecker(S, vad=FakeVAD(), tagger=FakeTagger({"Television": 0.6})).check(loud)["answer"] == "tv_or_music"
    assert c.check(b"not a wav")["answer"] == "cant_tell"
    assert c.check(to_wav_bytes(tone(200, 0.5)))["answer"] == "cant_tell"               # under 1 second
    assert c.check(None)["answer"] == "cant_tell"


def test_loader_falls_back_safely():
    assert isinstance(load_sound_checker(Settings(sound_checker="placeholder")), PlaceholderSoundChecker)
    pytest.importorskip("onnxruntime")
    c = load_sound_checker(Settings(sound_checker="silero"))
    assert isinstance(c, SoundChecker) and c.tagger is None


# ---------- own voice ----------

def test_own_voice_enroll_match_and_forget(tmp_path):
    ov = OwnVoice(tmp_path / "voiceprint.json", embedder=FakeEmbedder(), threshold=0.999)
    with pytest.raises(ValueError):
        ov.enroll(to_wav_bytes(tone(150, 3.0)))                     # too short
    info = ov.enroll(to_wav_bytes(tone(150, 12.0)))
    assert ov.enrolled and info["windows"] == 4 and info["consistency"] > 0.99
    saved = (tmp_path / "voiceprint.json").read_text()
    assert "vector" in saved and len(saved) < 2000                    # only numbers, not the recording
    assert ov.is_user(tone(150, 2.0)) and not ov.is_user(tone(2500, 2.0))
    assert not ov.is_user(tone(150, 0.5))                             # too short to judge: still counts as speech
    assert OwnVoice(tmp_path / "voiceprint.json", embedder=FakeEmbedder()).enrolled   # survives restart
    ov.forget()
    assert not ov.enrolled and not (tmp_path / "voiceprint.json").exists()


def test_checker_ignores_own_voice(tmp_path):
    ov = OwnVoice(tmp_path / "vp.json", embedder=FakeEmbedder(), threshold=0.999)
    ov.enroll(to_wav_bytes(tone(150, 12.0)))
    c = SoundChecker(S, vad=FakeVAD(), own_voice=ov)
    mine = c.check(to_wav_bytes(tone(150, 4.0)))
    assert mine["answer"] == "no" and mine["reason"] == "only your own voice"
    assert c.check(to_wav_bytes(tone(2500, 4.0)))["answer"] == "yes"


def test_cosine():
    assert cosine(np.array([1.0, 0]), np.array([1.0, 0])) == pytest.approx(1.0)
    assert cosine(np.array([1.0, 0]), np.array([0, 1.0])) == pytest.approx(0.0)


# ---------- server ----------

@pytest.fixture
def client(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    monkeypatch.setenv("USE_FAKE_MODELS", "1")
    monkeypatch.setenv("VERA_DATA_DIR", str(tmp_path / "vera"))
    import importlib
    import server
    importlib.reload(server)
    from fastapi.testclient import TestClient
    return TestClient(server.app)


def test_voice_endpoints(client):
    assert client.get("/api/voice").json() == {"enrolled": False}
    short = client.post("/api/voice/enroll", files={"audio": ("v.wav", to_wav_bytes(tone(150, 2.0)), "audio/wav")})
    assert short.status_code == 400
    ok = client.post("/api/voice/enroll", files={"audio": ("v.wav", to_wav_bytes(tone(150, 12.0)), "audio/wav")})
    assert ok.status_code == 200 and client.get("/api/voice").json() == {"enrolled": True}
    client.delete("/api/my-data")
    assert client.get("/api/voice").json() == {"enrolled": False}


# ---------------------------------------------------------------- 15 s clips: AST must hear the newest sound too

def test_tagger_windows_cover_the_whole_clip_and_end_at_the_newest_sound():
    from reality_check.sound import AST_WINDOW, tagger_windows
    x = np.arange(15 * SR)
    parts = tagger_windows(x)
    assert len(parts) == 2 and all(len(p) == AST_WINDOW for p in parts)
    assert parts[0][0] == 0 and parts[-1][-1] == x[-1]
    assert set(np.concatenate(parts)) == set(x)
    assert len(tagger_windows(x[:10 * SR])) == 1                       # short clips are scored once, as before
    long = np.arange(40 * SR)
    assert set(np.concatenate(tagger_windows(long))) == set(long)


@pytest.mark.parametrize("start_s", [0, 4, 10])
def test_a_tv_heard_in_only_part_of_the_clip_is_still_noticed(start_s):
    from reality_check.sound import AST_WINDOW, ASTTagger
    tagger = ASTTagger.__new__(ASTTagger)                              # no model: a loud part stands in for a TV

    def one(x):
        x = x[:AST_WINDOW]                                             # the real model drops the rest
        return {"Television": 0.9 if np.abs(x).max() > 0.5 else 0.0, "Speech": 0.8}
    tagger._scores_one = one
    x = np.zeros(15 * SR, np.float32)
    x[start_s * SR:(start_s + 5) * SR] = 1.0
    assert group_scores(tagger.scores(x))["tv"] == 0.9
