"""Tests for the Raspberry Pi badge program and the laptop's connection to it.
No Pi needed: the camera and microphone are replaced with stand-ins."""
import importlib.util
import io
import threading
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from reality_check.badge import BadgeClient, BadgeUnavailable

flask = pytest.importorskip("flask")

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("badge_server", ROOT / "badge" / "badge_server.py")
badge_server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(badge_server)


def jpeg_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), (90, 90, 90)).save(buf, format="JPEG")
    return buf.getvalue()


def wav_seconds(data):
    with wave.open(io.BytesIO(data)) as w:
        return w.getnframes() / w.getframerate()


# ---------- the 10-second sound memory ----------

def test_rolling_audio_keeps_only_last_10_seconds():
    a = badge_server.RollingAudio(sample_rate=16000, seconds=10)
    a.add(np.ones(16000 * 3, dtype=np.int16))
    assert wav_seconds(a.wav_bytes()) == pytest.approx(3.0)
    for _ in range(15):                       # 15 more seconds in 1-second chunks
        a.add(np.full(16000, 7, dtype=np.int16))
    data = a.wav_bytes()
    assert wav_seconds(data) == pytest.approx(10.0)
    with wave.open(io.BytesIO(data)) as w:
        samples = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    assert (samples == 7).all()               # the oldest sound is gone


def test_rolling_audio_empty_is_valid_wav():
    assert wav_seconds(badge_server.RollingAudio().wav_bytes()) == 0


# ---------- the badge's web server ----------

class RecordingMotor:
    def __init__(self):
        self.played = []

    def play(self, ms):
        self.played.append(ms)


def make_badge_app(monkeypatch, token="secret", motor=None):
    monkeypatch.setattr(badge_server, "TOKEN", token)
    audio = badge_server.RollingAudio()
    audio.add(np.zeros(16000, dtype=np.int16))
    return badge_server.create_app(jpeg_bytes, audio, motor)


def test_badge_requires_token(monkeypatch):
    c = make_badge_app(monkeypatch).test_client()
    assert c.get("/frame").status_code == 403
    assert c.get("/room_audio", headers={"X-Badge-Token": "wrong"}).status_code == 403
    r = c.get("/frame", headers={"X-Badge-Token": "secret"})
    assert r.status_code == 200 and r.mimetype == "image/jpeg"
    assert c.get("/health").json == {"ok": True}


# ---------- the laptop talking to a running badge ----------

@pytest.fixture
def running_badge(monkeypatch):
    from werkzeug.serving import make_server
    srv = make_server("127.0.0.1", 0, make_badge_app(monkeypatch))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_client_gets_frame_and_sound(running_badge):
    frame, room = BadgeClient(running_badge, token="secret").capture()
    assert Image.open(io.BytesIO(frame)).size == (320, 240)
    assert wav_seconds(room) == pytest.approx(1.0)


def test_client_wrong_token_is_unavailable(running_badge):
    with pytest.raises(BadgeUnavailable):
        BadgeClient(running_badge, token="wrong").capture()


def test_client_unreachable_badge_is_unavailable():
    with pytest.raises(BadgeUnavailable):
        BadgeClient("http://127.0.0.1:9", timeout=0.5).capture()


# ---------- the app server prefers the badge, then falls back to the phone ----------

class FakeBadge:
    def __init__(self, works=True):
        self.works = works
        self.buzzed = []
        self.buzz_event = threading.Event()

    def capture(self):
        if not self.works:
            raise BadgeUnavailable("off")
        return jpeg_bytes(), b"RIFF"

    def buzz(self, ms):
        self.buzzed.append(ms)
        self.buzz_event.set()
        return self.works


@pytest.fixture
def server_module(monkeypatch):
    pytest.importorskip("fastapi")
    monkeypatch.setenv("USE_FAKE_MODELS", "1")
    import importlib
    import server
    importlib.reload(server)
    return server


def test_server_uses_badge_when_phone_sends_no_photo(server_module, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setattr(server_module, "badge", FakeBadge(works=True))
    r = TestClient(server_module.app).post("/api/check", data={"question_text": "Is there a cup?"})
    assert r.json()["answer"] != "unavailable" and r.json()["source"] == "camera"


def test_server_falls_back_to_phone_photo_when_badge_is_off(server_module, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setattr(server_module, "badge", FakeBadge(works=False))
    r = TestClient(server_module.app).post("/api/check", files={"frame": ("f.jpg", jpeg_bytes(), "image/jpeg")},
                                           data={"question_text": "Is there a cup?"})
    assert r.json()["answer"] != "unavailable"


def test_server_with_badge_off_and_no_phone_photo(server_module, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setattr(server_module, "badge", FakeBadge(works=False))
    r = TestClient(server_module.app).post("/api/check", data={"question_text": "Is there a cup?"})
    assert r.json()["answer"] == "unavailable"


# ---------- vibration motor ----------

def test_pattern_validation():
    assert badge_server.valid_pattern([150, 120, 150])
    assert not badge_server.valid_pattern([])
    assert not badge_server.valid_pattern([5000])
    assert not badge_server.valid_pattern([1500, 100, 1500])
    assert not badge_server.valid_pattern("buzz")
    assert not badge_server.valid_pattern([1.5])


def test_haptic_endpoint(monkeypatch):
    motor = RecordingMotor()
    c = make_badge_app(monkeypatch, motor=motor).test_client()
    assert c.post("/haptic", json={"ms": [150]}).status_code == 403
    h = {"X-Badge-Token": "secret"}
    assert c.post("/haptic", json={"ms": [9999]}, headers=h).status_code == 400
    assert c.post("/haptic", json={"ms": [150, 120, 150]}, headers=h).status_code == 200
    assert motor.played == [[150, 120, 150]]


def test_motor_plays_pattern_and_ends_off():
    events, done = [], threading.Event()
    def off():
        events.append("off")
        if len(events) >= 4:
            done.set()
    motor = badge_server.HapticMotor(lambda: events.append("on"), off, sleep=lambda s: None)
    motor.play([150, 120, 150])
    assert done.wait(2)
    assert events == ["on", "off", "on", "off"]


def test_client_buzz(running_badge_with_motor):
    url, motor = running_badge_with_motor
    assert BadgeClient(url, token="secret").buzz([500]) is True
    assert motor.played == [[500]]
    assert BadgeClient("http://127.0.0.1:9", timeout=0.5).buzz([500]) is False


@pytest.fixture
def running_badge_with_motor(monkeypatch):
    from werkzeug.serving import make_server
    motor = RecordingMotor()
    srv = make_server("127.0.0.1", 0, make_badge_app(monkeypatch, motor=motor))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}", motor
    srv.shutdown()


def test_server_buzzes_badge_with_the_answer(server_module, monkeypatch):
    from fastapi.testclient import TestClient
    from reality_check import haptics
    fake = FakeBadge(works=True)
    monkeypatch.setattr(server_module, "badge", fake)
    r = TestClient(server_module.app).post("/api/check", data={"question_text": "I want to hurt myself"})
    assert fake.buzz_event.wait(2)
    assert fake.buzzed[-1] == haptics.PATTERNS["crisis"] == r.json()["haptic"]["ms"]


def test_server_press_ticks_the_badge(server_module, monkeypatch):
    from fastapi.testclient import TestClient
    from reality_check import haptics
    fake = FakeBadge(works=True)
    monkeypatch.setattr(server_module, "badge", fake)
    TestClient(server_module.app).post("/api/press")
    assert fake.buzz_event.wait(2) and fake.buzzed[-1] == haptics.PATTERNS["listening"]


def test_server_practice_buzzes_the_badge(server_module, monkeypatch):
    from fastapi.testclient import TestClient
    from reality_check import haptics
    fake = FakeBadge(works=True)
    monkeypatch.setattr(server_module, "badge", fake)
    TestClient(server_module.app).post("/api/practice", json={"pattern": "cant_tell"})
    assert fake.buzz_event.wait(2) and fake.buzzed[-1] == haptics.PATTERNS["cant_tell"]
