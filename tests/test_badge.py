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

from reality_check.badge import BadgeClient, BadgeUnavailable, open_media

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


KEY = bytes(range(32))


def make_badge_app(monkeypatch, token="secret", motor=None):
    monkeypatch.setattr(badge_server, "TOKEN", token)
    audio = badge_server.RollingAudio()
    audio.add(np.zeros(16000, dtype=np.int16))
    return badge_server.create_app(jpeg_bytes, audio, motor, media_key=KEY)


def test_badge_requires_token(monkeypatch):
    c = make_badge_app(monkeypatch).test_client()
    assert c.get("/frame").status_code == 403
    assert c.get("/room_audio", headers={"X-Badge-Token": "wrong"}).status_code == 403
    r = c.get("/frame", headers={"X-Badge-Token": "secret"})
    assert r.status_code == 200 and r.mimetype == "application/octet-stream"
    assert open_media(r.data, "frame", KEY) == jpeg_bytes()
    assert c.get("/health").json == {"ok": True}


def test_badge_media_is_encrypted_on_the_wifi(monkeypatch):
    """Someone on the same Wi-Fi who copies the token still gets only ciphertext without the Bluetooth-only key."""
    from nacl.exceptions import CryptoError
    c = make_badge_app(monkeypatch).test_client()
    frame = c.get("/frame", headers={"X-Badge-Token": "secret"}).data
    sound = c.get("/room_audio", headers={"X-Badge-Token": "secret"}).data
    assert b"\xff\xd8" not in frame[:64] and b"RIFF" not in sound and b"WAVE" not in sound
    assert open_media(sound, "room_audio", KEY)[:4] == b"RIFF"
    assert frame[:24] != c.get("/frame", headers={"X-Badge-Token": "secret"}).data[:24]   # fresh nonce each time
    with pytest.raises(CryptoError):
        open_media(frame, "frame", bytes(32))                 # wrong key
    with pytest.raises(CryptoError):
        open_media(frame, "room_audio", KEY)                  # a photo can't pass as sound
    with pytest.raises(CryptoError):
        open_media(frame[:-1] + bytes([frame[-1] ^ 1]), "frame", KEY)   # changed on the way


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
    frame, room = BadgeClient(running_badge, token="secret", media_key=KEY.hex()).capture()
    assert Image.open(io.BytesIO(frame)).size == (320, 240)
    assert wav_seconds(room) == pytest.approx(1.0)


def test_client_wrong_token_is_unavailable(running_badge):
    with pytest.raises(BadgeUnavailable):
        BadgeClient(running_badge, token="wrong", media_key=KEY.hex()).capture()


def test_client_wrong_media_key_is_unavailable(running_badge):
    with pytest.raises(BadgeUnavailable):
        BadgeClient(running_badge, token="secret", media_key=bytes(32).hex()).capture()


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

    def breathe(self, inhale_ms, exhale_ms, cycles):
        return self.works

    def stop(self):
        return self.works


@pytest.fixture
def server_module(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    monkeypatch.setenv("USE_FAKE_MODELS", "1")
    monkeypatch.setenv("VERA_DATA_DIR", str(tmp_path / "vera"))
    monkeypatch.setenv("SHOW_CHECK_ANSWER", "1")      # these tests check the answer buzz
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


def test_breathe_and_stop_endpoints(monkeypatch):
    motor = RecordingMotor()
    c = make_badge_app(monkeypatch, motor=motor).test_client()
    h = {"X-Badge-Token": "secret"}
    body = {"inhale_ms": 4000, "exhale_ms": 6000, "cycles": 6}
    assert c.post("/breathe", json=body).status_code == 403
    assert c.post("/breathe", json={**body, "cycles": 99}, headers=h).status_code == 400    # never more than 2 min
    assert c.post("/breathe", json={**body, "inhale_ms": 500}, headers=h).status_code == 400
    r = c.post("/breathe", json=body, headers=h)
    assert r.status_code == 200 and r.json["seconds"] == 60
    assert motor.played[-1] == badge_server.breathing_pattern(4000, 6000, 6)
    assert c.post("/stop", headers=h).status_code == 200 and motor.played[-1] == [0]


def test_badge_breathing_matches_package():
    from reality_check import haptics
    assert badge_server.breathing_pattern(4000, 6000, 1) == haptics.breathing_cycle(4000, 6000)
    assert sum(haptics.breathing_cycle(4000, 6000)) == 10000


def test_server_breathes_after_answer(server_module, monkeypatch):
    from fastapi.testclient import TestClient
    fake = FakeBadge(works=True)
    fake.breathed = []
    fake.breathe = lambda i, e, c: fake.breathed.append((i, e, c)) or True  # noqa: E731
    monkeypatch.setattr(server_module, "badge", fake)
    monkeypatch.setattr(server_module.time, "sleep", lambda s: None)
    r = TestClient(server_module.app).post("/api/check", files={"frame": ("f.jpg", jpeg_bytes(), "image/jpeg")})
    assert r.json()["coach"]["breathing"]["cycles"] == 6
    for _ in range(100):
        if fake.breathed:
            break
        threading.Event().wait(0.02)
    assert fake.breathed == [(4000, 6000, 6)]


def test_no_breathing_or_coping_during_crisis(server_module, monkeypatch):
    from fastapi.testclient import TestClient
    fake = FakeBadge(works=True)
    fake.breathed = []
    fake.breathe = lambda i, e, c: fake.breathed.append((i, e, c)) or True  # noqa: E731
    monkeypatch.setattr(server_module, "badge", fake)
    monkeypatch.setattr(server_module.time, "sleep", lambda s: None)
    r = TestClient(server_module.app).post("/api/check", data={"question_text": "I want to hurt myself"})
    assert r.json()["crisis"] is True and r.json()["coach"] is None
    assert fake.buzz_event.wait(2)
    threading.Event().wait(0.1)
    assert fake.breathed == []


def test_rolling_audio_converts_mic_rate_to_16k():
    a = badge_server.RollingAudio(sample_rate=16000, seconds=10)
    t = np.arange(48000) / 48000
    a.add((np.sin(2 * np.pi * 440 * t) * 10000).astype(np.int16), from_rate=48000)   # 1 s at 48 kHz
    assert a.filled == 16000 and wav_seconds(a.wav_bytes()) == 1


def test_find_mic_prefers_the_usb_mic():
    devices = [{"name": "bcm2835 HDMI", "max_input_channels": 0},
               {"name": "seeed-voicecard", "max_input_channels": 2},
               {"name": "USB PnP Sound Device: Audio (hw:2,0)", "max_input_channels": 1}]
    assert badge_server.find_mic(devices) == 2
    assert badge_server.find_mic(devices, name="seeed") == 1
    assert badge_server.find_mic(devices[:1]) is None
    assert badge_server.find_mic(devices[:2], name="nothing-matches") == 1


def test_fake_badge_serves_a_wav_file_and_a_frame(tmp_path, monkeypatch):
    path = tmp_path / "room.wav"
    t = np.arange(16000 * 3) / 16000
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((0.2 * np.sin(2 * np.pi * 220 * t) * 32767).astype(np.int16).tobytes())
    monkeypatch.setenv("BADGE_FAKE_WAV", str(path))
    camera_jpeg, audio, motor = badge_server.start_fake_hardware()
    assert camera_jpeg()[:2] == b"\xff\xd8"
    with wave.open(io.BytesIO(audio.wav_bytes())) as w:
        assert w.getframerate() == 16000 and w.getnframes() == 16000 * 3
    motor.play([0])


@pytest.mark.parametrize("rate", [44100, 48000])
def test_mic_sound_is_filtered_before_it_is_converted(rate):
    def level(freq):
        a = badge_server.RollingAudio(sample_rate=16000, seconds=4)
        x = (np.sin(2 * np.pi * freq * np.arange(rate * 2) / rate) * 10000).astype(np.int16)
        for i in range(0, len(x), 512):                                # small blocks, the way the mic sends them
            a.add(x[i:i + 512], from_rate=rate)
        y = a.buf[-a.filled:].astype(float)[2000:]
        return np.sqrt((y ** 2).mean()) / (10000 / np.sqrt(2))
    assert level(11000) < 0.01 and level(9000) < 0.01                  # used to fold down onto speech
    assert level(440) > 0.98 and level(3000) > 0.95 and level(5000) > 0.93
