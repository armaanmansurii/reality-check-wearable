"""The ML service for Hamza's Vera app: logic checks plus wire checks against the contract."""
import base64
import io
import os
import random
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from PIL import Image

from reality_check import vera_contract as vc
from reality_check.fakes import FakeObjectDetector, FakeTranscriber, FakeVAD, FakeVision
from reality_check.sound import SR, to_wav_bytes

BANNED = vc.re.compile(  # same list as Hamza's ml_client.language_ok
    r"\b(not real|isn'?t real|wasn'?t real|aren'?t real|weren'?t real|imagin\w*|hallucinat\w*|"
    r"delusion\w*|psychotic|psychosis|paranoi\w*|crazy|in your head|made it up|symptom\w*)\b", vc.re.I)
SOURCE_LABELS = {"none", "tv", "phone_speaker", "radio_music", "person_nearby", "next_room", "user", "unknown"}


def tone(seconds, level=0.2, freq=220):
    t = np.arange(int(seconds * SR)) / SR
    return (level * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def wav(x):
    return to_wav_bytes(x)


class Tagger:
    def __init__(self, speech=0.8, tv=0.0, music=0.0):
        self.s = {"Speech": speech, "Television": tv, "Music": music}

    def scores(self, x):
        return dict(self.s)


# ---------------------------------------------------------------- audio

def test_silence_is_none():
    r = vc.analyze_audio(wav(np.zeros(SR * 3, np.float32)), "audio/wav", FakeVAD())
    assert r["source_label"] == "none" and not r["speech_detected"] and r["transcript"] == ""


def test_speech_without_ast_is_unknown_not_a_guess():
    r = vc.analyze_audio(wav(tone(4)), "audio/wav", FakeVAD(), transcriber=FakeTranscriber("hi there"))
    assert r["speech_detected"] and r["source_label"] == "unknown" and r["confidence"] < 0.5
    assert r["transcript"] == "hi there"


@pytest.mark.parametrize("tagger,label", [(Tagger(tv=0.6), "tv"), (Tagger(music=0.8), "radio_music"),
                                          (Tagger(), "person_nearby")])
def test_speech_labels(tagger, label):
    r = vc.analyze_audio(wav(tone(4)), "audio/wav", FakeVAD(), tagger=tagger, transcriber=FakeTranscriber("hello you"))
    assert r["source_label"] == label and 0 <= r["confidence"] <= 1


def test_missing_transcript_is_marked_inaudible():
    r = vc.analyze_audio(wav(tone(4)), "audio/wav", FakeVAD(), tagger=Tagger(), transcriber=None)
    assert r["transcript"] == "[inaudible]"


def test_own_voice():
    class Mine:
        enrolled = True

        def is_user(self, seg):
            return True
    r = vc.analyze_audio(wav(tone(4)), "audio/wav", FakeVAD(), tagger=Tagger(), own_voice=Mine())
    assert r["own_voice"] and r["source_label"] == "user"


def test_bad_audio_raises():
    with pytest.raises(vc.BadInput):
        vc.analyze_audio(b"RIFFnonsense", "audio/wav", FakeVAD())


# ---------------------------------------------------------------- context

def test_context_friendly_words_not_for_user():
    r = vc.analyze_context("Do you want to grab lunch after this?")
    assert r["threat"] == "none" and r["directed_at_user"] == "unclear"  # "you": can't know who it was for


def test_context_threat_is_possible_and_never_no():
    r = vc.analyze_context("I'm going to kill you")
    assert r["threat"] == "possible" and r["directed_at_user"] == "unclear"


def test_context_insult_is_unclear():
    r = vc.analyze_context("he is such an idiot honestly")
    assert r["threat"] == "unclear" and r["directed_at_user"] == "unclear"


def test_context_inaudible_is_unclear():
    r = vc.analyze_context("[inaudible]")
    assert r["threat"] == "unclear" and r["confidence"] < 0.5


def test_every_reading_obeys_language_rule():
    for text in vc.READINGS.values():
        assert not BANNED.search(text)


# ---------------------------------------------------------------- vision

def jpeg(color=(180, 170, 160), size=(640, 480)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


def test_vision_objects_and_people():
    r = vc.analyze_vision(jpeg(), FakeObjectDetector(), FakeVision(p=0.1))
    labels = [o["label"] for o in r["objects"]]
    assert "couch" in labels and "TV" in labels and "plant" in labels
    assert "No people in view." in r["description"] and r["models_agree"]


def test_vision_person_on_screen_is_described():
    det = FakeObjectDetector([{"label": "tv", "box": (0, 0, 400, 300), "conf": 0.9},
                              {"label": "person", "box": (50, 50, 150, 250), "conf": 0.8}])
    r = vc.analyze_vision(jpeg(), det, FakeVision(p=0.9))
    assert "appears on a screen" in r["description"] and r["models_agree"]


def test_vision_disagreement_lowers_confidence():
    r = vc.analyze_vision(jpeg(), FakeObjectDetector(), FakeVision(p=0.9))  # BLIP sees a person, YOLO doesn't
    assert not r["models_agree"] and r["confidence"] < 0.5


def test_vision_dark_image():
    r = vc.analyze_vision(jpeg((5, 5, 5)), FakeObjectDetector(), None)
    assert r["confidence"] < 0.5 and not r["models_agree"]


def test_vision_bad_image():
    with pytest.raises(vc.BadInput):
        vc.analyze_vision(b"not an image", FakeObjectDetector())


# ---------------------------------------------------------------- journal

def test_journal_matches_app_vocabulary():
    r = vc.extract_journal("At work two people were laughing near the printer and I was sure it was about me.")
    assert r["type"] == "misreading" and r["theme"] == "feeling watched or talked about"
    assert set(r["triggers"]) >= {"work stress", "feeling watched"}


@pytest.mark.parametrize("text", ["I keep thinking everyone would be better off without me",
                                  "I want to die", "the voice was telling me to hurt myself",
                                  "I don't want to wake up tomorrow", "thinking about suicide"])
def test_risk_flag_catches(text):
    assert vc.extract_journal(text)["risk_flag"] and vc.extract_journal(text)["distress"] == 5


def test_calm_day_is_low_distress():
    r = vc.extract_journal("Pretty good day, calm one. Went for a walk with my sister.")
    assert not r["risk_flag"] and r["distress"] == 1 and r["theme"] == "family"


# ---------------------------------------------------------------- insights

def test_insights_finds_planted_sleep_pattern_and_counts():
    rng = random.Random(3)
    start = datetime(2026, 9, 1, tzinfo=timezone.utc)
    health, entries, checkins = [], [], []
    for i in range(90):
        day = start + timedelta(days=i)
        short = rng.random() < 0.3
        health.append({"day": day.date().isoformat(), "sleep_hours": 5.0 if short else 7.5, "steps": 6000,
                       "resting_hr": None, "hrv_ms": None})
        if rng.random() < (0.8 if short else 0.15):
            entries.append({"at": (day + timedelta(hours=20)).isoformat(), "type": "voice",
                            "theme": "hearing my name", "distress": 3, "triggers": ["poor sleep"]})
    checkins.append({"at": start.isoformat(), "distress_before": 4, "distress_after": 2,
                     "speech_detected": False, "source_label": "none"})
    r = vc.get_insights({"window_days": 90, "checkins": checkins, "entries": entries, "health": health})
    assert r["baseline_flags"][0]["title"] == "More logged episodes after short sleep"
    assert r["top_triggers"][0]["trigger"] == "poor sleep" and r["distress_change"] == -2.0


def test_insights_no_health_no_flags():
    r = vc.get_insights({"window_days": 60, "checkins": [], "entries": [], "health": []})
    assert r["baseline_flags"] == [] and r["distress_change"] is None


# ---------------------------------------------------------------- over the wire

@pytest.fixture
def client(monkeypatch):
    pytest.importorskip("httpx")
    monkeypatch.setenv("USE_FAKE_MODELS", "1")
    import importlib
    import ml_service
    importlib.reload(ml_service)
    ml_service.API_KEY = "k123"
    from fastapi.testclient import TestClient
    return TestClient(ml_service.app)


AUTH = {"Authorization": "Bearer k123"}


def b64(b):
    return base64.b64encode(b).decode()


def test_service_needs_key(client):
    assert client.post("/v1/extract_journal", json={"text": "hi"}).status_code == 401


def test_service_all_six_endpoints(client):
    a = client.post("/v1/analyze_audio", headers=AUTH, json={"audio_b64": b64(wav(tone(4))), "mime_type": "audio/wav"})
    assert a.status_code == 200 and a.json()["source_label"] in SOURCE_LABELS
    c = client.post("/v1/analyze_context", headers=AUTH, json={"transcript": a.json()["transcript"]})
    assert c.status_code == 200 and c.json()["threat"] in {"none", "unclear", "possible"}
    v = client.post("/v1/analyze_vision", headers=AUTH, json={"image_b64": b64(jpeg()), "mime_type": "image/jpeg"})
    assert v.status_code == 200 and v.json()["objects"]
    t = client.post("/v1/transcribe_reflection", headers=AUTH, json={"audio_b64": b64(wav(tone(2))), "mime_type": "audio/wav"})
    assert t.status_code == 200 and t.json()["text"]
    j = client.post("/v1/extract_journal", headers=AUTH, json={"text": t.json()["text"]})
    assert j.status_code == 200 and set(j.json()) == {"type", "theme", "distress", "triggers", "risk_flag"}
    i = client.post("/v1/get_insights", headers=AUTH, json={"patient_id": "p", "data": {
        "window_days": 60, "checkins": [], "entries": [], "health": []}})
    assert i.status_code == 200 and "generated_at" in i.json()


def test_service_bad_media_is_422(client):
    r = client.post("/v1/analyze_vision", headers=AUTH, json={"image_b64": b64(b"nope"), "mime_type": "image/jpeg"})
    assert r.status_code == 422


def test_insights_coping_rates():
    now = datetime(2026, 12, 1, tzinfo=timezone.utc)
    coping = [{"at": (now - timedelta(days=i)).isoformat(), "strategy": "hum", "rating": r, "hour": 20}
              for i, r in enumerate(["helped", "helped", "no", None])]
    r = vc.get_insights({"checkins": [], "entries": [], "health": [], "coping": coping})
    assert r["coping"] == [{"strategy": "hum", "suggested": 4, "rated": 3, "help_rate": 0.67}]


def test_service_coach_and_voice(client):
    s = client.get("/v1/coping_strategies", headers=AUTH)
    assert s.status_code == 200 and {x["id"] for x in s.json()["strategies"]} >= {"hum", "grounding"}
    ctx = {"hour": 20, "earbuds": False, "check_shown": True}
    sug = client.post("/v1/suggest_coping", headers=AUTH, json={"model": None, "approved": None, "context": ctx})
    assert sug.status_code == 200 and sug.json()["strategy"]
    rated = client.post("/v1/rate_coping", headers=AUTH, json={
        "model": sug.json()["model"], "strategy": sug.json()["strategy"], "x": sug.json()["x"], "rating": "helped"})
    assert rated.status_code == 200 and rated.json()["model"]["counts"][sug.json()["strategy"]] == 1
    assert client.post("/v1/suggest_coping", headers=AUTH, json={"context": {"hour": 99}}).status_code == 422

    short = client.post("/v1/enroll_voice", headers=AUTH, json={"audio_b64": b64(wav(tone(4)))})
    assert short.status_code == 422
    e = client.post("/v1/enroll_voice", headers=AUTH, json={"audio_b64": b64(wav(tone(9))), "mime_type": "audio/wav"})
    assert e.status_code == 200 and e.json()["windows"] == 3
    vp = e.json()["voiceprint"]
    mine = client.post("/v1/analyze_audio", headers=AUTH, json={"audio_b64": b64(wav(tone(4))), "voiceprint": vp})
    assert mine.status_code == 200 and mine.json()["own_voice"] is True and mine.json()["source_label"] == "user"
    # someone else's voiceprint (the stand-in speaker model can't tell two tones apart, so use an opposite one)
    other = client.post("/v1/analyze_audio", headers=AUTH, json={
        "audio_b64": b64(wav(tone(4))), "voiceprint": [-1.0, 0.0, 0.0]})
    assert other.status_code == 200 and other.json()["own_voice"] is False
    bad = client.post("/v1/analyze_audio", headers=AUTH, json={"audio_b64": b64(wav(tone(4))), "voiceprint": ["x"]})
    assert bad.status_code == 422
    assert "warming" in client.get("/health").json()


def test_service_warms_up_at_startup(monkeypatch):
    pytest.importorskip("httpx")
    monkeypatch.setenv("USE_FAKE_MODELS", "1")
    monkeypatch.delenv("WARMUP", raising=False)
    import importlib
    import ml_service
    importlib.reload(ml_service)
    from fastapi.testclient import TestClient
    with TestClient(ml_service.app) as c:        # the context manager runs startup, like uvicorn does
        h = c.get("/health").json()
    assert h["ready"] and set(h["first_request_ms"]) == {"analyze_audio", "analyze_vision", "transcribe_15s"}
    assert all(isinstance(v, int) for v in h["first_request_ms"].values())


def test_context_no_is_reachable_without_second_person():
    r = vc.analyze_context("the bus is running late again today")
    assert r["directed_at_user"] == "no" and r["threat"] == "none"


def test_audio_never_returns_reserved_labels():
    for tagger in (None, Tagger(), Tagger(tv=0.6), Tagger(music=0.8)):
        for x in (tone(4), tone(0.6), np.zeros(SR * 3, np.float32)):
            r = vc.analyze_audio(wav(x), "audio/wav", FakeVAD(), tagger=tagger)
            assert r["source_label"] not in {"phone_speaker", "next_room"}


@pytest.mark.parametrize("text", [
    "I don\u2019t want to be here anymore",               # curly apostrophe, as iPhones type it
    "I don't want to exist", "I started self harming again", "I can't promise I'll be safe tonight",
    "everyone would be happier if I just wasn't around", "I don't think I'll last the night",
    "the voices say I should jump", "I feel like killing him", "I tried to end things on Sunday",
])
def test_risk_flag_catches_other_ways_of_saying_it(text):
    assert vc.extract_journal(text)["risk_flag"] is True


@pytest.mark.parametrize("text", [
    "I didn't sleep well last night", "I couldn't sleep last week", "this homework is killing me",
    "I don't want to wake up at six for the early shift", "I can't go on the school trip", "we ended things last month",
    "I don't want to live in this flat anymore", "I didn't make it to the shop", "my phone died on the bus",
])
def test_risk_flag_leaves_ordinary_sentences_alone(text):
    assert vc.extract_journal(text)["risk_flag"] is False


# ---------------------------------------------------------------- recordings that can't be read

class UnreadableTranscriber:
    def transcribe(self, audio):
        raise ValueError("couldn't read the audio")


def test_an_empty_or_broken_recording_is_bad_input_not_a_server_error():
    with pytest.raises(vc.BadInput):
        vc.transcribe_reflection(b"", "audio/wav", FakeTranscriber("hi"))
    with pytest.raises(vc.BadInput):
        vc.transcribe_reflection(b"RIFFbroken", "audio/wav", UnreadableTranscriber())
    with pytest.raises(vc.BadInput):
        vc.analyze_audio(b"RIFFbroken", "audio/wav", FakeVAD())


def test_transcriber_reports_unreadable_sound(monkeypatch):
    import sys
    import types
    from reality_check.speech import Transcriber
    fake = types.SimpleNamespace(load_model=lambda size: types.SimpleNamespace(
        transcribe=lambda audio, **kw: {"text": f" {len(audio)} samples "}))
    monkeypatch.setitem(sys.modules, "whisper", fake)
    t = Transcriber()
    fake.load_audio = lambda path: np.zeros(5, np.float32)
    assert t.transcribe(b"sound") == "5 samples"
    fake.load_audio = lambda path: np.zeros(0, np.float32)
    with pytest.raises(ValueError):
        t.transcribe(b"sound")

    def broken(path):
        raise RuntimeError("Failed to load audio")
    fake.load_audio = broken
    with pytest.raises(ValueError):
        t.transcribe(b"sound")
    with pytest.raises(ValueError):
        t.transcribe(b"")


def test_yolo_never_installs_packages_mid_request():
    import ml_service  # noqa: F401
    assert os.environ["YOLO_AUTOINSTALL"] == "false"
