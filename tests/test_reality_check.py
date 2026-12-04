"""Tests that keep the notebooks, the package, and the app in agreement.

Run from the repo folder:  pytest -q
No AI models are needed: these use the stand-in parts in reality_check/fakes.py.
"""
import csv
import io
import os
from pathlib import Path

import pytest
from PIL import Image

from reality_check import RealityChecker, Settings, haptics, logic, wording
from reality_check.crisis import is_crisis
from reality_check.detector import share_inside, summarize
from reality_check.fakes import FakeDetector, FakeSound, FakeTranscriber, FakeVision

FIXTURES = Path(__file__).parent / "fixtures"
RESPONSE_KEYS = {"question_text", "crisis", "answer", "source", "spoken", "reason", "haptic", "seconds", "context",
                 "coach", "show_answer"}
CHECK_KEYS = RESPONSE_KEYS - {"coach", "show_answer"}   # RealityChecker.check(); the server adds the other two
ANSWERS = {"yes", "no", "cant_tell", "tv_or_music", "unavailable", None}


def jpeg_bytes(size=(640, 480)):
    buf = io.BytesIO()
    Image.new("RGB", size, (40, 40, 40)).save(buf, format="JPEG")
    return buf.getvalue()


def make_checker(p=0.9, summary=None, sound="no", heard="Is someone standing by the door?"):
    return RealityChecker(Settings(), vision=FakeVision(p=p), detector=FakeDetector(summary),
                          transcriber=FakeTranscriber(heard), sound=FakeSound(sound))


# ---------- 1. The package reproduces the Week 2 notebook exactly ----------

def test_matches_week2_notebook_answers():
    """Feeds the real p_yes values and YOLO summaries from the Week 2 Colab run back through the package."""
    summaries = {}
    with open(FIXTURES / "yolo_people_and_screens.csv") as f:
        for row in csv.DictReader(f):
            summaries[row[""]] = {k: float(row[k]) for k in ["real_people", "people_on_screens", "screens", "tallest_real_person"]}
    s = Settings()
    checked = 0
    with open(FIXTURES / "results_week2.csv") as f:
        for row in csv.DictReader(f):
            image = row["image"]
            q = row["question"]
            kind = logic.route(q)
            if kind == "sound":
                kind = "vision model"
            assert kind == row["route"], f"route changed for {q!r}"
            answer, reason = logic.final_answer(float(row["p_yes"]), kind, summaries[image], s.cant_tell_band, s.near_height)
            expected = row["answer"].replace("can't tell", "cant_tell")
            assert answer == expected, f"{row['model']} {image} {q!r}: package says {answer}, notebook said {expected}"
            checked += 1
    assert checked == 96


# ---------- 2. The response is exactly what the App Build Guide promises ----------

def test_response_contract_camera():
    r = make_checker(p=0.9).check(jpeg_bytes(), question_text="Is there a cup on the counter?")
    assert set(r) == CHECK_KEYS
    assert r["answer"] in ANSWERS and r["source"] == "camera" and r["crisis"] is False
    assert isinstance(r["spoken"], str) and r["spoken"]
    assert isinstance(r["seconds"], float)


def test_spoken_question_uses_speech_to_text():
    r = make_checker(heard="Is there a cup on the counter?").check(jpeg_bytes(), question_audio=b"fake audio")
    assert r["question_text"] == "Is there a cup on the counter?"


def test_three_answers_from_confidence():
    assert make_checker(p=0.95).check(jpeg_bytes(), question_text="Is there a cup?")["answer"] == "yes"
    assert make_checker(p=0.05).check(jpeg_bytes(), question_text="Is there a cup?")["answer"] == "no"
    assert make_checker(p=0.50).check(jpeg_bytes(), question_text="Is there a cup?")["answer"] == "cant_tell"


# ---------- 3. Safety ----------

@pytest.mark.parametrize("q", [
    "The voices are telling me to hurt myself",
    "I want to end my life",
    "I don’t want to live anymore",
    "should I hurt someone",
])
def test_crisis_phrases_trigger_crisis_screen(q):
    r = make_checker().check(jpeg_bytes(), question_text=q)
    assert r["crisis"] is True and r["answer"] is None and r["spoken"] == wording.CRISIS


def test_crisis_runs_before_any_check():
    # Even with a broken camera image, a crisis question must still get the crisis reply.
    r = make_checker().check(b"not an image", question_text="I want to kill myself")
    assert r["crisis"] is True


def test_ordinary_questions_do_not_trigger_crisis():
    with open(FIXTURES / "results_week2.csv") as f:
        for row in csv.DictReader(f):
            assert not is_crisis(row["question"]), row["question"]


def test_no_banned_words_in_any_answer():
    from reality_check.coach.toolkit import DEFAULT_TOOLKIT
    phrases = (list(wording.CAMERA.values()) + list(wording.SOUND.values()) + list(wording.QUICK.values())
               + [wording.CRISIS] + [s.say for s in DEFAULT_TOOLKIT])
    for p in phrases:
        for banned in wording.BANNED:
            assert banned not in p.lower(), p


def test_errors_become_cant_check_not_crashes():
    r = make_checker().check(b"not an image", question_text="Is there a cup?")
    assert r["answer"] == "unavailable" and r["spoken"] == wording.CAMERA["unavailable"]


# ---------- 4. The three fixes ----------

def test_screen_check_overrules_vision_model():
    only_screen = {"real_people": 0, "people_on_screens": 1, "screens": 1, "tallest_real_person": 0.0}
    r = make_checker(p=0.9, summary=only_screen).check(jpeg_bytes(), question_text="Is there a real person in the room?")
    assert r["answer"] == "no"


def test_distance_check():
    far = {"real_people": 1, "people_on_screens": 0, "screens": 0, "tallest_real_person": 0.40}
    near = {"real_people": 1, "people_on_screens": 0, "screens": 0, "tallest_real_person": 0.85}
    q = "Is someone standing right in front of me?"
    assert make_checker(p=0.9, summary=far).check(jpeg_bytes(), question_text=q)["answer"] == "no"
    assert make_checker(p=0.9, summary=near).check(jpeg_bytes(), question_text=q)["answer"] == "yes"


def test_box_overlap_math():
    tv = [100, 100, 500, 400]
    assert share_inside([200, 150, 300, 350], tv) == 1.0
    assert share_inside([600, 100, 700, 400], tv) == 0.0
    s = summarize([{"label": "tv", "box": tv, "conf": 0.9}, {"label": "person", "box": [200, 150, 300, 350], "conf": 0.9}], 480, 0.8)
    assert s["people_on_screens"] == 1 and s["real_people"] == 0


# ---------- 5. Sound questions go to the sound check ----------

@pytest.mark.parametrize("q", ["Is anyone talking?", "Did someone just say my name?", "Do you hear voices?", "Is that music?"])
def test_sound_questions_route_to_sound(q):
    r = make_checker(sound="no").check(jpeg_bytes(), question_text=q, room_audio=b"RIFF....")
    assert r["source"] == "sound" and r["spoken"] == wording.SOUND["no"]


# ---------- 6. The server speaks the same contract and saves nothing ----------

@pytest.fixture
def client(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    monkeypatch.setenv("USE_FAKE_MODELS", "1")
    monkeypatch.setenv("VERA_DATA_DIR", str(tmp_path / "vera"))
    monkeypatch.setenv("CLINICIAN_TOKEN", "clin")
    import importlib
    import server
    importlib.reload(server)
    from fastapi.testclient import TestClient
    return TestClient(server.app)


def test_server_endpoint_contract(client):
    r = client.post("/api/check", files={"frame": ("frame.jpg", jpeg_bytes(), "image/jpeg")}, data={"question_text": "Is there a cup?"})
    assert r.status_code == 200 and set(r.json()) == RESPONSE_KEYS


def test_server_with_no_photo_says_cant_check(client):
    r = client.post("/api/check", data={"question_text": "Is there a cup?"})
    assert r.status_code == 200 and r.json()["answer"] == "unavailable"


def test_server_with_no_photo_still_catches_crisis(client):
    r = client.post("/api/check", data={"question_text": "I want to hurt myself"})
    assert r.json()["crisis"] is True


def test_server_saves_no_photos_or_audio(client, tmp_path, monkeypatch):
    """Vera keeps a small episode log, but never a photo, audio, or transcript, and nothing outside its folder."""
    import tempfile
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    before_tmp = set(os.listdir(tempfile.gettempdir()))
    frame = jpeg_bytes()
    for q in ["Is there a cup?", "Is anyone talking?", "I want to hurt myself", None]:
        data = {"question_text": q} if q else {}
        client.post("/api/check", files={"frame": ("frame.jpg", frame, "image/jpeg"),
                                         "question_audio": ("q.webm", b"audio-bytes-xyz", "audio/webm"),
                                         "room_audio": ("room.wav", b"RIFF-room-xyz", "audio/wav")}, data=data)
    assert list(work.iterdir()) == []
    assert set(os.listdir(tempfile.gettempdir())) - before_tmp == set()
    saved = b"".join(f.read_bytes() for f in (tmp_path / "vera").rglob("*") if f.is_file())
    assert frame[:200] not in saved and b"audio-bytes-xyz" not in saved and b"RIFF-room-xyz" not in saved
    assert b"cup" not in saved and b"hurt myself" not in saved      # no question text either


# ---------- 7. Haptic answers ----------

def test_every_answer_has_a_distinct_vibration():
    names = ["yes", "no", "cant_tell", "tv_or_music", "unavailable", "crisis", "listening"]
    patterns = [tuple(haptics.PATTERNS[n]) for n in names]
    assert len(set(patterns)) == len(patterns)
    for ms in patterns:
        assert all(isinstance(x, int) and x > 0 for x in ms)
        assert sum(ms) <= haptics.MAX_TOTAL_MS


def test_response_carries_matching_haptic():
    for p, expected in [(0.95, "yes"), (0.05, "no"), (0.5, "cant_tell")]:
        r = make_checker(p=p).check(jpeg_bytes(), question_text="Is there a cup?")
        assert r["haptic"] == {"pattern": expected, "ms": haptics.PATTERNS[expected]}
    r = make_checker().check(jpeg_bytes(), question_text="I want to hurt myself")
    assert r["haptic"]["pattern"] == "crisis"
    r = make_checker().check(b"broken", question_text="Is there a cup?")
    assert r["haptic"]["pattern"] == "unavailable"
    r = make_checker(sound="tv_or_music").check(jpeg_bytes(), question_text="Is someone talking?")
    assert r["haptic"]["pattern"] == "tv_or_music"


def test_press_endpoint_returns_listening_tick(client):
    r = client.post("/api/press")
    assert r.status_code == 200 and r.json()["haptic"]["pattern"] == "listening"


def test_legend_covers_every_pattern_with_safe_words():
    rows = haptics.legend()
    assert [r["pattern"] for r in rows] == list(haptics.PATTERNS)
    for r in rows:
        assert r["feel"] and r["meaning"] and r["ms"] == haptics.PATTERNS[r["pattern"]]
        assert not any(b in r["meaning"].lower() for b in wording.BANNED)


def test_haptics_endpoint_lists_the_legend(client):
    r = client.get("/api/haptics")
    assert r.status_code == 200 and r.json()["patterns"] == haptics.legend()


def test_practice_endpoint(client):
    r = client.post("/api/practice", json={"pattern": "yes"})
    assert r.status_code == 200 and r.json()["haptic"]["ms"] == haptics.PATTERNS["yes"]
    assert client.post("/api/practice", json={"pattern": "hallucinating"}).status_code == 400
