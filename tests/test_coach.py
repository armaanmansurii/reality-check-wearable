"""Tests for Vera's coach: recommender, toolkit, context, trigger finder, log, meds, quick check, endpoints."""
import random
from datetime import datetime

import numpy as np
import pytest

from reality_check import RealityChecker, Settings, haptics, wording
from reality_check.coach import insights
from reality_check.coach.bandit import EXPLORE, PERSONAL_VAR, VARIETY, LinearThompson, RandomPolicy
from reality_check.coach.coach import Coach
from reality_check.coach.context import FEATURES, features, situation, time_bucket
from reality_check.coach.meds import MedSchedule
from reality_check.coach.simulator import SimUser, World, run_user
from reality_check.coach.toolkit import Toolkit
from reality_check.fakes import FakeDetector, FakeSound, FakeTranscriber, FakeVision


# ---------- recommender ----------

def test_bandit_learns_the_better_strategy():
    m = LinearThompson(["a", "b"], 2, explore=EXPLORE, variety=VARIETY, seed=0)
    rng = np.random.default_rng(0)
    x = np.array([1.0, 0.0])
    for _ in range(300):
        arm = m.choose(x)
        m.update(arm, x, float(rng.random() < (0.8 if arm == "a" else 0.3)))
    assert m.predict(x)["a"] > m.predict(x)["b"]
    assert m.counts["a"] > m.counts["b"]


def test_bandit_learns_context():
    """Strategy a helps at home, b helps away: the model should learn both."""
    m = LinearThompson(["a", "b"], 2, seed=1)
    rng = np.random.default_rng(1)
    for _ in range(600):
        home = float(rng.random() < 0.5)
        x = np.array([1.0, home])
        arm = m.choose(x)
        p = (0.8 if home else 0.2) if arm == "a" else (0.2 if home else 0.8)
        m.update(arm, x, float(rng.random() < p))
    assert m.choose(np.array([1.0, 1.0])) == "a" or m.predict([1, 1])["a"] > m.predict([1, 1])["b"]
    assert m.predict([1, 0])["b"] > m.predict([1, 0])["a"]


def test_population_prior_sets_the_starting_point_not_the_certainty():
    pop = LinearThompson(["a", "b"], 2)
    for _ in range(5000):     # a population that is very sure "a" helps 0.7
        pop.update("a", np.array([1.0, 0.0]), 0.7)
    user = LinearThompson(["a", "b"], 2).prior_from(pop, PERSONAL_VAR)
    assert np.allclose(user.mean("a"), pop.mean("a"))
    for _ in range(60):       # this person: "a" does NOT help
        user.update("a", np.array([1.0, 0.0]), 0.0)
    assert user.mean("a")[0] < 0.35     # their own ratings can overrule the population


def test_save_load_and_propensity():
    m = LinearThompson(["a", "b", "c"], 3, explore=0.3, seed=0)
    m.update("a", [1, 0, 1], 1.0)
    m2 = LinearThompson.from_dict(m.to_dict())
    assert np.allclose(m2.mean("a"), m.mean("a")) and m2.explore == 0.3 and m2.counts == m.counts
    p = m.propensity([1, 0, 1], ["a", "b"], draws=50)
    assert set(p) == {"a", "b"} and abs(sum(p.values()) - 1) < 1e-9


def test_only_allowed_strategies_are_chosen():
    m = LinearThompson(["a", "b", "c"], 2, seed=0)
    assert all(m.choose([1, 0], ["b"]) == "b" for _ in range(20))
    with pytest.raises(ValueError):
        m.choose([1, 0], [])


def test_simulation_vera_beats_random_when_people_differ():
    tk = Toolkit()
    world = World(tk.ids, seed=3)
    pop = LinearThompson(tk.ids, len(FEATURES), seed=0)
    rng = np.random.default_rng(0)
    for _ in range(40):          # pilot group with random suggestions
        u = SimUser(world, "large", rng)
        for day, x, sit in u.episodes(56):
            arm = random.Random(day).choice(tk.allowed(sit))
            r = u.respond(arm, x)
            if r is not None:
                pop.update(arm, np.array(x), r)
    vera, rand = [], []
    for i in range(30):
        seed = 1000 + i
        u = SimUser(world, "large", np.random.default_rng(seed))
        vera += [p for _, p, _ in run_user(LinearThompson(tk.ids, len(FEATURES), explore=EXPLORE, variety=VARIETY, seed=i)
                                           .prior_from(pop, PERSONAL_VAR), u, tk.allowed)]
        u = SimUser(world, "large", np.random.default_rng(seed))
        rand += [p for _, p, _ in run_user(RandomPolicy(tk.ids, seed=i), u, tk.allowed)]
    assert np.mean(vera) > np.mean(rand) + 0.05


# ---------- toolkit and context ----------

def test_toolkit_respects_approval_and_needs():
    tk = Toolkit()
    night_alone = tk.allowed(situation(2, earbuds=False, no_one_detected=True, check_shown=True))
    assert "reach_out" not in night_alone and "postpone" not in night_alone and "music" not in night_alone
    assert "check_reminder" in night_alone
    assert "check_reminder" not in tk.allowed(situation(14, no_one_detected=False, check_shown=True))
    # with the check answer hidden (the default), Vera never mentions what the check found
    assert "check_reminder" not in tk.allowed(situation(2, no_one_detected=True, check_shown=False))
    tk.set_approved("hum", False)
    assert "hum" not in tk.allowed(situation(14, earbuds=True))


def test_toolkit_texting_waits_for_user():
    assert Toolkit().strategies["reach_out"].confirm_before_acting is True


def test_context_features():
    assert len(features(9)) == len(FEATURES)
    assert features(23, at_home=True, sleep_hours=5, people_nearby=True, others_talking=False, noisy=True) == \
        [1, 0, 0, 1, 1, 1, 1, 0, 1]
    from reality_check.coach.context import features_from_context, no_one_detected
    ctx = {"people_nearby": False, "others_talking": False, "noise_rms": 0.2}
    assert features_from_context(13, ctx)[-3:] == [0, 0, 1] and no_one_detected(ctx)
    assert not no_one_detected({"people_nearby": False, "others_talking": None})   # unknown is not "no one"
    assert time_bucket(8) == "morning" and time_bucket(13) == "afternoon" and time_bucket(20) == "evening"


# ---------- trigger finder ----------

def test_fisher_and_bh():
    assert abs(insights.fisher_greater(3, 0, 0, 3) - 0.05) < 1e-9     # textbook value 1/20
    assert insights.fisher_greater(0, 5, 5, 0) == pytest.approx(1.0)
    assert insights.benjamini_hochberg([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.04, 0.04])


def _days(n, rng, planted=True):
    days = []
    for _ in range(n):
        sleep = rng.uniform(4, 10)
        p = 0.7 if (planted and sleep < 5.5) else 0.15
        days.append({"sleep_hours": sleep, "stress": rng.integers(0, 4), "episode": rng.random() < p})
    return days


def test_finds_a_planted_trigger_and_words_it_safely():
    found = insights.find_triggers(_days(120, np.random.default_rng(0)), confirm=True)
    assert [r["trigger"] for r in found] == ["short_sleep"]
    assert "not proof of a cause" in found[0]["message"]


def test_finds_nothing_in_random_data_usually():
    hits = sum(bool(insights.find_triggers(_days(120, np.random.default_rng(s), planted=False), confirm=True))
               for s in range(30))
    assert hits <= 3


# ---------- coach, log, meds ----------

def test_coach_press_rate_learn_and_log(tmp_path):
    c = Coach(tmp_path, seed=0)
    step = c.start("no", at_home=True, now=datetime(2026, 12, 1, 21, 0),
                   context={"people_nearby": False, "others_talking": False, "noise_rms": 0.0123456, "junk": "x"})
    assert step["strategy"]["id"] in c.toolkit.ids
    assert step["breathing"]["cycles"] == haptics.BREATHING["cycles"]
    before = c.model.counts[step["strategy"]["id"]]
    c.rate(step["episode_id"], "helped")
    c.rate(step["episode_id"], "no")                      # a second rating is ignored
    assert c.model.counts[step["strategy"]["id"]] == before + 1
    again = Coach(tmp_path, seed=0)                        # model and log survive a restart
    assert again.model.counts == c.model.counts
    ep = again.store.episodes()[0]
    assert ep["rating"] == "helped" and ep["check_answer"] == "no" and "propensity" in ep
    assert ep["sensed"]["noise_rms"] == 0.012 and "junk" not in ep["sensed"]       # only numbers we chose
    with pytest.raises(ValueError):
        c.rate(step["episode_id"], "great")


def test_coach_never_suggests_unapproved(tmp_path):
    c = Coach(tmp_path, seed=0)
    for s in c.toolkit.ids:
        if s != "grounding":
            c.set_approved(s, False)
    assert all(c.start("cant_tell")["strategy"]["id"] == "grounding" for _ in range(10))
    assert Coach(tmp_path).toolkit.strategies["hum"].approved is False     # clinician choices are saved
    assert Toolkit().strategies["hum"].approved is True                     # ...without changing the defaults


def test_insights_and_delete(tmp_path):
    c = Coach(tmp_path, seed=0)
    for d in range(1, 9):
        c.log_day(f"2026-12-0{d}", sleep_hours=7)
        step = c.start("no", now=datetime(2026, 12, d, 20, 0))
        c.rate(step["episode_id"], "a_little")
    out = c.insights()
    assert out["episodes"] == 8 and out["rated"] == 8 and out["episodes_by_time_of_day"] == {"evening": 8}
    assert all(v["help_rate"] == 0.5 for v in out["strategies"].values())
    c.delete_everything()
    assert c.store.episodes() == [] and c.store.days() == {} and c.insights()["episodes"] == 0


def test_meds_schedule():
    m = MedSchedule(["08:00", "20:00"], grace_minutes=120)
    assert m.due(datetime(2026, 12, 1, 8, 30), set()) == ["08:00"]
    assert m.due(datetime(2026, 12, 1, 8, 30), {"08:00"}) == []
    assert m.day_status(datetime(2026, 12, 1, 11, 0), set()) is False
    assert m.day_status(datetime(2026, 12, 1, 11, 0), {"08:00"}) is True
    assert m.day_status(datetime(2026, 12, 1, 7, 0), set()) is None


# ---------- quick check (one press, no question) ----------

def _checker(summary=None, sound="no"):
    return RealityChecker(Settings(), vision=FakeVision(0.5), detector=FakeDetector(summary),
                          transcriber=FakeTranscriber(""), sound=FakeSound(sound))


def _jpeg():
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (64, 48)).save(buf, "JPEG")
    return buf.getvalue()


@pytest.mark.parametrize("people,screens,sound,answer,key", [
    (1, 0, "no", "yes", "yes_person"),
    (0, 0, "yes", "yes", "yes_talking"),
    (0, 1, "no", "tv_or_music", "tv_or_music"),
    (0, 0, "tv_or_music", "tv_or_music", "tv_or_music"),
    (0, 0, "no", "no", "no"),
    (0, 0, "cant_tell", "cant_tell", "cant_tell_sound"),
])
def test_quick_check_combines_camera_and_sound(people, screens, sound, answer, key):
    summary = {"real_people": people, "people_on_screens": screens, "screens": screens, "tallest_real_person": 0.5}
    r = _checker(summary, sound).check(_jpeg(), room_audio=b"RIFF")
    assert r["source"] == "quick" and r["answer"] == answer and r["spoken"] == wording.QUICK[key]


def test_quick_check_with_nothing_says_cant_check():
    r = _checker().check(None)
    assert r["answer"] == "unavailable" and r["source"] == "quick"


# ---------- server ----------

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


def test_press_check_rate_flow(client):
    r = client.post("/api/check", files={"frame": ("f.jpg", _jpeg(), "image/jpeg")}, data={"at_home": "true"}).json()
    assert r["source"] == "quick" and r["coach"]["strategy"] and r["coach"]["breathing"]["cycle_ms"]
    ok = client.post("/api/rate", json={"episode_id": r["coach"]["episode_id"], "rating": "helped"})
    assert ok.status_code == 200 and ok.json()["rating"] == "helped"
    assert client.post("/api/rate", json={"episode_id": "nope", "rating": "helped"}).status_code == 404
    assert client.post("/api/rate", json={"episode_id": r["coach"]["episode_id"], "rating": "x"}).status_code == 400


def test_clinician_endpoints_need_token_and_consent(client):
    assert client.get("/api/clinician/insights").status_code == 403
    h = {"X-Clinician-Token": "clin"}
    assert client.get("/api/clinician/insights", headers=h).status_code == 403      # user hasn't shared
    assert client.get("/api/clinician/summary", headers=h).status_code == 403
    assert client.put("/api/sharing", json={"clinician": True}).json() == {"clinician": True, "support_person": False}
    assert client.get("/api/clinician/insights", headers=h).status_code == 200
    assert client.get("/api/clinician/summary", headers=h).status_code == 200
    assert client.put("/api/clinician/toolkit/hum", json={"approved": False}, headers=h).json()["approved"] is False
    tk = client.get("/api/clinician/toolkit", headers=h).json()["strategies"]
    assert next(s for s in tk if s["id"] == "hum")["approved"] is False
    assert client.put("/api/clinician/toolkit/nope", json={"approved": True}, headers=h).status_code == 404


def test_day_meds_and_delete(client):
    assert client.post("/api/day", json={"sleep_hours": 5.5, "date": "2026-12-01"}).json()["sleep_hours"] == 5.5
    assert "due" in client.get("/api/meds").json()
    assert client.post("/api/meds/taken", json={"dose": "08:00"}).json()["doses"] == ["08:00"]
    client.post("/api/check", data={})
    client.put("/api/sharing", json={"clinician": True})
    assert client.delete("/api/my-data").json()["ok"] is True
    assert client.get("/api/sharing").json() == {"clinician": False, "support_person": False}   # sharing reset too
    client.put("/api/sharing", json={"clinician": True})
    assert client.get("/api/clinician/insights", headers={"X-Clinician-Token": "clin"}).json()["episodes"] == 0


# ---------- camera in the quick check: distance and screen second opinion ----------

def _summary(people, screens, on_screens=0, tallest=0.6):
    return {"real_people": people, "people_on_screens": on_screens, "screens": screens, "tallest_real_person": tallest}


def _vision_checker(summary, p, sound="no", screen_classifier=None):
    return RealityChecker(Settings(), vision=FakeVision(p), detector=FakeDetector(summary),
                          transcriber=FakeTranscriber(""), sound=FakeSound(sound), screen_classifier=screen_classifier)


def test_quick_far_person_is_not_called_near():
    r = _vision_checker(_summary(1, 0, tallest=0.2), 0.5).check(_jpeg(), room_audio=b"RIFF")
    assert r["answer"] == "yes" and r["spoken"] == wording.QUICK["yes_person_far"]


@pytest.mark.parametrize("p,answer,key", [(0.9, "tv_or_music", "tv_or_music"),
                                          (0.5, "cant_tell", "cant_tell_screen"),
                                          (0.1, "yes", "yes_person")])
def test_quick_screen_second_opinion(p, answer, key):
    """A person AND a screen in view: the second opinion decides (photo 06 case)."""
    r = _vision_checker(_summary(1, 1), p).check(_jpeg(), room_audio=b"RIFF")
    assert r["answer"] == answer and r["spoken"] == wording.QUICK[key]


def test_quick_real_talking_beats_maybe_screen():
    r = _vision_checker(_summary(1, 1), 0.5, sound="yes").check(_jpeg(), room_audio=b"RIFF")
    assert r["answer"] == "yes" and r["spoken"] == wording.QUICK["yes_talking"]


def test_trained_screen_classifier_is_used_when_present(tmp_path):
    import json as _json
    from reality_check.screen_classifier import ScreenClassifier

    class Emb:
        def embed(self, image):
            return np.ones(4, np.float32) / 2

    path = tmp_path / "probe.json"
    path.write_text(_json.dumps({"coef": [4, 4, 4, 4], "intercept": -1.0}))
    clf = ScreenClassifier.load(path, embedder=Emb())
    assert clf.p_on_screen(None) > 0.9
    r = _vision_checker(_summary(1, 1), 0.0, screen_classifier=clf).check(_jpeg(), room_audio=b"RIFF")
    assert r["answer"] == "tv_or_music"              # classifier overrules the (fake) vision model
    assert ScreenClassifier.load(tmp_path / "missing.json") is None


def test_coco_caption_labels():
    import sys
    sys.path.insert(0, "research")
    from screen_probe import label
    assert label(["A man on a television screen talking."]) == "screen"
    assert label(["A tv showing a woman reading the news."]) == "screen"
    assert label(["Two men sitting on a couch.", "Men play a game on the tv"]) is None
    assert label(["A man watching tv in the living room."]) is None
    assert label(["A woman riding a horse in a field."]) == "real"
    assert label(["People standing near a picture on the wall"]) is None


def test_audioset_groups():
    import sys
    pytest.importorskip("pandas")  # the research extra; not installed with dev
    sys.path.insert(0, "research")
    from audioset_eval import category
    assert category(["Speech", "Male speech, man speaking"]) == "Speech only"
    assert category(["Television", "Speech"]) == "TV or radio"
    assert category(["Music", "Guitar"]) == "Music, no speech"
    assert category(["Dog", "Bark"]) == "No speech, music, or TV"
    assert category(["Laughter"]) is None


def test_old_model_with_other_features_restarts(tmp_path):
    import json as _json
    c = Coach(tmp_path, seed=0)
    c._save()
    d = _json.loads((tmp_path / "model.json").read_text())
    d["dim"] = 7
    (tmp_path / "model.json").write_text(_json.dumps(d))
    assert Coach(tmp_path).model.dim == len(FEATURES)


def test_check_answer_hidden_by_default(client):
    r = client.post("/api/check", files={"frame": ("f.jpg", _jpeg(), "image/jpeg")}).json()
    assert r["show_answer"] is False and r["coach"] is not None
    assert set(r["context"]) >= {"people_nearby", "others_talking", "noise_rms"}
    crisis = client.post("/api/check", data={"question_text": "I want to hurt myself"}).json()
    assert crisis["show_answer"] is True and crisis["coach"] is None


def test_hidden_answer_means_no_answer_buzz(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    monkeypatch.setenv("USE_FAKE_MODELS", "1")
    monkeypatch.setenv("VERA_DATA_DIR", str(tmp_path / "vera"))
    monkeypatch.delenv("SHOW_CHECK_ANSWER", raising=False)
    import importlib
    import threading
    import server
    importlib.reload(server)
    calls = []
    done = threading.Event()

    class B:
        def capture(self):
            from reality_check.badge import BadgeUnavailable
            raise BadgeUnavailable("no badge photo in this test")

        def buzz(self, ms):
            calls.append(("buzz", ms))

        def breathe(self, i, e, c):
            calls.append(("breathe", c))
            done.set()

    monkeypatch.setattr(server, "badge", B())
    from fastapi.testclient import TestClient
    TestClient(server.app).post("/api/check", files={"frame": ("f.jpg", _jpeg(), "image/jpeg")})
    assert done.wait(2) and calls == [("breathe", 6)]



# ---------- weekly summary ----------

def _episode(day, strategy, rating, home, noise, tod="evening"):
    return {"id": f"{day}-{strategy}-{home}", "date": f"2026-12-{day:02d}", "time_of_day": tod, "strategy": strategy,
            "rating": rating, "at_home": home, "sensed": {"noise_rms": noise, "people_nearby": False}}


def test_strategy_by_situation_pattern():
    from reality_check.coach.summary import strategy_by_situation
    eps = ([_episode(d, "hum", "helped", True, 0.01) for d in range(1, 7)]
           + [_episode(d, "hum", "no", False, 0.2) for d in range(7, 13)])
    msgs = [p["message"] for p in strategy_by_situation(eps)]
    assert any("Hum helped more at home (100% vs 0% away from home; 12 ratings)" in m for m in msgs)
    assert strategy_by_situation(eps[:6] + eps[-3:]) == []        # too few ratings on one side: nothing claimed
    mixed = ([_episode(d, "hum", "helped" if d % 2 else "no", True, 0.01) for d in range(1, 7)]
             + [_episode(d, "hum", "helped" if d % 3 == 0 else "no", False, 0.2) for d in range(7, 13)])
    assert strategy_by_situation(mixed) == []                     # 50% vs 33% on 12 ratings could be chance


def test_summary_counts_only_and_support_is_short(tmp_path):
    from datetime import date
    c = Coach(tmp_path, seed=0)
    for d in range(1, 9):
        c.log_day(f"2026-12-{d:02d}", sleep_hours=7, meds_taken=d != 3)
        step = c.start("cant_tell", now=datetime(2026, 12, d, 20, 0), context={"noise_rms": 0.01, "people_nearby": False})
        c.rate(step["episode_id"], "helped")
    full = c.summary("clinician", today=date(2026, 12, 8))
    assert full["episodes"] == 7 and full["episodes_previous_period"] == 1
    assert full["days_all_doses_confirmed"] == "6 of 7" and full["strategy_help_rate"] == 1.0
    assert "pattern_note" in full and full["demo_data"] is False
    assert "2026-12-05T20" not in str(full)                          # no per-episode times
    short = c.summary("support", today=date(2026, 12, 8))
    assert "strategies_all_time" not in short and "possible_patterns" not in short
    assert "used 7 times" in short["text"]


def test_support_endpoint_needs_its_own_consent(client, monkeypatch):
    import server
    monkeypatch.setattr(server, "SUPPORT_TOKEN", "sup")
    h = {"X-Support-Token": "sup"}
    client.put("/api/sharing", json={"clinician": True})
    assert client.get("/api/support/summary", headers=h).status_code == 403      # only the clinician was chosen
    client.put("/api/sharing", json={"support_person": True})
    assert client.get("/api/support/summary", headers=h).status_code == 200
    assert client.get("/api/support/summary", headers={"X-Support-Token": "x"}).status_code == 403
    assert client.get("/api/summary?audience=support").status_code == 200          # the user's own preview


def test_demo_profile_is_labeled_and_fills_the_clinician_view(tmp_path):
    import sys
    sys.path.insert(0, "scripts")
    from make_demo_profile import make
    c = make(tmp_path / "demo")
    s = c.summary("clinician")
    assert s["demo_data"] is True and s["text"].startswith("DEMO DATA (simulated, not a real person)")
    assert s["possible_patterns"] and s["strategy_by_situation"] and s["strategies_all_time"]
    assert c.sharing() == {"clinician": False, "support_person": False}        # still off until turned on
