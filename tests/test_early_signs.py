import random
from datetime import datetime, timedelta, timezone

from reality_check.early_signs import early_signs
from research.early_signs_sim import NOW, person


def _health(sleep, days=60, skip=()):
    return [{"day": (NOW - timedelta(days=i)).date().isoformat(), "sleep_hours": sleep(i), "steps": 6000 + 100 * (i % 5),
             "resting_hr": 64 + i % 3, "hrv_ms": 48 + i % 4} for i in range(days, 0, -1) if i not in skip]


def _signal(r, key):
    return next((s for s in r["signals"] if s["key"] == key), None)


def test_no_data_is_not_enough_data_not_all_clear():
    assert early_signs({}, NOW)["status"] == "not_enough_data"
    assert early_signs({"health": _health(lambda i: 7, days=20)}, NOW)["status"] == "not_enough_data"


def test_one_area_is_one_change():
    r = early_signs({"health": _health(lambda i: (5 if i <= 14 else 7.5) + 0.2 * (i % 3))}, NOW)
    assert r["status"] == "one_change"
    s = _signal(r, "sleep_hours")
    assert s["changed"] and s["n_recent"] == 14 and s["recent"] < s["usual"]


def test_improving_is_not_flagged():
    r = early_signs({"health": _health(lambda i: 8.5 if i <= 14 else 5.5)}, NOW)
    assert r["status"] == "usual"


def test_silence_is_not_read_as_quiet():
    """Someone who stopped using Vera has no recent experiences to count, so there is nothing to compare."""
    entries = [{"at": (NOW - timedelta(days=i)).isoformat(), "type": "voice", "theme": "t", "distress": 3, "triggers": []}
               for i in range(20, 60)]
    r = early_signs({"entries": entries, "health": _health(lambda i: 7, skip=range(0, 15))}, NOW)
    assert _signal(r, "experiences") is None and r["status"] == "not_enough_data"


def test_today_is_left_out():
    h = _health(lambda i: 7 + 0.1 * (i % 3))
    assert early_signs({"health": h}, NOW) == early_signs(
        {"health": h + [{"day": NOW.date().isoformat(), "sleep_hours": 0.5, "steps": 3, "resting_hr": 120, "hrv_ms": 5}]}, NOW)


def test_dates_are_read_in_the_patients_time_zone():
    late = datetime(2026, 12, 27, 23, tzinfo=timezone(timedelta(hours=-8)))      # already the 28th in UTC
    now = datetime(2026, 12, 28, 6, tzinfo=timezone.utc)                         # still the 27th for them
    base = [{"at": (late - timedelta(days=i)).isoformat(), "type": "voice", "theme": "t", "distress": 3, "triggers": []}
            for i in range(0, 50)]
    assert _signal(early_signs({"entries": base}, now), "experiences")["n_recent"] == 14


def test_steady_people_are_rarely_flagged_and_clear_changes_are_seen():
    rng = random.Random(7)
    steady = [early_signs(person(rng), NOW)["status"] for _ in range(300)]
    worse = [early_signs(person(rng, 1.0), NOW)["status"] for _ in range(300)]
    assert steady.count("several_changes") <= 6 and steady.count("usual") >= 255
    assert worse.count("several_changes") >= 280


def test_never_a_probability_or_a_verdict():
    r = early_signs(person(random.Random(2), 1.0), NOW)
    assert set(r) == {"status", "recent_days", "usual_days", "signals"}
