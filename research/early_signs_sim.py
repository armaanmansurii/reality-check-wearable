"""How often does early_signs() raise something when nothing changed, and does it notice when something did?

    python research/early_signs_sim.py [people]

SIMULATED PEOPLE ONLY. This checks the arithmetic (false alarms on steady data, and how big a change it can see).
It says nothing about real relapses: nobody here has one, and the "worse" people change because this file says so.
"""
import random
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone

sys.path.insert(0, ".")
from reality_check.early_signs import early_signs  # noqa: E402

NOW = datetime(2026, 12, 28, 20, tzinfo=timezone.utc)
THEMES = ["hearing my name", "being watched", "commentary", "whispering", "general reflection"]


def person(rng, worse=0.0):
    """60 days of one made-up person. worse=0: steady. worse=1: a clear change over the last two weeks."""
    rate, sleep, steps = rng.uniform(0.2, 1.2), rng.gauss(7, 0.6), rng.gauss(6500, 1500)
    spread, hr, hrv = rng.uniform(0.7, 1.5), rng.gauss(66, 6), rng.gauss(45, 10)
    weights = [rng.uniform(0.3, 1) for _ in THEMES]
    out = {"window_days": 60, "entries": [], "checkins": [], "health": [], "coping": []}
    drift = 0.0
    for i in range(60, 0, -1):
        w = worse if i <= 14 else 0.0
        drift = 0.6 * drift + rng.gauss(0, 0.4)            # good and bad spells, so days in a row are alike
        day = NOW - timedelta(days=i)
        slept = max(2, sleep + spread * (0.8 * rng.gauss(0, 1) + 0.5 * drift) - 1.5 * w)
        out["health"].append({"day": day.date().isoformat(), "sleep_hours": round(slept, 2),
                              "steps": max(200, int(steps + 2000 * rng.gauss(0, 1) - 1800 * w)),
                              "resting_hr": round(hr + 3 * rng.gauss(0, 1) + 3 * w),
                              "hrv_ms": round(hrv + 6 * rng.gauss(0, 1) - 5 * w)})
        lam = rate * (1 + w) * (1.4 if slept < 6 else 1)
        for _ in range(sum(rng.random() < lam / 5 for _ in range(5))):
            hour = rng.choice([23, 1, 2]) if rng.random() < 0.1 + 0.2 * w else rng.randint(9, 21)
            out["entries"].append({"at": day.replace(hour=hour).isoformat(), "type": "voice",
                                   "theme": rng.choices(THEMES, weights)[0], "triggers": [],
                                   "distress": max(1, min(5, round(3 - 0.3 * drift + 0.8 * w + rng.gauss(0, 0.9))))})
        if rng.random() < 0.4:
            before = max(1, min(5, round(3.3 + 0.7 * w + rng.gauss(0, 0.9))))
            at = day.replace(hour=20).isoformat()
            out["checkins"].append({"at": at, "distress_before": before,
                                    "distress_after": max(1, round(before - max(0, rng.gauss(1.1 - 0.5 * w, 0.7))))})
            out["coping"].append({"at": at, "rating": rng.choices(["helped", "a_little", "no"], [4, 3, 3])[0]})
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    for name, worse in (("steady", 0.0), ("somewhat worse", 0.5), ("clearly worse", 1.0)):
        rng, got, keys = random.Random(1), Counter(), Counter()
        for _ in range(n):
            r = early_signs(person(rng, worse), NOW)
            got[r["status"]] += 1
            keys.update(s["key"] for s in r["signals"] if s["changed"])
        print(f"{name:15}", {k: f"{got[k] / n:.1%}" for k in ("usual", "one_change", "several_changes", "not_enough_data")})
        print(" " * 15, {k: f"{v / n:.1%}" for k, v in keys.most_common()})
