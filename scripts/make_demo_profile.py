"""Makes a DEMO profile: 16 weeks of simulated Vera use, for the video and the clinician-view demo.

    python scripts/make_demo_profile.py ~/.vera-demo
    VERA_DATA_DIR=~/.vera-demo USE_FAKE_MODELS=1 uvicorn server:app --port 8000

Every summary made from it starts with "DEMO DATA (simulated, not a real person)". Never present its
numbers as results: the real results are in research/RESULTS.md.

It runs the real Coach (recommender, log, ratings, summary) on a simulated person who, by design:
  - has voices bother them on about 45% of days, about 3x as often after nights under 6 hours, and
    does the morning check-in on 95% of days
  - finds humming helps at home but rarely when out (90% vs 10%), music helps in noisy places (90% vs 30%),
    texting a support person helps fairly often, and postponing rarely helps
so the clinician view has patterns to show. Those patterns are planted, and stronger and better logged
than research/pattern_power.py suggests most real people would be: that's what makes it a demo.
The default seed (27) was picked so every part of the clinician view has something to show, and only
planted (true) patterns appear.
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from reality_check.coach.coach import Coach  # noqa: E402
from reality_check.coach.context import NOISY_RMS  # noqa: E402

TRUE_HELP = {  # chance each strategy helps this simulated person: (at home, quiet) adjustments below
    "breathe_more": 0.55, "grounding": 0.6, "reach_out": 0.7, "postpone": 0.3, "check_reminder": 0.5,
}


def p_help(strategy, home, noisy):
    if strategy == "hum":
        return 0.9 if home else 0.1
    if strategy == "music":
        return 0.9 if noisy else 0.3
    return TRUE_HELP.get(strategy, 0.5)


def make(folder, weeks=16, seed=27, today=None):
    folder = Path(folder).expanduser()
    Coach(folder).delete_everything()
    coach = Coach(folder, seed=seed)
    rng = np.random.default_rng(seed)
    today = today or datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    first = today - timedelta(days=weeks * 7 - 1)
    for i in range(weeks * 7):
        day = first + timedelta(days=i)
        sleep = round(float(rng.normal(7.2, 1.2)), 1)
        if rng.random() < 0.95:
            coach.log_day(day.date().isoformat(), sleep_hours=sleep, meds_taken=bool(rng.random() < 0.93))
        if rng.random() > min(0.95, 0.45 * (3 if sleep < 6 else 1)):
            continue
        for _ in range(1 + rng.poisson(0.3)):
            hour = int(rng.choice([9, 12, 15, 18, 20, 22, 1], p=[.1, .1, .15, .2, .2, .15, .1]))
            home = bool(rng.random() < 0.6)
            noise = 0.12 if (not home and rng.random() < 0.6) else 0.01
            ctx = {"people_nearby": bool(rng.random() < 0.3), "others_talking": bool(rng.random() < 0.2),
                   "noise_rms": noise}
            when = day.replace(hour=hour, minute=int(rng.integers(0, 60)))
            step = coach.start("cant_tell", at_home=home, earbuds=bool(rng.random() < 0.6), sleep_hours=sleep,
                               now=when, context=ctx)
            sid = step["strategy"]["id"] if step["strategy"] else None
            if sid is None or rng.random() > 0.8:          # some episodes never get rated
                continue
            r = rng.random()
            p = p_help(sid, home, noise >= NOISY_RMS)
            coach.rate(step["episode_id"], "helped" if r < p else ("a_little" if r < p + 0.3 * (1 - p) else "no"))
    coach.store.save_json("demo.json", {"note": "simulated demo profile; not a real person",
                                        "made_by": "scripts/make_demo_profile.py", "seed": seed})
    return coach


if __name__ == "__main__":
    c = make(sys.argv[1] if len(sys.argv) > 1 else "~/.vera-demo")
    s = c.summary("clinician")
    print(s["text"])
    print(f"\n{len(c.store.episodes())} episodes logged over 16 weeks. Sharing is off; turn it on in the app for the demo.")
