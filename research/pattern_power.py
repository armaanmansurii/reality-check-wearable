"""How many weeks of using Vera until a real personal trigger shows up, and how often a fake one does.

Each simulated user:
  - has a "bothered by voices" day-rate copied from one of the 22 CrossCheck participants with voices on
    10% or more of days (real data)
  - does the optional morning check-in (hours slept, a 0-3 stress rating) on 70% of days (assumed)
  - takes medication and misses a dose on 10% of days (assumed)
  - presses Vera on 80% of the days voices bother them (assumed: not every episode gets logged)
  - has ONE real trigger: after a short night (under 6 hours, about 16% of nights here; CrossCheck: 18%),
    voices are R times as likely (R = 1.5, 2, or 3), or no trigger at all (R = 1). Stress and missed
    doses have no effect, so any pattern about them is a false one.

Vera's trigger finder (reality_check/coach/insights.py) runs on the logged days after 2 to 16 weeks.
We count how often it finds the real trigger, and how often it reports a pattern that isn't real.
Run:  python research/pattern_power.py
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from reality_check.coach.insights import TRIGGERS, find_triggers  # noqa: E402
from reality_check.coach.simulator import CROSSCHECK_VOICE_DAY_RATES  # noqa: E402

VERA_TRIGGERS = [t for t in TRIGGERS if t.name in ("short_sleep", "high_stress", "missed_meds")]
CHECKIN_RATE, PRESS_RATE, MISSED_DOSE_RATE = 0.7, 0.8, 0.1


def simulate_days(rng, base_rate, ratio, days):
    out = []
    for _ in range(days):
        sleep = rng.normal(7.2, 1.2)
        short = sleep < 6.0
        p = min(0.95, base_rate * (ratio if short else 1.0))
        bothered = rng.random() < p
        checked_in = rng.random() < CHECKIN_RATE
        out.append({
            "episode": bool(bothered and rng.random() < PRESS_RATE),
            "sleep_hours": round(float(sleep), 1) if checked_in else None,
            "stress": int(rng.integers(0, 4)) if checked_in else None,
            "meds_taken": bool(rng.random() > MISSED_DOSE_RATE),
        })
    return out


def run(users=300, weeks=(2, 4, 6, 8, 12, 16), ratios=(1.0, 1.5, 2.0, 3.0), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for ratio in ratios:
        for u in range(users):
            base = float(rng.choice(CROSSCHECK_VOICE_DAY_RATES))
            days = simulate_days(rng, base, ratio, max(weeks) * 7)
            for w in weeks:
                part = days[: w * 7]
                for mode, confirm in [("strict (Vera)", True), ("plain", False)]:
                    found = {r["trigger"] for r in find_triggers(part, VERA_TRIGGERS, confirm=confirm)}
                    rows.append({"ratio": ratio, "weeks": w, "mode": mode, "base_rate": base,
                                 "found_real": "short_sleep" in found and ratio > 1,
                                 "found_false": bool(found - ({"short_sleep"} if ratio > 1 else set()))})
    return pd.DataFrame(rows)


def tables(df):
    real = (df[df["ratio"] > 1].pivot_table(index=["mode", "ratio"], columns="weeks", values="found_real") * 100).round(0)
    false = (df.pivot_table(index=["mode", "ratio"], columns="weeks", values="found_false") * 100).round(0)
    return real, false


if __name__ == "__main__":
    df = run()
    real, false = tables(df)
    print("% of users where Vera finds the REAL trigger (short sleep), by weeks of use:\n")
    print(real.to_string(), "\n")
    print("% of users where Vera reports a FALSE pattern (stress or missed doses, which have no effect):\n")
    print(false.to_string(), "\n")
    mid = df[(df["mode"] == "strict (Vera)") & (df["ratio"] == 2.0) & (df["weeks"] == 8)]
    lo = mid[mid["base_rate"] < 0.3]["found_real"].mean()
    hi = mid[mid["base_rate"] >= 0.3]["found_real"].mean()
    print(f"Strict mode, risk doubled, 8 weeks: found in {lo:.0%} of users bothered on <30% of days, "
          f"{hi:.0%} of users bothered on 30%+ of days")
