"""Early warning signs: is the last two weeks different from this person's own usual?

    early_signs(data) -> {"status", "recent_days", "usual_days", "signals": [...]}

It takes the same structured data as get_insights and compares the last 14 full days with the days before them,
one signal at a time. Each person is only ever compared with themselves. Published relapse research works the same
way (Henson 2021, Adler 2020: changes from a personal baseline, often in two areas at once).

THIS IS NOT A RELAPSE PREDICTOR. Vera has no records of real relapses, so nothing here was trained or tested on
one, and it never returns a probability. It says what changed; what that means is for the patient and clinician.

Pure Python, no packages. backend/ml_early_signs.py in the Vera repo is a copy, used by its mock ML. Keep them the same.
"""
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from math import sqrt

RECENT_DAYS = 14
MIN_USUAL_DAYS = 21        # days of history before the recent window
MIN_SIGNALS = 3            # fewer than this with enough data: say so instead of saying "usual"
Z = 2.6                    # how far outside the usual spread counts as a change (see research/early_signs_sim.py)

# key: (area, direction that matters, smallest change worth showing, smallest spread assumed)
# Two signals in the same area count once, so one bad week of sleep can't look like several separate changes.
NUMBERS = {
    "sleep_hours": ("sleep", -1, 0.75, 0.6),
    "steps": ("activity", -1, 1000, 800),
    "resting_hr": ("body", 1, 2.5, 2.0),
    "hrv_ms": ("body", -1, 5.0, 4.0),
    "experiences": ("experiences", 1, 0.3, 0.4),      # logged per day
    "distress": ("distress", 1, 0.5, 0.6),            # 1-5, reflections and check-ins (before)
    "relief": ("relief", -1, 0.5, 0.6),               # points distress fell after a check-in
    "coping": ("coping", -1, 0.25, 0.3),              # helped 1, a little 0.5, no 0
}
SHARES = {"night": ("sleep", 0.2), "theme": ("themes", 0.2)}
ORDER = ["sleep_hours", "night", "experiences", "distress", "theme", "relief", "coping", "steps", "resting_hr", "hrv_ms"]
RATING = {"helped": 1.0, "a_little": 0.5, "no": 0.0}


def _when(v):
    return datetime.fromisoformat(str(v).replace("Z", "+00:00"))


def _mean(xs):
    return sum(xs) / len(xs)


def _compare(key, recent, usual, need=(4, 8)):
    """One number per day or per rating, recent against usual. None when there is too little to compare."""
    if len(recent) < need[0] or len(usual) < need[1]:
        return None
    area, sign, smallest, floor = NUMBERS[key]
    a, b = _mean(recent), _mean(usual)
    spread = max(floor, sqrt(sum((x - b) ** 2 for x in usual) / (len(usual) - 1)))
    z = sign * (a - b) / (spread * sqrt(1 / len(recent) + 1 / len(usual)))
    return {"key": key, "area": area, "recent": round(a, 2), "usual": round(b, 2), "n_recent": len(recent),
            "n_usual": len(usual), "changed": z >= Z and sign * (a - b) >= smallest}


def _share(key, k1, n1, k0, n0, label=None):
    if n1 < 6 or n0 < 10:
        return None
    area, smallest = SHARES[key]
    a, b, pool = k1 / n1, k0 / n0, (k1 + k0) / (n1 + n0)
    z = (a - b) / sqrt(max(pool * (1 - pool), 0.05) * (1 / n1 + 1 / n0))
    out = {"key": key, "area": area, "recent": round(a, 2), "usual": round(b, 2), "n_recent": n1, "n_usual": n0,
           "changed": z >= Z and a - b >= smallest and k1 >= 4}
    return {**out, "label": label} if label else out


def early_signs(data, now=None):
    now = now or datetime.now(timezone.utc)
    entries = [{**e, "at": _when(e["at"])} for e in data.get("entries") or []]
    checkins = [{**c, "at": _when(c["at"])} for c in data.get("checkins") or []]
    coping = [{**c, "at": _when(c["at"])} for c in data.get("coping") or []]
    health = {h["day"] if isinstance(h["day"], date) else date.fromisoformat(str(h["day"])[:10]): h
              for h in data.get("health") or []}

    # Dates are read in the patient's own time zone, as they were sent. Today is left out because it isn't over:
    # half a day of steps would always look like less activity.
    latest = max((x["at"] for x in entries + checkins), default=None)
    today = now.astimezone(latest.tzinfo).date() if latest and latest.tzinfo else now.date()
    start = today - timedelta(days=RECENT_DAYS)
    seen = [x["at"].date() for x in entries + checkins] + list(health)
    first = max(min(seen, default=today), today - timedelta(days=int(data.get("window_days") or 60)))
    usual_days = max(0, (start - first).days)

    def split(rows):
        """rows: (day, value). Returns (recent values, usual values)."""
        rows = [(d, v) for d, v in rows if v is not None and first <= d < today]
        return [v for d, v in rows if d >= start], [v for d, v in rows if d < start]

    found = []
    if usual_days >= MIN_USUAL_DAYS:
        for key in ("sleep_hours", "steps", "resting_hr", "hrv_ms"):
            found.append(_compare(key, *split((d, h.get(key)) for d, h in health.items()), need=(7, 14)))
        # Days with nothing logged count as zero, but only if the person used Vera at all in the last two weeks.
        # Silence is missing data, never good news.
        logged = [e for e in entries if e.get("type") != "other"]
        if any(start <= x["at"].date() < today for x in entries + checkins):
            per_day = Counter(e["at"].date() for e in logged)
            days = [first + timedelta(days=i) for i in range((today - first).days)]
            found.append(_compare("experiences", *split((d, per_day[d]) for d in days)))
        found.append(_compare("distress", *split([(e["at"].date(), e.get("distress")) for e in entries]
                                                 + [(c["at"].date(), c.get("distress_before")) for c in checkins])))
        found.append(_compare("relief", *split(
            (c["at"].date(), c["distress_before"] - c["distress_after"]) for c in checkins
            if c.get("distress_before") is not None and c.get("distress_after") is not None)))
        found.append(_compare("coping", *split((c["at"].date(), RATING.get(c.get("rating"))) for c in coping)))
        hours_r, hours_u = split((e["at"].date(), e["at"].hour) for e in entries)
        late = lambda hs: sum(h >= 22 or h < 5 for h in hs)  # noqa: E731  same night as the dashboard's time of day
        found.append(_share("night", late(hours_r), len(hours_r), late(hours_u), len(hours_u)))
        themes_r, themes_u = split((e["at"].date(), e.get("theme")) for e in entries)
        rc, uc = Counter(themes_r), Counter(themes_u)
        rising = [t for t in rc if t != "general reflection"]
        if rising and themes_u:
            t = max(rising, key=lambda t: rc[t] / len(themes_r) - uc[t] / len(themes_u))
            found.append(_share("theme", rc[t], len(themes_r), uc[t], len(themes_u), label=t))

    signals = sorted((s for s in found if s), key=lambda s: (not s["changed"], ORDER.index(s["key"])))
    areas = {s["area"] for s in signals if s["changed"]}
    if len(signals) < MIN_SIGNALS:
        status = "not_enough_data"
    else:
        status = "several_changes" if len(areas) >= 2 else "one_change" if areas else "usual"
    return {"status": status, "recent_days": RECENT_DAYS, "usual_days": min(usual_days, 365), "signals": signals}
