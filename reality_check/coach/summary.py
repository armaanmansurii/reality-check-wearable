"""The weekly summary a user can choose to share with their clinician or support person.

Rules:
  - Nothing is shared unless the user turns sharing on, separately for the clinician and the support person.
  - The user can always preview exactly what would be shared (the same function makes both).
  - Summaries hold counts and rates only: no per-episode times, no photos, audio, or transcripts.
  - It leads with what Vera can show reliably from week one (what happened, which strategies helped,
    check-ins). Possible personal triggers come last and are labeled: in our simulation
    (research/pattern_power.py) a real trigger that doubles risk was found in about 1 in 10 people after
    8 weeks, so it's something to discuss, not a finding.
"""
from datetime import date, datetime, timedelta

from .context import is_noisy
from .insights import benjamini_hochberg, find_triggers, fisher_greater

RATING_VALUE = {"helped": 1.0, "a_little": 0.5, "no": 0.0}
SITUATIONS = [  # (key, label when true, label when false, how to read it from an episode)
    ("at_home", "at home", "away from home", lambda e: e.get("at_home")),
    ("noisy", "in noisy places", "in quiet places", lambda e: None if (e.get("sensed") or {}).get("noise_rms") is None
     else is_noisy(e["sensed"]["noise_rms"])),
    ("people", "with people nearby", "with no one nearby", lambda e: (e.get("sensed") or {}).get("people_nearby")),
    ("night", "at night", "during the day", lambda e: e.get("time_of_day") == "night"),
]
PATTERN_NOTE = ("Possible patterns only appear after they repeat in both halves of the logged days. In testing, "
                "real patterns took months to show up and were found in a minority of people, so treat these as "
                "things to discuss, not causes.")


def _in(e, start, end):
    d = date.fromisoformat(e["date"])
    return start <= d < end


def _help_rate(eps):
    rated = [RATING_VALUE[e["rating"]] for e in eps if e.get("rating") in RATING_VALUE]
    return (sum(rated) / len(rated), len(rated)) if rated else (None, 0)


def strategy_by_situation(episodes, min_each=5, min_gap=0.3, fdr=0.02):
    """'Humming helped 4 of 5 times at home but 1 of 5 times away.' Reported only when both sides have at
    least `min_each` ratings, the help rates differ by `min_gap`, and a one-sided Fisher exact test on
    "helped" vs. not, corrected for checking many strategy-situation pairs (Benjamini-Hochberg), says the
    difference is unlikely to be chance. fdr=0.02 because at 0.1, about 1 in 5 reported patterns were false
    in simulation (many strategy-situation pairs get checked); at 0.02 it was about 1 in 13 (1 of 13)."""
    cands = []
    for sid in sorted({e["strategy"] for e in episodes if e.get("strategy")}):
        eps = [e for e in episodes if e.get("strategy") == sid and e.get("rating") in RATING_VALUE]
        for key, yes_label, no_label, read in SITUATIONS:
            yes = [e for e in eps if read(e) is True]
            no = [e for e in eps if read(e) is False]
            (ry, ny), (rn, nn) = _help_rate(yes), _help_rate(no)
            if ny < min_each or nn < min_each:
                continue
            hy = sum(e["rating"] == "helped" for e in yes)
            hn = sum(e["rating"] == "helped" for e in no)
            if ry >= rn:
                p = fisher_greater(hy, ny - hy, hn, nn - hn)
                better, worse, hi, lo = yes_label, no_label, ry, rn
            else:
                p = fisher_greater(hn, nn - hn, hy, ny - hy)
                better, worse, hi, lo = no_label, yes_label, rn, ry
            cands.append({"strategy": sid, "situation": key, "better_when": better, "gap": hi - lo, "p": p,
                          "message": f"{sid.replace('_', ' ').capitalize()} helped more {better} "
                                     f"({hi:.0%} vs {lo:.0%} {worse}; {ny + nn} ratings)."})
    if not cands:
        return []
    for c, q in zip(cands, benjamini_hochberg([c["p"] for c in cands])):
        c["q"] = q
    return [c for c in cands if c["gap"] >= min_gap and c["q"] <= fdr]


def build(episodes, days, toolkit_titles, period_days=7, today=None, audience="clinician"):
    """audience: 'clinician' (full) or 'support' (short). Returns a dict plus a plain-text version."""
    today = today or datetime.now().date()
    start, prev = today - timedelta(days=period_days - 1), today - timedelta(days=2 * period_days - 1)
    end = today + timedelta(days=1)
    this = [e for e in episodes if _in(e, start, end)]
    last = [e for e in episodes if _in(e, prev, start)]
    rate, n_rated = _help_rate(this)

    logged = {d: v for d, v in days.items() if start <= date.fromisoformat(d) < end}
    meds = [v["meds_taken"] for v in logged.values() if v.get("meds_taken") is not None]
    sleep = [v["sleep_hours"] for v in logged.values() if v.get("sleep_hours") is not None]

    s = {"audience": audience, "period": f"{start.isoformat()} to {today.isoformat()}",
         "episodes": len(this), "episodes_previous_period": len(last),
         "strategy_help_rate": None if rate is None else round(rate, 2), "ratings": n_rated,
         "days_all_doses_confirmed": f"{sum(meds)} of {len(meds)}" if meds else "no medication check-ins",
         "average_sleep_logged": round(sum(sleep) / len(sleep), 1) if sleep else None}
    if audience == "support":
        s["text"] = (f"Vera summary, {s['period']}: used {len(this)} times (previous week: {len(last)}). "
                     + (f"Suggested coping strategies helped about {rate:.0%} of the times rated. " if rate is not None else "")
                     + (f"All doses confirmed on {s['days_all_doses_confirmed']} days." if meds else ""))
        return s

    by_time = {}
    for e in this:
        by_time[e["time_of_day"]] = by_time.get(e["time_of_day"], 0) + 1
    situations = {}
    for key, yes_label, _, read in SITUATIONS:
        known = [read(e) for e in this if read(e) is not None]
        if known:
            situations[yes_label] = f"{sum(known)} of {len(known)}"
    strategies = []
    for sid in sorted({e["strategy"] for e in episodes if e.get("strategy")}):
        r, n = _help_rate([e for e in episodes if e.get("strategy") == sid])
        strategies.append({"strategy": toolkit_titles.get(sid, sid), "suggested": sum(e.get("strategy") == sid for e in episodes),
                           "rated": n, "help_rate": None if r is None else round(r, 2)})
    all_days = [{**v, "episode": d in {e["date"] for e in episodes}} for d, v in sorted(days.items())]
    s.update({"episodes_by_time_of_day": by_time, "episodes_by_situation": situations,
              "strategies_all_time": strategies,
              "strategy_by_situation": [p["message"] for p in strategy_by_situation(episodes)],
              "possible_patterns": [r["message"] for r in find_triggers(all_days, confirm=True)],
              "pattern_note": PATTERN_NOTE})
    lines = [f"Vera summary for the clinician, {s['period']}",
             f"Episodes: {len(this)} (previous week: {len(last)}).",
             f"Coping strategies helped about {rate:.0%} of the {n_rated} times rated." if rate is not None else "No ratings this week.",
             f"Medication: all doses confirmed on {s['days_all_doses_confirmed']} days." if meds else "",
             f"Average logged sleep: {s['average_sleep_logged']} h." if sleep else ""]
    lines += [f"- {m}" for m in s["strategy_by_situation"]]
    if s["possible_patterns"]:
        lines += ["Possible patterns (to discuss, not causes):"] + [f"- {m}" for m in s["possible_patterns"]]
    s["text"] = "\n".join(line for line in lines if line)
    return s
