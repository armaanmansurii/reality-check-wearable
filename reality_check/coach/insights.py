"""Personal trigger finder: patterns like "voices bothered you more after nights with less sleep than usual".

Works on one person's daily records. For each possible trigger it compares how often episodes happened
on trigger days vs. other days, tests whether that difference could be chance (one-sided Fisher exact
test), and corrects for testing many triggers at once (Benjamini-Hochberg). Only clear, repeated patterns
are reported, always worded as a pattern, never as a cause.

"Usual" is personal: a trigger day is below that person's own 25th percentile (or above their 75th),
so it adapts to each person's normal.

Pure Python (no scipy), so the same code runs on the laptop server and in research notebooks.
Tested on the CrossCheck dataset (60 people with schizophrenia): see research/crosscheck_triggers.py.
"""
from dataclasses import dataclass
from math import comb


@dataclass(frozen=True)
class Trigger:
    name: str
    column: str
    direction: str      # "low": below personal 25th percentile; "high": above 75th; "flag": value is 0/False
    phrase: str         # finishes the sentence "Episodes were more common ..."


TRIGGERS = [
    Trigger("short_sleep", "sleep_hours", "low", "after nights with less sleep than usual"),
    Trigger("poor_sleep", "sleep_quality", "low", "after nights you rated as poor sleep"),
    Trigger("high_stress", "stress", "high", "on more stressful days"),
    Trigger("less_talking", "conversation", "low", "on days with less conversation than usual"),
    Trigger("late_phone", "night_phone", "high", "on days with more late-night phone use"),
    Trigger("stayed_in", "distance", "low", "on days you traveled less than usual"),
    Trigger("missed_meds", "meds_taken", "flag", "on days a medication dose was missed"),
]


def _quantile(values, q):
    v = sorted(values)
    if not v:
        return None
    pos = (len(v) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def fisher_greater(a, b, c, d):
    """One-sided Fisher exact p-value that trigger days have MORE episodes.
    Table: [[a = trigger & episode, b = trigger & none], [c = other & episode, d = other & none]]."""
    n_trig, n_ep, n = a + b, a + c, a + b + c + d
    denom = comb(n, n_trig)
    p = 0.0
    for k in range(a, min(n_trig, n_ep) + 1):
        p += comb(n_ep, k) * comb(n - n_ep, n_trig - k) / denom
    return min(1.0, p)


def benjamini_hochberg(pvals):
    """q-values for a list of p-values."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    q = [0.0] * m
    prev = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        prev = min(prev, pvals[i] * m / rank)
        q[i] = prev
    return q


def trigger_days(days, trig):
    """Marks each day True/False/None (None = no data) for one trigger, using this person's own thresholds."""
    vals = [d.get(trig.column) for d in days]
    known = [v for v in vals if v is not None]
    if trig.direction == "flag":
        return [None if v is None else (not bool(v)) for v in vals]
    if len(known) < 8:
        return [None] * len(vals)
    cut = _quantile(known, 0.25 if trig.direction == "low" else 0.75)
    if trig.direction == "low":
        return [None if v is None else v < cut for v in vals]
    return [None if v is None else v > cut for v in vals]


def compare(days, trig, outcome="episode"):
    """2x2 counts and rates for one trigger, or None if there isn't enough data."""
    marks = trigger_days(days, trig)
    a = b = c = d = 0
    for day, m in zip(days, marks):
        ep = day.get(outcome)
        if m is None or ep is None:
            continue
        if m and ep:
            a += 1
        elif m:
            b += 1
        elif ep:
            c += 1
        else:
            d += 1
    if a + b == 0 or c + d == 0:
        return None
    rate_t, rate_o = a / (a + b), c / (c + d)
    ratio = ((a + 0.5) / (a + b + 1)) / ((c + 0.5) / (c + d + 1))   # smoothed so small counts don't explode
    return {"trigger": trig.name, "phrase": trig.phrase, "trigger_days": a + b, "other_days": c + d,
            "episodes_on_trigger_days": a, "rate_trigger": rate_t, "rate_other": rate_o,
            "ratio": ratio, "p": fisher_greater(a, b, c, d)}


def find_triggers(days, triggers=TRIGGERS, outcome="episode", fdr=0.1, min_trigger_days=5,
                  min_episodes=3, min_ratio=1.5, confirm=False):
    """
    days: list of dicts, one per day in time order, e.g. {"episode": True, "sleep_hours": 6.5, "stress": 2}.
          Missing values may be None or absent.
    confirm: also require the pattern in BOTH the first and second half of the person's days. Vera uses
             this: on CrossCheck, unconfirmed triggers held up later about as often as chance (44% vs 36%).
    Returns triggers that pass all checks, strongest first, each with a plain-language message.
    """
    results = [r for t in triggers if (r := compare(days, t, outcome))]
    results = [r for r in results if r["trigger_days"] >= min_trigger_days and r["episodes_on_trigger_days"] >= min_episodes]
    if not results:
        return []
    for r, q in zip(results, benjamini_hochberg([r["p"] for r in results])):
        r["q"] = q
    found = [r for r in results if r["q"] <= fdr and r["ratio"] >= min_ratio]
    if confirm:
        half = len(days) // 2
        by_name = {t.name: t for t in triggers}

        def in_both(r):
            first, second = compare(days[:half], by_name[r["trigger"]], outcome), compare(days[half:], by_name[r["trigger"]], outcome)
            return bool(first and second and first["rate_trigger"] > first["rate_other"]
                        and second["rate_trigger"] > second["rate_other"])
        found = [r for r in found if in_both(r)]
    for r in found:
        r["message"] = (f"Episodes were more common {r['phrase']}: {r['rate_trigger']:.0%} of those days vs "
                        f"{r['rate_other']:.0%} of other days ({r['trigger_days']} vs {r['other_days']} days). "
                        "This is a pattern to discuss, not proof of a cause.")
    return sorted(found, key=lambda r: -r["ratio"])
