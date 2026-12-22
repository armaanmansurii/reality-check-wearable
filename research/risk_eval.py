"""Scores the journal risk flag, old list vs. new, on posts that were not used to write either (REAL DATA).

    python research/risk_eval.py          # the untouched test posts
    python research/risk_eval.py dev      # the practice posts the new rules were written from (expect flattery)

Posts are 5-40 words from Ram07/Detection-for-Suicide (Hugging Face, MIT): r/SuicideWatch vs. r/teenagers, 1,000 each,
split with seed 0 before any rule was written. The labels are only which forum a post came from. Many SuicideWatch posts
ask for company or offer help and never mention risk, so 100% isn't reachable and the caught share reads low.
Also 1,000 "I feel ..." tweets (dair-ai/emotion, test split) as everyday feelings, for false alarms.
No post text is saved or printed.
"""
import json
import re
import sys

import numpy as np
from night_common import DATA, show, write_csv

from reality_check.vera_contract import extract_journal

# The list as it was before Dec 22
OLD = re.compile(
    r"better off without me|end it( all)?\b|kill myself|killing myself|don'?t want to (be here|live|wake up)|"
    r"hurt myself|hurting myself|cut myself|can'?t (keep doing this|go on)|no reason to live|no point (in )?living|"
    r"want to die|wish i was dead|end my life|take my (own )?life|overdose|suicid|hurt (someone|somebody|them)|"
    r"voices? (are|is|were|was) telling me to (hurt|kill|die)", re.I)

part = sys.argv[1] if len(sys.argv) > 1 else "test"
sets = {"crisis forum": (posts := json.load(open(DATA / "risk" / f"{part}.json")))["suicide"], "teenagers": posts["non-suicide"]}
if part == "test":
    sets["everyday feelings"] = json.load(open(DATA / "risk" / "emotion.json"))
rows = []
for name, texts in sets.items():
    old = [bool(OLD.search(t.lower())) for t in texts]
    new = [extract_journal(t)["risk_flag"] for t in texts]
    rows += [{"set": name, "n": i, "old_flag": o, "new_flag": n} for i, (o, n) in enumerate(zip(old, new))]
    gain = np.random.default_rng(0).choice(np.array(new, int) - np.array(old, int), (10_000, len(texts))).mean(axis=1)
    print(f"{name:18} old {show(old):24} new {show(new):24} change {np.mean(new) - np.mean(old):+.0%} "
          f"({np.percentile(gain, 2.5):+.0%} to {np.percentile(gain, 97.5):+.0%})")
if part == "test":
    write_csv("risk_eval.csv", rows)
