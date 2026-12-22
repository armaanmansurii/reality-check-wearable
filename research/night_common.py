"""Shared bits for the overnight tests (Dec 22): a bootstrap interval, CSV output, and the banned-word check.

These scripts only measure. They call the real functions in reality_check/vera_contract.py with the current
settings and change nothing. No audio, photo or transcript of a private person is saved; datasets stay
outside the repo in ~/vera-eval (change with VERA_EVAL_DIR).
"""
import csv
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research")]
DATA = Path(os.environ.get("VERA_EVAL_DIR", Path.home() / "vera-eval"))
RESULTS = ROOT / "research" / "night_results"

# Copied from tests/test_vera_contract.py
BANNED = re.compile(
    r"\b(not real|isn'?t real|wasn'?t real|aren'?t real|weren'?t real|imagin\w*|hallucinat\w*|"
    r"delusion\w*|psychotic|psychosis|paranoi\w*|crazy|in your head|made it up|symptom\w*)\b", re.I)


def ci(hits, n_boot=10_000, seed=0):
    """Share of True, with a 95% percentile bootstrap interval over clips. All-0% or all-100% groups give a
    zero-width interval (a known limit of the bootstrap), so those use the rule of three instead."""
    x = np.asarray(hits, float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    if x.min() == x.max() and x[0] in (0.0, 1.0):
        edge = min(1.0, 3 / len(x))
        return (0.0, 0.0, edge) if x[0] == 0 else (1.0, 1 - edge, 1.0)
    m = np.random.default_rng(seed).choice(x, (n_boot, len(x))).mean(axis=1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def show(hits):
    p, lo, hi = ci(hits)
    return f"{p:.0%} ({lo:.0%}–{hi:.0%}), {int(np.sum(hits))}/{len(hits)}"


def write_csv(name, rows):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[{len(rows)} rows -> research/night_results/{name}]")


def read_csv(name):
    with open(RESULTS / name, newline="") as f:
        return list(csv.DictReader(f))
