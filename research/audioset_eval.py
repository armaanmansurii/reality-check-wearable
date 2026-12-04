"""Tests the TV-or-music layer of the sound check on AudioSet (real YouTube audio, human-labeled).

Data: agkphysics/AudioSet on Hugging Face, "balanced" config. The AST model was trained on AudioSet's
training clips, so thresholds are chosen on the `train` split and results are reported on `test`
(AudioSet's evaluation set, which AST was not trained on).

Runs in Colab (needs Hugging Face access, torch, transformers). See notebooks/week4_sound_check.ipynb.
"""
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from reality_check.config import Settings  # noqa: E402
from reality_check.sound import MUSIC_LABELS, SPEECH_LABELS, TV_LABELS, decide, group_scores, speech_segments, to_16k  # noqa: E402

EXPECTED = {"Speech only": "yes", "TV or radio": "tv_or_music", "Music, no speech": "tv_or_music",
            "No speech, music, or TV": "no", "Speech with music": None}


def category(labels):
    """Puts one AudioSet clip into a test group from its human labels (None = skip)."""
    L = set(labels)
    speech, tv, music = bool(L & SPEECH_LABELS), bool(L & TV_LABELS), bool(L & MUSIC_LABELS)
    if tv:
        return "TV or radio"
    if speech and music:
        return "Speech with music"
    if speech:
        return "Speech only"
    if music:
        return "Music, no speech"
    human = {"Laughter", "Cough", "Sneeze", "Crying, sobbing", "Baby cry, infant cry", "Breathing", "Snoring",
             "Whispering", "Shout", "Yell", "Screaming", "Singing", "Humming", "Babbling"}
    if L & human:
        return None        # human sounds that aren't clearly speech or silence: skip (ambiguous)
    return "No speech, music, or TV"


def collect(split, per_group=150, seed=0):
    """Streams AudioSet and keeps up to `per_group` clips per test group."""
    from datasets import load_dataset
    ds = load_dataset("agkphysics/AudioSet", "balanced", split=split, streaming=True).shuffle(seed=seed, buffer_size=2000)
    got = {k: [] for k in EXPECTED}
    for row in ds:
        g = category(row["human_labels"])
        if g is None or len(got[g]) >= per_group:
            continue
        a = row["audio"]
        got[g].append(to_16k(np.asarray(a["array"], np.float32), a["sampling_rate"]))
        if all(len(v) >= per_group for v in got.values()):
            break
    return got


def features(clips, vad, tagger):
    """Runs Silero and AST once per clip and keeps what the decision needs (so thresholds can be swept)."""
    rows = []
    for group, xs in clips.items():
        for x in xs:
            t = time.perf_counter()
            probs = vad.frame_probs(x)
            g = group_scores(tagger.scores(x))
            rows.append({"group": group, "expected": EXPECTED[group], "probs": probs, **g,
                         "ms": (time.perf_counter() - t) * 1000})
    return pd.DataFrame(rows)


def answers(df, settings, use_tags=True):
    out = []
    for r in df.itertuples():
        sp = sum(b - a for a, b in speech_segments(r.probs, settings.vad_threshold))
        groups = {"speech": r.speech, "tv": r.tv, "music": r.music} if use_tags else None
        out.append(decide(sp, groups, settings)[0])
    return out


def score(df, ans):
    d = df.assign(answer=ans)
    d = d[d["expected"].notna()]
    per = d.groupby("group").apply(lambda g: (g["answer"] == g["expected"]).mean(), include_groups=False)
    return per.mean(), per          # mean of per-group accuracy (every group counts equally)


def tune(train_df, base=Settings()):
    best = None
    for tv in [0.05, 0.1, 0.15, 0.2, 0.3, 0.4]:
        for mu in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
            s = Settings(**{**base.__dict__, "tv_threshold": tv, "music_threshold": mu})
            acc, _ = score(train_df, answers(train_df, s))
            if best is None or acc > best[0]:
                best = (acc, s)
    return best[1]


def table(df, settings):
    rows = {}
    for name, use in [("Silero VAD only", False), ("Silero VAD + AST", True)]:
        ans = answers(df, settings, use)
        d = df.assign(answer=ans)
        for g, gd in d.groupby("group"):
            counts = gd["answer"].value_counts(normalize=True)
            rows[(name, g)] = {"clips": len(gd), "expected": EXPECTED[g] or "(no single right answer)",
                               **{k: f"{counts.get(k, 0):.0%}" for k in ["yes", "tv_or_music", "no", "cant_tell"]}}
    return pd.DataFrame(rows).T
