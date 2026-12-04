"""Tests Vera's sound check on real recordings.

Local sets (no Hugging Face needed):
  ESC-50 (Piczak 2015, CC BY-NC): 2,000 five-second clips of 50 everyday sounds, NO speech.
      Includes human non-speech sounds (laughing, coughing, crying baby, breathing, snoring, sneezing),
      the hardest cases for a speech detector.         https://github.com/karolpiczak/ESC-50
  Free Spoken Digit Dataset (CC BY-SA): 3,000 recordings of spoken digits, 6 speakers (8 kHz).
      Strung into ~7-second clips of continuous speech. https://github.com/Jakobovski/free-spoken-digit-dataset
  Mixed: those speech clips laid over ESC-50 background sounds at 10, 5 and 0 dB
      (0 dB = speech as loud as the background), and quiet "across the room" speech at -20 dB.

Fair split: settings are chosen on speakers george/jackson/lucas + ESC-50 folds 1-2 ("tune"), and
results are reported on speakers nicolas/theo/yweweler + folds 3-5 ("test"), which were never used to choose.

Colab adds AudioSet (real YouTube audio labeled Speech / Television / Music) for the TV-or-music layer:
see notebooks/week4_sound_check.ipynb.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from reality_check.config import Settings  # noqa: E402
from reality_check.sound import SR, SileroVAD, SoundChecker, decode_wav, to_16k, to_wav_bytes  # noqa: E402

HUMAN_NONSPEECH = {"crying_baby", "laughing", "coughing", "sneezing", "breathing", "snoring"}
TUNE_SPEAKERS, TEST_SPEAKERS = {"george", "jackson", "lucas"}, {"nicolas", "theo", "yweweler"}


def load(path):
    x, sr = decode_wav(Path(path).read_bytes())
    return to_16k(x, sr)


def esc50(esc_dir, folds):
    meta = pd.read_csv(Path(esc_dir) / "meta" / "esc50.csv")
    meta = meta[meta["fold"].isin(folds)]
    for _, r in meta.iterrows():
        group = "human non-speech sounds" if r["category"] in HUMAN_NONSPEECH else "other everyday sounds"
        yield {"set": f"ESC-50: {group}", "expected": "no", "x": load(Path(esc_dir) / "audio" / r["filename"]),
               "category": r["category"]}


def digit_speech(fsdd_dir, speakers, n_clips=60, seed=0):
    """Continuous speech: 10 random digits from one speaker, 0.25 s apart (about 7 seconds)."""
    rng = np.random.default_rng(seed)
    files = sorted(Path(fsdd_dir, "recordings").glob("*.wav"))
    by = {s: [f for f in files if f.stem.split("_")[1] == s] for s in speakers}
    clips = []
    for i in range(n_clips):
        spk = sorted(speakers)[i % len(speakers)]
        parts = []
        for f in rng.choice(by[spk], 10, replace=False):
            parts += [load(f), np.zeros(int(0.25 * SR), np.float32)]
        x = np.concatenate(parts)
        clips.append(x / (np.abs(x).max() + 1e-9) * 0.5)
    return clips


def mix(speech, noise, snr_db):
    n = np.resize(noise, len(speech))
    ps, pn = np.mean(speech ** 2), np.mean(n ** 2) + 1e-12
    out = speech + n * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    return out / max(1.0, np.abs(out).max())


def build(esc_dir, fsdd_dir, part):
    folds, speakers, seed = ([1, 2], TUNE_SPEAKERS, 0) if part == "tune" else ([3, 4, 5], TEST_SPEAKERS, 1)
    items = list(esc50(esc_dir, folds))
    speech = digit_speech(fsdd_dir, speakers, seed=seed)
    rng = np.random.default_rng(seed)
    backgrounds = [it["x"] for it in items if it["set"].endswith("other everyday sounds")]
    for x in speech:
        items.append({"set": "Speech, quiet room", "expected": "yes", "x": x})
    for snr in [10, 5, 0]:
        for x in speech:
            items.append({"set": f"Speech over everyday sounds, {snr} dB", "expected": "yes",
                          "x": mix(x, backgrounds[rng.integers(len(backgrounds))], snr)})
    for x in speech:   # someone talking across the room: 10x quieter, with a background sound
        items.append({"set": "Quiet speech across the room (-20 dB) + background", "expected": "yes",
                      "x": mix(x * 0.1, backgrounds[rng.integers(len(backgrounds))], 5)})
    return items


def run(checker, items):
    rows = []
    for it in items:
        t = time.perf_counter()
        r = checker.check(to_wav_bytes(it["x"]))
        rows.append({"set": it["set"], "expected": it["expected"], "answer": r["answer"],
                     "speech_s": r.get("speech_seconds", 0), "ms": (time.perf_counter() - t) * 1000})
    return pd.DataFrame(rows)


def report(df):
    g = df.groupby("set")
    out = pd.DataFrame({
        "clips": g.size(),
        "says someone is talking": g["answer"].apply(lambda a: (a == "yes").mean()),
        "says no one": g["answer"].apply(lambda a: (a == "no").mean()),
        "can't tell": g["answer"].apply(lambda a: (a == "cant_tell").mean()),
        "correct": g.apply(lambda d: (d["answer"] == d["expected"]).mean(), include_groups=False),
    })
    for c in out.columns[1:]:
        out[c] = (out[c] * 100).round(1).astype(str) + "%"
    return out


def summary(df):
    speech = df[df["expected"] == "yes"]
    quiet = df[df["expected"] == "no"]
    return {"missed real speech (said 'no one')": f"{(speech['answer'] == 'no').mean():.1%}",
            "false alarm on no-speech sounds (said 'talking')": f"{(quiet['answer'] == 'yes').mean():.1%}",
            "overall correct": f"{(df['answer'] == df['expected']).mean():.1%}",
            "median time per 5-10 s clip": f"{df['ms'].median():.0f} ms"}


def sweep(items, vad):
    """Choose vad_threshold and min_speech_seconds on the TUNE part only."""
    probs = [(it, vad.frame_probs(it["x"])) for it in items]
    from reality_check.sound import speech_segments
    best = None
    rows = []
    for thr in [0.3, 0.4, 0.5, 0.6, 0.7]:
        for min_s in [0.3, 0.6, 1.0, 1.5]:
            miss = fa = n_sp = n_q = 0
            for it, p in probs:
                sp = sum(b - a for a, b in speech_segments(p, thr))
                if it["expected"] == "yes":
                    n_sp += 1
                    miss += sp < min_s * 0.25     # would say "no one"
                else:
                    n_q += 1
                    fa += sp >= min_s             # would say "someone is talking"
            # missing real speech and false alarms both matter; weight them equally
            score = miss / n_sp + fa / n_q
            rows.append({"vad_threshold": thr, "min_speech_seconds": min_s,
                         "missed speech": round(miss / n_sp, 3), "false alarms": round(fa / n_q, 3), "score": round(score, 3)})
            if best is None or score < best[0]:
                best = (score, thr, min_s)
    return pd.DataFrame(rows).sort_values("score"), best


if __name__ == "__main__":
    esc_dir, fsdd_dir = sys.argv[1], sys.argv[2]
    vad = SileroVAD()
    tune = build(esc_dir, fsdd_dir, "tune")
    table, (score, thr, min_s) = sweep(tune, vad)
    print("Tuning (folds 1-2, 3 speakers), best 5:\n", table.head().to_string(index=False), "\n")
    s = Settings(vad_threshold=thr, min_speech_seconds=min_s, unsure_speech_seconds=min_s * 0.25)
    test = build(esc_dir, fsdd_dir, "test")
    df = run(SoundChecker(s, vad=SileroVAD()), test)
    print(f"Chosen: vad_threshold={thr}, min_speech_seconds={min_s}\n")
    print("TEST (never used for tuning), Silero VAD only:\n", report(df).to_string(), "\n")
    for k, v in summary(df).items():
        print(f"{k}: {v}")
    fa = df[(df["expected"] == "no") & (df["answer"] == "yes")]
    print("\nFalse alarms by sound:", fa["set"].value_counts().to_dict())
