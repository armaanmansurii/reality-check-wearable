"""Quiet, far-away speech: is the speech check too strict for a phone mic across a room?

Hamza's report (Dec 6): a real 15 s phone capture with speech at about RMS 0.012-0.015 came back
speech_detected=false. This tests what would fix that and what each fix costs in false alarms.

Far-field speech clips (simulated from real recordings, no new recordings needed):
  - real speech: Free Spoken Digit Dataset (test speakers only) + Silero's test.wav (continuous English)
  - room echo: synthetic room impulse response, RT60 0.3-0.9 s, direct sound 0-6 dB quieter than the echo
  - room noise: pink noise or an ESC-50 everyday sound, 5-15 dB under the speech
  - 15 s clip with 4-7 s of speech, whole clip scaled to RMS 0.008-0.015 (Hamza's level)
False-alarm clips (no speech): ESC-50 folds 3-5, at their own level and scaled down to RMS 0.01,
  plus room tone alone (echoey pink noise at RMS 0.003-0.01).

"Speech detected" uses the same rule as ml_service: total VAD speech >= 0.4 s.

Run:  python research/farfield_eval.py ~/audio      (needs esc50/, fsdd/, sv-repo/tests/data/test.wav)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve

sys.path.insert(0, ".")
from reality_check.sound import SR, SileroVAD, decode_wav, speech_segments, to_16k  # noqa: E402

TEST_SPEAKERS = ["nicolas", "theo", "yweweler"]
UNSURE_S = 0.4
VARIANTS = {   # name: (vad_threshold, normalize)
    "current (0.40)": (0.40, False),
    "threshold 0.30": (0.30, False),
    "threshold 0.25": (0.25, False),
    "threshold 0.20": (0.20, False),
    "level-normalized, 0.40": (0.40, True),
    "level-normalized, 0.30": (0.30, True),
}


def load(p):
    x, sr = decode_wav(Path(p).read_bytes())
    return to_16k(x, sr)


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)) + 1e-12)


def pink(n, rng):
    f = np.fft.rfftfreq(n)
    spec = (rng.normal(size=len(f)) + 1j * rng.normal(size=len(f))) / np.maximum(f, 1 / n) ** 0.5
    x = np.fft.irfft(spec, n)
    return (x / rms(x)).astype(np.float32)


def rir(rng):
    rt60 = rng.uniform(0.3, 0.9)
    n = int(rt60 * SR)
    t = np.arange(n) / SR
    tail = rng.normal(size=n) * np.exp(-6.9 * t / rt60)
    tail[: int(0.005 * SR)] = 0
    drr_db = rng.uniform(-6, 0)
    h = tail / np.sqrt(np.sum(tail ** 2))
    h[0] = 10 ** (drr_db / 20)
    return h.astype(np.float32)


def normalize(x, target=0.1, max_gain=30.0):
    """Scales so the loudest 10% of 32 ms frames sit at `target` RMS. Gain is capped, so silence stays quiet."""
    f = x[: len(x) // 512 * 512].reshape(-1, 512)
    loud = np.sqrt(np.percentile(np.mean(f ** 2, axis=1), 90)) + 1e-9
    return np.clip(x * min(max_gain, target / loud), -1, 1).astype(np.float32)


def speech_sources(root, rng):
    files = sorted(Path(root, "fsdd", "recordings").glob("*.wav"))
    by = {s: [f for f in files if f.stem.split("_")[1] == s] for s in TEST_SPEAKERS}
    test_wav = load(Path(root, "sv-repo", "tests", "data", "test.wav"))
    while True:
        if rng.random() < 0.5:
            spk = rng.choice(TEST_SPEAKERS)
            parts = []
            for f in rng.choice(by[spk], 8, replace=False):
                parts += [load(f), np.zeros(int(rng.uniform(0.1, 0.4) * SR), np.float32)]
            yield "digits", np.concatenate(parts)
        else:
            dur = int(rng.uniform(4, 7) * SR)
            start = rng.integers(0, max(1, len(test_wav) - dur))
            yield "sentences", test_wav[start:start + dur]


def far_clip(speech, backgrounds, rng):
    s = fftconvolve(speech, rir(rng))[: len(speech) + SR // 2].astype(np.float32)
    clip = np.zeros(15 * SR, np.float32)
    off = rng.integers(0, len(clip) - len(s))
    clip[off:off + len(s)] = s / rms(s)
    snr = rng.uniform(5, 15)
    if rng.random() < 0.5:
        noise = pink(len(clip), rng)
    else:
        b = backgrounds[rng.integers(len(backgrounds))]
        noise = np.resize(b, len(clip))
        noise = noise / rms(noise)
    clip = clip + noise * 10 ** (-snr / 20) * (len(s) / len(clip)) ** 0.5   # SNR measured over the speech part
    return (clip / rms(clip) * rng.uniform(0.008, 0.015)).astype(np.float32)


def detected(vad, x, threshold, norm):
    if norm:
        x = normalize(x)
    segs = speech_segments(vad.frame_probs(x), threshold)
    return sum(b - a for a, b in segs) >= UNSURE_S


def main(root):
    rng = np.random.default_rng(6)
    vad = SileroVAD()
    meta = pd.read_csv(Path(root, "esc50", "meta", "esc50.csv"))
    test = meta[meta["fold"].isin([3, 4, 5])]
    ambient = test[test["category"].isin(["rain", "wind", "clock_tick", "keyboard_typing", "vacuum_cleaner",
                                          "washing_machine", "engine", "airplane", "sea_waves", "crackling_fire"])]
    backgrounds = [load(Path(root, "esc50", "audio", f)) for f in ambient["filename"]]

    sets = []
    src = speech_sources(root, rng)
    for _ in range(150):
        kind, sp = next(src)
        sets.append((f"far speech ({kind})", True, far_clip(sp, backgrounds, rng)))
    for f in test["filename"]:
        x = load(Path(root, "esc50", "audio", f))
        sets.append(("ESC-50 no speech, own level", False, x))
        sets.append(("ESC-50 no speech, scaled to RMS 0.01", False, x / rms(x) * 0.01))
    for _ in range(100):
        tone = fftconvolve(pink(15 * SR, rng), rir(rng))[: 15 * SR]
        sets.append(("room tone only", False, (tone / rms(tone) * rng.uniform(0.003, 0.01)).astype(np.float32)))

    rows = []
    for name, has_speech, x in sets:
        r = {"set": name, "speech": has_speech}
        for v, (thr, norm) in VARIANTS.items():
            r[v] = detected(vad, x, thr, norm) == has_speech
        rows.append(r)
    df = pd.DataFrame(rows)
    table = (df.groupby("set")[list(VARIANTS)].mean() * 100).round(1)
    table.insert(0, "clips", df.groupby("set").size())
    print("% correct (speech sets: % detected; no-speech sets: % correctly NOT detected)\n")
    print(table.to_string())
    return table


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(Path.home() / "audio"))
