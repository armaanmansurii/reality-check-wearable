"""B4. Transcription (REAL DATA: LibriSpeech test-clean) and words nobody said (REAL DATA: AudioSet, no speech).

    python research/night_speech.py wer [part] [parts]
    python research/night_speech.py nospeech [part] [parts]
    python research/night_speech.py report

wer: 200 random test-clean clips (seed 0) through transcribe_reflection with the service's Whisper model, four ways:
  clean, everyday noise added at 10 dB and 5 dB (SIMULATED mix of real recordings), and scaled to RMS 0.01.
  Noise is AudioSet clips labelled as having no speech, music or TV. WER is total word errors / total words after
  lower-casing, dropping punctuation and spelling out digits the same way on both sides; the interval resamples clips.
nospeech: 100 AudioSet clips whose human labels have no speech, human voice, music or TV, through analyze_audio.
Only word counts are saved for LibriSpeech; for the no-speech clips the invented words are saved, since nobody said them.
"""
import io
import json
import random
import re
import sys

import numpy as np
from night_common import DATA, RESULTS, read_csv, show, write_csv

from reality_check import vera_contract as vc
from reality_check.config import DEFAULT_SETTINGS as S
from reality_check.sound import to_16k, to_wav_bytes

WAYS = ["clean", "noise_10db", "noise_5db", "quiet_rms_0.01"]


def norm(t):
    from whisper.normalizers import EnglishTextNormalizer
    global _n
    if "_n" not in globals():
        _n = EnglishTextNormalizer()
    return _n(t)


def quiet_clips():
    picks = [p for p in json.load(open(DATA / "audioset" / "pick.json")) if p["group"] == "No speech, music, or TV"]
    return [p for p in picks if (DATA / "audioset" / "clips" / f"{p['row']}.flac").exists()]


def audio(raw):
    import soundfile as sf
    x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    return to_16k(x.mean(axis=1), sr)


def clip_audio(p):
    return audio((DATA / "audioset" / "clips" / f"{p['row']}.flac").read_bytes())


def mix(x, noise, db):
    n = np.resize(noise, len(x))
    y = x + n * np.sqrt(np.mean(x ** 2) / (np.mean(n ** 2) * 10 ** (db / 10)))
    return y / max(1.0, float(np.abs(y).max()))


def whisper(parts):
    import torch
    from reality_check.speech import Transcriber
    torch.set_num_threads(max(1, 8 // parts))
    return Transcriber(S.whisper_model)


def wer(part, parts):
    import jiwer
    import pyarrow.parquet as pq
    t = pq.read_table(DATA / "libri" / "test.clean.parquet", columns=["id", "text", "audio"])
    ids = random.Random(0).sample(range(t.num_rows), 200)
    # noise that is itself near-silent would make "10 dB" meaningless, so only clips with real sound in them
    noises = [n for n in (clip_audio(p) for p in quiet_clips()) if np.sqrt(np.mean(n ** 2)) > 0.01]
    tr, rows = whisper(parts), []
    for k, i in list(enumerate(ids))[part::parts]:
        r = t.slice(i, 1).to_pylist()[0]
        x, noise = audio(r["audio"]["bytes"]), noises[k % len(noises)]
        for way in WAYS:
            y = {"clean": lambda: x, "noise_10db": lambda: mix(x, noise, 10), "noise_5db": lambda: mix(x, noise, 5),
                 "quiet_rms_0.01": lambda: x * 0.01 / np.sqrt(np.mean(x ** 2))}[way]()
            hyp = vc.transcribe_reflection(to_wav_bytes(y), "audio/wav", tr)["text"]
            m = jiwer.process_words(norm(r["text"]), norm(hyp))
            rows.append({"clip": r["id"], "way": way, "words": m.hits + m.substitutions + m.deletions,
                         "errors": m.substitutions + m.deletions + m.insertions, "substituted": m.substitutions,
                         "missed": m.deletions, "added": m.insertions})
    write_csv(f"b4_wer_{part}.csv", rows)


def nospeech(part, parts):
    from reality_check.sound import ASTTagger, SileroVAD
    vad, tagger, tr, rows = SileroVAD(), ASTTagger(), whisper(parts), []
    for p in quiet_clips()[:100][part::parts]:
        wav = to_wav_bytes(clip_audio(p))
        out = vc.analyze_audio(wav, "audio/wav", vad, tagger, tr)
        words = "" if out["transcript"] == "[inaudible]" else out["transcript"]
        rows.append({"row": p["row"], "human_labels": "; ".join(p["labels"]), "speech_detected": out["speech_detected"],
                     "source_label": out["source_label"], "confidence": round(out["confidence"], 2),
                     "invented_words": words,
                     "whisper_alone": tr.transcribe(wav)})       # what the check for speech is protecting against
    write_csv(f"b4_nospeech_{part}.csv", rows)


def join(name, key):
    files = sorted(RESULTS.glob(f"{name}_[0-9]*.csv"))
    if files:
        write_csv(f"{name}.csv", sorted((r for f in files for r in read_csv(f.name)), key=key))
        for f in files:
            f.unlink()
    return read_csv(f"{name}.csv")


def report():
    rows = join("b4_wer", lambda r: (r["clip"], WAYS.index(r["way"])))
    rng = np.random.default_rng(0)
    for way in WAYS:
        e, w = (np.array([int(r[k]) for r in rows if r["way"] == way]) for k in ("errors", "words"))
        i = rng.integers(0, len(e), (10_000, len(e)))
        b = e[i].sum(axis=1) / w[i].sum(axis=1)
        print(f"{way:15} WER {e.sum() / w.sum():.1%} ({np.percentile(b, 2.5):.1%}–{np.percentile(b, 97.5):.1%}), "
              f"{len(e)} clips, {w.sum()} words, perfect: {show(list(e == 0))}")
    rows = join("b4_nospeech", lambda r: int(r["row"]))
    said = lambda r, k: bool(re.search(r"\w", r[k]))  # noqa: E731
    print("no-speech clips: says speech was heard:", show([r["speech_detected"] == "True" for r in rows]))
    print("                 returns words nobody said:", show([said(r, "invented_words") for r in rows]))
    print("                 Whisper alone would have:  ", show([said(r, "whisper_alone") for r in rows]))
    print("                 calls it a person nearby:  ", show([r["source_label"] == "person_nearby" for r in rows]))
    for r in rows:
        if said(r, "invented_words"):
            print(f"  {r['source_label']:14} {r['human_labels'][:60]!r} -> {r['invented_words'][:110]!r}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "report":
        report()
    else:
        {"wer": wer, "nospeech": nospeech}[a[0]](int(a[1]) if len(a) > 1 else 0, int(a[2]) if len(a) > 2 else 1)
