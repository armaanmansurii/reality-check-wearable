"""B4. Transcription (REAL DATA: LibriSpeech test-clean) and words nobody said (REAL DATA: ESC-50 and AudioSet).

    python research/night_speech.py wer [part] [parts]
    python research/night_speech.py nospeech esc50
    python research/night_speech.py nospeech audioset
    python research/night_speech.py report

wer: 200 random test-clean clips (seed 0) through transcribe_reflection with the service's Whisper model, four ways:
  clean, everyday noise added at 10 dB and 5 dB (SIMULATED mix of real recordings), and scaled to RMS 0.01.
  Noise is AudioSet clips labelled as having no speech, music or TV. WER is total word errors / total words after
  lower-casing, dropping punctuation and spelling out digits the same way on both sides; the interval resamples clips.
nospeech: 100 clips through analyze_audio. AudioSet clips with no speech label came first (Dec 22), but reading the
  output showed that many of them do contain talking the labels leave out, so ESC-50 was added: 100 random clips from
  folds 3-5 (not the folds used to choose vad_threshold), a set built from single everyday sounds.
Only word counts are saved for LibriSpeech and AudioSet. For ESC-50 the words are saved, since nobody said them.
"""
import csv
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


def nospeech(name):
    from reality_check.sound import ASTTagger, SileroVAD
    if name == "esc50":
        d = DATA / "esc50"
        clips = [(r["filename"], r["category"], lambda f=r["filename"]: audio((d / "audio" / f).read_bytes()))
                 for r in csv.DictReader(open(d / "pick.csv"))]
    else:
        clips = [(p["row"], "; ".join(p["labels"]), lambda p=p: clip_audio(p)) for p in quiet_clips()[:100]]
    count = lambda t: len(re.findall(r"\w+", t))  # noqa: E731
    vad, tagger, tr, rows = SileroVAD(), ASTTagger(), whisper(1), []
    for clip, labels, load in clips:
        wav = to_wav_bytes(load())
        out = vc.analyze_audio(wav, "audio/wav", vad, tagger, tr)
        words = "" if out["transcript"] == "[inaudible]" else out["transcript"]
        alone = tr.transcribe(wav)                            # what the check for speech is protecting against
        rows.append({"clip": clip, "labels": labels, "speech_detected": out["speech_detected"],
                     "source_label": out["source_label"], "confidence": round(out["confidence"], 2),
                     "words_returned": count(words), "words_from_whisper_alone": count(alone),
                     **({"text": words, "whisper_alone_text": alone} if name == "esc50" else {})})
    write_csv(f"b4_nospeech_{name}.csv", rows)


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
    for name in ("esc50", "audioset"):
        rows = read_csv(f"b4_nospeech_{name}.csv")
        print(name, "- says speech was heard:    ", show([r["speech_detected"] == "True" for r in rows]))
        print("      returns words:              ", show([int(r["words_returned"]) > 0 for r in rows]))
        print("      Whisper alone would return: ", show([int(r["words_from_whisper_alone"]) > 0 for r in rows]))
        print("      calls it a person nearby:   ", show([r["source_label"] == "person_nearby" for r in rows]))
        for r in rows:
            if r["speech_detected"] == "True" and "text" in r:
                print(f"  {r['source_label']:14} {r['labels']} -> {r['text'][:110]!r}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "report":
        report()
    else:
        nospeech(a[1]) if a[0] == "nospeech" else wer(int(a[1]) if len(a) > 1 else 0, int(a[2]) if len(a) > 2 else 1)
