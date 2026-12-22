"""B1. Person vs. TV vs. music vs. nothing, on AudioSet's evaluation split (REAL DATA).

    python research/night_sound.py [part] [parts]     # run the clips (split into parts to use more cores)
    python research/night_sound.py report

Same groups and current thresholds as research/audioset_eval.py, without its tuning step. The clips come from
agkphysics/AudioSet ("balanced" config, `test`), up to 150 per group drawn at random with seed 0; there are only
100 TV or radio clips in the whole split, so all of them are used. AST's training data did not include this split.
Whisper is left out because it doesn't affect the source label.
"""
import io
import json
import sys

import numpy as np
from night_common import DATA, RESULTS, read_csv, show, write_csv

from audioset_eval import EXPECTED, SPEECH_LABELS
from reality_check import vera_contract as vc
from reality_check.sound import to_16k, to_wav_bytes

SAID = {"person_nearby": "person", "tv": "tv or music", "radio_music": "tv or music", "phone_speaker": "tv or music",
        "none": "nothing", "unknown": "can't tell", "user": "own voice"}
COLS = ["person", "tv or music", "nothing", "can't tell"]


def run(part, parts):
    import soundfile as sf
    import torch
    from reality_check.sound import ASTTagger, SileroVAD
    torch.set_num_threads(max(1, 6 // parts))
    vad, tagger = SileroVAD(), ASTTagger()
    rows = []
    for p in json.load(open(DATA / "audioset" / "pick.json"))[part::parts]:
        path = DATA / "audioset" / "clips" / f"{p['row']}.flac"
        if not path.exists():
            continue
        x, sr = sf.read(io.BytesIO(path.read_bytes()), dtype="float32", always_2d=True)
        out = vc.analyze_audio(to_wav_bytes(to_16k(x.mean(axis=1), sr)), "audio/wav", vad, tagger)
        rows.append({"row": p["row"], "video_id": p["video_id"], "group": p["group"],
                     "human_labels": "; ".join(p["labels"]), "seconds": round(len(x) / sr, 1),
                     "speech_detected": out["speech_detected"], "source_label": out["source_label"],
                     "said": SAID[out["source_label"]], "confidence": round(out["confidence"], 2)})
    write_csv(f"b1_sound_{part}.csv", rows)


def report():
    parts = sorted(RESULTS.glob("b1_sound_[0-9]*.csv"))
    if parts:
        write_csv("b1_sound.csv", sorted((r for f in parts for r in read_csv(f.name)), key=lambda r: int(r["row"])))
        for f in parts:
            f.unlink()
    rows = read_csv("b1_sound.csv")
    talk = lambda r: bool(SPEECH_LABELS & set(r["human_labels"].split("; ")))  # noqa: E731
    groups = [(g, [r for r in rows if r["group"] == g]) for g in EXPECTED]
    tv = dict(groups)["TV or radio"]
    groups += [("  TV or radio, with talking", [r for r in tv if talk(r)]),
               ("  TV or radio, no talking label", [r for r in tv if not talk(r)]),
               ("  Television only", [r for r in tv if "Television" in r["human_labels"].split("; ")]),
               ("  Radio only", [r for r in tv if "Radio" in r["human_labels"].split("; ")])]
    print(f"{'what it was':32}" + "".join(f"{'said ' + c:>32}" for c in COLS))
    for g, rs in groups:
        print(f"{g:32}" + "".join(f"{show([r['said'] == c for r in rs]):>32}" for c in COLS))
    conf = {k: np.mean([float(r["confidence"]) for r in rows if r["said"] == "person" and r["group"] == g])
            for k, g in (("real person", "Speech only"), ("TV or radio", "TV or radio"))}
    print("mean confidence when it says 'person':", {k: round(float(v), 2) for k, v in conf.items()})


if __name__ == "__main__":
    a = sys.argv[1:]
    report() if a[:1] == ["report"] else run(int(a[0]) if a else 0, int(a[1]) if len(a) > 1 else 1)
