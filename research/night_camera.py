"""B3. Is a person in view, do the two models agree, people on screens, and dark photos (REAL DATA: COCO).

    python research/night_camera.py [part] [parts]    # run the photos (split into parts to use more cores)
    python research/night_camera.py report

Every photo goes through analyze_vision with the current settings (YOLO11s + BLIP).
  people / no_people: 300 + 300 random val2017 photos (seed 0), by COCO's own person boxes.
  screen_val:   every val2017 photo that research/screen_probe.py's label() calls a person ON a screen. Only 7.
  screen_train: 100 random train2017 photos with the same label. Kept apart because YOLO was trained on
                train2017, so this group may flatter it.
  dark_30 / dark_10: 100 of the people / no_people photos (50 + 50) at 30% and 10% brightness.
Limits: caption labels are noisy, and BLIP's question-answering training (VQA v2) drew on photos that overlap
COCO val2017, so its answers here may look better than on badge photos.
"""
import io
import json
import random
import sys
from collections import defaultdict

import numpy as np
from night_common import BANNED, DATA, RESULTS, read_csv, show, write_csv

from reality_check import vera_contract as vc
from reality_check.config import DEFAULT_SETTINGS as S
from screen_probe import label

COCO = DATA / "coco" / "x"


def screens(split):
    caps = defaultdict(list)
    for a in json.load(open(COCO / f"captions_{split}2017.json"))["annotations"]:
        caps[a["image_id"]].append(a["caption"])
    return sorted(i for i, c in caps.items() if label(c) == "screen")


def plan():
    d = json.load(open(COCO / "instances_val2017.json"))
    person = next(c["id"] for c in d["categories"] if c["name"] == "person")
    have = {a["image_id"] for a in d["annotations"] if a["category_id"] == person}
    ids = sorted(i["id"] for i in d["images"])
    rng = random.Random(0)
    yes = rng.sample([i for i in ids if i in have], 300)
    no = rng.sample([i for i in ids if i not in have], 300)
    train = screens("train")
    print(len(train), "train2017 photos labelled as a person on a screen")
    return ([("people", i, "val2017", 1.0) for i in yes] + [("no_people", i, "val2017", 1.0) for i in no]
            + [("screen_val", i, "val2017", 1.0) for i in screens("val")]
            + [("screen_train", i, "train2017", 1.0) for i in rng.sample(train, 100)]
            + [(f"dark_{int(k * 100)}", i, "val2017", k) for k in (0.3, 0.1) for i in yes[:50] + no[:50]])


def run(part, parts):
    import torch
    from PIL import Image, ImageEnhance
    from reality_check.detector import PeopleScreenDetector
    from reality_check.vision import load_vision_model
    torch.set_num_threads(max(1, 8 // parts))
    yolo = PeopleScreenDetector(S.yolo_weights, S.detect_confidence, S.screen_overlap)
    blip = load_vision_model(S.vision_model)
    rows = []
    for group, i, split, light in plan()[part::parts]:
        path = COCO / split / f"{i:012d}.jpg"
        if not path.exists():
            print("missing", path.name)
            continue
        data = path.read_bytes()
        if light < 1:
            buf = io.BytesIO()
            ImageEnhance.Brightness(Image.open(path).convert("RGB")).enhance(light).save(buf, "JPEG", quality=92)
            data = buf.getvalue()
        out = vc.analyze_vision(data, yolo, blip)
        text = out["description"]
        rows.append({"group": group, "image_id": i, "split": split, "brightness": light,
                     "too_dark": text.startswith("The image is too dark"),
                     "says_person": any(w in text for w in ("in view.", "is in view", "on a screen", "on screens"))
                     and "No people in view" not in text,
                     "says_on_screen": "on a screen" in text or "on screens" in text,
                     "models_agree": out["models_agree"], "confidence": out["confidence"],
                     "banned_word": bool(BANNED.search(text)), "description": text})
    write_csv(f"b3_camera_{part}.csv", rows)


def report():
    parts = sorted(RESULTS.glob("b3_camera_[0-9]*.csv"))
    if parts:
        write_csv("b3_camera.csv", sorted((r for f in parts for r in read_csv(f.name)),
                                          key=lambda r: (r["group"], int(r["image_id"]))))
        for f in parts:
            f.unlink()
    rows = [{k: {"True": True, "False": False}.get(v, v) for k, v in r.items()} for r in read_csv("b3_camera.csv")]
    g = lambda *k: [r for r in rows if r["group"] in k]  # noqa: E731
    right = lambda r: r["says_person"] == (r["group"] == "people")  # noqa: E731
    both = g("people", "no_people")
    print("right about a person, all:      ", show([right(r) for r in both]))
    print("  person there, says person:    ", show([right(r) for r in g("people")]))
    print("  no person, says no person:    ", show([right(r) for r in g("no_people")]))
    print("models disagree:                ", show([not r["models_agree"] for r in both]))
    print("  right when they agree:        ", show([right(r) for r in both if r["models_agree"]]))
    print("  right when they disagree:     ", show([right(r) for r in both if not r["models_agree"]]))
    for k in ("screen_val", "screen_train"):
        print(f"{k}: says on a screen:   ", show([r["says_on_screen"] for r in g(k)]),
              "| only says person in view:", show([r["says_person"] and not r["says_on_screen"] for r in g(k)]),
              "| no person:", show([not r["says_person"] for r in g(k)]))
    print("no screen label, says on a screen:", show([r["says_on_screen"] for r in both]))
    base = {r["image_id"]: r for r in both}
    for k in ("dark_30", "dark_10"):
        d = [(base[r["image_id"]], r) for r in g(k)]
        drop = [float(b["confidence"]) - float(r["confidence"]) for b, r in d]
        m = np.random.default_rng(0).choice(drop, (10_000, len(drop))).mean(axis=1)
        print(f"{k}: mean confidence {np.mean([float(b['confidence']) for b, _ in d]):.2f} -> "
              f"{np.mean([float(r['confidence']) for _, r in d]):.2f}, mean drop {np.mean(drop):.2f} "
              f"({np.percentile(m, 2.5):.2f}–{np.percentile(m, 97.5):.2f}); dropped:", show([x > 0 for x in drop]),
              "| rose:", show([x < 0 for x in drop]), "| 'too dark':", show([r["too_dark"] for _, r in d]))
        seen = [(b, r) for b, r in d if not r["too_dark"]]
        print(f"   not called too dark ({len(seen)}): right about a person",
              show([r["says_person"] == (b["group"] == "people") for b, r in seen]))
    print("descriptions with a banned word:", sum(r["banned_word"] for r in rows), "of", len(rows))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["plan"]:
        print(*(f"{i:012d}.jpg" for grp, i, *_ in plan() if grp == "screen_train"), sep="\n")
    elif a[:1] == ["report"]:
        report()
    else:
        run(int(a[0]) if a else 0, int(a[1]) if len(a) > 1 else 1)
