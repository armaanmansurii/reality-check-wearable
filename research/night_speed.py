"""B5. Speed and reliability of the running service (REAL DATA in, one request at a time).

    ML_API_KEY=... python research/night_speed.py http://localhost:9100 <pid of ml_service>

200 requests in a shuffled order (seed 0): 100 fifteen-second clips to analyze_audio (50 with speech from LibriSpeech,
50 AudioSet clips repeated to 15 s), 50 of the speech clips to transcribe_reflection, 50 COCO photos to analyze_vision.
Then broken files. Times are from the client on the same Mac, so they leave out phone Wi-Fi and Vera's backend.
Run it with nothing else going on.
"""
import base64
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request

import numpy as np
from night_common import DATA, write_csv

from night_speech import audio, clip_audio, quiet_clips
from reality_check.sound import SR, to_wav_bytes

URL, PID = sys.argv[1].rstrip("/"), int(sys.argv[2])


def post(path, data):
    req = urllib.request.Request(URL + "/v1/" + path, json.dumps(data).encode(), {
        "Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("ML_API_KEY", "")})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            code, body = r.status, r.read()
    except urllib.error.HTTPError as e:
        code, body = e.code, e.read()
    except Exception as e:
        code, body = 0, repr(e).encode()
    return code, body, (time.perf_counter() - t) * 1000


def health():
    return json.load(urllib.request.urlopen(URL + "/health", timeout=10))


def memory():
    import psutil
    p = psutil.Process(PID)
    return sum(q.memory_info().rss for q in [p, *p.children(recursive=True)]) / 1e6


def main():
    import pyarrow.parquet as pq
    b64 = lambda b: base64.b64encode(b).decode()  # noqa: E731
    rng = random.Random(0)
    n15 = 15 * SR
    t = pq.read_table(DATA / "libri" / "test.clean.parquet", columns=["audio"])
    order, speech = rng.sample(range(t.num_rows), 400), []
    while len(speech) < 100:                                   # join whole clips until there are 15 seconds of talking
        x = np.zeros(0, np.float32)
        while len(x) < n15:
            x = np.concatenate([x, audio(t.slice(order.pop(), 1).to_pylist()[0]["audio"]["bytes"])])
        speech.append(b64(to_wav_bytes(x[:n15])))
    other = [b64(to_wav_bytes(np.resize(clip_audio(p), n15))) for p in quiet_clips()[:50]]
    photos = [b64(p.read_bytes()) for p in rng.sample(sorted((DATA / "coco" / "x" / "val2017").glob("*.jpg")), 50)]
    wav = lambda a: {"audio_b64": a, "mime_type": "audio/wav"}  # noqa: E731
    jobs = ([("analyze_audio", "speech", wav(a)) for a in speech[:50]] + [("analyze_audio", "no speech", wav(a)) for a in other]
            + [("transcribe_reflection", "speech", wav(a)) for a in speech[50:]]
            + [("analyze_vision", "photo", {"image_b64": p, "mime_type": "image/jpeg"}) for p in photos])
    rng.shuffle(jobs)

    print("health:", health())
    start, rows = memory(), []
    for i, (path, kind, data) in enumerate(jobs):
        code, _, ms = post(path, data)
        rows.append({"n": i, "endpoint": path, "kind": kind, "status": code, "ms": round(ms), "memory_mb": round(memory())})
    write_csv("b5_speed.csv", rows)
    for path, kind in [("analyze_audio", None), ("analyze_audio", "speech"), ("analyze_audio", "no speech"),
                       ("transcribe_reflection", None), ("analyze_vision", None)]:
        ms = np.array([r["ms"] for r in rows if r["endpoint"] == path and kind in (None, r["kind"])])
        m = np.median(np.random.default_rng(0).choice(ms, (10_000, len(ms))), axis=1)
        print(f"{path + (' (' + kind + ')' if kind else ''):34} n={len(ms):3}  median {np.median(ms):5.0f} ms "
              f"({np.percentile(m, 2.5):.0f}–{np.percentile(m, 97.5):.0f})  p95 {np.percentile(ms, 95):5.0f}  slowest {ms.max():5.0f}")
    print("errors:", [r for r in rows if r["status"] != 200] or "none", f"| memory {start:.0f} -> {memory():.0f} MB, "
          f"peak {max(r['memory_mb'] for r in rows)} MB")

    good, jpg = base64.b64decode(speech[0]), base64.b64decode(photos[0])
    broken = []
    for path in ("analyze_audio", "transcribe_reflection"):
        broken += [(path, "empty", wav("")), (path, "header only", wav(b64(good[:44]))), (path, "cut inside the header", wav(b64(good[:20]))),
                   (path, "cut in half", wav(b64(good[:len(good) // 2]))), (path, "cut mid-sample", wav(b64(good[:len(good) // 2 + 1]))),
                   (path, "a photo instead", wav(b64(jpg))), (path, "a photo labelled m4a", {"audio_b64": b64(jpg), "mime_type": "audio/m4a"}),
                   (path, "random bytes", wav(b64(random.Random(1).randbytes(5000)))), (path, "not base64", wav("!!!")),
                   (path, "no file at all", {})]
    broken += [("analyze_vision", k, {"image_b64": v, "mime_type": "image/jpeg"}) for k, v in (
        ("empty", ""), ("cut in half", b64(jpg[:len(jpg) // 2])), ("cut inside the header", b64(jpg[:20])),
        ("sound instead", b64(good)), ("random bytes", b64(random.Random(2).randbytes(5000))), ("not base64", "!!!"))]
    broken += [("analyze_vision", "no file at all", {})]
    out = []
    for path, what, data in broken:
        code, reply, ms = post(path, data)
        alive = health()["ok"]
        out.append({"endpoint": path, "sent": what, "status": code, "ms": round(ms), "still_up": alive,
                    "reply": reply.decode("utf-8", "replace")[:160]})
        print(f"  {path:22} {what:24} -> {code} {'' if alive else 'SERVICE DOWN '}{out[-1]['reply'][:110]}")
    write_csv("b5_broken.csv", out)
    code, _, ms = post("analyze_audio", wav(speech[0]))
    print(f"a good clip afterwards: {code}, {ms:.0f} ms")


if __name__ == "__main__":
    main()
