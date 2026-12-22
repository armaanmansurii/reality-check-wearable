"""Checks which of Vera's models actually load on this laptop, and times one check.

    python scripts/check_setup.py            # real models (downloads ~2.7 GB the first time)
    python scripts/check_setup.py --badge    # also checks the badge at BADGE_URL with BADGE_TOKEN

Anything marked FALLBACK still runs, but in a weaker mode: fix it before the demo.
"""
import io
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def line(name, ok, detail=""):
    print(f"  {'OK      ' if ok else 'FALLBACK'}  {name}{': ' + detail if detail else ''}")


def main():
    import numpy as np
    from PIL import Image

    from reality_check import RealityChecker, Settings
    from reality_check.screen_classifier import ScreenClassifier
    from reality_check.sound import PlaceholderSoundChecker, SoundChecker, load_sound_checker, to_wav_bytes

    print("Vera setup check\n")
    s = Settings()
    t = time.perf_counter()
    sound = load_sound_checker(s)
    if isinstance(sound, PlaceholderSoundChecker):
        line("Sound check", False, "onnxruntime missing: pip install onnxruntime (sound will always say 'can't tell')")
    else:
        line("Silero VAD (speech detection)", True)
        line("AST (TV / music vs. live voice)", sound.tagger is not None,
             "" if sound.tagger is not None else "torch/transformers missing: speech only, no TV/music detection")
    clf = ScreenClassifier.load()
    line("Trained screen classifier", clf is not None, "" if clf else "not trained yet: the vision model gives the second opinion instead. "
         "Not used by ml_service (the Vera app), which uses YOLO's screen check + BLIP")
    vp = Path(os.environ.get("VERA_DATA_DIR", Path.home() / ".vera")).expanduser() / "voiceprint.json"
    line("Own-voice filter", vp.exists(), "" if vp.exists() else "no voiceprint yet: the wearer's own talking counts as someone nearby. "
         "Fix: python scripts/enroll_voice.py me.wav (see that file)")

    checker = RealityChecker(s, sound=sound, screen_classifier=clf)
    img = Image.new("RGB", (640, 480), (120, 120, 120))
    buf = io.BytesIO()
    img.save(buf, "JPEG")
    room = to_wav_bytes(np.zeros(16000 * 10, np.float32))
    print("\nLoading camera models and timing one quick check (first run downloads models)...")
    t = time.perf_counter()
    r = checker.check(buf.getvalue(), room_audio=room)
    first = time.perf_counter() - t
    t = time.perf_counter()
    r = checker.check(buf.getvalue(), room_audio=room)
    warm = time.perf_counter() - t
    line("YOLO + quick check", r["answer"] != "unavailable", f"answer={r['answer']} ({r['reason']})")
    print(f"\n  First check (loads models): {first:.1f} s   Next checks: {warm:.2f} s   Target: under 3 s")

    if "--badge" in sys.argv:
        from reality_check.badge import BadgeClient, BadgeUnavailable
        url, token = os.environ.get("BADGE_URL"), os.environ.get("BADGE_TOKEN", "")
        print(f"\nBadge at {url}:")
        try:
            frame, audio = BadgeClient(url, token=token, media_key=os.environ.get("BADGE_MEDIA_KEY", "")).capture()
            line("Badge photo + 10 s of sound", True, f"{len(frame) // 1024} KB photo, {len(audio) // 1024} KB sound")
            r = checker.check(frame, room_audio=audio)
            line("Check on the badge's real photo and sound", True, f"answer={r['answer']}, context={r['context']}")
        except BadgeUnavailable as e:
            line("Badge", False, f"can't reach it ({e}); is badge_server.py running and BADGE_URL/BADGE_TOKEN/BADGE_MEDIA_KEY set?")


if __name__ == "__main__":
    main()
