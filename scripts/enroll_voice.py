"""Teach ml_service the wearer's voice, so their own talking isn't reported as "someone nearby".

1. Record the wearer reading anything aloud for about 20 seconds, in a quiet room, alone. On a Mac:
       ffmpeg -f avfoundation -i ":0" -t 20 -ac 1 -ar 16000 me.wav
   (or record in Voice Memos and convert: ffmpeg -i memo.m4a -ac 1 -ar 16000 me.wav)
2. python scripts/enroll_voice.py me.wav          (needs: pip install -e ".[voice]")
3. Delete me.wav, then restart ml_service. Its startup log shows "warm own_voice" without "(not loaded)".

Only the 192-number voiceprint is kept, in $VERA_DATA_DIR/voiceprint.json (default ~/.vera).
Remove it with: python scripts/enroll_voice.py --forget
One voiceprint per ml_service: fine for a demo with one wearer. The app's requests don't say which
patient a clip is from, so several wearers would need a contract change.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reality_check.voiceprint import OwnVoice  # noqa: E402

PATH = Path(os.environ.get("VERA_DATA_DIR", Path.home() / ".vera")).expanduser() / "voiceprint.json"


def main(args):
    if args == ["--forget"]:
        PATH.unlink(missing_ok=True)
        print(f"Removed {PATH}")
        return
    if len(args) != 1:
        sys.exit(__doc__)
    result = OwnVoice(PATH).enroll(Path(args[0]).read_bytes())
    print(f"Saved the voiceprint to {PATH} ({result['windows']} windows, consistency {result['consistency']}).")
    if result["consistency"] < 0.5:
        print("Consistency is low: there may be background noise or another voice. Record again somewhere quieter.")
    print(f"Now delete {args[0]} and restart ml_service.")


if __name__ == "__main__":
    main(sys.argv[1:])
