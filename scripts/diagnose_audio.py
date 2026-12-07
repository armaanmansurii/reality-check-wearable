"""Why did a clip come back speech_detected=false? Run this on the WAV, on your own laptop:

    python scripts/diagnose_audio.py clip.wav

It prints the file format, loudness and speech-detector score second by second, and the same decision
ml_service makes. Nothing is uploaded or saved. Also listen to the clip: if voices sound slowed down or
deeper than normal, the phone sent a different sample rate than the header says (see the last check).
"""
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reality_check.config import Settings  # noqa: E402
from reality_check.sound import SR, SileroVAD, decode_wav, rms, speech_segments, to_16k  # noqa: E402


def main(path):
    data = Path(path).read_bytes()
    with wave.open(str(path)) as w:
        print(f"Format: {w.getframerate()} Hz, {w.getnchannels()} channel(s), {8 * w.getsampwidth()}-bit, "
              f"{w.getnframes() / w.getframerate():.1f} s")
    x, sr = decode_wav(data)
    x = to_16k(x, sr)
    s = Settings()
    probs = SileroVAD().frame_probs(x)
    per_s = int(round(1 / 0.032))
    print(f"Overall RMS {rms(x):.4f}  (silence cut-off {s.silence_rms}); peak {np.abs(x).max():.3f}\n")
    print(" second   RMS     top speech score")
    for i in range(0, len(probs), per_s):
        seg = x[i * 512:(i + per_s) * 512]
        p = probs[i:i + per_s].max() if len(probs[i:i + per_s]) else 0
        print(f"  {i // per_s:4d}   {rms(seg):.4f}   {p:.2f}  {'#' * int(p * 20)}")
    print()
    for thr in (s.vad_threshold, 0.3, 0.2):
        segs = speech_segments(probs, thr)
        total = sum(b - a for a, b in segs)
        verdict = ("speech_detected=true" if total >= s.unsure_speech_seconds else "speech_detected=false")
        tag = "  <- what ml_service uses" if thr == s.vad_threshold else ""
        print(f"threshold {thr:.2f}: {total:4.1f} s of speech in {len(segs)} part(s) -> {verdict}{tag}")

    spec = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    above_1k = spec[f > 1000].sum() / spec.sum()
    centroid = (f * spec).sum() / spec.sum()
    print(f"\nShare of sound energy above 1 kHz: {above_1k:.0%}; spectral centre {centroid:.0f} Hz")
    if above_1k < 0.02 and rms(x) > s.silence_rms:
        print("  Very little high-frequency sound. If the clip has speech, the audio may have been recorded at a"
              " higher rate than its header says (slowed down), or heavily low-pass filtered.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
