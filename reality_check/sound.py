"""Sound check: is someone else talking nearby, or is it a TV / music, or nothing?

    load_sound_checker(settings).check(room_wav_bytes)
        -> {"answer": "yes" | "no" | "cant_tell" | "tv_or_music", "reason": str, "speech_seconds": float, ...}

Three layers, each optional so the check still works when a part is missing:
  1. Silero VAD (voice activity detection, MIT license): finds which 32 ms frames contain speech.
     Runs with onnxruntime + numpy only, so it works on the laptop and could run on a Raspberry Pi.
  2. AST, the Audio Spectrogram Transformer fine-tuned on AudioSet (527 sound labels): says whether
     the sound looks like TV/radio or music. Needs torch + transformers (the laptop's model extras).
  3. Own-voice filter (reality_check/voiceprint.py): if the user enrolled their voice, speech that
     matches it is ignored, so muttering to yourself isn't "someone else talking".

What it never does: save the audio, transcribe it, or keep anything after answering.

Honest limit: AST hears "TV-like" sound (laugh tracks, music beds, broadcast audio). A person on a
video call or a TV show with no music can still sound like a live voice. The team's own recordings
(TV on vs. person talking, same room) are the test of how often that happens.
"""
import io
import wave
from pathlib import Path

import numpy as np

from .config import DEFAULT_SETTINGS

SR = 16000
VAD_MODEL = Path(__file__).with_name("models") / "silero_vad.onnx"

# AudioSet label groups (names exactly as in the AST model's labels)
SPEECH_LABELS = {"Speech", "Male speech, man speaking", "Female speech, woman speaking",
                 "Child speech, kid speaking", "Conversation", "Narration, monologue"}
TV_LABELS = {"Television", "Radio"}
MUSIC_LABELS = {"Music", "Singing", "Musical instrument", "Pop music", "Hip hop music", "Rock music",
                "Electronic music", "Song", "Background music", "Theme music", "Soundtrack music"}


# ---------------------------------------------------------------- audio in
def decode_wav(data):
    """WAV bytes -> (mono float32 samples in -1..1, sample rate). Handles 8/16/24/32-bit PCM and stereo."""
    with wave.open(io.BytesIO(data)) as w:
        sr, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if width == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
    elif width == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        x = ((b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
             << 8 >> 8).astype(np.float32) / 8388608
    else:
        x = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def to_wav_bytes(x, sr=SR):
    """float samples -> 16-bit mono WAV bytes (what the badge and phone send)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def to_16k(x, sr):
    """Resample to 16 kHz (linear interpolation; plenty for speech detection)."""
    if sr == SR or len(x) == 0:
        return x.astype(np.float32)
    n = int(round(len(x) * SR / sr))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def rms(x):
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0


# ---------------------------------------------------------------- layer 1: Silero VAD
class SileroVAD:
    """Silero VAD v6 via onnxruntime: one speech probability per 512-sample (32 ms) frame at 16 kHz."""
    FRAME, CONTEXT = 512, 64

    def __init__(self, path=VAD_MODEL):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])

    def frame_probs(self, x16k):
        state = np.zeros((2, 1, 128), np.float32)
        context = np.zeros((1, self.CONTEXT), np.float32)
        sr = np.array(SR, np.int64)
        probs = []
        for i in range(0, len(x16k) - self.FRAME + 1, self.FRAME):
            chunk = np.concatenate([context, x16k[i:i + self.FRAME][None, :]], axis=1)
            out, state = self.session.run(None, {"input": chunk, "state": state, "sr": sr})
            probs.append(float(out[0, 0]))
            context = chunk[:, -self.CONTEXT:]
        return np.array(probs, np.float32)


def speech_segments(probs, threshold=0.5, min_speech_s=0.25, min_gap_s=0.1, frame_s=0.032):
    """Frame probabilities -> list of (start_s, end_s). Short blips are dropped; short gaps are merged."""
    on = probs >= threshold
    segs, start = [], None
    for i, v in enumerate(list(on) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            segs.append([start * frame_s, i * frame_s])
            start = None
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] < min_gap_s:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [(round(a, 3), round(b, 3)) for a, b in merged if b - a >= min_speech_s]


# ---------------------------------------------------------------- layer 2: AST sound labels
AST_WINDOW = int(10.24 * SR)      # the most sound AST can take at once; its feature extractor silently drops the rest


def tagger_windows(x16k, size=AST_WINDOW):
    """Splits a clip into overlapping parts AST can hear in full. The last part always ends at the newest sound."""
    if len(x16k) <= size:
        return [x16k]
    last = len(x16k) - size
    return [x16k[s:s + size] for s in [*range(0, last, size // 2), last]]


class ASTTagger:
    """AudioSet labels from MIT/ast-finetuned-audioset-10-10-0.4593 (86.6M parameters, 16 kHz input).

    The badge sends 15 s with the newest sound last, but AST reads only 10.24 s, so longer clips are scored in
    overlapping parts and each label keeps its highest score. A TV that just came on is then heard too."""

    def __init__(self, model_name="MIT/ast-finetuned-audioset-10-10-0.4593"):
        import torch
        from transformers import ASTFeatureExtractor, ASTForAudioClassification
        self.torch = torch
        self.fx = ASTFeatureExtractor.from_pretrained(model_name)
        self.model = ASTForAudioClassification.from_pretrained(model_name).eval()
        self.labels = self.model.config.id2label

    def scores(self, x16k):
        parts = [self._scores_one(p) for p in tagger_windows(x16k)]
        return {label: max(p[label] for p in parts) for label in parts[0]}

    def _scores_one(self, x16k):
        with self.torch.no_grad():
            inputs = self.fx(x16k, sampling_rate=SR, return_tensors="pt")
            probs = self.torch.sigmoid(self.model(**inputs).logits)[0].numpy()
        return {self.labels[i]: float(p) for i, p in enumerate(probs)}


def group_scores(tags):
    """Collapse 527 labels into the three numbers the decision uses."""
    get = lambda names: max((tags.get(n, 0.0) for n in names), default=0.0)  # noqa: E731
    return {"speech": get(SPEECH_LABELS), "tv": get(TV_LABELS), "music": get(MUSIC_LABELS)}


# ---------------------------------------------------------------- the decision (pure, easy to test)
def decide(speech_s, groups, settings=DEFAULT_SETTINGS, own_voice_s=0.0):
    """
    speech_s: seconds of speech NOT from the user (after the own-voice filter)
    groups: {"speech", "tv", "music"} scores from AST, or None if AST isn't available
    Returns (answer, reason).
    """
    s = settings
    tv_like = groups is not None and (groups["tv"] >= s.tv_threshold or groups["music"] >= s.music_threshold)
    if speech_s >= s.min_speech_seconds:
        if tv_like:
            return "tv_or_music", f"{speech_s:.1f}s of speech that sounds like TV, radio, or music"
        return "yes", f"{speech_s:.1f}s of speech from someone else"
    if groups is not None and groups["music"] >= s.music_threshold:
        return "tv_or_music", "music, no talking"
    if speech_s >= s.unsure_speech_seconds:
        return "cant_tell", f"only {speech_s:.1f}s of possible speech"
    if own_voice_s >= s.min_speech_seconds:
        return "no", "only your own voice"
    return "no", "no talking heard"


class SoundChecker:
    def __init__(self, settings=DEFAULT_SETTINGS, vad=None, tagger=None, own_voice=None):
        self.settings = settings
        self.vad = vad
        self.tagger = tagger
        self.own_voice = own_voice

    def check(self, room_wav_bytes):
        s = self.settings
        if not room_wav_bytes:
            return {"answer": "cant_tell", "reason": "no room sound was sent"}
        try:
            x, sr = decode_wav(room_wav_bytes)
        except Exception:
            return {"answer": "cant_tell", "reason": "couldn't read the sound (send 16 kHz WAV)"}
        x = to_16k(x, sr)
        if len(x) < SR:
            return {"answer": "cant_tell", "reason": "less than 1 second of sound"}
        loud = rms(x)
        if loud < s.silence_rms:
            return {"answer": "no", "reason": "very quiet", "speech_seconds": 0.0, "rms": loud}
        segs = speech_segments(self.vad.frame_probs(x), s.vad_threshold)
        own = []
        if self.own_voice is not None and self.own_voice.enrolled:
            own = [g for g in segs if self.own_voice.is_user(x[int(g[0] * SR):int(g[1] * SR)])]
            segs = [g for g in segs if g not in own]
        speech_s = sum(b - a for a, b in segs)
        own_s = sum(b - a for a, b in own)
        groups = group_scores(self.tagger.scores(x)) if self.tagger is not None else None
        answer, reason = decide(speech_s, groups, s, own_s)
        out = {"answer": answer, "reason": reason, "speech_seconds": round(speech_s, 2),
               "own_voice_seconds": round(own_s, 2), "rms": round(loud, 4)}
        if groups:
            out.update({k: round(v, 3) for k, v in groups.items()})
        return out


class PlaceholderSoundChecker:
    def check(self, room_wav_bytes):
        if not room_wav_bytes:
            return {"answer": "cant_tell", "reason": "no room sound was sent"}
        return {"answer": "cant_tell", "reason": "sound check not built yet"}


def load_sound_checker(settings=DEFAULT_SETTINGS, own_voice=None):
    """Builds the best checker the installed packages allow, falling back step by step."""
    if settings.sound_checker == "placeholder":
        return PlaceholderSoundChecker()
    try:
        vad = SileroVAD()
    except Exception:
        return PlaceholderSoundChecker()          # onnxruntime missing: never guess about sound
    tagger = None
    if settings.sound_checker == "silero_ast":
        try:
            tagger = ASTTagger()
        except Exception:
            tagger = None                             # torch/transformers missing: VAD only
    return SoundChecker(settings, vad=vad, tagger=tagger, own_voice=own_voice)
