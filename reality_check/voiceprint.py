"""Own-voice filter: so the user muttering to themselves doesn't count as "someone else talking".

Setup (once, in the app's Settings): the user reads a short paragraph out loud for about 20 seconds.
A speaker-recognition model (SpeechBrain ECAPA-TDNN, trained on VoxCeleb) turns it into a "voiceprint":
192 numbers that describe how the voice sounds. Only those numbers are kept, on the laptop, in
VERA_DATA_DIR/voiceprint.json. The recording itself is never saved. Delete my data removes it.

During a check, each speech segment is compared to the voiceprint (cosine similarity). Segments that
match are set aside. Segments under 0.8 s are too short to judge, so they still count as other speech:
that can only make Vera say "can't tell" or "yes", never wrongly hide someone else.
"""
import json
from pathlib import Path

import numpy as np

from .sound import SR, decode_wav, to_16k

MIN_SEGMENT_S = 0.8
MIN_ENROLL_S = 8.0


class ECAPAEmbedder:
    """speechbrain/spkrec-ecapa-voxceleb. Needs `pip install speechbrain` (laptop or Colab)."""

    def __init__(self):
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
        self.torch = torch
        self.model = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                                    run_opts={"device": "cpu"})

    def embed(self, x16k):
        with self.torch.no_grad():
            e = self.model.encode_batch(self.torch.tensor(x16k)[None, :])
        return e.squeeze().numpy().astype(np.float32)


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def make_voiceprint(wav_bytes, embedder):
    """The voiceprint (unit vector) and how consistent the recording was, without writing anything to disk.
    Used by the Vera app service, which keeps each user's voiceprint encrypted in the app's own database."""
    x, sr = decode_wav(wav_bytes)
    x = to_16k(x, sr)
    if len(x) < MIN_ENROLL_S * SR:
        raise ValueError(f"need at least {MIN_ENROLL_S:.0f} seconds of speech")
    win = 3 * SR
    vecs = [embedder.embed(x[i:i + win]) for i in range(0, len(x) - win + 1, win)]
    v = np.mean([u / np.linalg.norm(u) for u in vecs], axis=0)
    v = (v / np.linalg.norm(v)).astype(np.float32)
    # low consistency means a noisy room or several speakers
    return v, {"windows": len(vecs), "consistency": round(min(cosine(u, v) for u in vecs), 3)}


class OwnVoice:
    def __init__(self, path, embedder=None, threshold=0.45):
        self.path = Path(path)
        self._embedder = embedder
        self.threshold = threshold
        self.vector = None
        if self.path is not None and self.path.exists():
            self.vector = np.array(json.loads(self.path.read_text())["vector"], np.float32)

    @classmethod
    def from_vector(cls, vector, embedder, threshold=0.45):
        """A voiceprint that came with the request (the Vera app stores it). Nothing is read or written."""
        ov = cls.__new__(cls)
        ov.path, ov._embedder, ov.threshold = None, embedder, threshold
        ov.vector = np.asarray(vector, np.float32)
        return ov

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = ECAPAEmbedder()
        return self._embedder

    @property
    def enrolled(self):
        return self.vector is not None

    def enroll(self, wav_bytes):
        """Builds the voiceprint from ~20 s of the user reading aloud. Averages 3-second windows."""
        self.vector, info = make_voiceprint(wav_bytes, self.embedder)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"model": "speechbrain/spkrec-ecapa-voxceleb",
                                         "vector": [round(float(a), 6) for a in self.vector]}))
        return info

    def similarity(self, segment16k):
        return cosine(self.embedder.embed(segment16k), self.vector)

    def is_user(self, segment16k):
        if not self.enrolled or len(segment16k) < MIN_SEGMENT_S * SR:
            return False
        return self.similarity(segment16k) >= self.threshold

    def forget(self):
        self.vector = None
        self.path.unlink(missing_ok=True)
