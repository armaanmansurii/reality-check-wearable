"""Stand-in parts with the same methods as the real ones. Used by tests and by the server's
practice mode (USE_FAKE_MODELS=1), so the app can be built before the models are installed."""
import random


class FakeVision:
    name = "fake vision"

    def __init__(self, p=None, seed=0):
        self.p = p
        self.rng = random.Random(seed)

    def p_yes(self, image, question):
        return self.p if self.p is not None else self.rng.choice([0.9, 0.5, 0.1])


class FakeDetector:
    def __init__(self, summary=None):
        self._summary = summary or {"real_people": 0, "people_on_screens": 0, "screens": 0, "tallest_real_person": 0.0}

    def summary(self, image):
        return dict(self._summary)


class FakeTranscriber:
    def __init__(self, text="Is someone standing by the door?"):
        self.text = text

    def transcribe(self, audio_bytes):
        return self.text


class FakeSound:
    def __init__(self, answer="no"):
        self.answer = answer

    def check(self, room_wav_bytes):
        return {"answer": self.answer, "reason": "fake sound check"}


class FakeEmbedder:
    """Stand-in voiceprint model: a 'voice' is described by its loudness and pitch-ish zero-crossing rate.
    Good enough to tell a low hum from a high tone in tests; not a real speaker model."""

    def embed(self, x16k):
        import numpy as np
        zc = float(np.mean(np.abs(np.diff(np.sign(x16k)))) / 2)
        return np.array([1.0, zc * 20, float(np.sqrt(np.mean(x16k ** 2))) * 5], np.float32)


class FakeObjectDetector:
    """Stand-in YOLO for the Vera app service: returns fixed detections (box = x1, y1, x2, y2 in pixels)."""

    def __init__(self, detections=None):
        self.detections = detections if detections is not None else [
            {"label": "couch", "box": (10, 200, 400, 380), "conf": 0.91},
            {"label": "potted plant", "box": (420, 120, 500, 300), "conf": 0.78},
            {"label": "tv", "box": (150, 40, 350, 160), "conf": 0.84},
        ]

    def detect(self, image):
        return [dict(d) for d in self.detections]


class FakeVAD:
    """Stand-in Silero VAD: a 32 ms frame counts as speech when it is loud. Not a real speech detector."""

    def frame_probs(self, x16k, frame=512, level=0.02):
        import numpy as np
        n = len(x16k) // frame
        return np.array([1.0 if float(np.sqrt(np.mean(x16k[i * frame:(i + 1) * frame] ** 2))) > level else 0.0
                         for i in range(n)], np.float32)
