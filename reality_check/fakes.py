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
