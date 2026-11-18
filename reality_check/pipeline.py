"""The single entry point everyone uses: RealityChecker.check().

The notebooks call it to measure accuracy; the app's server calls it to answer users.
Its return value is exactly the JSON the App Build Guide promises the app.
"""
import time

from . import haptics, logic, wording
from .config import DEFAULT_SETTINGS
from .crisis import is_crisis
from .images import load_image


class RealityChecker:
    def __init__(self, settings=DEFAULT_SETTINGS, vision=None, detector=None, transcriber=None, sound=None):
        """Pass ready-made parts to reuse them (or fakes for testing). Anything left as None loads on first use."""
        self.settings = settings
        self._vision, self._detector, self._transcriber, self._sound = vision, detector, transcriber, sound

    # ---- parts load lazily, so starting the server is quick and tests need no models ----
    @property
    def vision(self):
        if self._vision is None:
            from .vision import load_vision_model
            self._vision = load_vision_model(self.settings.vision_model)
        return self._vision

    @property
    def detector(self):
        if self._detector is None:
            from .detector import PeopleScreenDetector
            s = self.settings
            self._detector = PeopleScreenDetector(s.yolo_weights, s.detect_confidence, s.screen_overlap)
        return self._detector

    @property
    def transcriber(self):
        if self._transcriber is None:
            from .speech import Transcriber
            self._transcriber = Transcriber(self.settings.whisper_model)
        return self._transcriber

    @property
    def sound(self):
        if self._sound is None:
            from .sound import load_sound_checker
            self._sound = load_sound_checker()
        return self._sound

    # ---- the camera check on its own (what the accuracy notebooks measure) ----
    def check_camera(self, image, question):
        """Returns a dict with answer, reason, route, p_yes, and the YOLO summary."""
        s = self.settings
        kind = logic.route(question)
        if kind == "sound":
            kind = "vision model"   # camera-only call: treat as a normal camera question
        p = self.vision.p_yes(image, question)
        summary = self.detector.summary(image)
        answer, reason = logic.final_answer(p, kind, summary, s.cant_tell_band, s.near_height)
        return {"answer": answer, "reason": reason, "route": kind, "p_yes": round(p, 3),
                "confidence_only": logic.decide(p, s.cant_tell_band), "summary": summary}

    # ---- the full check the app calls ----
    def check(self, frame, question_text=None, question_audio=None, room_audio=None):
        """
        frame: JPEG bytes, a file path, or a PIL image (required)
        question_text: typed question (skips speech-to-text), or None
        question_audio: bytes of the spoken question, used when question_text is None
        room_audio: WAV bytes of the 10 seconds before the button press
        Returns the API response dict described in the App Build Guide.
        """
        start = time.perf_counter()

        def done(**fields):
            name = haptics.pattern_for(fields["answer"], fields["crisis"])
            fields["haptic"] = {"pattern": name, "ms": list(haptics.PATTERNS[name])}
            fields["seconds"] = round(time.perf_counter() - start, 2)
            return fields

        try:
            text = (question_text or "").strip()
            if not text and question_audio:
                text = self.transcriber.transcribe(question_audio)
            if not text:
                return done(question_text="", crisis=False, answer="unavailable", source=None,
                            spoken=wording.CAMERA["unavailable"], reason="no question was heard")

            if is_crisis(text):
                return done(question_text=text, crisis=True, answer=None, source=None,
                            spoken=wording.CRISIS, reason="crisis phrase")

            if logic.route(text) == "sound":
                result = self.sound.check(room_audio)
                return done(question_text=text, crisis=False, answer=result["answer"], source="sound",
                            spoken=wording.spoken(result["answer"], "sound"), reason=result["reason"])

            image = load_image(frame, self.settings.max_image_side)
            cam = self.check_camera(image, text)
            return done(question_text=text, crisis=False, answer=cam["answer"], source="camera",
                        spoken=wording.spoken(cam["answer"], "camera"), reason=cam["reason"])
        except Exception as e:  # never crash the app; say "I can't check right now"
            return done(question_text=question_text or "", crisis=False, answer="unavailable", source=None,
                        spoken=wording.CAMERA["unavailable"], reason=f"error: {type(e).__name__}")
