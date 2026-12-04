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
    def __init__(self, settings=DEFAULT_SETTINGS, vision=None, detector=None, transcriber=None, sound=None,
                 own_voice=None, screen_classifier=None):
        """Pass ready-made parts to reuse them (or fakes for testing). Anything left as None loads on first use."""
        self.settings = settings
        self._vision, self._detector, self._transcriber, self._sound = vision, detector, transcriber, sound
        self.own_voice = own_voice   # optional voiceprint.OwnVoice, so the user's own voice isn't "someone else"
        self.screen_classifier = screen_classifier   # optional screen_classifier.ScreenClassifier (trained in Colab)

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
            self._sound = load_sound_checker(self.settings, own_voice=self.own_voice)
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

    # ---- one press, no question: is anyone else here or talking? ----
    SCREEN_QUESTION = "Is the person on a TV or computer screen?"

    def person_on_screen(self, image):
        """Second opinion when a person and a screen are both in view but YOLO didn't place the person
        inside the screen (the photo 06 problem). Uses the trained screen classifier if one is installed,
        otherwise asks the vision model. Returns the chance the person is on a screen."""
        if self.screen_classifier is not None:
            return self.screen_classifier.p_on_screen(image)
        return self.vision.p_yes(image, self.SCREEN_QUESTION)

    def camera_quick(self, frame):
        """-> (state, detail): state is "near", "far", "screen", "maybe_screen", or "none"."""
        image = load_image(frame, self.settings.max_image_side)
        summary = self.detector.summary(image)
        if not summary["real_people"]:
            return ("screen" if summary["people_on_screens"] else "none"), summary
        if summary["screens"]:
            p = self.person_on_screen(image)
            low, high = self.settings.cant_tell_band
            if p >= high:
                return "screen", summary
            if p > low:
                return "maybe_screen", summary
        near = summary["tallest_real_person"] >= self.settings.near_height
        return ("near" if near else "far"), summary

    def check_quick(self, frame, room_audio):
        """Combines the camera (real people, not people on screens) and the sound check.
        Returns (answer, spoken_key, reason)."""
        cam = self.camera_quick(frame)[0] if frame is not None else None
        snd = self.sound.check(room_audio)["answer"] if room_audio else None
        if cam is None and snd is None:
            return "unavailable", "unavailable", "no photo and no sound"
        if cam == "near":
            return "yes", "yes_person", "camera found a real person close by"
        if snd == "yes":
            return "yes", "yes_talking", "sound check heard someone talking"
        if cam == "far":
            return "yes", "yes_person_far", "camera found a real person farther away"
        if cam == "maybe_screen":
            return "cant_tell", "cant_tell_screen", "a person and a screen; unsure which"
        if cam == "screen" or snd == "tv_or_music":
            return "tv_or_music", "tv_or_music", f"camera={cam}, sound={snd}"
        if cam == "none" and snd == "no":
            return "no", "no", "no person seen, no talking heard"
        if cam == "none":
            return "cant_tell", "cant_tell_sound", f"no person seen; sound={snd}"
        return "cant_tell", "cant_tell", f"camera={cam}, sound={snd}"

    # ---- the full check the app calls ----
    def check(self, frame, question_text=None, question_audio=None, room_audio=None):
        """
        frame: JPEG bytes, a file path, or a PIL image
        question_text: typed question (skips speech-to-text), or None
        question_audio: bytes of the spoken question, used when question_text is None.
                        With no question at all, runs the quick check (anyone here or talking?).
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
            if not text:   # one press, no question: the quick check
                answer, key, reason = self.check_quick(frame, room_audio)
                return done(question_text="", crisis=False, answer=answer, source="quick",
                            spoken=wording.QUICK[key], reason=reason)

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
