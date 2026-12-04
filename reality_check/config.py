"""Every tunable setting in one place. Notebooks and the server both read from here."""
from dataclasses import dataclass


@dataclass
class Settings:
    # Which vision model answers camera questions: "blip" (main model) or "qwen"
    vision_model: str = "blip"

    # Photos are shrunk to this size so answers stay fast
    max_image_side: int = 768

    # Say "can't tell" when the model's chance of "yes" falls inside this band
    cant_tell_band: tuple = (0.35, 0.65)

    # Screen check: a person counts as "on a screen" when this share of their box is inside a TV/laptop/phone box
    screen_overlap: float = 0.8
    # How sure YOLO must be to count something it finds
    detect_confidence: float = 0.35
    # YOLO weights file (downloads automatically the first time)
    yolo_weights: str = "yolo11s.pt"

    # Distance check: a person is "right in front of me" when they fill at least this share of the photo's height
    near_height: float = 0.45

    # Whisper model size for speech-to-text: "tiny", "base", or "small"
    whisper_model: str = "base"

    # ---- Sound check (reality_check/sound.py) ----
    # "silero_ast": Silero VAD + AST sound labels (full); "silero": VAD only (light, runs on a Pi); "placeholder"
    sound_checker: str = "silero_ast"
    # Silero gives a speech chance every 32 ms; frames above this count as speech
    # (chosen on ESC-50 folds 1-2 + 3 speakers; see research/sound_eval_results.txt)
    vad_threshold: float = 0.4
    # At least this much speech (seconds, out of ~10) before Vera says someone is talking
    min_speech_seconds: float = 1.5
    # Some speech, but less than min_speech_seconds: too little to be sure -> "can't tell"
    unsure_speech_seconds: float = 0.4
    # Quieter than this (RMS, 0-1 scale) is treated as silence
    silence_rms: float = 0.002
    # AST label scores (0-1) at or above these mean "TV or radio" / "music"
    tv_threshold: float = 0.15
    music_threshold: float = 0.3
    # Own-voice filter: a speech segment this similar (cosine) to the user's enrolled voice is ignored
    own_voice_similarity: float = 0.45


DEFAULT_SETTINGS = Settings()
