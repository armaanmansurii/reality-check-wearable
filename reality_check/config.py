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


DEFAULT_SETTINGS = Settings()
