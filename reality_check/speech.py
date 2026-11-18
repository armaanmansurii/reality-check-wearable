"""Speech-to-text with Whisper, run on the laptop so the user's voice never leaves it.

Needs ffmpeg installed (Mac: `brew install ffmpeg`). Accepts any audio the phone records
(webm from Android, mp4 from iPhone, or wav).
"""
import os
import tempfile


class Transcriber:
    def __init__(self, model_size="base"):
        import whisper
        self.model = whisper.load_model(model_size)

    def transcribe(self, audio_bytes):
        # Whisper reads from a file path, so write a temporary file and delete it immediately after.
        fd, path = tempfile.mkstemp(suffix=".audio")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(audio_bytes)
            result = self.model.transcribe(path, fp16=False, language="en")
            return result["text"].strip()
        finally:
            os.remove(path)
