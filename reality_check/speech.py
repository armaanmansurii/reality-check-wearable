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
        """Audio bytes -> text. Raises ValueError if the recording is empty or can't be read."""
        import whisper
        if not audio_bytes:
            raise ValueError("empty recording")
        # Whisper reads from a file path, so write a temporary file and delete it immediately after.
        fd, path = tempfile.mkstemp(suffix=".audio")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(audio_bytes)
            try:
                audio = whisper.load_audio(path)
            except RuntimeError as e:             # ffmpeg couldn't decode it
                raise ValueError("couldn't read the audio") from e
            if len(audio) == 0:
                raise ValueError("empty recording")
            result = self.model.transcribe(audio, fp16=False, language="en")
            return result["text"].strip()
        finally:
            os.remove(path)
