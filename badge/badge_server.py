"""Runs ON THE RASPBERRY PI BADGE. The badge is only eyes and ears: it never runs AI.

It keeps the last 10 seconds of room sound in memory (never on disk) and hands the laptop
one camera frame plus that sound when the laptop asks. Nothing is recorded or saved.

Setup on the Pi (Raspberry Pi OS Lite, 64-bit):
    sudo apt install -y python3-picamera2 python3-flask python3-numpy portaudio19-dev
    pip install sounddevice --break-system-packages
Run:
    BADGE_TOKEN=pick-a-long-secret python3 badge_server.py
The laptop server must use the same BADGE_TOKEN, so nobody else on the Wi-Fi can ask the badge for a photo.
"""
import io
import os
import threading
import wave

import numpy as np

SAMPLE_RATE = 16000
SECONDS = 10
PORT = int(os.environ.get("BADGE_PORT", "8001"))
TOKEN = os.environ.get("BADGE_TOKEN", "")


class RollingAudio:
    """Last N seconds of mono 16-bit audio, kept in a fixed-size array in memory."""

    def __init__(self, sample_rate=SAMPLE_RATE, seconds=SECONDS):
        self.sample_rate = sample_rate
        self.buf = np.zeros(sample_rate * seconds, dtype=np.int16)
        self.filled = 0
        self.lock = threading.Lock()

    def add(self, samples):
        samples = np.asarray(samples, dtype=np.int16).ravel()
        with self.lock:
            n = len(samples)
            if n >= len(self.buf):
                self.buf[:] = samples[-len(self.buf):]
            else:
                self.buf = np.roll(self.buf, -n)
                self.buf[-n:] = samples
            self.filled = min(len(self.buf), self.filled + n)

    def wav_bytes(self):
        with self.lock:
            data = self.buf[-self.filled:].copy() if self.filled else np.zeros(0, dtype=np.int16)
        out = io.BytesIO()
        with wave.open(out, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.sample_rate)
            w.writeframes(data.tobytes())
        return out.getvalue()


def create_app(camera_jpeg, audio):
    """camera_jpeg: function returning one JPEG frame as bytes. audio: a RollingAudio."""
    from flask import Flask, Response, abort, request

    app = Flask(__name__)

    def check_token():
        if TOKEN and request.headers.get("X-Badge-Token") != TOKEN:
            abort(403)

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.get("/frame")
    def frame():
        check_token()
        return Response(camera_jpeg(), mimetype="image/jpeg")

    @app.get("/room_audio")
    def room_audio():
        check_token()
        return Response(audio.wav_bytes(), mimetype="audio/wav")

    return app


def main():
    import sounddevice as sd
    from picamera2 import Picamera2

    cam = Picamera2()
    cam.configure(cam.create_still_configuration(main={"size": (1280, 960)}))
    cam.start()

    def camera_jpeg():
        buf = io.BytesIO()
        cam.capture_file(buf, format="jpeg")
        return buf.getvalue()

    audio = RollingAudio()
    stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                            callback=lambda indata, frames, t, status: audio.add(indata[:, 0]))
    stream.start()

    if not TOKEN:
        print("WARNING: no BADGE_TOKEN set; anyone on this Wi-Fi could request a photo.")
    create_app(camera_jpeg, audio).run(host="0.0.0.0", port=PORT)


if __name__ == "__main__":
    main()
