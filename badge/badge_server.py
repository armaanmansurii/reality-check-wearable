"""Runs ON THE RASPBERRY PI BADGE. The badge is only eyes and ears: it never runs AI.

It keeps the last 15 seconds of room sound in memory (never on disk) and hands the laptop
one camera frame plus that sound when the laptop asks. Nothing is recorded or saved.
It also drives a small vibration motor, so the user can feel the answer without anyone noticing.

Wiring the vibration motor module (one with a built-in driver: pins VCC, GND, IN or SIG):
    VCC -> Pi pin 1 (3.3 V)    GND -> Pi pin 6 (GND)    IN -> Pi pin 12 (GPIO 18)
Change the pin with HAPTIC_PIN if you wire it elsewhere.

Setup on the Pi (Raspberry Pi OS Lite, 64-bit):
    sudo apt install -y python3-picamera2 python3-flask python3-numpy python3-gpiozero python3-lgpio portaudio19-dev
    pip install sounddevice --break-system-packages
Run:
    BADGE_TOKEN=pick-a-long-secret python3 badge_server.py
Microphone: it uses the first input whose name contains MIC_NAME (default "USB"); set MIC_NAME to part of
the name `python3 -m sounddevice` prints if yours differs. It records at the mic's own rate (often
44.1 or 48 kHz) and converts to 16 kHz in memory.
The laptop server must use the same BADGE_TOKEN, so nobody else on the Wi-Fi can ask the badge for a photo.
"""
import io
import os
import threading
import wave

import numpy as np

SAMPLE_RATE = 16000
SECONDS = int(os.environ.get("BADGE_SECONDS", "15"))   # the Vera app sends 15 s, so keep 15
PORT = int(os.environ.get("BADGE_PORT", "8001"))
TOKEN = os.environ.get("BADGE_TOKEN", "")
MIC_NAME = os.environ.get("MIC_NAME", "USB")
HAPTIC_PIN = int(os.environ.get("HAPTIC_PIN", "18"))
MAX_PATTERN_MS = 2000   # matches reality_check/haptics.py


def valid_pattern(ms):
    """A pattern is a short list of whole milliseconds: [buzz, pause, buzz, ...]."""
    return (isinstance(ms, list) and 0 < len(ms) <= 20
            and all(isinstance(x, int) and 0 <= x <= MAX_PATTERN_MS for x in ms)
            and sum(ms) <= MAX_PATTERN_MS)


def breathing_pattern(inhale_ms, exhale_ms, cycles, pulse_on_ms=200, pulse_off_ms=200):
    """Same as reality_check.haptics.breathing_cycle, repeated. Copied here so the badge needs no other code."""
    one, t = [], 0
    while t + pulse_on_ms <= inhale_ms:
        one += [pulse_on_ms, pulse_off_ms]
        t += pulse_on_ms + pulse_off_ms
    one[-1] += exhale_ms + (inhale_ms - t)
    return one * cycles


def valid_breathing(body):
    try:
        i, e, c = int(body["inhale_ms"]), int(body["exhale_ms"]), int(body["cycles"])
    except (KeyError, TypeError, ValueError):
        return None
    if 2000 <= i <= 8000 and 2000 <= e <= 10000 and 1 <= c <= 12:
        return i, e, c
    return None


class HapticMotor:
    """Plays vibration patterns on a motor in the background. A new pattern replaces one still playing."""

    def __init__(self, on, off, sleep=None):
        import time
        self.on, self.off = on, off
        self.sleep = sleep or time.sleep
        self.lock = threading.Lock()
        self.generation = 0

    def play(self, ms):
        with self.lock:
            self.generation += 1
            gen = self.generation
        threading.Thread(target=self._run, args=(ms, gen), daemon=True).start()

    def _run(self, ms, gen):
        try:
            for i, duration in enumerate(ms):
                if gen != self.generation:
                    return
                (self.on if i % 2 == 0 else self.off)()
                self.sleep(duration / 1000)
        finally:
            if gen == self.generation:
                self.off()


class RollingAudio:
    """Last N seconds of mono 16-bit audio, kept in a fixed-size array in memory."""

    def __init__(self, sample_rate=SAMPLE_RATE, seconds=SECONDS):
        self.sample_rate = sample_rate
        self.buf = np.zeros(sample_rate * seconds, dtype=np.int16)
        self.filled = 0
        self.lock = threading.Lock()

    def add(self, samples, from_rate=None):
        """Adds int16 samples. If they were recorded at another rate, they're converted to this buffer's rate."""
        samples = np.asarray(samples, dtype=np.int16).ravel()
        if from_rate and from_rate != self.sample_rate and len(samples):
            n = max(1, int(round(len(samples) * self.sample_rate / from_rate)))
            samples = np.interp(np.linspace(0, len(samples) - 1, n), np.arange(len(samples)),
                                samples.astype(np.float32)).astype(np.int16)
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


def create_app(camera_jpeg, audio, motor=None):
    """camera_jpeg: function returning one JPEG frame as bytes. audio: a RollingAudio. motor: a HapticMotor or None."""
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

    @app.post("/haptic")
    def haptic():
        check_token()
        ms = (request.get_json(silent=True) or {}).get("ms")
        if not valid_pattern(ms):
            abort(400)
        if motor is None:
            abort(503)
        motor.play(ms)
        return {"ok": True}

    @app.post("/breathe")
    def breathe():
        """Calm step: slow breathing guide (pulses = breathe in, stillness = breathe out). Max 2 minutes."""
        check_token()
        parsed = valid_breathing(request.get_json(silent=True) or {})
        if parsed is None:
            abort(400)
        if motor is None:
            abort(503)
        motor.play(breathing_pattern(*parsed))
        return {"ok": True, "seconds": round(sum(breathing_pattern(*parsed)) / 1000)}

    @app.post("/stop")
    def stop():
        """Stops whatever the motor is doing (the user tapped "stop" on the phone)."""
        check_token()
        if motor is None:
            abort(503)
        motor.play([0])
        return {"ok": True}

    return app


def find_mic(devices, name=MIC_NAME):
    """Index of the first input device whose name contains `name` (any input if none match), or None."""
    inputs = [(i, d) for i, d in enumerate(devices) if d.get("max_input_channels", 0) > 0]
    for i, d in inputs:
        if name.lower() in d["name"].lower():
            return i
    return inputs[0][0] if inputs else None


def start_hardware():
    """Opens the camera, the microphone and the motor. Returns (camera_jpeg, audio, motor).
    Shared with vera_ble.py, which runs the Bluetooth side for the Vera app in the same process."""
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
    mic = find_mic(sd.query_devices())
    if mic is None:
        raise SystemExit("No microphone found. Plug in the USB mic (through the OTG adapter) and check `arecord -l`.")
    mic_rate = int(sd.query_devices(mic)["default_samplerate"])
    print(f"Microphone: {sd.query_devices(mic)['name']} at {mic_rate} Hz -> 16000 Hz")
    stream = sd.InputStream(device=mic, samplerate=mic_rate, channels=1, dtype="int16",
                            callback=lambda indata, frames, t, status: audio.add(indata[:, 0], from_rate=mic_rate))
    stream.start()
    audio.stream = stream   # keep a reference so it isn't garbage-collected

    from gpiozero import DigitalOutputDevice
    pin = DigitalOutputDevice(HAPTIC_PIN)
    motor = HapticMotor(pin.on, pin.off)
    return camera_jpeg, audio, motor


def main():
    camera_jpeg, audio, motor = start_hardware()
    motor.play([40, 100, 40])     # two tiny ticks: the badge is ready
    if not TOKEN:
        print("WARNING: no BADGE_TOKEN set; anyone on this Wi-Fi could request a photo.")
    create_app(camera_jpeg, audio, motor).run(host="0.0.0.0", port=PORT)


if __name__ == "__main__":
    main()
