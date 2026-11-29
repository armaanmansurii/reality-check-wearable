"""Laptop side: asks the Raspberry Pi badge for one frame and its last 10 seconds of sound.

The badge runs badge/badge_server.py. Set BADGE_URL (for example http://raspberrypi.local:8001)
and the same BADGE_TOKEN on the laptop and the badge.
"""
import json
import urllib.request


class BadgeUnavailable(Exception):
    pass


class BadgeClient:
    def __init__(self, url, token="", timeout=2.0):
        self.url = url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def _get(self, path):
        req = urllib.request.Request(self.url + path, headers={"X-Badge-Token": self.token})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.read()
        except Exception as e:
            raise BadgeUnavailable(f"{path}: {type(e).__name__}") from e

    def capture(self):
        """Returns (jpeg_bytes, wav_bytes). Raises BadgeUnavailable if the badge can't be reached."""
        return self._get("/frame"), self._get("/room_audio")

    def _post(self, path, payload):
        body = json.dumps(payload).encode()
        req = urllib.request.Request(self.url + path, data=body, method="POST",
                                     headers={"X-Badge-Token": self.token, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.status == 200
        except Exception:
            return False

    def breathe(self, inhale_ms, exhale_ms, cycles):
        """Starts the breathing guide on the badge. Never raises."""
        return self._post("/breathe", {"inhale_ms": inhale_ms, "exhale_ms": exhale_ms, "cycles": cycles})

    def stop(self):
        return self._post("/stop", {})

    def buzz(self, ms):
        """Plays a vibration pattern on the badge's motor. Returns True if the badge accepted it.
        Never raises: a missed buzz must not stop the answer reaching the phone."""
        body = json.dumps({"ms": list(ms)}).encode()
        req = urllib.request.Request(self.url + "/haptic", data=body, method="POST",
                                     headers={"X-Badge-Token": self.token, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.status == 200
        except Exception:
            return False
