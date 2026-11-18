"""The real app server. Same endpoint and fields as the practice server in the App Build Guide.

Setup (on the laptop):
    pip install -e ".[models,server]"       # from this folder
    brew install ffmpeg                       # Mac; needed for speech-to-text
Run:
    uvicorn server:app --port 8000            # real models
    USE_FAKE_MODELS=1 uvicorn server:app --port 8000   # practice mode, no models needed
Then start the tunnel:  ngrok http 8000   (or)   cloudflared tunnel --url http://localhost:8000

With the Raspberry Pi badge (badge = eyes, ears, and vibration; phone = button, screen, optional voice):
    BADGE_URL=http://raspberrypi.local:8001 BADGE_TOKEN=same-secret-as-the-badge uvicorn server:app --port 8000
The server takes the photo and room sound from the badge. If the badge can't be reached, it falls back
to the photo and sound the phone sent, so the demo keeps working.
"""
import os
import threading
from pathlib import Path

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from reality_check import RealityChecker, Settings, haptics


def build_checker():
    settings = Settings(vision_model=os.environ.get("VISION_MODEL", "blip"))
    if os.environ.get("USE_FAKE_MODELS") == "1":
        from reality_check.fakes import FakeDetector, FakeSound, FakeTranscriber, FakeVision
        return RealityChecker(settings, vision=FakeVision(), detector=FakeDetector(),
                              transcriber=FakeTranscriber(), sound=FakeSound())
    return RealityChecker(settings)


def build_badge():
    url = os.environ.get("BADGE_URL")
    if not url:
        return None
    from reality_check.badge import BadgeClient
    return BadgeClient(url, token=os.environ.get("BADGE_TOKEN", ""))


app = FastAPI(title="Reality-Check Wearable")
checker = build_checker()
badge = build_badge()
PAGE = Path(__file__).parent / "app" / "index.html"


@app.get("/")
def page():
    if PAGE.exists():
        return FileResponse(PAGE)
    return JSONResponse({"message": "Put the app's index.html in the app/ folder."})


@app.get("/api/health")
def health():
    return {"ok": True}


def buzz_badge(ms):
    """Send a vibration pattern to the badge in the background, so a slow or missing badge never delays the phone."""
    if badge is not None:
        threading.Thread(target=badge.buzz, args=(ms,), daemon=True).start()


@app.post("/api/press")
def press():
    """The phone calls this the moment the button is pressed: the badge gives a tiny 'listening' tick."""
    buzz_badge(haptics.PATTERNS["listening"])
    return {"ok": True, "haptic": {"pattern": "listening", "ms": haptics.PATTERNS["listening"]}}


@app.get("/api/haptics")
def haptic_legend():
    """The vibration legend (feel, meaning, pattern) for the app's 'Learn the buzzes' screen."""
    return {"patterns": haptics.legend()}


@app.post("/api/practice")
def practice(pattern: str = Body(..., embed=True)):
    """Plays one named pattern on the badge so the user can learn the buzzes (also used for the blind feel test).
    It runs no checks and gives no answer."""
    if pattern not in haptics.PATTERNS:
        raise HTTPException(status_code=400, detail=f"unknown pattern; use one of {list(haptics.PATTERNS)}")
    buzz_badge(haptics.PATTERNS[pattern])
    return {"ok": True, "haptic": {"pattern": pattern, "ms": haptics.PATTERNS[pattern]}}


@app.post("/api/check")
async def check(
    frame: UploadFile = File(None),
    question_audio: UploadFile = File(None),
    room_audio: UploadFile = File(None),
    question_text: str = Form(None),
):
    # Everything is read into memory and discarded after the answer; nothing is saved.
    frame_bytes = await frame.read() if frame else None
    question_bytes = await question_audio.read() if question_audio else None
    room_bytes = await room_audio.read() if room_audio else None

    if badge is not None:
        from reality_check.badge import BadgeUnavailable
        try:
            frame_bytes, room_bytes = badge.capture()   # the badge's eyes and ears win when it's reachable
        except BadgeUnavailable:
            pass                                        # fall back to whatever the phone sent

    # With no photo at all, the crisis check still runs first; camera questions then answer "I can't check right now".
    result = checker.check(frame_bytes, question_text=question_text,
                           question_audio=question_bytes, room_audio=room_bytes)
    buzz_badge(result["haptic"]["ms"])   # the user feels the answer on the badge
    return result
