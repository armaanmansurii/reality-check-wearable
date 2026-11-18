"""The real app server. Same endpoint and fields as the practice server in the App Build Guide.

Setup (on the laptop):
    pip install -e ".[models,server]"       # from this folder
    brew install ffmpeg                       # Mac; needed for speech-to-text
Run:
    uvicorn server:app --port 8000            # real models
    USE_FAKE_MODELS=1 uvicorn server:app --port 8000   # practice mode, no models needed
Then start the tunnel:  ngrok http 8000   (or)   cloudflared tunnel --url http://localhost:8000
"""
import os
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from reality_check import RealityChecker, Settings


def build_checker():
    settings = Settings(vision_model=os.environ.get("VISION_MODEL", "blip"))
    if os.environ.get("USE_FAKE_MODELS") == "1":
        from reality_check.fakes import FakeDetector, FakeSound, FakeTranscriber, FakeVision
        return RealityChecker(settings, vision=FakeVision(), detector=FakeDetector(),
                              transcriber=FakeTranscriber(), sound=FakeSound())
    return RealityChecker(settings)


app = FastAPI(title="Reality-Check Wearable")
checker = build_checker()
PAGE = Path(__file__).parent / "app" / "index.html"


@app.get("/")
def page():
    if PAGE.exists():
        return FileResponse(PAGE)
    return JSONResponse({"message": "Put the app's index.html in the app/ folder."})


@app.get("/api/health")
def health():
    return {"ok": True}


@app.post("/api/check")
async def check(
    frame: UploadFile = File(...),
    question_audio: UploadFile = File(None),
    room_audio: UploadFile = File(None),
    question_text: str = Form(None),
):
    # Everything is read into memory and discarded after the answer; nothing is saved.
    frame_bytes = await frame.read()
    question_bytes = await question_audio.read() if question_audio else None
    room_bytes = await room_audio.read() if room_audio else None
    return checker.check(frame_bytes, question_text=question_text,
                         question_audio=question_bytes, room_audio=room_bytes)
