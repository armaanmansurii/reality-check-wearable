"""The real app server. Same endpoint and fields as the practice server in the App Build Guide.

Setup (on the laptop):
    pip install -e ".[models,server]"       # from this folder
    brew install ffmpeg                       # Mac; needed for speech-to-text
Run:
    uvicorn server:app --port 8000            # real models
    USE_FAKE_MODELS=1 uvicorn server:app --port 8000   # practice mode, no models needed
Then start the tunnel:  ngrok http 8000   (or)   cloudflared tunnel --url http://localhost:8000

With the Raspberry Pi badge (badge = eyes, ears, and vibration; phone = button, screen, optional voice):
    BADGE_URL=http://raspberrypi.local:8001 BADGE_TOKEN=same-as-the-badge BADGE_MEDIA_KEY=same-as-the-badge uvicorn server:app --port 8000
The server takes the photo and room sound from the badge. If the badge can't be reached, it falls back
to the photo and sound the phone sent, so the demo keeps working.

Vera (Check -> Calm -> Cope): every check that isn't a crisis also returns a `coach` step: the breathing
guide (played on the badge) and one approved coping strategy. The phone later sends "did it help?" to
/api/rate, which teaches the recommender. The personal log lives in VERA_DATA_DIR (default ~/.vera)
and never contains photos or audio. Clinician endpoints need the CLINICIAN_TOKEN header.
"""
import os
import threading
import time
from datetime import datetime
from pathlib import Path

from fastapi import Body, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from reality_check import RealityChecker, Settings, haptics
from reality_check.coach.coach import Coach
from reality_check.coach.meds import MedSchedule


DATA_DIR = Path(os.environ.get("VERA_DATA_DIR", Path.home() / ".vera")).expanduser()
FAKE = os.environ.get("USE_FAKE_MODELS") == "1"


def build_own_voice(settings):
    from reality_check.voiceprint import OwnVoice
    embedder = None
    if FAKE:
        from reality_check.fakes import FakeEmbedder
        embedder = FakeEmbedder()
    return OwnVoice(DATA_DIR / "voiceprint.json", embedder=embedder, threshold=settings.own_voice_similarity)


def build_checker(settings, own_voice):
    if FAKE:
        from reality_check.fakes import FakeDetector, FakeSound, FakeTranscriber, FakeVision
        return RealityChecker(settings, vision=FakeVision(), detector=FakeDetector(),
                              transcriber=FakeTranscriber(), sound=FakeSound(), own_voice=own_voice)
    from reality_check.screen_classifier import ScreenClassifier
    return RealityChecker(settings, own_voice=own_voice, screen_classifier=ScreenClassifier.load())


def build_badge():
    url = os.environ.get("BADGE_URL")
    if not url:
        return None
    from reality_check.badge import BadgeClient
    return BadgeClient(url, token=os.environ.get("BADGE_TOKEN", ""), media_key=os.environ.get("BADGE_MEDIA_KEY", ""))


app = FastAPI(title="Vera (Reality-Check Wearable)")
settings = Settings(vision_model=os.environ.get("VISION_MODEL", "blip"),
                    sound_checker=os.environ.get("SOUND_CHECKER", "silero_ast"))
own_voice = build_own_voice(settings)
checker = build_checker(settings, own_voice)
badge = build_badge()
coach = Coach(DATA_DIR)
meds = MedSchedule([t for t in os.environ.get("MED_TIMES", "08:00,20:00").split(",") if t])
CLINICIAN_TOKEN = os.environ.get("CLINICIAN_TOKEN", "")
# The "is anyone here?" answer is optional and OFF by default: Vera leads with Calm and Cope.
# When off, the badge skips the answer buzz and the app doesn't show the answer (crisis always shows).
SHOW_CHECK_ANSWER = os.environ.get("SHOW_CHECK_ANSWER", "0") == "1"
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


def answer_then_breathe(answer_ms, breathing):
    """Badge: play the answer (if any), pause, then start the breathing guide. Runs in the background."""
    b = badge      # keep this badge even if the setting changes while the thread runs
    if b is None:
        return

    def run():
        if answer_ms:
            b.buzz(answer_ms)
            time.sleep(sum(answer_ms) / 1000 + 1.0)
        if breathing:
            b.breathe(breathing["inhale_ms"], breathing["exhale_ms"], breathing["cycles"])
    threading.Thread(target=run, daemon=True).start()


def require_clinician(token):
    if not CLINICIAN_TOKEN or token != CLINICIAN_TOKEN:
        raise HTTPException(status_code=403, detail="clinician token required")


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
    at_home: bool = Form(False),
    earbuds: bool = Form(False),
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
    # Calm + Cope: never during a crisis (the phone shows the 988 screen instead)
    result["show_answer"] = result["crisis"] or SHOW_CHECK_ANSWER
    result["coach"] = None if result["crisis"] else coach.start(
        result["answer"], at_home=at_home, earbuds=earbuds, context=result["context"], check_shown=SHOW_CHECK_ANSWER)
    answer_then_breathe(result["haptic"]["ms"] if result["show_answer"] else None,
                        result["coach"] and result["coach"]["breathing"])
    return result


@app.post("/api/rate")
def rate(episode_id: str = Body(...), rating: str = Body(...)):
    """The phone asks "Did that help?" a few minutes later: helped / a_little / no."""
    try:
        ep = coach.rate(episode_id, rating)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except KeyError:
        raise HTTPException(status_code=404, detail="unknown episode")
    return {"ok": True, "rating": ep["rating"]}


@app.post("/api/stop")
def stop():
    """The user tapped "Stop": ends the breathing guide."""
    if badge is not None:
        threading.Thread(target=badge.stop, daemon=True).start()
    return {"ok": True}


@app.post("/api/day")
def day(sleep_hours: float = Body(None), date: str = Body(None)):
    """Morning check-in: hours slept (optional). Used as context and for possible patterns."""
    return coach.log_day(date or datetime.now().date().isoformat(), sleep_hours=sleep_hours)


@app.get("/api/meds")
def meds_due():
    today = datetime.now().date().isoformat()
    confirmed = set(coach.store.days().get(today, {}).get("doses", []))
    return {"due": meds.due(datetime.now(), confirmed), "times": meds.times}


@app.post("/api/meds/taken")
def meds_taken(dose: str = Body(..., embed=True)):
    """The user tapped "Taken" for a dose time like "08:00"."""
    now = datetime.now()
    today = now.date().isoformat()
    doses = sorted(set(coach.store.days().get(today, {}).get("doses", [])) | {dose})
    coach.store.update_day(today, doses=doses)
    coach.log_day(today, meds_taken=meds.day_status(now, set(doses)))
    return {"ok": True, "doses": doses}


@app.delete("/api/my-data")
def delete_my_data():
    """Settings > Delete my data: erases the episode log, daily entries, the learned model, and the voiceprint."""
    coach.delete_everything()
    own_voice.forget()
    return {"ok": True}


# ---- own-voice setup (Settings > "Teach Vera my voice") ----
@app.post("/api/voice/enroll")
async def voice_enroll(audio: UploadFile = File(...)):
    """~20 s of the user reading aloud (16 kHz WAV). Keeps only the 192-number voiceprint, never the audio."""
    data = await audio.read()
    try:
        info = own_voice.enroll(data)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        raise HTTPException(status_code=400, detail="couldn't read that recording (send 16 kHz WAV)")
    finally:
        del data
    return {"ok": True, **info}


@app.get("/api/voice")
def voice_status():
    return {"enrolled": own_voice.enrolled}


@app.delete("/api/voice")
def voice_forget():
    own_voice.forget()
    return {"ok": True}


# ---- sharing: off until the user turns it on; the user can always preview what would be shared ----
SUPPORT_TOKEN = os.environ.get("SUPPORT_TOKEN", "")


@app.get("/api/sharing")
def get_sharing():
    return coach.sharing()


@app.put("/api/sharing")
def put_sharing(clinician: bool = Body(None), support_person: bool = Body(None)):
    return coach.set_sharing(clinician=clinician, support_person=support_person)


@app.get("/api/summary")
def preview_summary(audience: str = "clinician"):
    """The user's preview: exactly what the clinician or support person would see."""
    if audience not in ("clinician", "support"):
        raise HTTPException(status_code=400, detail="audience is clinician or support")
    return coach.summary(audience)


def require_shared(who):
    if not coach.sharing()[who]:
        raise HTTPException(status_code=403, detail="the user hasn't chosen to share this")


@app.get("/api/support/summary")
def support_summary(x_support_token: str = Header(None)):
    if not SUPPORT_TOKEN or x_support_token != SUPPORT_TOKEN:
        raise HTTPException(status_code=403, detail="support token required")
    require_shared("support_person")
    return coach.summary("support")


# ---- clinician ----
@app.get("/api/clinician/summary")
def clinician_summary(x_clinician_token: str = Header(None)):
    require_clinician(x_clinician_token)
    require_shared("clinician")
    return coach.summary("clinician")


@app.get("/api/clinician/insights")
def insights(x_clinician_token: str = Header(None)):
    require_clinician(x_clinician_token)
    require_shared("clinician")
    return coach.insights()


@app.get("/api/clinician/toolkit")
def toolkit(x_clinician_token: str = Header(None)):
    require_clinician(x_clinician_token)
    return {"strategies": coach.toolkit.to_list()}


@app.put("/api/clinician/toolkit/{strategy_id}")
def approve(strategy_id: str, approved: bool = Body(..., embed=True), x_clinician_token: str = Header(None)):
    require_clinician(x_clinician_token)
    if strategy_id not in coach.toolkit.strategies:
        raise HTTPException(status_code=404, detail="unknown strategy")
    coach.set_approved(strategy_id, approved)
    return {"ok": True, "strategy": strategy_id, "approved": approved}
