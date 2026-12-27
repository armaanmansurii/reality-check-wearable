"""Vera ML service for Hamza's app (github.com/HamzaLovesCoding/Vera). Serves the six endpoints in his
docs/ML_CONTRACT.md, so his backend switches from mocks to our models by changing two settings:

    backend/.env:   USE_MOCK_ML=false
                    ML_BASE_URL=http://localhost:9000
                    ML_API_KEY=<same value as below, optional>

Run (laptop, from this folder):
    pip install -e ".[models,server]"            # brew install ffmpeg too (Whisper needs it)
    ML_API_KEY=some-secret uvicorn ml_service:app --port 9000
    USE_FAKE_MODELS=1 uvicorn ml_service:app --port 9000     # no models: stand-ins, for wiring tests

Optional:
    ZERO_SHOT=1          also run a small zero-shot text model for analyze_context (on top of the word rules)
    VERA_DATA_DIR=...    where a single-user voiceprint lives (voiceprint.json). The Vera app sends each user's
                         voiceprint with the request instead, so this is only a fallback.
    WHISPER_MODEL=small  Whisper size (tiny/base/small). Small is the default: fewer wrong words in echoey rooms
    WARMUP=0             (or ML_WARMUP=0) skip loading and warming every model at startup (on by default: the service only
                         starts answering once every model has run once, so no request pays the cold start)

Beyond the six analysis endpoints, the coach and voice endpoints keep no state either: the app sends each
user's coping model and voiceprint with the request and saves what comes back (see reality_check/coach/service.py).

Nothing is stored or logged: requests are processed in memory and dropped. Only the endpoint name and the
error type are logged when something fails.
"""
import io
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

os.environ["YOLO_AUTOINSTALL"] = "false"   # never pip install anything while answering a request (see detector.py)

import numpy as np

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from reality_check import vera_contract as vc
from reality_check.coach import service as coach
from reality_check.config import Settings

log = logging.getLogger("vera.ml_service")
if not log.handlers:          # uvicorn only sets up its own loggers; show ours too (no request data is ever logged)
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("vera-ml: %(message)s"))
    log.addHandler(_h)
    log.setLevel(logging.INFO)
FAKE = os.environ.get("USE_FAKE_MODELS") == "1"
API_KEY = os.environ.get("ML_API_KEY", "")
DATA_DIR = Path(os.environ.get("VERA_DATA_DIR", Path.home() / ".vera")).expanduser()
SETTINGS = Settings()

WARMUP = os.environ.get("WARMUP", "1") != "0" and os.environ.get("ML_WARMUP", "1") != "0"
STATUS = {"ready": False, "warm_seconds": None, "first_request_ms": {}}


class Models:
    """Each model loads on first use; one that can't load is recorded as missing instead of crashing."""

    def __init__(self):
        self._lock = threading.RLock()    # re-entrant: one loader may ask for another model
        self._loaded = {}
        self.missing = {}

    def get(self, name, required=True):
        with self._lock:
            if name not in self._loaded and name not in self.missing:
                try:
                    self._loaded[name] = getattr(self, "_load_" + name)()
                except Exception as e:
                    self.missing[name] = f"{type(e).__name__}: {e}"[:200]
                    log.warning("model %s unavailable: %s", name, type(e).__name__)
            m = self._loaded.get(name)
        if m is None and required:
            raise HTTPException(503, f"{name} model unavailable")
        return m

    def _load_vad(self):
        if FAKE:
            from reality_check.fakes import FakeVAD
            return FakeVAD()
        from reality_check.sound import SileroVAD
        return SileroVAD()

    def _load_tagger(self):
        if FAKE:
            return None
        from reality_check.sound import ASTTagger
        return ASTTagger()

    def _load_whisper(self):
        if FAKE:
            from reality_check.fakes import FakeTranscriber
            return FakeTranscriber("Do you want to grab lunch after this?")
        from reality_check.speech import Transcriber
        return Transcriber(os.environ.get("WHISPER_MODEL", "small"))

    def _load_detector(self):
        if FAKE:
            from reality_check.fakes import FakeObjectDetector
            return FakeObjectDetector()
        from reality_check.detector import PeopleScreenDetector
        s = SETTINGS
        return PeopleScreenDetector(s.yolo_weights, s.detect_confidence, s.screen_overlap)

    def _load_blip(self):
        if FAKE:
            from reality_check.fakes import FakeVision
            return FakeVision(p=0.1)
        from reality_check.vision import load_vision_model
        return load_vision_model(SETTINGS.vision_model)

    def _load_ecapa(self):
        """Speaker model for own-voice matching. Needs `pip install speechbrain` (the `voice` extra)."""
        if FAKE:
            from reality_check.fakes import FakeEmbedder
            return FakeEmbedder()
        from reality_check.voiceprint import ECAPAEmbedder
        return ECAPAEmbedder()

    def _load_own_voice(self):
        """Single-user fallback: a voiceprint.json on this machine. Used only when the request has none."""
        path = DATA_DIR / "voiceprint.json"
        if FAKE or not path.exists():
            return None
        embedder = self.get("ecapa", required=False)
        if embedder is None:
            return None          # no speaker model: skip own-voice matching instead of failing the request
        from reality_check.voiceprint import OwnVoice
        ov = OwnVoice(path, embedder=embedder, threshold=SETTINGS.own_voice_similarity)
        return ov if ov.enrolled else None

    def _load_zero_shot(self):
        if os.environ.get("ZERO_SHOT") != "1" or FAKE:
            return None
        return vc.ZeroShot()


MODELS = Models()
MODEL_NAMES = ["vad", "tagger", "whisper", "detector", "blip", "ecapa", "own_voice", "zero_shot"]


def warm_up():
    """Loads every model and runs each once, then times one realistic request per endpoint.
    PyTorch and ONNX do most of their one-off setup on the first inference, not at load time,
    which is why the first analyze_vision call used to take over 30 s."""
    from PIL import Image
    from reality_check.sound import to_wav_bytes
    t0 = time.perf_counter()
    rng = np.random.default_rng(0)
    noise = (rng.normal(size=15 * vc.SR) * 0.01).astype(np.float32)          # a quiet 15 s clip, like the app's
    wav = to_wav_bytes(noise)
    buf = io.BytesIO()
    Image.fromarray((rng.random((480, 640, 3)) * 255).astype(np.uint8)).save(buf, "JPEG")
    jpeg = buf.getvalue()
    image = Image.open(io.BytesIO(jpeg)).convert("RGB")
    runs = {"vad": lambda m: m.frame_probs(noise[:vc.SR]),
            "tagger": lambda m: m.scores(noise[:vc.SR]),
            "whisper": lambda m: m.transcribe(to_wav_bytes(noise[:vc.SR])),
            "detector": lambda m: m.detect(image),
            "blip": lambda m: m.p_yes(image, vc.PERSON_QUESTION),
            "zero_shot": lambda m: m.p_hostile("see you later")}
    for name in MODEL_NAMES:
        t = time.perf_counter()
        m = MODELS.get(name, required=False)
        if m is not None and name in runs:
            try:
                runs[name](m)
            except Exception as e:
                MODELS.missing[name] = f"warm-up failed: {type(e).__name__}"
                log.warning("model %s failed its warm-up run: %s", name, type(e).__name__)
        log.info("warm %-9s %5.1f s%s", name, time.perf_counter() - t, "" if m is not None else " (not loaded)")

    timings = {}
    calls = {"analyze_audio": lambda: vc.analyze_audio(wav, "audio/wav", MODELS.get("vad"),
                                                       MODELS.get("tagger", False), MODELS.get("whisper", False),
                                                       MODELS.get("own_voice", False), SETTINGS),
             "analyze_vision": lambda: vc.analyze_vision(jpeg, MODELS.get("detector"), MODELS.get("blip", False),
                                                         SETTINGS),
             "transcribe_15s": lambda: MODELS.get("whisper").transcribe(wav)}
    for name, call in calls.items():
        t = time.perf_counter()
        try:
            call()
            timings[name] = round((time.perf_counter() - t) * 1000)
        except Exception as e:
            timings[name] = f"failed: {type(e).__name__}"
    STATUS.update(ready=True, warm_seconds=round(time.perf_counter() - t0, 1), first_request_ms=timings)
    log.info("ready after %.1f s; first-request times (ms): %s", STATUS["warm_seconds"], timings)


@asynccontextmanager
async def lifespan(app):
    if WARMUP:
        warm_up()      # blocks startup on purpose: the backend gets "connection refused", not a 30 s timeout
    else:
        STATUS["ready"] = True
    yield


app = FastAPI(title="Vera ML service", docs_url="/docs" if FAKE else None, redoc_url=None, lifespan=lifespan)


def check_key(authorization):
    if API_KEY and authorization != f"Bearer {API_KEY}":
        raise HTTPException(401, "bad or missing key")


async def body(request):
    try:
        data = await request.json()
    except Exception:
        raise HTTPException(422, "body must be JSON")
    if not isinstance(data, dict):
        raise HTTPException(422, "body must be a JSON object")
    return data


def field(data, name):
    v = data.get(name)
    if not isinstance(v, str):
        raise HTTPException(422, f"missing {name}")
    return v


@app.exception_handler(vc.BadInput)
async def bad_input(request, exc):
    log.info("bad input on %s: %s", request.url.path, exc)
    return JSONResponse({"detail": str(exc)}, status_code=422)


@app.exception_handler(coach.BadRequest)
async def bad_request(request, exc):
    log.info("bad request on %s: %s", request.url.path, exc)
    return JSONResponse({"detail": str(exc)}, status_code=422)


@app.get("/health")
def health():
    return {"ok": True, "ready": STATUS["ready"], "warming": not STATUS["ready"], "fake": FAKE,
            "missing": sorted(MODELS.missing), "warm_seconds": STATUS["warm_seconds"],
            "first_request_ms": STATUS["first_request_ms"]}


def own_voice_for(d):
    """The user's voiceprint from the request, or the single-user file, or None."""
    vp = d.get("voiceprint")
    if vp is None:
        return MODELS.get("own_voice", required=False)
    if not isinstance(vp, list) or not 2 <= len(vp) <= 1024 or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in vp):
        raise HTTPException(422, "voiceprint must be a list of numbers")
    embedder = MODELS.get("ecapa", required=False)
    if embedder is None:
        return None              # can't compare voices right now: everything counts as other speech (safe side)
    from reality_check.voiceprint import OwnVoice
    return OwnVoice.from_vector(vp, embedder, threshold=SETTINGS.own_voice_similarity)


@app.post("/v1/analyze_audio")
async def analyze_audio(request: Request, authorization: str = Header(None)):
    check_key(authorization)
    d = await body(request)
    audio = vc.b64decode(field(d, "audio_b64"))
    return vc.analyze_audio(audio, d.get("mime_type", "audio/wav"), MODELS.get("vad"),
                            tagger=MODELS.get("tagger", required=False),
                            transcriber=MODELS.get("whisper", required=False),
                            own_voice=own_voice_for(d), settings=SETTINGS)


@app.post("/v1/analyze_context")
async def analyze_context(request: Request, authorization: str = Header(None)):
    check_key(authorization)
    d = await body(request)
    return vc.analyze_context(field(d, "transcript"), MODELS.get("zero_shot", required=False))


@app.post("/v1/analyze_vision")
async def analyze_vision(request: Request, authorization: str = Header(None)):
    check_key(authorization)
    d = await body(request)
    image = vc.b64decode(field(d, "image_b64"))
    return vc.analyze_vision(image, MODELS.get("detector"), MODELS.get("blip", required=False), SETTINGS)


@app.post("/v1/transcribe_reflection")
async def transcribe_reflection(request: Request, authorization: str = Header(None)):
    check_key(authorization)
    d = await body(request)
    audio = vc.b64decode(field(d, "audio_b64"))
    return vc.transcribe_reflection(audio, d.get("mime_type", "audio/wav"), MODELS.get("whisper"))


@app.post("/v1/extract_journal")
async def extract_journal(request: Request, authorization: str = Header(None)):
    check_key(authorization)
    d = await body(request)
    return vc.extract_journal(field(d, "text"))


@app.post("/v1/get_insights")
async def get_insights(request: Request, authorization: str = Header(None)):
    check_key(authorization)
    d = await body(request)
    data = d.get("data")
    if not isinstance(data, dict):
        raise HTTPException(422, "missing data")
    try:
        return vc.get_insights(data)
    except (KeyError, TypeError, ValueError):
        raise HTTPException(422, "data doesn't match the contract")


@app.post("/v1/enroll_voice")
async def enroll_voice(request: Request, authorization: str = Header(None)):
    """~10 s of the user reading aloud -> their voiceprint. Nothing is kept here: the app stores it."""
    check_key(authorization)
    d = await body(request)
    audio = vc.to_wav(vc.b64decode(field(d, "audio_b64")), d.get("mime_type", "audio/wav"))
    from reality_check.voiceprint import make_voiceprint
    try:
        vector, info = make_voiceprint(audio, MODELS.get("ecapa"))
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:
        raise vc.BadInput("couldn't read the audio") from e
    return {"voiceprint": [round(float(v), 6) for v in vector], **info}


@app.get("/v1/coping_strategies")
def coping_strategies(authorization: str = Header(None)):
    check_key(authorization)
    return {"strategies": coach.strategies()}


@app.post("/v1/suggest_coping")
async def suggest_coping(request: Request, authorization: str = Header(None)):
    check_key(authorization)
    d = await body(request)
    return coach.suggest(d.get("model"), d.get("approved"), d.get("context"))


@app.post("/v1/rate_coping")
async def rate_coping(request: Request, authorization: str = Header(None)):
    check_key(authorization)
    d = await body(request)
    return coach.rate(d.get("model"), d.get("strategy"), d.get("x"), d.get("rating"))
