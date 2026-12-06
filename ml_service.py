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
    WHISPER_MODEL=base   Whisper size (tiny/base/small)
    ML_WARMUP=0          don't load the models at startup (they then load on first use, which can take 30+ s)

Beyond the six analysis endpoints, the coach and voice endpoints keep no state either: the app sends each
user's coping model and voiceprint with the request and saves what comes back (see reality_check/coach/service.py).

Nothing is stored or logged: requests are processed in memory and dropped. Only the endpoint name and the
error type are logged when something fails.
"""
import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from reality_check import vera_contract as vc
from reality_check.coach import service as coach
from reality_check.config import Settings

log = logging.getLogger("vera.ml_service")
FAKE = os.environ.get("USE_FAKE_MODELS") == "1"
API_KEY = os.environ.get("ML_API_KEY", "")
DATA_DIR = Path(os.environ.get("VERA_DATA_DIR", Path.home() / ".vera")).expanduser()
SETTINGS = Settings()

WARMUP = os.environ.get("ML_WARMUP", "1") != "0"
WARM_MODELS = ["vad", "tagger", "whisper", "detector", "blip", "ecapa"]


class Models:
    """Each model loads on first use; one that can't load is recorded as missing instead of crashing."""

    def __init__(self):
        self._lock = threading.RLock()    # re-entrant: one loader may ask for another model
        self._loaded = {}
        self.missing = {}
        self.warming = False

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
        return Transcriber(os.environ.get("WHISPER_MODEL", "base"))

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


def warm_up():
    """Loads every model and runs one tiny check, so the app's first real request is fast."""
    MODELS.warming = True
    try:
        for name in WARM_MODELS:
            MODELS.get(name, required=False)
        try:
            import io as _io
            from PIL import Image
            buf = _io.BytesIO()
            Image.new("RGB", (64, 48), (128, 128, 128)).save(buf, "JPEG")
            vc.analyze_vision(buf.getvalue(), MODELS.get("detector", required=False),
                              MODELS.get("blip", required=False), SETTINGS)
        except Exception as e:
            log.warning("warm-up check failed: %s", type(e).__name__)
    finally:
        MODELS.warming = False


@asynccontextmanager
async def lifespan(app):
    if WARMUP:
        threading.Thread(target=warm_up, daemon=True).start()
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
    return {"ok": True, "fake": FAKE, "warming": MODELS.warming, "missing": sorted(MODELS.missing)}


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
