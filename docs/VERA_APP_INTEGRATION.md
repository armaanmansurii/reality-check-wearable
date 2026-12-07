# Connecting Hamza's Vera app to the ML models and the badge

For Hamza (and his coding agent). His app: github.com/HamzaLovesCoding/Vera. This repo: the models, the ML service and the badge programs.

**Short version:** his backend needs no code changes. Set `USE_MOCK_ML=false`, run `ml_service.py` from this repo on port 9000, and the app gets our models instead of the mocks. The badge gets `badge/vera_ble.py`, which follows his Bluetooth spec.

Tested on Dec 5: his backend (unchanged, all 72 tests passing), in real-ML mode, called our service for all six endpoints through his own routes: check-in audio + photo, silence, quick-log transcribe, journal extract (risk case), and clinician insights for all four seeded patients. Every response passed his pydantic validation and his language check. Those runs used stand-in models (`USE_FAKE_MODELS=1`), so they test the wiring, not accuracy. The real models are the same ones in `research/RESULTS.md`.

---

## 1. The pipeline

```
 Badge (Pi Zero 2 W)                    Phone (Hamza's Expo app)            His backend (FastAPI :8000)        ML service (this repo, :9000)
 ───────────────────                    ────────────────────────            ───────────────────────────        ─────────────────────────────
 button ── BLE gesture event ─────────▶ badge/ble.ts → actions.ts
 motor  ◀─ BLE haptic command ───────── (1/2/3 pulses after a check)
 camera + mic ── Wi-Fi (optional) ────▶ badgeMedia.ts (or phone mic/cam)
                                        WAV + JPEG ── /checkins/analyze ──▶ ml_client.py ── /v1/analyze_audio ──────▶ Silero VAD + AST + Whisper
                                                                                         ── /v1/analyze_context ────▶ word rules (+ optional zero-shot)
                                                                                         ── /v1/analyze_vision ─────▶ YOLO11s + BLIP second opinion
                                        quick log ── /journal/transcribe ─▶              ── /v1/transcribe_reflection ▶ Whisper
                                        text ─────── /journal/extract ────▶              ── /v1/extract_journal ────▶ keyword rules (his vocabulary)
                         dashboard ─── /clinician/.../insights ──────────▶              ── /v1/get_insights ───────▶ strict pattern finder + theme shifts
```

The laptop runs both servers. The phone only talks to his backend.

## 2. Setup

### Laptop: ML service (this repo)
```bash
git clone https://github.com/armaanmansurii/reality-check-wearable && cd reality-check-wearable
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[models,server]"
brew install ffmpeg
python scripts/check_setup.py          # prints OK / FALLBACK for every model
ML_API_KEY=pick-a-secret uvicorn ml_service:app --port 9000
```
The service loads and runs every model once **before** it accepts requests, then logs one timed request per endpoint (`ready after N s; first-request times (ms): ...`). Start his backend's check-ins only after that line; `curl localhost:9000/health` shows `"ready": true` and the same timings. `WARMUP=0` turns this off. To test the wiring without downloading models: `USE_FAKE_MODELS=1 uvicorn ml_service:app --port 9000`. Health check: `curl localhost:9000/health` (lists any model that failed to load).

### Laptop: his backend
In `backend/.env`:
```
USE_MOCK_ML=false
ML_BASE_URL=http://localhost:9000
ML_API_KEY=pick-a-secret        # same value as above
ML_TIMEOUT_SECONDS=30
```
Restart his backend. Nothing else changes. To go back to mocks for a demo, set `USE_MOCK_ML=true`.

### Badge (Raspberry Pi Zero 2 W)
1. Do the setup at the top of `badge/badge_server.py` (camera, mic, motor).
2. Wire the button: one leg to pin 11 (GPIO 17), the other to pin 9 (GND). Any small tactile button works.
3. `pip install bless --break-system-packages`, then in `sudo bluetoothctl`: `power on`, `agent NoInputNoOutput`, `default-agent`, `pairable on`.
4. Run `BADGE_TOKEN=pick-a-long-secret python3 vera_ble.py` (add `--ble-only` for button + motor without camera/mic).
5. Test with nRF Connect before the app: connect to "Vera Badge", enable notifications on `7e5a0002`, press the button.

Send `BADGE_TOKEN` privately, not in the group chat.

## 3. What each endpoint does, and its limits

| Endpoint | Models | Honest limits |
|---|---|---|
| `analyze_audio` | Silero VAD finds speech; AST tells TV and music from a person; ECAPA voiceprint spots the wearer if a voiceprint is enrolled; Whisper writes the exact words | Never returns `phone_speaker` or `next_room`: nothing here can tell those apart yet. If AST isn't installed, speech comes back `unknown` with confidence 0.45, so the app says "not sure" instead of guessing between a person and a TV. The speech detector was 95% correct on held-out real recordings (RESULTS.md section 5); the TV/music layer hasn't been scored on real data yet |
| `analyze_context` | Word rules for threatening and unfriendly words; `ZERO_SHOT=1` adds a small text model | A transcript can't show who words were for, so any sentence with "you" gets `directed_at_user: "unclear"`. Threat words give `possible`, insults give `unclear`, never `none`. The readings are fixed sentences that pass the language rule |
| `analyze_vision` | YOLO11s objects and people, with the person-on-a-screen check; BLIP asks "is there a person?" as the second model | `models_agree` is false when YOLO and BLIP disagree about people, which caps confidence below 0.5 (the app shows "Not sure"). Too-dark photos say so. Objects use plain names ("TV", "plant") |
| `transcribe_reflection` | Whisper (`WHISPER_MODEL`, default `base`) | Accepts WAV directly; other formats need ffmpeg |
| `extract_journal` | Keyword rules using exactly the theme and trigger labels from his mocks, so charts keep grouping | The risk list is wider than the mock's (adds "want to die", "don't want to wake up", "voice telling me to hurt...") and errs toward flagging. Rules, not a model: they miss unusual phrasing, so the 988 button must stay visible everywhere, not only after a flag |
| `get_insights` | The same personal-pattern finder as the rest of Vera (Fisher test + FDR + must appear in both halves of the data); theme shifts the same way as his mock | **Gives fewer flags than his mock, on purpose.** See below |

**Why the dashboard will show fewer flags.** His mock flags "more episodes after short sleep" for Alex, Jordan and Sam. On those 60 days the real gap isn't strong enough to rule out chance (p = 0.11, 0.15 and 0.62; Sam's rates are identical). Our CrossCheck and simulation work showed that a real personal pattern usually takes months of data, so the service only flags one that passes the test and shows up in both halves. Theme shifts, top triggers and the distress change still appear. For the demo, either seed a stronger or longer sleep pattern (about 120 days) or say on stage that Vera waits for enough data before flagging anything.

**Privacy.** The service stores nothing and logs only an endpoint name and error type on failure. Bad media gets 422, a missing model 503, and his backend shows "Vera couldn't check right now" for both.

## 4. The badge's Bluetooth side

`badge/vera_ble.py` follows `docs/BADGE_BLE_SPEC.md` from his repo: same UUIDs, 8-byte button events (matches his example bytes exactly), all six haptic presets plus the custom form with clamping, the status flags, and the battery service. Gesture timing matches his simulator: long press at 2 s, taps within 400 ms, triple fires immediately. It buzzes once on every gesture, as his spec says. Ten tests cover the timing, bytes and haptics.

One addition: a **Media URL** characteristic (`7e5a0007-...`, read) with the badge's Wi-Fi address. The badge's camera frame and last 15 s of sound are served there over Wi-Fi (Bluetooth is too slow: 15 s of audio is about 480 KB). `integrations/vera-app/badgeMedia.ts` is an optional drop-in for his app that reads it and falls back to the phone's mic and camera. It needs `NSLocalNetworkUsageDescription` in `app.json`. It hasn't been type-checked against his app yet.

**Not tested on hardware yet:** the Bluetooth glue (bless library on BlueZ), pairing and encryption, and the media helper. The battery level is a fixed number because the Pi has no battery gauge.

## 5. Decisions for the team

1. **The coping coach isn't in his app yet.** Our Check → Calm → Cope flow (breathing on the badge, one approved strategy, "did it help?" ratings training the recommender validated on HeartSteps) has no screen or endpoint in his app. His before/after distress ratings are close to our "did it help?" signal. If we want it, the next step is two new endpoints (`suggest_coping`, `rate_coping`) plus one screen after a check-in. That's the part of the pitch with real-data results.
2. **The check answer.** His app always shows what the sensors picked up. After Judy's critique we made that optional and off by default in our server. His app's wording follows the "report, don't judge" rule, which helps, but the team should decide this once for both.
3. **Hosting.** Both servers run on the laptop for the demo. If his backend moves to the cloud, the ML service needs a tunnel (cloudflared) with `ML_API_KEY` set.

## 6. Follow-ups from the first real test (Dec 6)

| Report | What changed |
|---|---|
| First `analyze_vision` took over 30 s | Every model now loads **and runs once** at startup (PyTorch does most of its setup on the first inference, not at load). The startup log and `/health` show real first-request times on your laptop, so check them against the 3 s goal there. |
| `phone_speaker` / `next_room` never returned; `directed_at_user` always `unclear` | Not supported yet, and we're not adding a guess. `directed_at_user` is `no` when the words address no one and aren't hostile ("the bus is late again"); anything with "you" stays `unclear`; `yes` is never returned. `integrations/vera-app/ML_CONTRACT.patch` documents this in his contract (`git apply` it in his repo). |
| Quiet far-field speech missed | Tested (RESULTS.md section 8): quiet, echoey speech at RMS 0.008–0.015 is detected 100% with current settings, and lowering the thresholds only adds false alarms. **Settings unchanged.** Run `python scripts/diagnose_audio.py clip.wav` on the clip that failed: it prints the speech score second by second and flags audio that looks slowed down. Also listen to it. |
| Screen classifier and own-voice show FALLBACK | The screen classifier isn't used by `ml_service` at all (it uses YOLO's screen check + BLIP), so it doesn't matter for the app. Own-voice does: without it, the wearer's own talking is reported as someone nearby. Enroll the demo wearer with `scripts/enroll_voice.py` (20 s recording, about a minute total, needs `pip install -e ".[voice]"`). |
| `.venv` not ignored | Added `.venv/`, `venv/` and `.env` to `.gitignore`. |

## 7. Access

This repo is private. Armaan needs to add Hamza as a collaborator (GitHub → Settings → Collaborators) before step 2 works. Nothing was pushed to Hamza's repo; the drop-in file in `integrations/vera-app/` is his to copy in or not.
