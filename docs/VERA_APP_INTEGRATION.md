# Connecting Hamza's Vera app to the ML models and the badge

For Hamza (and his coding agent). His app: github.com/HamzaLovesCoding/Vera. This repo: the models, the ML service and the badge programs.

**Short version:** his backend needs no code changes. Set `USE_MOCK_ML=false`, run `ml_service.py` from this repo on port 9000, and the app gets our models instead of the mocks. The badge gets `badge/vera_ble.py`, which follows his Bluetooth spec.

Tested on Dec 5: his backend (unchanged, all 72 tests passing), in real-ML mode, called our service for all six endpoints through his own routes: check-in audio + photo, silence, quick-log transcribe, journal extract (risk case), and clinician insights for all four seeded patients. Every response passed his pydantic validation and his language check. Those runs used stand-in models (`USE_FAKE_MODELS=1`), so they test the wiring, not accuracy. The real models are the same ones in `research/RESULTS.md`.

**Update, Dec 6 (branch `vera-integration`).** His app now uses the coach, the badge camera and mic, breathing on the motor and voice enrollment. That needed four new endpoints here (`suggest_coping`, `rate_coping`, `enroll_voice`, `coping_strategies`), a `voiceprint` field on `analyze_audio`, coping data in `get_insights`, a model warm-up at startup, and badge changes (breathing and stop commands, a media token, a fake mode for laptops, Pi setup files). Tested end to end on a Mac with the **real** models (not `USE_FAKE_MODELS`): a press on his on-screen badge fetched sound and a photo from `badge_server.py` in fake mode, Whisper and YOLO answered, the coach suggested a strategy, breathing ran, and the "helped" rating trained the model through `rate_coping`. Not tested: ECAPA (no internet to download it on that run), Bluetooth and the Pi itself.

---

## 1. The pipeline

```
 Badge (Pi Zero 2 W)                    Phone (Hamza's Expo app)            His backend (FastAPI :8000)        ML service (this repo, :9000)
 ───────────────────                    ────────────────────────            ───────────────────────────        ─────────────────────────────
 button ── BLE gesture event ─────────▶ badge/ble.ts → actions.ts
 motor  ◀─ BLE haptic command ───────── (pulses after a check; FE = breathing, 00 = stop)
 camera + mic ── Wi-Fi + token ───────▶ badgeMedia.ts (or phone mic/cam)
                                        WAV + JPEG ── /checkins/analyze ──▶ ml_client.py ── /v1/analyze_audio ──────▶ Silero VAD + AST + Whisper (+ ECAPA if a voiceprint is sent)
                                                                                         ── /v1/analyze_context ────▶ word rules (+ optional zero-shot)
                                                                                         ── /v1/analyze_vision ─────▶ YOLO11s + BLIP second opinion
                                        after results ── /coping/suggest ─▶              ── /v1/suggest_coping ─────▶ LinearThompson (model sent in, sent back)
                                        "did it help?" ── /checkins ──────▶              ── /v1/rate_coping ────────▶ same, one update
                                        read aloud 12 s ── /voice/enroll ─▶              ── /v1/enroll_voice ───────▶ ECAPA → 192 numbers
                                        quick log ── /journal/transcribe ─▶              ── /v1/transcribe_reflection ▶ Whisper (only if the phone hasn't downloaded its own Whisper)
                                        reflection text: fields worked out on the phone (copy of extract_journal), saved end-to-end encrypted
                         dashboard ─── /clinician/.../insights ──────────▶              ── /v1/get_insights ───────▶ strict pattern finder + theme shifts + what helped
                         dashboard ─── /clinician/.../toolkit ───────────▶ (his DB: which strategies the clinician approved)
```

The laptop runs both servers. The phone only talks to his backend. **This service still stores nothing.** Vera's database keeps each patient's coach data and voiceprint, encrypted, and sends them with each request. For the coach, what's saved is numbers, strategy ids and ratings only: no sound, photos, transcripts or journal text.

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
`/health` returns `{ok, ready, warming, fake, missing, warm_seconds, first_request_ms}`. Start the demo once `ready` is true. Offline (no internet), start the service with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` so it uses the cached models instead of waiting on Hugging Face; anything never downloaded shows up in `missing`.
Restart his backend. Nothing else changes. To go back to mocks for a demo, set `USE_MOCK_ML=true`.

### Badge (Raspberry Pi Zero 2 W)
Parts, wiring and SD card setup are in **[HARDWARE.md](HARDWARE.md)**. Short version: wire the button to pins 22/20 and the motor to pins 4/6/16, then on the Pi run `bash badge/setup_pi.sh` and reboot. It installs everything, makes a random badge token in `/etc/vera-badge.env`, and starts `vera-badge.service` and the pairing agent at boot. The phone reads the token and the media key over bonded Bluetooth (`7e5a0008`, `7e5a0009`), so nobody copies them by hand.

### Laptop: a pretend badge (no Pi needed)
```bash
BADGE_FAKE=1 BADGE_TOKEN=pick-a-secret BADGE_MEDIA_KEY=$(openssl rand -hex 32) BADGE_FAKE_WAV=room.wav BADGE_FAKE_FRAME=frame.jpg \
  python badge/badge_server.py            # serves :8001; without the two files it uses the Mac's mic and a plain grey picture
```
In his app: Settings → Demo tools → Pretend badge, address `http://<laptop-ip>:8001` (or `http://localhost:8001` from the simulator), the same token, and the same key. A press on the on-screen badge then uses that sound and photo.

## 3. What each endpoint does, and its limits

| Endpoint | Models | Honest limits |
|---|---|---|
| `analyze_audio` | Silero VAD finds speech; AST tells TV and music from a person; ECAPA spots the wearer when his backend sends that person's `voiceprint` with the request; Whisper writes the exact words | Never returns `phone_speaker` or `next_room`: nothing here can tell those apart yet. If AST isn't installed, speech comes back `unknown` with confidence 0.45, so the app says "not sure" instead of guessing between a person and a TV. The speech detector was 95% correct on held-out real recordings (RESULTS.md section 5); the TV/music layer hasn't been scored on real data yet |
| `analyze_context` | Word rules for threatening and unfriendly words; `ZERO_SHOT=1` adds a small text model | A transcript can't show who words were for, so any sentence with "you" gets `directed_at_user: "unclear"`. Threat words give `possible`, insults give `unclear`, never `none`. The readings are fixed sentences that pass the language rule |
| `analyze_vision` | YOLO11s objects and people, with the person-on-a-screen check; BLIP asks "is there a person?" as the second model | `models_agree` is false when YOLO and BLIP disagree about people, which caps confidence below 0.5 (the app shows "Not sure"). Too-dark photos say so. Objects use plain names ("TV", "plant") |
| `transcribe_reflection` | Whisper (`WHISPER_MODEL`, default `small`) | Accepts WAV directly; other formats need ffmpeg |
| `extract_journal` | Keyword rules using exactly the theme and trigger labels from his mocks, so charts keep grouping | The risk list is wider than the mock's (adds "want to die", "don't want to wake up", "voice telling me to hurt...") and errs toward flagging. Rules, not a model: they miss unusual phrasing, so the 988 button must stay visible everywhere, not only after a flag. **His app now runs a TypeScript copy of these rules on the phone** (`mobile/src/journal/extract.ts`) so reflection text never leaves it unencrypted, and no longer calls this endpoint. If you change the rules here, the copy and its test cases (`mobile/scripts/extract-cases.json`) need the same change |
| `get_insights` | The same personal-pattern finder as the rest of Vera (Fisher test + FDR + must appear in both halves of the data); theme shifts the same way as his mock; `coping` lists each strategy's suggested / rated / help rate, plus "helps more when..." flags from `coach/summary.py` | **Gives fewer flags than his mock, on purpose.** See below |
| `coping_strategies` (GET) | None: each strategy id with when it can be used (`needs`) | His app keeps the wording (so his language check covers it); this returns no text |
| `suggest_coping` | LinearThompson from `reality_check/coach/`, the recommender validated on HeartSteps | Stateless: his backend sends the person's model (or `null` for a new person) and the approved list, and gets back `{strategy, propensity, x, model, breathing}`. `strategy` is `null` when nothing approved fits (reach out and postpone only in the daytime, music only with earbuds, check reminder only when no one else is around). His app sends `at_home` and `noisy` as false for now |
| `rate_coping` | Same model, one update | Takes the `x` that `suggest_coping` returned plus `helped` / `a_little` / `no`. Returns the new model; his backend stores it encrypted |
| `enroll_voice` | ECAPA (speechbrain) | Needs at least 8 s of speech, else 422. Returns `{voiceprint: [192 numbers], windows, consistency}`; nothing kept here. 503 if speechbrain or the model is missing |

**Why the dashboard will show fewer flags.** His mock flags "more episodes after short sleep" for Alex, Jordan and Sam. On those 60 days the real gap isn't strong enough to rule out chance (p = 0.11, 0.15 and 0.62; Sam's rates are identical). Our CrossCheck and simulation work showed that a real personal pattern usually takes months of data, so the service only flags one that passes the test and shows up in both halves. Theme shifts, top triggers and the distress change still appear. For the demo, either seed a stronger or longer sleep pattern (about 120 days) or say on stage that Vera waits for enough data before flagging anything.

**Dec 22 (branch `demo-night`).** In his app breathing now comes right after the results, then one idea, then "Did that help?". His backend always sends `earbuds` and `check_shown` as false and leaves out `postpone`, so `music`, `check_reminder` and `postpone` are never suggested. A per-patient coach folder on this machine was considered and not built: his database already keeps each person's model apart, encrypted, and deletes it with the account.

**Privacy.** The service stores nothing and logs only an endpoint name and error type on failure. Bad media gets 422, a missing model 503, and his backend shows "Vera couldn't check right now" for both.

## 4. The badge's Bluetooth side

`badge/vera_ble.py` follows `docs/BADGE_BLE_SPEC.md` from his repo: same UUIDs, 8-byte button events (matches his example bytes exactly), all six haptic presets plus the custom form with clamping, the status flags, and the battery service. Gesture timing matches his simulator: long press at 2 s, taps within 400 ms, triple fires immediately. It buzzes once on every gesture, as his spec says. Ten tests cover the timing, bytes and haptics.

Additions beyond his first spec (his `docs/BADGE_BLE_SPEC.md` is updated to match):
- **Media URL** (`7e5a0007-...`, read): the badge's Wi-Fi address. The camera frame and last 15 s of sound are served there (Bluetooth is too slow: 15 s of audio is about 480 KB).
- **Media Token** (`7e5a0008-...`, encrypted read): the `BADGE_TOKEN` that `/frame` and `/room_audio` check. Only a bonded phone can read it, so nobody types the token in.
- **Media Key** (`7e5a0009-...`, encrypted read): 32 bytes. `/frame` and `/room_audio` are encrypted with it (XChaCha20-Poly1305, 24-byte nonce first, additional data `vera-badge|frame` / `vera-badge|room_audio`). It never crosses the Wi-Fi, so a sniffed token gets only ciphertext. `BadgeClient` (this repo's laptop app) takes it as `BADGE_MEDIA_KEY`. Without `BADGE_MEDIA_KEY`, `badge_server.py` makes a random one per start (fake mode prints it for his app's pretend badge setting).
- **Breathing** on Haptic Command (since Dec 22 his app sends `FF 05 14 14` at 0 s and 2 s of each in-breath instead, so nothing buzzes on the out-breath; the badge plays both): `FE <inhale> <exhale> <cycles>`, times in 100 ms (default `FE 28 3C 06` = 4 s in, 6 s out, 6 breaths). **Stop:** `00` ends whatever is playing.

`integrations/vera-app/badgeMedia.ts` was adapted into his app as `mobile/src/badge/badgeMedia.ts` (type-checked, 4 s timeout, falls back to the phone's mic and camera). A badge photo on press is a setting in his app, off by default.

**Not tested on hardware yet:** the Bluetooth glue (bless library on BlueZ), pairing and encryption, the token read, and the real camera and mic. The battery level is a fixed number unless the X306 turns out to report one (question 7 below).

## 5. Decisions for the team

1. **The coping coach is in his app now, without stored state here.** After a check-in his app suggests one clinician-approved strategy (Try / Not now), breathing plays on screen and on the badge motor, and "Did that help?" trains that person's model. Clinicians turn strategies on and off from the dashboard, which also shows what helped. `coach/coach.py` writing `model.json` would have meant one model for everyone and data stored on the ML host, so `coach/service.py` passes the model in and out instead. Open questions are in the PR for this branch.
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

This repo is private. Armaan needs to add Hamza as a collaborator (GitHub → Settings → Collaborators) before step 2 works. The drop-in file in `integrations/vera-app/` is now in his app; the original stays here for reference.
