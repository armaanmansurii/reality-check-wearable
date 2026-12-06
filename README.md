# Vera: shared AI code

Vera is a wearable for people who hear voices. **One press does three things in about 10 seconds:**

1. **Check:** camera and sound look for other people nearby or talking (no question needed).
2. **Calm:** the badge's motor guides slow breathing (pulses = breathe in, still = breathe out).
3. **Cope:** the phone suggests **one** clinician-approved strategy, chosen by a recommender that learns what helps *this* person in *this* situation from their "did it help?" taps.

The clinician sees which strategies are working and possible patterns, and approves or removes strategies.

One Python package, `reality_check`, used by **everyone**: the ML notebooks (to measure accuracy) and the app's server (to answer users). Nothing gets copied between them, so they can't drift apart.

```
reality_check/
  config.py     every setting (model choice, "can't tell" band, screen and distance thresholds)
  pipeline.py   RealityChecker.check(): the one function the app server calls
  logic.py      routing + decisions (screen check, distance check, confidence band)
  detector.py   YOLO people-and-screens check
  vision.py     BLIP and Qwen, both with p_yes(image, question)
  speech.py     Whisper speech-to-text (runs on the laptop)
  sound.py      sound check (audio lead fills this in; placeholder says "can't tell")
  crisis.py     crisis phrase list (runs before any answer)
  wording.py    the exact sentences the app shows (spoken only if voice is on)
  haptics.py    the vibration patterns + their meanings (the main way users get answers)
  images.py     opens JPEG, PNG, and iPhone HEIC the same way everywhere
  fakes.py      stand-in parts for tests and practice mode
  badge.py      laptop side of the badge connection (photo + sound, buzz, breathing guide)
  coach/        Calm + Cope + clinician insights:
    coach.py      Coach.start() after each check, Coach.rate() for "did it help?", Coach.insights()
    bandit.py     the coping recommender (contextual bandit, linear Thompson sampling)
    toolkit.py    the only strategies Vera may suggest; clinician turns each on or off
    context.py    time of day, at home, short sleep, check result -> numbers for the recommender
    insights.py   personal trigger finder (strict: patterns must repeat), for the clinician
    store.py      the personal log (never photos, audio, or transcripts) + delete everything
    meds.py       medication reminders with dose confirmation
    simulator.py  simulated voice-hearers for testing the recommender
server.py       the app's server (endpoints listed below)
ml_service.py   the six ML endpoints for Hamza's Vera app (see docs/VERA_APP_INTEGRATION.md)
research/       experiments on real datasets (HeartSteps, CrossCheck) + RESULTS.md
notebooks/      Colab notebooks (week4_vera_models.ipynb reruns every experiment)
badge/          runs ON the Raspberry Pi badge: badge_server.py (camera + 15 s sound memory, no AI),
                vera_ble.py (Bluetooth button + haptics for the Vera app)
integrations/   optional drop-in files for Hamza's app
app/            the app lead puts index.html here
tests/          run `pytest -q`; must pass before every merge
```

## Design rule: the user asks, the device never watches

The device checks **only when the user asks** (button press). It does not listen all the time, it never compares what the user says to what's around them on its own, and it never says "hallucinating". Reasons: it can't know what the user is experiencing, false alarms would hurt trust and could increase distress, an always-on camera and mic would record everyone nearby, and automatic symptom detection would make it a medical device. A hands-free wake phrase is fine later, because the user still chooses when to check.

## Ground rules (so nothing ever breaks between notebook and app)

1. **New AI code goes in `reality_check/`, not in a notebook.** Notebooks only import and measure.
2. **Settings live in `config.py`.** Change the "can't tell" band there, not in a notebook cell.
3. **Don't change the response fields** (`question_text`, `crisis`, `answer`, `source`, `spoken`, `reason`, `haptic`, `seconds`, `coach`) without telling the app lead. The tests check them.
4. **Run `pytest -q` before pushing.** (109 tests.) One test feeds the real Week 2 results back through the package and must match all 96 answers.

## Using it in a Colab notebook

```python
!git clone https://github.com/<team>/reality-check-wearable.git
%cd reality-check-wearable
!pip install -q -e ".[models]"

from reality_check import RealityChecker, Settings
checker = RealityChecker(Settings(vision_model="blip"))
result = checker.check_camera(image, "Is there a real person in the room?")   # for accuracy tests
```

## Running the app server on the laptop

```bash
pip install -e ".[models,server]"
brew install ffmpeg                      # Mac, for speech-to-text
uvicorn server:app --port 8000           # real models
USE_FAKE_MODELS=1 uvicorn server:app --port 8000   # practice mode, no models
ngrok http 8000                          # or: cloudflared tunnel --url http://localhost:8000
```

Open the tunnel's `https://` link on the phone. On a Mac, the models run on the laptop's Apple GPU automatically.

## How the three parts work together

| Part | Job |
| --- | --- |
| **Badge** (Raspberry Pi Zero 2 W) | Eyes, ears, and vibration: camera + last 15 s of room sound (kept in memory, sent only when the laptop asks) + a vibration motor the user feels |
| **Phone** (web page in `app/`) | The button, the answer on screen, optional voice through earbuds (off by default), the "Learn the buzzes" screen, and the crisis screen (call or text 988, call support person) |
| **Laptop** (`server.py`) | Runs all the AI |

When the phone's button is pressed, the badge ticks and the phone sends the spoken question to the laptop. The laptop asks the badge for one photo and its 15 seconds of sound, runs the checks, sends the vibration pattern to the badge, and sends the answer back to the phone. **If the badge can't be reached, the laptop uses the photo and sound the phone sent instead**, so the demo never depends on the badge.

On the badge (Raspberry Pi OS Lite, 64-bit):

```bash
sudo apt install -y python3-picamera2 python3-flask python3-numpy portaudio19-dev
pip install sounddevice --break-system-packages
BADGE_TOKEN=pick-a-long-secret python3 badge/badge_server.py
```

On the laptop:

```bash
BADGE_URL=http://raspberrypi.local:8001 BADGE_TOKEN=pick-a-long-secret uvicorn server:app --port 8000
```

The token stops anyone else on the Wi-Fi from asking the badge for a photo. Use the same one on both.

## Feeling the answer (haptics)

Answers are felt, not heard, so nobody nearby knows. Every response includes a `haptic` field, and the laptop sends the same pattern to the badge's motor. Android phones can also vibrate it with `navigator.vibrate(ms)`. **iPhones can't vibrate from a web page**, which is why the badge's motor is the main channel.

| Feel | Meaning |
| --- | --- |
| One tiny tick | Button press registered; ask your question |
| Two short | Yes, I detect it |
| One long | I don't detect it |
| Three short | I can't tell |
| Long + short | It's a TV or music, not a person |
| Short + long | I can't check right now |
| Two long | Look at your phone (crisis support screen) |

The badge has no screen or speaker on purpose: it stays small, cheap, and private.

Patterns and their meanings live only in `reality_check/haptics.py`. Two endpoints help users learn them:

- `GET /api/haptics` returns the legend (`feel`, `meaning`, `ms` for each pattern) for the app's "Learn the buzzes" screen.
- `POST /api/practice` with `{"pattern": "yes"}` plays that pattern on the badge. It runs no checks. Use it for practice and for the blind feel test in the Hardware Guide; run that test before changing any pattern.

Badge wiring for a vibration motor module with a built-in driver: VCC → pin 1 (3.3 V), GND → pin 6, IN → pin 12 (GPIO 18).

## Vera: Calm and Cope

**What a press looks like to the server.** The phone sends `POST /api/check` with no question. The response has:
- the check answer,
- a `coach` step: `episode_id`, the chosen `strategy` (`id`, `title`, `say`, `confirm_before_acting`), and `breathing` (`inhale_ms`, `exhale_ms`, `cycles`, `cycle_ms`).

The badge plays the answer buzz, then the 1-minute breathing guide. A few minutes later the phone asks **"Did that help?"** and sends `POST /api/rate {"episode_id", "rating": "helped" | "a_little" | "no"}`.

| Endpoint | Who | Purpose |
| --- | --- | --- |
| `POST /api/check` | phone | Check, then Calm + Cope (`at_home`, `earbuds` optional form fields) |
| `POST /api/rate` | phone | "Did that help?" (teaches the recommender) |
| `POST /api/stop` | phone | Stop the breathing guide |
| `POST /api/day` | phone | Morning check-in: hours slept (optional) |
| `GET /api/meds`, `POST /api/meds/taken` | phone | Medication reminders and "Taken" |
| `DELETE /api/my-data` | phone | Settings → Delete my data |
| `GET /api/clinician/insights` | clinician | Strategy help rates, episodes by time of day, possible patterns |
| `GET /api/clinician/toolkit`, `PUT /api/clinician/toolkit/{id}` | clinician | Approve or remove strategies |

Clinician endpoints need the header `X-Clinician-Token` (set `CLINICIAN_TOKEN` on the laptop) **and** the user's consent.

**The check's answer is optional and off by default** (`SHOW_CHECK_ANSWER=1` turns it on). When it's off:
- the badge skips the answer buzz and goes straight to breathing,
- the response has `"show_answer": false`, so the app doesn't show the answer,
- crisis always shows.

Every response also has `context`: what the sensors noticed, as yes/no values and one loudness number (`people_nearby`, `others_talking`, `tv_or_music`, `noise_rms`). It feeds the recommender and the patterns and is never a photo or audio.

**Sharing (opt-in).** Nothing is shared until the user turns it on, separately for the clinician and the support person.

| Endpoint | Who | Purpose |
| --- | --- | --- |
| `GET/PUT /api/sharing` | user | `{"clinician": bool, "support_person": bool}`, both false by default |
| `GET /api/summary?audience=clinician\|support` | user | Preview exactly what would be shared |
| `GET /api/clinician/summary` | clinician (token + consent) | Weekly summary: episodes, which strategies helped, check-ins, possible patterns |
| `GET /api/support/summary` | support person (`SUPPORT_TOKEN` + consent) | Short version: how often Vera was used, how often strategies helped, doses confirmed |

**Demo profile (for the video):** `python scripts/make_demo_profile.py ~/.vera-demo`, then run the server with `VERA_DATA_DIR=~/.vera-demo`. It holds 16 weeks of made-up history, and every summary starts with "DEMO DATA (simulated, not a real person)".

**Safety rules in the code:**
- Only approved strategies can be suggested.
- "Text your support person" only offers; the user taps Send themselves.
- No breathing or coping during a crisis: the 988 screen comes first.
- 1 in 10 suggestions is a random approved strategy, so one bad day can't rule a strategy out forever.

**What's stored now.** Vera keeps a small log on the laptop (`VERA_DATA_DIR`, default `~/.vera`):
- time of each episode, its context, the strategy suggested, and the rating,
- optional sleep hours and medication taps.

It **never stores photos, audio, or transcripts**, and a test checks this. Settings → Delete my data erases everything.

**Results on real data** (full write-up: `research/RESULTS.md`):
- **HeartSteps** (a real phone-suggestion trial): starting from the population and then personalizing beat learning from scratch (+6% vs. +3% more steps than random), but one rule for everyone was best there (+19%).
- **Simulated voice-hearers, 8 weeks:** when people differ a lot, the chance Vera's suggestion helps rose from 61% to 70% by weeks 5–8, vs. 57% for one rule for everyone.
- **CrossCheck** (60 people with schizophrenia): phone sensors alone predicted voice days worse than chance for a new person (AUROC 0.41), while each person's own history scored 0.89. That's why Vera learns each person individually.

## Running the tests

```bash
pip install -e ".[dev]"
pytest -q
```

*Built with help from Claude (Anthropic). Listed in the team's AI Tool Disclosure Log.*
