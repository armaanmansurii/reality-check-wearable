# Reality-Check Wearable: shared AI code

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
  badge.py      laptop side of the badge connection (asks the badge for a photo + sound)
server.py       the app's server: /api/check, /api/press, /api/haptics, /api/practice
badge/          badge_server.py runs ON the Raspberry Pi badge (camera + 10 s sound memory, no AI)
app/            the app lead puts index.html here
tests/          run `pytest -q`; must pass before every merge
```

## Design rule: the user asks, the device never watches

The device checks **only when the user asks** (button press). It does not listen all the time, it never compares what the user says to what's around them on its own, and it never says "hallucinating". Reasons: it can't know what the user is experiencing, false alarms would hurt trust and could increase distress, an always-on camera and mic would record everyone nearby, and automatic symptom detection would make it a medical device. A hands-free wake phrase is fine later, because the user still chooses when to check.

## Ground rules (so nothing ever breaks between notebook and app)

1. **New AI code goes in `reality_check/`, not in a notebook.** Notebooks only import and measure.
2. **Settings live in `config.py`.** Change the "can't tell" band there, not in a notebook cell.
3. **Don't change the response fields** (`question_text`, `crisis`, `answer`, `source`, `spoken`, `reason`, `haptic`, `seconds`) without telling the app lead. The tests check them.
4. **Run `pytest -q` before pushing.** (45 tests.) One test feeds the real Week 2 results back through the package and must match all 96 answers.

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
| **Badge** (Raspberry Pi Zero 2 W) | Eyes, ears, and vibration: camera + last 10 s of room sound (kept in memory, sent only when the laptop asks) + a vibration motor the user feels |
| **Phone** (web page in `app/`) | The button, the answer on screen, optional voice through earbuds (off by default), the "Learn the buzzes" screen, and the crisis screen (call or text 988, call support person) |
| **Laptop** (`server.py`) | Runs all the AI |

When the phone's button is pressed, the badge ticks and the phone sends the spoken question to the laptop. The laptop asks the badge for one photo and its 10 seconds of sound, runs the checks, sends the vibration pattern to the badge, and sends the answer back to the phone. **If the badge can't be reached, the laptop uses the photo and sound the phone sent instead**, so the demo never depends on the badge.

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

## Running the tests

```bash
pip install -e ".[dev]"
pytest -q
```

*Built with help from Claude (Anthropic). Listed in the team's AI Tool Disclosure Log.*
