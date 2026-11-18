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
  wording.py    the exact sentences the app shows and speaks
  images.py     opens JPEG, PNG, and iPhone HEIC the same way everywhere
  fakes.py      stand-in parts for tests and practice mode
server.py       the app's server: POST /api/check (same contract as the App Build Guide)
app/            the app lead puts index.html here
tests/          run `pytest -q`; must pass before every merge
```

## Ground rules (so nothing ever breaks between notebook and app)

1. **New AI code goes in `reality_check/`, not in a notebook.** Notebooks only import and measure.
2. **Settings live in `config.py`.** Change the "can't tell" band there, not in a notebook cell.
3. **Don't change the response fields** (`question_text`, `crisis`, `answer`, `source`, `spoken`, `reason`, `seconds`) without telling the app lead. The tests check them.
4. **Run `pytest -q` before pushing.** One test feeds the real Week 2 results back through the package and must match all 96 answers.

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

## Running the tests

```bash
pip install -e ".[dev]"
pytest -q
```

*Built with help from Claude (Anthropic). Listed in the team's AI Tool Disclosure Log.*
