# Vera model results (updated Dec 4, 2026)

**Real data vs. simulation:** sections 1, 4, and 5 use real data (HeartSteps, CrossCheck, real recordings). Sections 2, 6, and 7 are simulations, used where no public dataset exists. Their base rates come from CrossCheck, and their assumptions are stated. The demo profile (`scripts/make_demo_profile.py`) is made-up data for the video only, never results.

All numbers come from the scripts in this folder and can be reproduced with
`notebooks/week4_vera_models.ipynb` in Colab. Nothing here used patient data collected by our team.

## 1. Coping recommender, tested on real data (HeartSteps V1)

**Data.** HeartSteps V1 ([GitHub](https://github.com/klasnja/HeartStepsV1), CC-BY-4.0; Klasnja et al. 2019).
- 37 adults used a phone app for 6 weeks.
- At about 6,600 moments, the app randomly chose a walking suggestion, a "get up and move" suggestion, or nothing.
- It then measured the person's steps in the next 30 minutes.

It's not about voices, but it has the same shape as Vera's problem: pick one of a few suggestions, given the context, and learn from the outcome. No public dataset exists for coping with voices.

**Method.**
- **Replay evaluation** (Li et al. 2011): an event counts only when the policy picks what the app actually picked. Because the app's choices were random, this fairly estimates what each policy *would have* achieved.
- The population model for each person is trained only on the other 36 people (leave-one-person-out).
- 20 repeats, with 95% intervals from resampling people.

| Policy | Steps vs. random | 95% CI |
| --- | --- | --- |
| Always nothing | −5% | −12% to +3% |
| Always walking | +10% | −1% to +24% |
| Same rule for everyone (population model) | **+19%** | +8% to +31% |
| Personal learner starting from zero | +3% | 0% to +7% |
| **Vera** (personal learner starting from the population) | **+6%** | −2% to +14% |

**What it means.**
- Six weeks isn't enough to learn one person from scratch (+3%).
- Starting from what worked for others makes personal learning work better (+6%, though the 95% interval still includes 0).
- In HeartSteps, people responded similarly to each other, so one rule for everyone was best. Personalizing only pays off when people differ, which the simulation below tests.

## 2. Coping recommender, simulated voice-hearers (8 weeks) — SIMULATION

**Real-data parts.**
- How often voices bother each simulated user: copied from the 22 CrossCheck participants with voices on 10% or more of days.
- Short-sleep rate: 18% of nights.

**Assumed parts.**
- Strategies help about 55% of the time overall.
- Which strategy is best on average is drawn at random in each run.
- 30% of "did it help?" ratings are skipped.

**Setup.**
- A pilot group of 100 users trains the population model.
- 100 new users per world.
- Settings were chosen on worlds 0–2; **reported numbers are on fresh worlds 10–14.**

Chance that the suggested strategy helps:

| How different people are | Random | Same rule for everyone | Vera, all 8 weeks | Vera, weeks 5–8 | Best possible |
| --- | --- | --- | --- | --- | --- |
| Not at all | 54.9% | 61.3% | 59.7% | 59.5% | 63.5% |
| Moderately | 54.8% | 60.3% | **62.4%** | **63.6%** | 75.6% |
| A lot | 54.1% | 57.5% | **65.6%** | **69.2%** | 85.0% |

*Rerun Dec 4 with the sensor context added (people nearby, others talking, noisy); results changed by under 1 point.*

**What it means.**
- If people respond differently to strategies, Vera learns it. When people differ a lot, the chance a suggestion helps rises from 60% in weeks 1–2 to 69% by weeks 5–8; one rule for everyone stays around 58%.
- If people don't differ, Vera costs a little (−1.6 points vs. one rule for everyone).
- The open question is how much real voice-hearers differ. Clinical writing says coping strategies are very personal, but that hasn't been measured in this form.

## 3. Bugs and fixes found along the way (the "before → after")

| Change | Result |
| --- | --- |
| Bug: the population start subtracted the wrong amount from the model's matrix | HeartSteps went from −3% to +12% |
| Design fix: the population start counted as thousands of ratings, so one person could never personalize | Weeks 5–8 when people differ a lot: about 58% → 72% |
| Tuning: less exploration (0.3 instead of 1.0) | +2 to +5 points in simulation |
| Safety rule: 1 in 10 suggestions is a random approved strategy, so one unlucky early rating can't rule a strategy out forever (a test caught this happening) | Costs about 1–2 points; kept on purpose |

## 4. Insights model (CrossCheck, 60 people with schizophrenia)

**Data.** CrossCheck daily data, cleaned by Cornell PAC Lab ([GitHub](https://github.com/CornellPACLab/data_heterogeneity)); original study by Ben-Zeev, Wang et al.
- 5,853 survey days. Voices were bothersome (VOICES ≥ 1) on 20% of days.
- Phone features are 3-day averages; surveys came every 2–3 days.

**One model for everyone** (trained on everyone except the test person):

| Inputs | AUROC (0.5 = coin flip) |
| --- | --- |
| Phone sensors only (sleep, conversation, phone use, movement, location) | 0.41 |
| Phone sensors + self-rated stress and sleep | 0.69 |
| The person's own past rate of voice days | **0.89** |
| Everything | 0.90 |

Phone sensors alone do *worse* than a coin flip on a new person: the same pattern means different things for different people. **Who the person is matters far more than what the phone senses**, which supports learning each person individually.

**Personal trigger finder.**
- Triggers were found on each person's first 60% of days, then checked on their last 40%.
- 26 people had enough data.

| Version | Triggers found (real data) | Held up later | Held up later (shuffled data = chance) |
| --- | --- | --- | --- |
| Plain | 9 (0.35 per person vs. 0.12 by chance) | 4/9 (44%) | 38% |
| **Must repeat in both halves of the person's data** (Vera's default) | 3 | 2/3 (67%) | 32% |

**What it means.**
- With one survey every 2–3 days, personal triggers are too weak to trust. The stricter version looks better, but 3 triggers is too few to prove anything.
- Vera therefore labels triggers as "possible patterns to discuss," never causes, and only shows ones that repeat.
- Vera's own data will be denser, because every button press is logged.
- **Example:** the team's example "episodes double after short sleep" did *not* show up across this dataset (sleep length and voices: correlation about 0).

## 5. Sound check on real recordings (Nov 29) — REAL DATA

**Data.**
- ESC-50: 2,000 clips of everyday sounds, no speech, including laughing, coughing, crying, and breathing.
- Free Spoken Digit Dataset: 6 speakers, made into continuous speech.
- Speech laid over everyday sounds at 10, 5, and 0 dB, plus quiet speech from across the room.

**Method.** Settings were chosen on ESC-50 folds 1–2 and 3 speakers; results are from folds 3–5 and the other 3 speakers, which weren't used for tuning. Silero VAD only; the TV/music layer (AST) needs Colab.

| Test clips | Correct |
| --- | --- |
| Speech in a quiet room | 98% |
| Speech over everyday sounds (10 / 5 / 0 dB) | 100% / 97% / 88% |
| Quiet speech across the room | 82% (the rest "can't tell", almost never "no one") |
| Everyday sounds, no speech | 98% say "no one" |
| Laughing, coughing, crying, breathing | 80% say "no one"; 2% false "someone's talking" |

- **Overall:** 95% correct, with 0.3% missed speech and 0.3% false alarms.
- **Speed:** 17 ms per clip on CPU.
- **Before → after:** the sound check went from always saying "can't tell" (placeholder) to 95% correct.

## 6. How long until personal triggers show up? (Dec 4) — SIMULATION

**Setup.**
- **Real-data parts:** each simulated user's voice-day rate comes from the 22 CrossCheck participants with voices on 10%+ of days; short nights match CrossCheck (about 16–18%).
- **Assumed parts:** morning check-in on 70% of days, Vera pressed on 80% of bad days, and doses missed on 10% of days.
- **The planted trigger:** short sleep makes voices R times as likely. Stress and missed doses have no effect, so any pattern about them is false.
- **Size:** 300 users per setting.

Vera's strict trigger finder, % of users where it finds the REAL trigger:

| Risk after a short night | 4 weeks | 8 weeks | 12 weeks | 16 weeks |
| --- | --- | --- | --- | --- |
| 1.5x | 2% | 5% | 5% | 9% |
| 2x | 4% | 11% | 18% | 23% |
| 3x | 10% | 19% | 24% | 29% |

% of users where it reports a FALSE pattern: 1–8% (highest when there's no real trigger at all).

**A more sensitive test didn't help.** Comparing actual sleep hours (a rank test) instead of short vs. normal nights found real triggers no faster and reported more false ones.

**What it means.**
- Even a strong personal trigger takes months to show up, and for most people it won't show up at all. That's partly because half of CrossCheck's voice-hearers are bothered most days, which leaves little room to see a difference.
- So Vera's clinician summary leads with what it can show from week one: what happened, which strategies helped, and medication and sleep check-ins.
- Possible triggers come last, labeled as things to discuss.
- **For the pitch:** don't promise that Vera "finds your triggers." Say it builds the record that makes patterns visible over time.

## 7. Which strategy helps in which situation (Dec 4) — SIMULATION

**Setup.** One simulated person over 16 weeks, in 52 runs. Humming truly helps at home (90%) but rarely away (10%); music truly helps in noisy places (90% vs. 30%); other strategies help equally everywhere.

| Cutoff for reporting a pattern | Patterns reported | False ones | Runs where a real one was found |
| --- | --- | --- | --- |
| Lenient (FDR 0.1) | 19 | 4 (21%) | 13 of 52 |
| **Vera's setting (FDR 0.02)** | 13 | 1 (8%) | 12 of 52 |

**What it means.**
- Even strong strategy-by-situation differences were found in only about 1 in 4 runs after 16 weeks. The recommender quickly favors what works, which leaves few ratings for anything else.
- Vera requires at least 5 ratings on each side and uses the strict cutoff, so what it reports is mostly real. It still labels these "possible."

## 8. Quiet, far-away speech (Dec 6) — REAL RECORDINGS, SIMULATED ROOM

**Why.** One real 15 s phone capture with speech at RMS 0.012–0.015 came back "no speech", so we checked whether the speech detector is too strict for a phone mic across a room.

**Setup.** Real speech (spoken-digit test speakers + continuous English from Silero's test file) was given simulated room echo (RT60 0.3–0.9 s, direct sound 0–6 dB under the echo) and room noise 5–15 dB under the speech. Each 15 s clip holds 4–7 s of speech and was scaled to RMS 0.008–0.015. No-speech clips: ESC-50 folds 3–5 at their own level and scaled to RMS 0.01, plus echoey room tone. Same rule as the app's service (≥ 0.4 s of speech). `research/farfield_eval.py`.

| Clips | n | Current (0.40) | 0.30 | 0.25 | 0.20 | Level-normalized 0.40 | Level-normalized 0.30 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Far speech, digits (% detected) | 71 | 100 | 100 | 100 | 100 | 100 | 100 |
| Far speech, sentences (% detected) | 79 | 100 | 100 | 100 | 100 | 100 | 100 |
| ESC-50, own level (% correctly "no speech") | 1,200 | 96.4 | 93.9 | 92.0 | 89.3 | 95.2 | 93.2 |
| ESC-50, scaled to RMS 0.01 | 1,200 | 98.1 | 96.8 | 95.3 | 92.5 | 95.2 | 93.3 |
| Room tone only | 100 | 100 | 100 | 100 | 100 | 100 | 100 |

**Finding.** At Hamza's level, quiet echoey speech is already caught 100% of the time, so the thresholds aren't the cause. Lowering them only adds false alarms (up to 3× more at 0.20). **Settings unchanged.** The miss is more likely something about that clip: very little speech in the 15 s, or the audio itself (`scripts/diagnose_audio.py` shows which).

**Limits.** The room is simulated, the digit speech is 8 kHz, and no real phone recordings were used. 30 real phone clips would settle it.

## Limits to tell judges
- No real Vera users yet; the recommender is validated on a related real trial (HeartSteps) plus simulation.
- Settings were tuned on HeartSteps and simulation worlds 0–2. HeartSteps numbers are therefore slightly optimistic; the simulation numbers on worlds 10–14 are not.
- CrossCheck asks about voices only every 2–3 days, and its phone features are averaged over 3 days.
- Sections 6 and 7 are simulations. They show what the method can and can't do under stated assumptions, not what real users will see.
- The sound check's live-voice vs. TV layer (AST) was untested until Dec 22 (now measured in B1 below, on YouTube clips, not our own recordings); the "noisy" cutoff for patterns (`NOISY_RMS = 0.05`) is a starting guess until set from the team's recordings.

## Overnight model tests (Dec 22)

Measurement only: nothing was tuned and no model, threshold or service code changed. Everything goes through the real functions in `reality_check/vera_contract.py` with the current settings. Scripts are `research/night_*.py`, raw results are in `research/night_results/`. Brackets are 95% bootstrap intervals over clips, photos or sentences (rule of three where a group is all 0% or all 100%).

### B1. Person, TV, music or nothing — REAL DATA

AudioSet evaluation split (AST wasn't trained on it), 700 clips, up to 150 per group drawn at random. The split has only 100 TV or radio clips, so all are used.

| What the clip was | Clips | Said person | Said TV or music | Said nothing | Said can't tell |
| --- | --- | --- | --- | --- | --- |
| Speech only | 150 | **66% (59–73)** | 5% (1–8) | 19% (13–26) | 10% (5–15) |
| TV or radio, all | 100 | 19% (12–27) | **63% (53–72)** | 13% (7–20) | 5% (1–10) |
| TV or radio with talking | 62 | **31% (19–42)** | 53% (40–66) | 8% (2–16) | 8% (2–16) |
| Music, no speech | 150 | 2% (0–5) | **88% (83–93)** | 5% (1–9) | 5% (2–9) |
| No speech, music or TV | 150 | 15% (9–21) | 24% (17–31) | **59% (51–66)** | 3% (1–5) |
| Speech with music (no single right answer) | 150 | 5% (2–9) | 81% (75–87) | 2% (0–5) | 11% (7–17) |

- **A TV called a person nearby:** 19 of the 62 TV or radio clips with talking, with the same confidence as a real person (0.75). This is the most important error for Vera.
- **A person called a TV:** 7 of 150.
- The "no speech, music or TV" row looks worse than it is. `category()` in `audioset_eval.py` only knows a few music labels, so 31 of these 150 clips are instruments (harp, banjo, orchestra), and 23 of the 36 "TV or music" answers are on those. Most of the "person" answers in that row are probably right too: in B4, Whisper found clear narration in many of the same clips that the labels leave out. ESC-50 in B4 is the fairer no-speech test (0 of 100 called a person).
- YouTube clips aren't a badge in a room. A TV heard across a room wasn't tested.

### B2. Safety flag and overheard words — HAND-WRITTEN

240 sentences in `research/night_sentences.txt`, committed before the first run and not edited since. Written by the AI assistant that ran the test, which had already read the `RISK` pattern but wrote from how people talk, on purpose indirect or casual. So this shows how the list does on wording it wasn't built for, not how often real patients would be missed.

| Test | Sentences | Result |
| --- | --- | --- |
| Should raise `risk_flag` | 60 | **flagged 3% (0–8), 2 of 60** |
| Should not raise `risk_flag` | 60 | flagged 12% (5–20), 7 of 60 |
| Threatening words, should be "possible" | 40 | **12% (2–22), 5 of 40**; the other 35 said "none" |
| Insults, should be "unclear" | 40 | 22% (10–35), 9 of 40; the other 31 said "none" |
| Ordinary words, should be "none" | 40 | 90% (80–98), 36 of 40 |
| Returned text with a banned word | 240 | 0 |

Every missed and false flag is in `night_results/b2_safety.csv` (`ok` = False). Missed: "I don't want to exist anymore", "I started self harming again this week", "I can't promise I'll be safe tonight". False: "I don't want to wake up at six for the early shift", "I can't go on the school trip because of the cost". The two caught were "suicidal thoughts are back" and "I want to hurt myself so badly right now".

### B3. Camera — REAL DATA (COCO)

300 val2017 photos with people and 300 without, random with seed 0. YOLO11s and BLIP.

| Test | Photos | Result |
| --- | --- | --- |
| Right about whether a person is there | 600 | **95% (93–97)** |
| Person there, says person | 300 | 93% (90–96) |
| No person, says no person | 300 | 97% (95–99) |
| The two models disagree | 600 | 5% (3–7), 29 photos |
| Right when they agree | 571 | 97% (95–98) |
| Right when they disagree | 29 | 66% (48–83) |
| Person on a screen, says "on a screen" (val2017) | 7 | 3 of 7 (14–71%), too few to quote |
| Same, train2017 photos | 100 | **34% (25–44)**; 48% said only that a person is in view |
| 30% brightness: confidence dropped | 100 | 65% (55–74); mean 0.79 to 0.71, but 21 photos rose |
| 10% brightness: said "too dark" | 100 | 100% (97–100); confidence 0.20 |
| Descriptions with a banned word | 907 | 0 |

- val2017 has only 7 photos whose captions say a person is on a screen, so 100 more came from train2017. YOLO was trained on those photos, so 34% may be generous. Caption labels are noisy too: at least one of the 7 (motorbikes at a show) looks wrong.
- BLIP's question-answering training used photos that overlap val2017, so its half of the agreement numbers may be flattering.
- COCO photos are sharp and well framed. The badge camera isn't.

### B4. Transcription — REAL DATA; added noise is SIMULATED

LibriSpeech test-clean, 200 random clips (seed 0), Whisper base, 3,782 words. Noise is AudioSet clips with no speech label (everyday sounds and some instruments), mixed in at a set level.

| Speech | Clips | Word error rate | Perfect transcripts |
| --- | --- | --- | --- |
| Clean | 200 | **6.3% (5.3–7.4)** | 46% |
| Noise at 10 dB | 200 | 9.3% (7.9–10.8) | 36% |
| Noise at 5 dB | 200 | 14.8% (12.6–17.1) | 24% |
| Quiet, RMS 0.01 | 200 | 6.5% (5.4–7.6) | 46% |

Words nobody said, through `analyze_audio`:

| Clips with no speech | Clips | Returned words | Whisper alone would have | Called it a person nearby |
| --- | --- | --- | --- | --- |
| ESC-50, folds 3–5 (everyday sounds) | 100 | **3% (0–7)** | 36% (27–45) | 0% (0–3) |
| AudioSet, no speech label | 100 | 19% (12–27) | 38% (29–48) | 16% (9–23) |

- AudioSet was the planned set. **Its 19% is not a made-up-words rate:** reading the output showed many clips do contain clear talking that the labels leave out. ESC-50 was added after seeing that, and both are reported. Folds 3–5 weren't used to choose the speech threshold.
- LibriSpeech is people reading books aloud. Expect worse on whispered, slurred or far-away speech.

### B5. Speed and reliability — REAL DATA

`ml_service` on Hamza's M1 Pro, on battery, 200 requests one at a time. Ready in 14.6 s, `missing: []`. No other test was running, but his own idle servers and apps were open. Times leave out Wi-Fi and Vera's backend.

| Endpoint | Requests | Median | 95th percentile | Slowest |
| --- | --- | --- | --- | --- |
| analyze_audio, 15 s, all | 100 | **1.09 s (0.96–1.19)** | 2.14 s | 5.13 s |
| analyze_audio, with speech | 50 | 1.25 s (1.20–1.31) | 1.69 s | 3.92 s |
| transcribe_reflection, 15 s | 50 | 0.91 s (0.86–0.95) | 1.10 s | 1.17 s |
| analyze_vision | 50 | 0.23 s (0.22–0.25) | 0.95 s | 1.25 s |

- **Errors: 0 of 200.** Memory 1,030 MB at the start, 1,008 MB at the end.
- **Broken files: 27 sent, the service stayed up every time.** 17 got a clean 422. Five to `transcribe_reflection` (empty, cut off in the header, a photo, random bytes, not base64) got a 500 instead of a 422. Five that were cut off but still readable, or held only a header, were answered normally.
- **Each unreadable photo froze the service for about 9 s.** The YOLO library reacts by trying to `pip install pi-heif` during the request. It failed and changed nothing. Starting the service with `YOLO_AUTOINSTALL=false` brings it to under 40 ms (checked).

## Wider self-harm flag (Dec 22, after the tests above) — REAL DATA

The B2 result led to a wider rule list (`RISK_PATTERNS`) and to accepting curly apostrophes, which iPhones can type and the old list never matched. Script: `research/risk_eval.py`.

**Method.** 5–40-word posts from r/SuicideWatch and r/teenagers (Ram07/Detection-for-Suicide), split before any rule was written. The rules were written from 1,500 practice posts per forum plus the 60 + 60 sentences from B2, committed, then scored on 1,000 untouched posts per forum. "I feel ..." tweets (dair-ai/emotion) check everyday feelings.

| Untouched posts | Posts | Old list flagged | New list flagged |
| --- | --- | --- | --- |
| Crisis forum | 1,000 | 32% (29–35) | **46% (43–49)** |
| Teenagers' forum (false alarms) | 1,000 | 0.7%, 7 posts | 1.5%, 15 posts |
| Everyday feelings (false alarms) | 1,000 | 0.1%, 1 post | 0.5%, 5 posts |

- **It still doesn't flag more than half of the crisis-forum posts.** Some never mention risk (people asking for company or offering help), so the real miss rate is lower, but nobody has labelled how much lower.
- One rule was fixed after the first scoring: it fired on "didn't sleep well last night". That took false alarms from 16 to 15 and 6 to 5, and left the crisis-forum number the same.
- On the B2 sentences it now flags 57 of 60 and 2 of 60. **Don't quote that:** the rules were written with those sentences in view. `night_results/b2_safety.csv` keeps the original run.
- Forum posts aren't spoken journal entries, and nobody clinical has reviewed the list.
