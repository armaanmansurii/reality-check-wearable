# Model report: Dec 22, 2026

All tests, tables and limits: `research/RESULTS.md`, "Overnight model tests". Nothing was tuned or changed.

## 5 numbers for the PDF

1. **Knows whether a person is in the photo 95% of the time** (93–97%). 600 COCO photos.
2. **About 6 word errors per 100 words on clear speech** (word error rate 6.3%, 5.3–7.4%). 200 LibriSpeech clips.
3. **Rarely makes up words: 3% of clips with no speech** (0–7%). Whisper on its own did it on 36%. 100 ESC-50 clips.
4. **Answers a 15-second clip in about 1.1 seconds** (0.96–1.19 s, median). 200 clips and photos in a row, no errors, on one laptop.
5. **Calls a TV or radio with talking "a person nearby" 31% of the time** (19–42%). 62 AudioSet clips. Put this one in: it's the honest limit, and judges will ask.

All public datasets, not our badge or our users. Say that next to the numbers.

## The 3 weakest spots

1. **The self-harm flag is a word list, and it misses most ways people say it.** It caught 2 of 60 indirect or casual hand-written sentences, and fired on 7 of 60 harmless ones. The phone uses the same list, so nothing backs it up. Don't claim Vera detects risk.
2. **A TV with people talking is called "a person nearby" about 1 time in 3** (19 of 62), just as confidently as for a real person. For someone checking whether a voice is in the room, this is the mistake that matters most.
3. **A person on a screen is usually described as a person in view.** Vera said "on a screen" for 34 of 100.

Threatening words are a word list too: 5 of 40 threats were marked "possible". The rest were reported as "didn't pick up threatening words", which is a false reassurance.

## Fixes (not applied)

| Problem | Fix | Risk |
| --- | --- | --- |
| Self-harm flag | Before the deadline, the safe step is wording: say the support screen is always one tap away and don't promise detection. Later, a proper text classifier next to the list, tested on sentences written by someone else and reviewed by a clinician. | Adding my 60 sentences to the list would make this test pass and prove nothing. More flags also means more false alarms. The list lives in both repos, so both must change together (`npm run check:extract`). |
| Threat words | Change "Vera didn't pick up threatening words" to say it only checks for a few words. The off-by-default `ZERO_SHOT=1` model might catch more. | That model wasn't tested tonight and can mark ordinary talk as hostile. |
| TV called a person | Lower the confidence for "person nearby", or say "a person or a TV" when TV can't be ruled out. | Real people get a vaguer answer too. |
| Unreadable audio gives a 500 from `transcribe_reflection` | Catch the error and answer 422, as `analyze_audio` does. | Very low. |
| An unreadable photo freezes the service about 9 s | Start it with `YOLO_AUTOINSTALL=false` (already in MORNING.md's command). | None found. |
| Person on a screen | Look at `screen_overlap` (0.8) and at frames where YOLO misses the TV itself. | Lower overlap could call a real person in front of a TV "on a screen", which is worse. |

## Likely to go wrong while filming

- **TV scene:** Vera may say a person is nearby. Do a test take with the exact clip. Music underneath helps.
- **Threat scene:** use "kill", "knife", "gun" or "watch your back". Most other wording gets nothing.
- **Dim room:** confidence barely drops at 30% light and the answer is usually still right. Very dark gives "too dark to describe".
- **Noisy room:** wrong words go from 6 in 100 to 15 in 100 when speech is only a little louder than the noise. Film the speaking parts somewhere quiet.
- **A slow answer now and then:** the slowest clip took 5.1 s. Most take 1–2 s.
