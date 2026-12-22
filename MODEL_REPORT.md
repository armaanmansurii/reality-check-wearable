# Model report: Dec 22, 2026

All tests, tables and limits: `research/RESULTS.md`, "Overnight model tests". Nothing was tuned or changed.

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
| Person on a screen | Look at `screen_overlap` (0.8) and at frames where YOLO misses the TV itself. | Lower overlap could call a real person in front of a TV "on a screen", which is worse. |

## Likely to go wrong while filming

- **TV scene:** Vera may say a person is nearby. Do a test take with the exact clip. Music underneath helps.
- **Threat scene:** use "kill", "knife", "gun" or "watch your back". Most other wording gets nothing.
- **Dim room:** confidence barely drops at 30% light and the answer is usually still right. Very dark gives "too dark to describe".
