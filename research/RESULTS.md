# Vera model results (Nov 29, 2026)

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

## 2. Coping recommender, simulated voice-hearers (8 weeks)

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
| Not at all | 55.5% | 61.3% | 60.1% | 60.0% | 64.5% |
| Moderately | 55.1% | 60.0% | **62.8%** | **64.1%** | 76.4% |
| A lot | 54.2% | 56.7% | **66.5%** | **69.7%** | 86.1% |

**What it means.**
- If people respond differently to strategies, Vera learns it. When people differ a lot, the chance a suggestion helps rises from 61% in weeks 1–2 to 70% by weeks 5–8; one rule for everyone stays around 57%.
- If people don't differ, Vera costs a little (−1.2 points vs. one rule for everyone).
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

## Limits to tell judges
- No real Vera users yet; the recommender is validated on a related real trial (HeartSteps) plus simulation.
- Settings were tuned on HeartSteps and simulation worlds 0–2. HeartSteps numbers are therefore slightly optimistic; the simulation numbers on worlds 10–14 are not.
- CrossCheck asks about voices only every 2–3 days, and its phone features are averaged over 3 days.
