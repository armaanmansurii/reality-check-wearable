"""Builds notebooks/week4_vera_models.ipynb. Run: python notebooks/build_week4.py"""
import json
from pathlib import Path

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# Week 4: Training and testing Vera's models on real datasets

**Vera · Presidential SI Challenge 2027**

Vera's press does three things: **Check** (camera + sound), **Calm** (haptic breathing guide), **Cope**
(one clinician-approved strategy). This notebook trains and tests the two models behind Cope and the
clinician view, using public research data:

| Model | What it does | Tested on |
| --- | --- | --- |
| **Coping recommender** (contextual bandit) | Learns which strategy helps *this* person in *this* situation | **HeartSteps V1**: a real phone-suggestion trial (37 people, 6 weeks), plus simulated voice-hearers built from CrossCheck |
| **Insights model** | Finds possible personal triggers for the clinician | **CrossCheck**: 60 people with schizophrenia, up to a year of phone data and "bothered by voices" ratings |

No GPU needed. **Runtime → Run all** (about 5 minutes).

*AI tool disclosure: drafted with Claude (Anthropic). Log it in the team's AI Tool Disclosure Log.*
""")

md("## 1. Get the code and the data")
code("""
!git clone -q https://github.com/armaanmansurii/reality-check-wearable.git 2>/dev/null || (cd reality-check-wearable && git pull -q)
%cd reality-check-wearable
!pip install -q -e . pandas scikit-learn matplotlib
!git clone -q --depth 1 https://github.com/klasnja/HeartStepsV1.git /content/HeartStepsV1 2>/dev/null || true
!wget -q -nc -O /content/crosscheck_daily.csv https://raw.githubusercontent.com/CornellPACLab/data_heterogeneity/refs/heads/main/data/crosscheck_daily_data_cleaned_w_sameday.csv
import sys; sys.path.insert(0, "research"); sys.path.insert(0, ".")
import matplotlib.pyplot as plt, pandas as pd, numpy as np
""")

md("""
## 2. Coping recommender on real data: HeartSteps replay

HeartSteps **randomly** chose a walking suggestion, a "get up and move" suggestion, or nothing, and
measured steps in the next 30 minutes. Because the choices were random, replaying the log fairly shows
what each policy *would have* achieved. Each person's population model is trained only on the other 36.
""")
code("""
import heartsteps_replay as hs
hs_table = hs.run("/content/HeartStepsV1/data_files/suggestions.csv", seeds=10)
display(hs_table)
t = hs_table[hs_table.policy != "Random (no learning)"]
plt.figure(figsize=(8, 3.5))
plt.barh(t.policy, np.exp(t["mean log-steps vs random"]) * 100 - 100, color="#5b7fa6")
plt.axvline(0, color="black", lw=0.8); plt.xlabel("% more steps than random suggestions")
plt.title("HeartSteps replay (real data)"); plt.gca().invert_yaxis(); plt.tight_layout(); plt.show()
""")
md("""
**Reading it:** learning one person from scratch barely helps in 6 weeks. Starting from the population
helps more. In HeartSteps people responded similarly, so one rule for everyone was best: personalizing
pays off only when people differ. The simulation below tests that.
""")

md("""
## 3. Coping recommender on simulated voice-hearers (8 weeks)

How often voices bother each simulated user comes from the 22 CrossCheck participants with voices on
10%+ of days. Everything else is a stated assumption (see `reality_check/coach/simulator.py`).
Settings were chosen on worlds 0-2; these runs use worlds 10-14, so they're a fair test.
""")
code("""
import simulate_coach as sc
sim = pd.concat([sc.simulate(h, test_users=60) for h in ["none", "moderate", "large"]])
display(sc.table(sim))
fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), sharey=True)
for ax, h in zip(axes, ["none", "moderate", "large"]):
    for name, g in sim[sim.setting == h].groupby("policy"):
        w = g.groupby("week")["p_help"].mean() * 100
        ax.plot(w.index, w.values, marker="o", ms=3, label=name, lw=2.5 if name == "Vera" else 1.2)
    ax.set_title(f"People differ: {h}"); ax.set_xlabel("week")
axes[0].set_ylabel("chance the suggestion helps (%)"); axes[2].legend(fontsize=7)
plt.tight_layout(); plt.show()
""")

md("""
## 4. Insights model on CrossCheck (60 people with schizophrenia)

**Part A.** Can one model for everyone predict "bothered by voices" days for a person it never saw?
**Part B.** Do personal triggers found in someone's first 60% of days still hold in their last 40%,
more often than "triggers" found in shuffled data?
""")
code("""
import crosscheck_triggers as cc
d = cc.load("/content/crosscheck_daily.csv")
print(f"{d.study_id.nunique()} people, {len(d)} survey days, voices bothersome on {d.episode.mean():.0%} of days")
display(cc.population_auc(d))
summary, per_trigger, examples = cc.replication(d)
display(pd.Series(summary, name="value").to_frame())
for pid, msg, verdict in examples:
    print(f"[{verdict}] {msg}")
""")
md("""
**Reading it:** phone sensors alone predict worse than a coin flip (AUROC 0.5) for a new person: the
same pattern means different things for different people. A person's own history is far stronger
(about 0.89). Personal triggers from surveys every 2-3 days were not reliable enough, so Vera only
shows patterns that repeat in both halves of a person's own data, worded as "possible patterns".
""")

md("""
## 5. Save to the results log

Copy these into the **Results log** in the project plan (date, dataset, numbers). Full write-up:
`research/RESULTS.md`. This notebook uses fewer repeats so it runs faster, so numbers can differ from
the write-up by a point or two.
""")
code("""
print(hs_table.to_string(index=False)); print(); print(sc.table(sim).to_string())
""")

nb = {"cells": cells, "metadata": {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
Path(__file__).with_name("week4_vera_models.ipynb").write_text(json.dumps(nb, indent=1))
print("wrote notebooks/week4_vera_models.ipynb")
