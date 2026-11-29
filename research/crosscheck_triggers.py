"""Real-data test of Vera's insights model on CrossCheck (60 people with schizophrenia, up to a year each).

Questions:
  1. Can ONE model for everyone predict "bothered by voices" days from phone data? (leave-one-person-out)
  2. Does the personal trigger finder find patterns that HOLD UP later in the same person's data,
     more often than it does on shuffled (meaningless) data?

Data: CrossCheck daily data, cleaned and shared by Cornell's PAC Lab
https://github.com/CornellPACLab/data_heterogeneity (data/crosscheck_daily_data_cleaned_w_sameday.csv).
Original study: Wang et al. 2016, Ben-Zeev et al. 2017. Behavior features are 3-day averages up to the
survey day; surveys came every 2 to 3 days. "Bothered by voices" = VOICES item >= 1 (0-3 scale).

Run:  python research/crosscheck_triggers.py /path/to/crosscheck_daily_data_cleaned_w_sameday.csv
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from reality_check.coach.insights import TRIGGERS, compare, find_triggers  # noqa: E402

COLUMN_MAP = {
    "sleep_duration": "sleep_hours",
    "ema_SLEEPING": "sleep_quality",
    "ema_STRESSED": "stress",
    "audio_convo_duration_ep_0": "conversation",
    "unlock_duration_ep_1": "night_phone",
    "loc_dist_ep_0": "distance",
}
PASSIVE = ["sleep_hours", "conversation", "night_phone", "distance", "act_still_ep_0", "act_on foot_ep_0",
           "unlock_duration_ep_0", "call_out_num_ep_0", "sms_out_num_ep_0", "audio_amp_mean_ep_0", "light_mean_ep_0"]
SELF_REPORT = ["stress", "sleep_quality"]
URL = ("https://raw.githubusercontent.com/CornellPACLab/data_heterogeneity/refs/heads/main/"
       "data/crosscheck_daily_data_cleaned_w_sameday.csv")


def load(path=URL):
    d = pd.read_csv(path).rename(columns=COLUMN_MAP).copy()
    d["date"] = pd.to_datetime(d["date"])
    d["episode"] = d["ema_VOICES"] >= 1
    d = d.sort_values(["study_id", "date"]).reset_index(drop=True)
    # each person's own history up to (not including) today: how often voices bothered them before
    d["past_rate"] = d.groupby("study_id")["episode"].transform(lambda s: s.shift().expanding().mean())
    return d


# ---------- 1. one model for everyone ----------
def population_auc(d):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    sets = {"Phone sensors only": PASSIVE,
            "Phone sensors + stress and sleep ratings": PASSIVE + SELF_REPORT,
            "Person's own past voices rate only": ["past_rate"],
            "Everything": PASSIVE + SELF_REPORT + ["past_rate"]}
    data = d.dropna(subset=["past_rate"]).copy()
    for c in PASSIVE:
        data[c] = np.log1p(data[c].clip(lower=0))
    rows = []
    for name, cols in sets.items():
        preds = pd.Series(index=data.index, dtype=float)
        for pid in data["study_id"].unique():       # leave one person out: test on someone the model never saw
            train, test = data[data["study_id"] != pid], data[data["study_id"] == pid]
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))
            m.fit(train[cols], train["episode"])
            preds[test.index] = m.predict_proba(test[cols])[:, 1]
        rows.append({"model (leave-one-person-out)": name,
                     "AUROC": round(roc_auc_score(data["episode"], preds), 3)})
    return pd.DataFrame(rows)


# ---------- 2. personal triggers that hold up later ----------
def as_days(frame):
    cols = ["episode"] + [t.column for t in TRIGGERS if t.column in frame.columns]
    return [{k: (None if pd.isna(v) else v) for k, v in row.items()} for row in frame[cols].to_dict("records")]


def replication(d, split=0.6, shuffles=20, min_days=40, min_episode_days=5, fdr=0.1, seed=0):
    rng = np.random.default_rng(seed)
    real_found, real_rep, chance_found, chance_rep, people, examples = 0, 0, 0, 0, 0, []
    per_trigger = {}
    for pid, g in d.groupby("study_id"):
        n = len(g)
        early, late = g.iloc[: int(n * split)], g.iloc[int(n * split):]
        if n < min_days or early["episode"].sum() < min_episode_days:
            continue
        people += 1
        early_days, late_days = as_days(early), as_days(late)

        def held_up(r):
            t = next(t for t in TRIGGERS if t.name == r["trigger"])
            later = compare(late_days, t)
            return bool(later and later["rate_trigger"] > later["rate_other"])

        found = find_triggers(early_days, fdr=fdr)
        real_found += len(found)
        for r in found:
            ok = held_up(r)
            real_rep += ok
            per_trigger.setdefault(r["trigger"], [0, 0])
            per_trigger[r["trigger"]][0] += 1
            per_trigger[r["trigger"]][1] += ok
            if len(examples) < 4:
                examples.append((pid, r["message"], "held up later" if ok else "did not hold up later"))
        for _ in range(shuffles):        # same person, voices days shuffled: any "trigger" is pure chance
            shuffled = [dict(x) for x in early_days]
            eps = [x["episode"] for x in shuffled]
            rng.shuffle(eps)
            for x, e in zip(shuffled, eps):
                x["episode"] = e
            fake = find_triggers(shuffled, fdr=fdr)
            chance_found += len(fake)
            chance_rep += sum(held_up(r) for r in fake)
    summary = {
        "people analyzed": people,
        "triggers found (real data)": real_found,
        "triggers found per person (real)": round(real_found / max(people, 1), 2),
        "triggers found per person (shuffled = chance)": round(chance_found / max(people * shuffles, 1), 3),
        "real triggers that held up later": f"{real_rep}/{real_found} ({real_rep / max(real_found, 1):.0%})",
        "chance triggers that held up later": f"{chance_rep}/{chance_found} ({chance_rep / max(chance_found, 1):.0%})",
    }
    return summary, per_trigger, examples


if __name__ == "__main__":
    d = load(sys.argv[1] if len(sys.argv) > 1 else URL)
    print(f"{d['study_id'].nunique()} people, {len(d)} survey days, voices on {d['episode'].mean():.0%} of days\n")
    print(population_auc(d).to_string(index=False), "\n")
    summary, per_trigger, examples = replication(d)
    for k, v in summary.items():
        print(f"{k}: {v}")
    print("\nBy trigger (found, held up):", per_trigger)
    for pid, msg, verdict in examples:
        print(f"\n[{verdict}] {msg}")
