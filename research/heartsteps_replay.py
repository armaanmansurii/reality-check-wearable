"""Real-data test of Vera's coping recommender algorithm, using the HeartSteps V1 trial.

Why HeartSteps: there is no public dataset of coping strategies for voices, but HeartSteps is a real
mobile-health trial (37 adults, 6 weeks) where a phone app RANDOMLY chose between a walking suggestion,
an "get up and move" suggestion, or nothing, and measured steps in the next 30 minutes. Because the
choices were random, we can replay the log and fairly measure what a learning policy WOULD have
achieved (the "replay" method, Li et al. 2011). Same problem shape as Vera: pick one of a few
suggestions, given context, and learn from the outcome.

Data: https://github.com/klasnja/HeartStepsV1 (CC-BY-4.0). Cite Klasnja et al. 2019, Annals of Behavioral Medicine.

Run:  python research/heartsteps_replay.py /path/to/HeartStepsV1/data_files/suggestions.csv
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from reality_check.coach.bandit import EXPLORE, PERSONAL_VAR, VARIETY, FixedPolicy, LinearThompson, RandomPolicy  # noqa: E402

ARMS = ["none", "walk", "move"]
DESIGN_PROB = {"none": 0.4, "walk": 0.3, "move": 0.3}   # HeartSteps V1 randomization design
FEATURES = ["const", "home", "work", "morning", "evening", "steps_before"]


def load(path):
    s = pd.read_csv(path, low_memory=False)
    d = s[s["avail"] == True].copy()  # noqa: E712  (only decision points where a suggestion could be sent)
    d["action"] = np.where(d["send.active"] == True, "walk",  # noqa: E712
                           np.where(d["send.sedentary"] == True, "move", "none"))  # noqa: E712
    d["reward_raw"] = np.log(d["jbsteps30.zero"] + 0.5)            # log steps in the 30 min after
    pre = np.log(d["jbsteps30pre.zero"] + 0.5)
    d["const"] = 1.0
    d["home"] = d["dec.location.category"].eq("home").astype(float)
    d["work"] = d["dec.location.category"].eq("work").astype(float)
    d["morning"] = d["sugg.decision.slot"].le(1).astype(float)
    d["evening"] = d["sugg.decision.slot"].ge(4).astype(float)
    d["steps_before"] = (pre - pre.mean()) / pre.std()
    mu, sd = d["reward_raw"].mean(), d["reward_raw"].std()
    d["reward"] = (d["reward_raw"] - mu) / sd                       # standardized for learning
    d = d.sort_values(["user.index", "decision.index"])
    return d, sd


def fit_population(df, noise_var=1.0):
    """One shared model learned from other people's logged data (used as the prior and as a baseline)."""
    m = LinearThompson(ARMS, len(FEATURES), noise_var=noise_var, seed=0)
    for x, a, r in zip(df[FEATURES].to_numpy(), df["action"], df["reward"]):
        m.update(a, x, r)
    return m


class Greedy:
    """Population model used without exploration: always picks the best-on-average arm for the context."""

    def __init__(self, model):
        self.model = model

    def choose(self, x, allowed=None):
        p = self.model.predict(x)
        return max(p, key=p.get)

    def update(self, *a):
        pass


def replay(policy, user_df, rng):
    """Rejection-sampling replay: an event counts only if the policy picks the logged action;
    accepting with prob min_p / p(action) makes the unequal design probabilities fair."""
    rewards = []
    pmin = min(DESIGN_PROB.values())
    for x, a, r, raw in zip(user_df[FEATURES].to_numpy(), user_df["action"], user_df["reward"], user_df["reward_raw"]):
        if policy.choose(x) != a:
            continue
        if rng.random() > pmin / DESIGN_PROB[a]:
            continue
        policy.update(a, x, r)
        rewards.append(raw)
    return rewards


def run(path, seeds=20):
    d, sd = load(path)
    users = sorted(d["user.index"].unique())
    makers = {
        "Random (no learning)": lambda u, s, pop: RandomPolicy(ARMS, seed=s),
        "Always nothing": lambda u, s, pop: FixedPolicy("none"),
        "Always walking": lambda u, s, pop: FixedPolicy("walk"),
        "Same rule for everyone (population model)": lambda u, s, pop: Greedy(pop),
        "Personal learner, starting from zero": lambda u, s, pop: LinearThompson(ARMS, len(FEATURES), seed=s),
        "Vera: personal learner + population start": lambda u, s, pop:
            LinearThompson(ARMS, len(FEATURES), explore=EXPLORE, variety=VARIETY, seed=s).prior_from(pop, PERSONAL_VAR),
    }
    # population model for each user is fit on everyone ELSE (leave-one-person-out), so nothing leaks
    pops = {u: fit_population(d[d["user.index"] != u]) for u in users}
    per_user = {name: {u: [] for u in users} for name in makers}
    for s in range(seeds):
        for u in users:
            ud = d[d["user.index"] == u]
            for name, make in makers.items():
                rng = np.random.default_rng(1000 * s + int(u))
                per_user[name][u].extend(replay(make(u, s, pops[u]), ud, rng))
    return summarize(per_user, users)


def summarize(per_user, users, boots=2000):
    rng = np.random.default_rng(0)
    base = per_user["Random (no learning)"]
    rows = []
    for name, by_user in per_user.items():
        means = np.array([np.mean(by_user[u]) - np.mean(base[u]) for u in users if by_user[u] and base[u]])
        boot = [rng.choice(means, len(means)).mean() for _ in range(boots)]
        diff = means.mean()
        rows.append({"policy": name,
                     "mean log-steps vs random": round(diff, 3),
                     "steps vs random": f"{np.exp(diff) - 1:+.0%}",
                     "95% CI": f"{np.exp(np.percentile(boot, 2.5)) - 1:+.0%} to {np.exp(np.percentile(boot, 97.5)) - 1:+.0%}",
                     "events scored": sum(len(v) for v in by_user.values())})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "HeartStepsV1/data_files/suggestions.csv"
    print(run(path).to_string(index=False))
