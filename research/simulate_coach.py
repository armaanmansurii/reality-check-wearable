"""Does Vera's coping recommender learn what helps each person? Simulation over 8 weeks of use.

Compares, on the SAME simulated users and episodes:
  Random                        pick any approved strategy (no learning)
  Same rule for everyone        best-on-average strategy learned from a pilot group, never personalized
  Personal learner from zero    contextual bandit that knows nothing at the start
  Vera                          contextual bandit that starts from the pilot group, then personalizes
  Best possible (oracle)        knows each person's true best strategy (an upper bound, not achievable)

Score: the average chance that the suggested strategy helps (higher is better), by week.
Run:  python research/simulate_coach.py
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from reality_check.coach.bandit import EXPLORE, PERSONAL_VAR, VARIETY, LinearThompson, RandomPolicy  # noqa: E402
from reality_check.coach.context import FEATURES  # noqa: E402
from reality_check.coach.simulator import SimUser, World, run_user  # noqa: E402
from reality_check.coach.toolkit import Toolkit  # noqa: E402

TOOLKIT = Toolkit()
ARMS = TOOLKIT.ids
DIM = len(FEATURES)


class Greedy:
    def __init__(self, model):
        self.model = model

    def choose(self, x, allowed):
        p = self.model.predict(x)
        return max(allowed, key=lambda a: p[a])

    def update(self, *a):
        pass


class Oracle:
    def __init__(self, user):
        self.user = user

    def choose(self, x, allowed):
        return max(allowed, key=lambda a: self.user.p_help(a, x))

    def update(self, *a):
        pass


def pilot_model(world, heterogeneity, n_users, seed):
    """A pilot group using random suggestions; their ratings train the population model."""
    pop = LinearThompson(ARMS, DIM, seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(n_users):
        u = SimUser(world, heterogeneity, rng)
        run_user(_Recorder(pop, seed), u, TOOLKIT.allowed)
    return pop


class _Recorder(RandomPolicy):
    """Random choices, but every rating is added to the population model."""

    def __init__(self, pop, seed):
        super().__init__(ARMS, seed)
        self.pop = pop

    def update(self, arm, x, r):
        self.pop.update(arm, x, r)


def simulate(heterogeneity, worlds=range(10, 15), pilot_users=100, test_users=100, days=56):
    """Worlds 10-14 were never used to choose settings (0-2 were), so these numbers are a fair test."""
    rows = []
    for w in worlds:
        world = World(ARMS, seed=w)
        pop = pilot_model(world, heterogeneity, pilot_users, seed=100 + w)
        rng = np.random.default_rng(200 + w)
        for i in range(test_users):
            user_seed = int(rng.integers(1 << 31))
            policies = {
                "Random": lambda: RandomPolicy(ARMS, seed=i),
                "Same rule for everyone": lambda: Greedy(pop),
                "Personal learner from zero": lambda: LinearThompson(ARMS, DIM, seed=i),
                "Vera": lambda: LinearThompson(ARMS, DIM, explore=EXPLORE, variety=VARIETY, seed=i).prior_from(pop, PERSONAL_VAR),
                "Best possible (oracle)": None,
            }
            for name, make in policies.items():
                user = SimUser(world, heterogeneity, np.random.default_rng(user_seed))
                policy = Oracle(user) if make is None else make()
                for day, p, best in run_user(policy, user, TOOLKIT.allowed, days):
                    rows.append({"setting": heterogeneity, "policy": name, "week": day // 7 + 1, "p_help": p})
    return pd.DataFrame(rows)


def table(df):
    df = df.copy()
    df["period"] = pd.cut(df["week"], [0, 2, 4, 8], labels=["weeks 1-2", "weeks 3-4", "weeks 5-8"])
    t = df.pivot_table(index=["setting", "policy"], columns="period", values="p_help", aggfunc="mean", observed=True)
    t["all 8 weeks"] = df.groupby(["setting", "policy"])["p_help"].mean()
    order = ["Random", "Same rule for everyone", "Personal learner from zero", "Vera", "Best possible (oracle)"]
    t = t.reindex([(s, p) for s in ["none", "moderate", "large"] for p in order if (s, p) in t.index])
    return (t * 100).round(1)


if __name__ == "__main__":
    df = pd.concat([simulate(h) for h in ["none", "moderate", "large"]])
    print("Chance the suggested strategy helps (%), by how different people are from each other:\n")
    print(table(df).to_string())
