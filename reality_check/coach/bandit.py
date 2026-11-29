"""The coping recommender: a contextual bandit that learns which strategy helps THIS person in THIS situation.

Algorithm: linear Thompson sampling with one model per strategy ("arm").
  - Each strategy keeps a Bayesian linear model: how much it helps, given the context features.
  - To choose, it samples one plausible version of each model and picks the strategy whose sample
    predicts the most help. Strategies it is unsure about get tried sometimes (exploration); strategies
    that keep helping get chosen more (exploitation).
  - A population prior lets a new user start from what worked for others, then personalize.

Only needs numpy, so it runs on the laptop, the Pi, or in Colab.
"""
import numpy as np

# Chosen on the HeartSteps replay and on simulation worlds 0-2 (see research/RESULTS.md); final numbers
# are reported on fresh simulation worlds that were not used for choosing.
PERSONAL_VAR = 0.01   # room for each person to differ from the population
EXPLORE = 0.3         # how much to try less-proven strategies
VARIETY = 0.1         # 1 in 10 suggestions is a random approved strategy, so one unlucky early rating
                      # can never rule a strategy out for good


class LinearThompson:
    def __init__(self, arms, dim, prior_var=1.0, noise_var=0.25, explore=1.0, variety=0.0, seed=None):
        """
        arms: list of strategy ids
        dim: number of context features (including the constant 1)
        prior_var: how far from the prior the weights may start (bigger = learns faster, noisier)
        noise_var: how noisy one rating is
        explore: how much to try less-proven strategies (1 = standard Thompson sampling, 0 = never)
        variety: chance of picking a random allowed strategy instead
        """
        self.arms = list(arms)
        self.dim = dim
        self.noise_var = noise_var
        self.prior_var = prior_var
        self.explore = explore
        self.variety = variety
        self.rng = np.random.default_rng(seed)
        # Precision matrix A and vector b per arm. Posterior mean = A^-1 b, covariance = noise_var * A^-1.
        self.A = {a: self._prior_A() for a in self.arms}
        self.b = {a: np.zeros(dim) for a in self.arms}
        self.counts = {a: 0 for a in self.arms}

    def _prior_A(self):
        return np.eye(self.dim) * (self.noise_var / self.prior_var)

    # ---- learning ----
    def update(self, arm, x, reward):
        x = np.asarray(x, dtype=float)
        self.A[arm] += np.outer(x, x)
        self.b[arm] += reward * x
        self.counts[arm] += 1

    def mean(self, arm):
        return np.linalg.solve(self.A[arm], self.b[arm])

    def predict(self, x):
        """Expected help for each arm in context x (no randomness). Used for insights and testing."""
        x = np.asarray(x, dtype=float)
        return {a: float(x @ self.mean(a)) for a in self.arms}

    # ---- choosing ----
    def _sample_scores(self, x, allowed):
        scores = {}
        for a in allowed:
            mean = self.mean(a)
            if self.explore <= 0:
                scores[a] = float(x @ mean)
                continue
            cov = (self.explore ** 2) * self.noise_var * np.linalg.inv(self.A[a])
            theta = self.rng.multivariate_normal(mean, (cov + cov.T) / 2)
            scores[a] = float(x @ theta)
        return scores

    def choose(self, x, allowed=None):
        """Pick one arm for context x from the allowed arms (strategies that are approved and usable right now)."""
        x = np.asarray(x, dtype=float)
        allowed = [a for a in (self.arms if allowed is None else allowed) if a in self.A]
        if not allowed:
            raise ValueError("no allowed strategies")
        if self.variety and self.rng.random() < self.variety:
            return allowed[self.rng.integers(len(allowed))]
        scores = self._sample_scores(x, allowed)
        return max(scores, key=scores.get)

    def propensity(self, x, allowed=None, draws=200):
        """Estimated chance of choosing each arm. Logged with every choice so future data can be
        evaluated fairly (off-policy evaluation)."""
        x = np.asarray(x, dtype=float)
        allowed = [a for a in (self.arms if allowed is None else allowed) if a in self.A]
        wins = {a: 0 for a in allowed}
        for _ in range(draws):
            s = self._sample_scores(x, allowed)
            wins[max(s, key=s.get)] += 1
        return {a: (1 - self.variety) * wins[a] / draws + self.variety / len(allowed) for a in allowed}

    # ---- population prior: start a new user from what worked for others ----
    def prior_from(self, population, personal_var=0.05):
        """Hierarchical start: begin at the population's average answer, with room `personal_var` for this
        person to differ. Small = trust the population longer; large = personalize faster but noisier.
        (The population's own certainty is NOT copied, or one person's few ratings could never move it.)"""
        for a in self.arms:
            if a in population.A:
                self.A[a] = np.eye(self.dim) * (self.noise_var / personal_var)
                self.b[a] = self.A[a] @ population.mean(a)
        return self

    # ---- save / load (plain JSON-safe dict) ----
    def to_dict(self):
        return {"arms": self.arms, "dim": self.dim, "noise_var": self.noise_var, "prior_var": self.prior_var, "explore": self.explore, "variety": self.variety,
                "A": {a: self.A[a].tolist() for a in self.arms},
                "b": {a: self.b[a].tolist() for a in self.arms},
                "counts": self.counts}

    @classmethod
    def from_dict(cls, d, seed=None):
        m = cls(d["arms"], d["dim"], prior_var=d.get("prior_var", 1.0), noise_var=d["noise_var"],
                explore=d.get("explore", 1.0), variety=d.get("variety", 0.0), seed=seed)
        m.A = {a: np.array(v) for a, v in d["A"].items()}
        m.b = {a: np.array(v) for a, v in d["b"].items()}
        m.counts = {a: int(v) for a, v in d["counts"].items()}
        return m


class RandomPolicy:
    """Baseline: picks uniformly at random (what you'd get with no learning)."""

    def __init__(self, arms, seed=None):
        self.arms = list(arms)
        self.rng = np.random.default_rng(seed)

    def choose(self, x, allowed=None):
        allowed = list(self.arms if allowed is None else allowed)
        return allowed[self.rng.integers(len(allowed))]

    def update(self, arm, x, reward):
        pass


class FixedPolicy:
    """Baseline: always the same strategy (e.g. the one that works best on average)."""

    def __init__(self, arm):
        self.arm = arm

    def choose(self, x, allowed=None):
        if allowed and self.arm not in allowed:
            return list(allowed)[0]
        return self.arm

    def update(self, arm, x, reward):
        pass
