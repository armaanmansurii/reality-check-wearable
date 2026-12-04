"""Simulated voice-hearers, for testing the coping recommender before any real user exists.

IMPORTANT: this tests whether the algorithm CAN learn personal differences IF they exist. It does not
prove those differences exist or how big they are. That's why it runs three settings: no personal
differences, moderate, and large.

What comes from real data (CrossCheck, 60 people with schizophrenia):
  - how often voices bother people: each simulated user gets the "bothered by voices" day-rate of one of
    the 22 CrossCheck participants with a rate of 10% or more
  - how often sleep is short: 18% of nights under 6 hours
What is assumed (stated, adjustable):
  - overall chance a strategy helps around 55% (Carter et al. 1996: most voice-hearers report at least
    some success with their own strategies)
  - which strategy works best on average is drawn at random each run (we don't claim to know it)
  - time of day, being at home, and the check result shift what works, differently for each person
"""
import numpy as np

from .context import FEATURES, features, situation

CROSSCHECK_VOICE_DAY_RATES = [0.11, 0.12, 0.12, 0.13, 0.14, 0.14, 0.16, 0.17, 0.25, 0.28, 0.43,
                              0.46, 0.47, 0.48, 0.51, 0.62, 0.76, 0.84, 0.9, 0.92, 0.95, 1.0]
SHORT_SLEEP_RATE = 0.18
HETEROGENEITY = {"none": 0.0, "moderate": 0.6, "large": 1.2}   # spread of personal differences (logit scale)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class World:
    """One shared 'truth' about which strategies help on average (drawn at random)."""

    def __init__(self, arms, seed=0, base_logit=0.2, arm_spread=0.3):
        rng = np.random.default_rng(seed)
        self.arms = list(arms)
        self.mean = {a: base_logit + rng.normal(0, arm_spread) for a in self.arms}


class SimUser:
    def __init__(self, world, heterogeneity, rng):
        self.world, self.rng = world, rng
        h = HETEROGENEITY[heterogeneity] if isinstance(heterogeneity, str) else heterogeneity
        self.offset = {a: rng.normal(0, h) for a in world.arms}               # "humming just works for me"
        self.ctx_w = {a: rng.normal(0, h / 2, size=len(FEATURES) - 1) for a in world.arms}  # "...but not at night"
        self.voice_rate = rng.choice(CROSSCHECK_VOICE_DAY_RATES)
        self.earbud_rate = rng.uniform(0.3, 0.9)
        self.answer_rate = rng.uniform(0.5, 0.9)                              # how often they rate "did it help?"
        self.episode_seed = int(rng.integers(1 << 31))     # same episodes no matter which policy is tested
        self.reply_rng = np.random.default_rng(int(rng.integers(1 << 31)))

    def episodes(self, days):
        """Yields (day, context vector, situation) for each button press over `days` days."""
        rng = np.random.default_rng(self.episode_seed)
        for day in range(days):
            if rng.random() > self.voice_rate:
                continue
            sleep = 5.0 if rng.random() < SHORT_SLEEP_RATE else 7.5
            for _ in range(1 + rng.poisson(0.5)):      # some days have more than one episode
                hour = int(rng.choice([8, 10, 13, 16, 19, 21, 23, 2], p=[.1, .1, .15, .15, .2, .15, .1, .05]))
                home = rng.random() < 0.6
                people = rng.random() < 0.3
                talking = rng.random() < 0.2
                noisy = rng.random() < (0.15 if home else 0.45)
                x = features(hour, at_home=home, sleep_hours=sleep, people_nearby=people, others_talking=talking,
                             noisy=noisy)
                sit = situation(hour, earbuds=rng.random() < self.earbud_rate,
                                no_one_detected=not people and not talking)
                yield day, x, sit

    def p_help(self, arm, x):
        return float(_sigmoid(self.world.mean[arm] + self.offset[arm] + np.dot(self.ctx_w[arm], x[1:])))

    def respond(self, arm, x):
        """Returns 1.0 (helped), 0.0 (didn't), or None (user skipped the rating)."""
        if self.reply_rng.random() > self.answer_rate:
            return None
        return float(self.reply_rng.random() < self.p_help(arm, x))


def run_user(policy, user, allowed_ids, days=56):
    """One user over `days` days. Returns list of (day, true chance the chosen strategy helped, best possible chance)."""
    out = []
    for day, x, sit in user.episodes(days):
        allowed = allowed_ids(sit)
        arm = policy.choose(np.array(x), allowed)
        r = user.respond(arm, x)
        if r is not None:
            policy.update(arm, np.array(x), r)
        best = max(user.p_help(a, x) for a in allowed)
        out.append((day, user.p_help(arm, x), best))
    return out
