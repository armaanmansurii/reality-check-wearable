"""Vera's coach: what happens after the check. One press = Check -> Calm -> Cope.

    coach = Coach("~/.vera")
    step = coach.start(check_answer="no", at_home=True, earbuds=False)
        -> {"episode_id", "strategy": {...}, "breathing": {...}}
    coach.rate(step["episode_id"], "helped")        # later, from the phone: helped / a_little / no
    coach.insights()                                # for the clinician

Safety rules built in:
  - Only clinician-approved strategies can be suggested (Toolkit).
  - Strategies that act for the user (texting someone) only offer; the user taps Send themselves.
  - Crisis never reaches the coach: the server shows the 988 screen instead.
  - Nothing from the camera or microphone is stored (see store.py).
"""
import uuid
from datetime import datetime

import numpy as np

from .. import haptics
from .bandit import EXPLORE, PERSONAL_VAR, VARIETY, LinearThompson
from .context import FEATURES, features_from_context, no_one_detected, situation, time_bucket
from .insights import find_triggers
from . import summary as summary_mod
from .store import Store
from .toolkit import Toolkit

RATINGS = {"helped": 1.0, "a_little": 0.5, "no": 0.0}
NEUTRAL_HELP = 0.55          # starting guess for every strategy when there's no population model yet
NEUTRAL_START_VAR = 0.05     # with no population to start from, let personal data move the model faster


def neutral_population(arms, dim=len(FEATURES)):
    """A 'population' that thinks every strategy helps 55% of the time in every context."""
    pop = LinearThompson(arms, dim)
    mean = np.zeros(dim)
    mean[0] = NEUTRAL_HELP
    for a in arms:
        pop.b[a] = pop.A[a] @ mean
    return pop


def _sensed(context):
    """Only yes/no values and a rounded loudness number are kept, never media."""
    c = context or {}
    keep = {k: c.get(k) for k in ("people_nearby", "people_far", "people_on_screen", "others_talking", "tv_or_music")}
    keep["noise_rms"] = None if c.get("noise_rms") is None else round(float(c["noise_rms"]), 3)
    return keep


class Coach:
    def __init__(self, folder, population=None, seed=None):
        """population: a LinearThompson trained on a pilot group, or None to start neutral."""
        self.store = Store(folder)
        saved_toolkit = self.store.load_json("toolkit.json")
        self.toolkit = Toolkit.load(self.store.folder / "toolkit.json") if saved_toolkit else Toolkit()
        saved = self.store.load_json("model.json")
        if saved and saved.get("dim") != len(FEATURES):
            saved = None      # the feature list changed since this model was saved: start learning again
        if saved:
            self.model = LinearThompson.from_dict(saved, seed=seed)
        elif population is not None:
            self.model = LinearThompson(self.toolkit.ids, len(FEATURES), explore=EXPLORE, variety=VARIETY, seed=seed).prior_from(population, PERSONAL_VAR)
        else:
            self.model = LinearThompson(self.toolkit.ids, len(FEATURES), explore=EXPLORE, variety=VARIETY, seed=seed).prior_from(
                neutral_population(self.toolkit.ids), NEUTRAL_START_VAR)

    def _save(self):
        self.store.save_json("model.json", self.model.to_dict())

    # ---- one press ----
    def start(self, check_answer, at_home=False, earbuds=False, sleep_hours=None, now=None, context=None,
              check_shown=False):
        """context: what the sensors noticed (RealityChecker.sense): people nearby, others talking, loudness.
        check_shown: whether the user sees the check's answer (off by default)."""
        now = now or datetime.now()
        if sleep_hours is None:
            sleep_hours = self.store.days().get(now.date().isoformat(), {}).get("sleep_hours")
        x = features_from_context(now.hour, context, at_home=at_home, sleep_hours=sleep_hours)
        allowed = self.toolkit.allowed(situation(now.hour, earbuds=earbuds, no_one_detected=no_one_detected(context),
                                                 check_shown=check_shown))
        strategy, propensity = None, None
        if allowed:
            propensity = self.model.propensity(x, allowed, draws=100)
            strategy = self.model.choose(x, allowed)
        episode = {"id": uuid.uuid4().hex[:12], "time": now.isoformat(timespec="minutes"),
                   "date": now.date().isoformat(), "time_of_day": time_bucket(now.hour),
                   "x": x, "check_answer": check_answer, "sensed": _sensed(context), "at_home": bool(at_home),
                   "strategy": strategy,
                   "propensity": propensity.get(strategy) if propensity else None, "rating": None}
        self.store.add_episode(episode)
        s = self.toolkit.strategies.get(strategy)
        return {"episode_id": episode["id"],
                "strategy": None if s is None else {"id": s.id, "title": s.title, "say": s.say,
                                                    "confirm_before_acting": s.confirm_before_acting},
                "breathing": {**haptics.BREATHING, "cycle_ms": haptics.breathing_cycle(
                    haptics.BREATHING["inhale_ms"], haptics.BREATHING["exhale_ms"])}}

    def rate(self, episode_id, rating):
        """The user's answer to "Did that help?". Teaches the recommender. Each episode counts once."""
        if rating not in RATINGS:
            raise ValueError(f"rating must be one of {list(RATINGS)}")
        ep = next((e for e in self.store.episodes() if e["id"] == episode_id), None)
        if ep is None:
            raise KeyError(episode_id)
        if ep["rating"] is not None or ep["strategy"] is None:
            return ep
        self.model.update(ep["strategy"], np.array(ep["x"]), RATINGS[rating])
        self._save()
        return self.store.update_episode(episode_id, rating=rating)

    # ---- daily entries ----
    def log_day(self, date, sleep_hours=None, meds_taken=None, stress=None):
        return self.store.update_day(date, sleep_hours=sleep_hours, meds_taken=meds_taken, stress=stress)

    # ---- clinician view ----
    def insights(self):
        eps = self.store.episodes()
        by_strategy = {}
        for e in eps:
            if not e["strategy"]:
                continue
            row = by_strategy.setdefault(e["strategy"], {"suggested": 0, "rated": 0, "helped": 0.0})
            row["suggested"] += 1
            if e["rating"] is not None:
                row["rated"] += 1
                row["helped"] += RATINGS[e["rating"]]
        for row in by_strategy.values():
            row["help_rate"] = round(row["helped"] / row["rated"], 2) if row["rated"] else None
            del row["helped"]
        by_time = {}
        for e in eps:
            by_time[e["time_of_day"]] = by_time.get(e["time_of_day"], 0) + 1
        # one record per logged day, in date order; a day with any press is an episode day
        episode_dates = {e["date"] for e in eps}
        days = [{**v, "episode": d in episode_dates} for d, v in sorted(self.store.days().items())]
        return {"episodes": len(eps), "rated": sum(e["rating"] is not None for e in eps),
                "strategies": by_strategy, "episodes_by_time_of_day": by_time,
                "possible_patterns": [r["message"] for r in find_triggers(days, confirm=True)],
                "note": "Patterns are only shown when they repeat in both halves of the logged days. "
                        "They are things to discuss, not causes."}

    # ---- sharing (opt-in, user-controlled) ----
    def sharing(self):
        """Who the user has chosen to share the weekly summary with. Both off until the user turns them on."""
        return {"clinician": False, "support_person": False, **(self.store.load_json("sharing.json") or {})}

    def set_sharing(self, clinician=None, support_person=None):
        cur = self.sharing()
        if clinician is not None:
            cur["clinician"] = bool(clinician)
        if support_person is not None:
            cur["support_person"] = bool(support_person)
        self.store.save_json("sharing.json", cur)
        return cur

    def summary(self, audience="clinician", period_days=7, today=None):
        """Exactly what would be shared. The user can preview it whether or not sharing is on."""
        titles = {sid: st.title for sid, st in self.toolkit.strategies.items()}
        out = summary_mod.build(self.store.episodes(), self.store.days(), titles, period_days, today, audience)
        out["demo_data"] = bool(self.store.load_json("demo.json"))
        if out["demo_data"]:
            out["text"] = "DEMO DATA (simulated, not a real person)\n" + out["text"]
        return out

    # ---- clinician controls ----
    def set_approved(self, strategy_id, approved):
        self.toolkit.set_approved(strategy_id, approved)
        self.toolkit.save(self.store.folder / "toolkit.json")

    def delete_everything(self):
        self.store.delete_all()
        self.__init__(self.store.folder)
