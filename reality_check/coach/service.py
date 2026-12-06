"""The coach for the Vera app service, with no state kept here.

`Coach` (coach.py) keeps one person's model in a folder, which suits our own single-user server. The Vera
app has many users and a rule that the ML service stores nothing, so here the caller holds each person's
model (Vera keeps it encrypted in its database) and sends it with every call:

    out = suggest(model=None, approved=None, ctx={"hour": 20, "people_nearby": False, ...})
        -> {"strategy", "propensity", "x", "model", "breathing"}     # save out["model"]
    rate(out["model"], out["strategy"], out["x"], "helped") -> {"model"}   # save it again

Same algorithm, toolkit and features as Coach, so research results carry over.
"""
import numpy as np

from .. import haptics
from .bandit import EXPLORE, VARIETY, LinearThompson
from .coach import NEUTRAL_START_VAR, RATINGS, neutral_population
from .context import FEATURES, features, situation
from .toolkit import Toolkit


class BadRequest(ValueError):
    """The request doesn't match the contract (the service answers 422)."""


def toolkit(approved=None):
    """The default toolkit with the clinician's choices applied. approved: list of ids, or None for all."""
    tk = Toolkit()
    if approved is not None:
        if not isinstance(approved, list) or not all(isinstance(a, str) for a in approved):
            raise BadRequest("approved must be a list of strategy ids")
        for sid in tk.ids:
            tk.set_approved(sid, sid in approved)
    return tk


def strategies():
    """What the app needs to show the list: ids and when each can be used. The app has its own wording."""
    return [{"id": s.id, "needs": list(s.needs), "confirm_before_acting": s.confirm_before_acting}
            for s in Toolkit().strategies.values()]


def _new_model(arms):
    return LinearThompson(arms, len(FEATURES), explore=EXPLORE, variety=VARIETY).prior_from(
        neutral_population(arms), NEUTRAL_START_VAR)


def load_model(d, arms):
    """The saved model, or a fresh neutral one if there is none or the feature list changed.
    Strategies added to the toolkit since it was saved start neutral; their old ones keep what they learned."""
    if not d:
        return _new_model(arms)
    try:
        if d.get("dim") != len(FEATURES):
            return _new_model(arms)
        m = LinearThompson.from_dict(d)
    except (KeyError, TypeError, ValueError, AttributeError):
        raise BadRequest("model doesn't match the contract")
    missing = [a for a in arms if a not in m.A]
    if missing:
        fresh = _new_model(missing)
        for a in missing:
            m.arms.append(a)
            m.A[a], m.b[a], m.counts[a] = fresh.A[a], fresh.b[a], 0
    return m


def _opt_bool(ctx, key):
    v = ctx.get(key)
    if v is not None and not isinstance(v, bool):
        raise BadRequest(f"{key} must be true, false or null")
    return v


def suggest(model, approved, ctx):
    if not isinstance(ctx, dict):
        raise BadRequest("missing context")
    hour = ctx.get("hour")
    if not isinstance(hour, int) or isinstance(hour, bool) or not 0 <= hour <= 23:
        raise BadRequest("context.hour must be 0-23")
    sleep = ctx.get("sleep_hours")
    if sleep is not None and (isinstance(sleep, bool) or not isinstance(sleep, (int, float))):
        raise BadRequest("context.sleep_hours must be a number or null")
    people, talking = _opt_bool(ctx, "people_nearby"), _opt_bool(ctx, "others_talking")
    x = features(hour, at_home=_opt_bool(ctx, "at_home"), sleep_hours=sleep, people_nearby=people,
                 others_talking=talking, noisy=_opt_bool(ctx, "noisy"))
    tk = toolkit(approved)
    m = load_model(model, tk.ids)
    # no_one: the sensors positively found no one nearby and no one else talking (unknown doesn't count)
    allowed = tk.allowed(situation(hour, earbuds=_opt_bool(ctx, "earbuds"),
                                   no_one_detected=people is False and talking is False,
                                   check_shown=_opt_bool(ctx, "check_shown")))
    strategy, propensity = None, None
    if allowed:
        propensity = m.propensity(x, allowed, draws=100)
        strategy = m.choose(x, allowed)
    b = haptics.BREATHING
    return {"strategy": strategy,
            "propensity": None if strategy is None else round(float(propensity[strategy]), 3),
            "x": x, "model": m.to_dict(),
            "breathing": {"inhale_ms": b["inhale_ms"], "exhale_ms": b["exhale_ms"], "cycles": b["cycles"]}}


def rate(model, strategy, x, rating):
    """The user's answer to "Did that help?" teaches the model. Returns the updated model."""
    if rating not in RATINGS:
        raise BadRequest(f"rating must be one of {list(RATINGS)}")
    if not isinstance(model, dict):
        raise BadRequest("missing model")
    m = load_model(model, [])
    if strategy not in m.A:
        raise BadRequest("unknown strategy")
    if not isinstance(x, list) or len(x) != m.dim or not all(isinstance(v, (int, float)) for v in x):
        raise BadRequest(f"x must be {m.dim} numbers")
    m.update(strategy, np.array(x, dtype=float), RATINGS[rating])
    return {"model": m.to_dict()}
