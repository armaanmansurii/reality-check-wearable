"""The coach endpoints for the Vera app: same algorithm as Coach, but the caller keeps the model."""
import pytest

from reality_check.coach import service as cs
from reality_check.coach.context import FEATURES
from reality_check.coach.toolkit import DEFAULT_TOOLKIT

EVENING = {"hour": 20, "people_nearby": None, "others_talking": None, "earbuds": False, "check_shown": True}


def test_first_suggestion_starts_a_model():
    out = cs.suggest(None, None, EVENING)
    assert out["strategy"] in {s.id for s in DEFAULT_TOOLKIT}
    assert len(out["x"]) == len(FEATURES) and out["model"]["dim"] == len(FEATURES)
    assert 0 < out["propensity"] <= 1 and out["breathing"]["inhale_ms"] == 4000


def test_rating_teaches_the_model():
    out = cs.suggest(None, ["hum"], EVENING)
    assert out["strategy"] == "hum"
    m = cs.rate(out["model"], "hum", out["x"], "helped")["model"]
    assert m["counts"]["hum"] == 1
    m = cs.rate(m, "hum", out["x"], "no")["model"]
    assert m["counts"]["hum"] == 2


def test_only_approved_and_usable_strategies():
    # music needs earbuds; check_reminder needs "no one detected" and the answer shown
    assert cs.suggest(None, ["music"], EVENING)["strategy"] is None
    assert cs.suggest(None, ["music"], {**EVENING, "earbuds": True})["strategy"] == "music"
    assert cs.suggest(None, ["check_reminder"], EVENING)["strategy"] is None
    alone = {**EVENING, "people_nearby": False, "others_talking": False}
    assert cs.suggest(None, ["check_reminder"], alone)["strategy"] == "check_reminder"
    # postpone and reach_out are daytime only
    assert cs.suggest(None, ["postpone"], {**EVENING, "hour": 23})["strategy"] is None
    assert cs.suggest(None, [], EVENING) == {**cs.suggest(None, [], EVENING), "strategy": None, "propensity": None}


def test_old_model_gains_new_strategies():
    out = cs.suggest(None, ["hum"], EVENING)
    m = dict(out["model"])
    m["arms"] = ["hum"]
    m["A"], m["b"], m["counts"] = {"hum": m["A"]["hum"]}, {"hum": m["b"]["hum"]}, {"hum": 3}
    again = cs.suggest(m, None, EVENING)
    assert set(again["model"]["arms"]) == {s.id for s in DEFAULT_TOOLKIT}
    assert again["model"]["counts"]["hum"] == 3


@pytest.mark.parametrize("ctx", [None, {}, {"hour": 24}, {"hour": "8"}, {"hour": 8, "earbuds": "yes"},
                                 {"hour": 8, "sleep_hours": "lots"}])
def test_bad_context(ctx):
    with pytest.raises(cs.BadRequest):
        cs.suggest(None, None, ctx)


def test_bad_rating():
    out = cs.suggest(None, ["hum"], EVENING)
    for args in [(out["model"], "hum", out["x"], "great"), (out["model"], "nope", out["x"], "helped"),
                 (out["model"], "hum", [1, 2], "helped"), (None, "hum", out["x"], "helped")]:
        with pytest.raises(cs.BadRequest):
            cs.rate(*args)
