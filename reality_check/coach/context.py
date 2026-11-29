"""Turns the moment of a button press into the numbers the coping recommender learns from.

Kept small on purpose: a few clear features learn faster from few episodes and are easy to explain.
No location tracking: "at home" is whatever the user's phone says when it's on their home Wi-Fi,
or what they set by hand.
"""
FEATURES = ["const", "morning", "evening", "night", "at_home", "short_sleep", "no_one_detected"]


def time_bucket(hour):
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 18:
        return "afternoon"
    if 18 <= hour < 23:
        return "evening"
    return "night"


def features(hour, at_home=False, sleep_hours=None, no_one_detected=False, short_sleep_below=6.0):
    """Returns the feature vector (list of floats, same order as FEATURES)."""
    b = time_bucket(hour)
    short = sleep_hours is not None and sleep_hours < short_sleep_below
    return [1.0, float(b == "morning"), float(b == "evening"), float(b == "night"),
            float(bool(at_home)), float(short), float(bool(no_one_detected))]


def situation(hour, earbuds=False, no_one_detected=False):
    """What's possible right now, for Toolkit.allowed()."""
    return {"earbuds": bool(earbuds), "no_one": bool(no_one_detected), "daytime": 7 <= hour < 22}
