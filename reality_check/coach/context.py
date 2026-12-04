"""Turns the moment of a button press into the numbers the coping recommender learns from.

Kept small on purpose: a few clear features learn faster from few episodes and are easy to explain.
The sensor features come from the check (see RealityChecker.sense): whether people were nearby,
whether others were talking, and whether it was loud. They are yes/no values, never the photo or audio.
No location tracking: "at home" is the user's own toggle in the app.
"""
FEATURES = ["const", "morning", "evening", "night", "at_home", "short_sleep",
            "people_nearby", "others_talking", "noisy"]

# Room loudness (RMS of the 10 s of sound, 0-1 scale) at or above which a place counts as noisy.
# A starting guess: replace it with a value from the team's own recordings (quiet room vs. busy place).
NOISY_RMS = 0.05


def time_bucket(hour):
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 18:
        return "afternoon"
    if 18 <= hour < 23:
        return "evening"
    return "night"


def is_noisy(noise_rms):
    return noise_rms is not None and noise_rms >= NOISY_RMS


def features(hour, at_home=False, sleep_hours=None, people_nearby=False, others_talking=False, noisy=False,
             short_sleep_below=6.0):
    """Returns the feature vector (list of floats, same order as FEATURES). Unknown (None) counts as 0."""
    b = time_bucket(hour)
    short = sleep_hours is not None and sleep_hours < short_sleep_below
    return [1.0, float(b == "morning"), float(b == "evening"), float(b == "night"),
            float(bool(at_home)), float(short), float(bool(people_nearby)), float(bool(others_talking)),
            float(bool(noisy))]


def features_from_context(hour, ctx, at_home=False, sleep_hours=None):
    ctx = ctx or {}
    return features(hour, at_home=at_home, sleep_hours=sleep_hours, people_nearby=ctx.get("people_nearby"),
                    others_talking=ctx.get("others_talking"), noisy=is_noisy(ctx.get("noise_rms")))


def no_one_detected(ctx):
    """True only when the sensors positively found no one nearby and no one else talking."""
    ctx = ctx or {}
    return ctx.get("people_nearby") is False and ctx.get("others_talking") is False


def situation(hour, earbuds=False, no_one_detected=False, check_shown=False):
    """What's possible right now, for Toolkit.allowed()."""
    return {"earbuds": bool(earbuds), "no_one": bool(no_one_detected), "daytime": 7 <= hour < 22,
            "check_shown": bool(check_shown)}
