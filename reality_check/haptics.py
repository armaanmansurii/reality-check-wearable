"""Vibration patterns: the main way the user gets an answer without anyone else noticing.

One source of truth for both the badge's motor and Android phones. Patterns use the browser's
navigator.vibrate format: milliseconds of [buzz, pause, buzz, pause, ...].

Design rule: patterns differ by NUMBER and LENGTH of pulses so they can be told apart without looking.
Run the blind "feel test" in the Hardware Guide before changing any pattern, and have the clinician or
NAMI contact review them.
"""

PATTERNS = {
    "listening":   [40],                 # tiny tick: button press registered, ask your question
    "yes":         [150, 120, 150],      # two short: I detect it
    "no":          [500],                # one long: I don't detect it
    "cant_tell":   [100, 100, 100, 100, 100],   # three short: I can't tell
    "tv_or_music": [500, 150, 150],      # long + short: it's a TV or music, not a person
    "unavailable": [100, 150, 600],      # short + long: I can't check right now
    "crisis":      [400, 300, 400],      # two long: look at your phone for support
}

MAX_TOTAL_MS = 2000   # no pattern may run longer than this

# What the user feels, and what it means. The app shows this in its "Learn the buzzes" screen.
FEEL = {
    "listening":   "One tiny tick",
    "yes":         "Two short",
    "no":          "One long",
    "cant_tell":   "Three short",
    "tv_or_music": "Long + short",
    "unavailable": "Short + long",
    "crisis":      "Two long",
}
MEANING = {
    "listening":   "Got your question",
    "yes":         "Yes, I detect it",
    "no":          "I don't detect it",
    "cant_tell":   "I can't tell",
    "tv_or_music": "It's a TV or music, not a person",
    "unavailable": "I can't check right now",
    "crisis":      "Look at your phone for support",
}

# The device only checks when the user asks (button press or, later, a wake phrase).
# It never listens on its own and never decides by itself that someone is hallucinating.


def legend():
    """Every pattern in a fixed order, for the app's legend and practice screen."""
    return [{"pattern": n, "feel": FEEL[n], "meaning": MEANING[n], "ms": PATTERNS[n]} for n in PATTERNS]


def pattern_for(answer, crisis=False):
    """Name of the pattern for an answer from RealityChecker.check()."""
    if crisis:
        return "crisis"
    return answer if answer in PATTERNS else "unavailable"
