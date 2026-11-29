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


# Calm step: the badge guides slow breathing. Breathe IN while it pulses, OUT while it's still.
# 4 s in, 6 s out = 6 breaths a minute; 6 cycles = 1 minute. Pulses (not one long buzz) feel gentler.
BREATHING = {"inhale_ms": 4000, "exhale_ms": 6000, "cycles": 6, "pulse_on_ms": 200, "pulse_off_ms": 200}
MAX_BREATH_CYCLES = 12   # never longer than 2 minutes without the user asking again


def breathing_cycle(inhale_ms=4000, exhale_ms=6000, pulse_on_ms=200, pulse_off_ms=200):
    """One breath as a vibration pattern: soft pulses for the in-breath, then stillness for the out-breath."""
    pattern, t = [], 0
    while t + pulse_on_ms <= inhale_ms:
        pattern += [pulse_on_ms, pulse_off_ms]
        t += pulse_on_ms + pulse_off_ms
    pattern[-1] += exhale_ms + (inhale_ms - t)     # the last pause stretches through the out-breath
    return pattern


def legend():
    """Every pattern in a fixed order, for the app's legend and practice screen."""
    return [{"pattern": n, "feel": FEEL[n], "meaning": MEANING[n], "ms": PATTERNS[n]} for n in PATTERNS]


def pattern_for(answer, crisis=False):
    """Name of the pattern for an answer from RealityChecker.check()."""
    if crisis:
        return "crisis"
    return answer if answer in PATTERNS else "unavailable"
