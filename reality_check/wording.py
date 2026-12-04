"""The exact sentences the app shows on screen (and speaks through earbuds only if the user turns voice on).
Matches the App Build Guide.

Rule: never say "hallucinating", "not real", "imagining", "in your head", or "nothing is there".
Change wording here only; the app displays whatever `spoken` the server sends.
"""

CAMERA = {
    "yes": "Yes, I can see that.",
    "no": "I don't see that right now.",
    "cant_tell": "I can't tell. That may be outside what I can see.",
    "unavailable": "I can't check right now.",
}

SOUND = {
    "yes": "Yes, I hear someone talking nearby.",
    "no": "I don't hear anyone talking right now.",
    "cant_tell": "I can't tell. The sound isn't clear enough.",
    "tv_or_music": "I hear a TV or music, not a person nearby.",
    "unavailable": "I can't check right now.",
}

# One press, no question: Vera checks for people nearby (camera) and other people talking (sound).
QUICK = {
    "yes_person": "I can see someone near you.",
    "yes_person_far": "I can see someone, but not close to you.",
    "cant_tell_screen": "I see a person, but they might be on a screen.",
    "yes_talking": "I hear someone else talking nearby.",
    "tv_or_music": "That seems to be a TV, music, or a screen, not a person in the room.",
    "no": "I don't see or hear anyone else right now.",
    "cant_tell_sound": "I don't see anyone near you. I can't tell about the sound.",
    "cant_tell": "I can't tell right now.",
    "unavailable": "I can't check right now.",
}

CRISIS = "It sounds like you're going through something really hard. You don't have to handle this alone."

BANNED = ["hallucinat", "not real", "imagining", "in your head", "nothing is there"]


def spoken(answer, source):
    table = SOUND if source == "sound" else CAMERA
    return table.get(answer, table["unavailable"])
