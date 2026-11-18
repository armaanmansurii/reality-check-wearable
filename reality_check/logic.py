"""Pure decision logic: no models, no files. Shared by the notebooks and the server.

Kept dependency-free so it can be tested anywhere and behaves identically everywhere.
"""
import re

CANT = "cant_tell"

PERSON = re.compile(r"\b(someone|somebody|anyone|person|people|man|woman|kid|child)\b", re.I)
PICTURE = re.compile(r"\b(screen|tv|television|monitor|laptop|phone|picture|photo|poster|mirror|painting)\b", re.I)
PRESENCE = re.compile(r"\b(real|in the room|with me)\b", re.I)
NEAR = re.compile(r"(in front of me|near me|close to me|next to me|beside me)", re.I)
SOUND = re.compile(r"\b(hear|heard|hearing|talk|talking|voice|voices|sound|sounds|noise|saying|say|said|whisper|whispering|music|knock|knocking|calling)\b", re.I)


def decide(p_yes, band):
    """Turn the model's chance of 'yes' into yes / no / cant_tell."""
    lo, hi = band
    if p_yes >= hi:
        return "yes"
    if p_yes <= lo:
        return "no"
    return CANT


def route(question):
    """Decide which check answers a question.

    Returns one of: "sound", "screen check", "distance check", "person guard", "vision model".
    """
    if SOUND.search(question):
        return "sound"
    if PERSON.search(question) and not PICTURE.search(question):
        if NEAR.search(question):
            return "distance check"
        if PRESENCE.search(question):
            return "screen check"
        return "person guard"
    return "vision model"


def final_answer(p_yes, kind, summary, band, near_height):
    """Combine the vision model's confidence with YOLO's people/screen summary.

    summary: dict with real_people, people_on_screens, screens, tallest_real_person
    Returns (answer, reason).
    """
    vlm = decide(p_yes, band)
    if kind == "screen check":
        if summary["real_people"] > 0:
            return "yes", "YOLO found a real person"
        if summary["people_on_screens"] > 0:
            return "no", "only people on screens"
        return vlm, "YOLO found no one; using vision model"
    if kind == "distance check":
        if summary["real_people"] > 0:
            tallest = summary["tallest_real_person"]
            near = tallest >= near_height
            return ("yes" if near else "no"), f"tallest real person fills {tallest:.0%} of the photo"
        if vlm == "yes":
            return CANT, "vision model says yes but YOLO found no real person"
        return "no", "no real person found"
    if kind == "person guard" and vlm == "yes" and summary["real_people"] == 0 and summary["people_on_screens"] > 0:
        return "no", "vision model said yes, but the only people are on screens"
    return vlm, "vision model"
