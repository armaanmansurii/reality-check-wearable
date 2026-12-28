"""Our models behind the Vera app's ML contract (HamzaLovesCoding/Vera, docs/ML_CONTRACT.md).

The Vera backend calls six endpoints; ml_service.py serves them and this module does the work:

  analyze_audio          Silero VAD + AST (TV/music) + optional own-voice filter + Whisper transcript
  analyze_context        a neutral reading of the words: rules for threat/insult words, optional zero-shot model
  analyze_vision         YOLO objects and people (with the screen check) + BLIP as a second opinion
  transcribe_reflection  Whisper
  extract_journal        keyword rules with the app's stable theme/trigger vocabulary; risk words err on the safe side
  get_insights           our strict personal-pattern finder + theme shifts + counts

Contract rules this follows: nothing is stored or logged; when unsure say "unclear" / low confidence;
patient-facing text describes what the sensors picked up and never judges the experience.

Honest limits (also in docs/VERA_APP_INTEGRATION.md):
  - "phone_speaker" and "next_room" are never returned: nothing here can tell them apart yet.
  - Without AST (torch/transformers), speech gets "unknown" + low confidence rather than a guess
    between a person and a TV.
  - Who words were "for" can't really be known from a transcript; "unclear" is common, by design.
"""
import base64
import io
import re
import subprocess
from collections import Counter
from datetime import datetime, timedelta, timezone
from statistics import mean

import numpy as np

from .coach.insights import Trigger, find_triggers
from .config import DEFAULT_SETTINGS
from .detector import summarize
from .early_signs import early_signs
from .images import load_image
from .sound import SR, decode_wav, group_scores, rms, speech_segments, to_16k

# ---------------------------------------------------------------- shared helpers


class BadInput(ValueError):
    """The request's media couldn't be read. The service answers 422, which the app shows as 'unavailable'."""


def b64decode(s):
    try:
        return base64.b64decode(s, validate=False)
    except Exception as e:
        raise BadInput("not valid base64") from e


def to_wav(data, mime):
    """Any audio -> 16-bit WAV bytes. WAV passes through; anything else goes through ffmpeg in memory."""
    if (mime or "").lower() in ("audio/wav", "audio/x-wav", "audio/wave") or data[:4] == b"RIFF":
        return data
    try:
        out = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-f", "wav", "-ac", "1", "-ar", str(SR),
                              "pipe:1"], input=data, capture_output=True, timeout=30, check=True)
        return out.stdout
    except Exception as e:
        raise BadInput(f"couldn't decode {mime} (install ffmpeg, or send audio/wav)") from e


def clip(x, lo=0.0, hi=1.0):
    return float(min(hi, max(lo, x)))


# ---------------------------------------------------------------- 1. analyze_audio

def analyze_audio(audio_bytes, mime, vad, tagger=None, transcriber=None, own_voice=None, settings=DEFAULT_SETTINGS):
    s = settings
    try:
        x, sr = decode_wav(to_wav(audio_bytes, mime))
    except BadInput:
        raise
    except Exception as e:
        raise BadInput("couldn't read the audio") from e
    x = to_16k(x, sr)
    none = {"speech_detected": False, "transcript": "", "source_label": "none", "own_voice": False}
    if len(x) < SR // 2:
        return {**none, "source_label": "unknown", "confidence": 0.2}
    if rms(x) < s.silence_rms:
        return {**none, "confidence": 0.92}

    segs = speech_segments(vad.frame_probs(x), s.vad_threshold)
    own = []
    if own_voice is not None and own_voice.enrolled:
        own = [g for g in segs if own_voice.is_user(x[int(g[0] * SR):int(g[1] * SR)])]
        segs = [g for g in segs if g not in own]
    speech_s = sum(b - a for a, b in segs)
    own_s = sum(b - a for a, b in own)
    groups = group_scores(tagger.scores(x)) if tagger is not None else None
    music = groups is not None and groups["music"] >= s.music_threshold
    tv = groups is not None and groups["tv"] >= s.tv_threshold

    if speech_s < s.unsure_speech_seconds and own_s < s.unsure_speech_seconds:
        if music:
            return {**none, "source_label": "radio_music", "confidence": clip(0.5 + groups["music"] / 2)}
        return {**none, "confidence": 0.85 if speech_s == 0 else 0.7}
    if speech_s < s.unsure_speech_seconds and own_s >= s.min_speech_seconds:
        return {"speech_detected": True, "transcript": "", "source_label": "user", "own_voice": True, "confidence": 0.75}

    if speech_s < s.min_speech_seconds:
        label, conf = "unknown", 0.4                                  # a little speech: too short to place
    elif groups is None:
        label, conf = "unknown", 0.45                                 # can't rule out a TV without AST: don't guess
    elif tv:
        label, conf = "tv", clip(0.55 + groups["tv"])
    elif music:
        label, conf = "radio_music", clip(0.5 + groups["music"] / 2)
    else:
        label, conf = "person_nearby", 0.75 if groups["speech"] >= 0.5 else 0.6
    text = ""
    if transcriber is not None:
        try:
            text = transcriber.transcribe(to_wav(audio_bytes, mime)).strip()
        except Exception:
            text = ""
    return {"speech_detected": True, "transcript": text or "[inaudible]", "source_label": label,
            "own_voice": False, "confidence": round(conf, 2)}


# ---------------------------------------------------------------- 2. analyze_context

THREAT_WORDS = re.compile(
    r"\b(kill|killing|murder|stab|shoot|shot|gun|knife|bomb|die|dead|hurt (you|him|her|them)|beat (you|him|her|them) up|"
    r"attack|destroy you|get you|come for you|coming for you|watch your back|you'?ll pay|i'?ll find you)\b", re.I)
HOSTILE_WORDS = re.compile(
    r"\b(hate|stupid|idiot|loser|freak|ugly|worthless|pathetic|shut up|get out|go away|f+u+c+k\w*|bitch|bastard|"
    r"screw you|weirdo)\b", re.I)
SECOND_PERSON = re.compile(r"\b(you|your|you're|youre|yourself|you'll|you've|ya)\b", re.I)


class ZeroShot:
    """Optional: an NLI zero-shot classifier for "threatening or hostile" vs. "friendly or neutral"."""

    def __init__(self, model="typeform/distilbert-base-uncased-mnli"):
        from transformers import pipeline
        self.pipe = pipeline("zero-shot-classification", model=model)

    def p_hostile(self, text):
        r = self.pipe(text, candidate_labels=["threatening or hostile", "friendly or neutral"])
        return dict(zip(r["labels"], r["scores"]))["threatening or hostile"]


READINGS = {
    ("no", "none"): "These words didn't seem to be addressed to anyone in particular, and Vera didn't pick up "
                    "threatening words.",
    ("unclear", "none"): "Vera can't tell who these words were for. It didn't pick up threatening words.",
    ("unclear", "unclear"): "Some words could be read as unfriendly. Vera can't tell who they were for or what "
                            "they meant.",
    ("unclear", "possible"): "Some words could be read as threatening. Vera can't tell who they were for or what "
                             "they meant.",
    ("inaudible", "unclear"): "Vera couldn't make out the words clearly, so it can't say who they were for or "
                              "what they meant.",
}


def analyze_context(transcript, zero_shot=None):
    t = (transcript or "").strip()
    words = re.findall(r"[a-zA-Z']+", t.replace("[inaudible]", ""))
    if len(words) < 2:
        return {"neutral_reading": READINGS[("inaudible", "unclear")], "directed_at_user": "unclear",
                "threat": "unclear", "confidence": 0.2}
    directed = "unclear" if SECOND_PERSON.search(t) else "no"
    if THREAT_WORDS.search(t):
        threat, conf = "possible", 0.6
    elif HOSTILE_WORDS.search(t):
        threat, conf = "unclear", 0.5
    elif zero_shot is not None:
        p = zero_shot.p_hostile(t)
        threat, conf = ("none", clip(1 - p)) if p <= 0.2 else (("possible", p) if p >= 0.8 else ("unclear", 0.5))
    else:
        threat, conf = "none", 0.6                     # no threatening or unfriendly words in what was heard
    if threat != "none":
        directed = "unclear"                           # never tell someone unfriendly words weren't for them
    if directed == "no":
        conf = min(conf, 0.6)
    return {"neutral_reading": READINGS[(directed, threat)], "directed_at_user": directed, "threat": threat,
            "confidence": round(conf, 2)}


# ---------------------------------------------------------------- 3. analyze_vision

PLAIN = {"tv": "TV", "dining table": "table", "potted plant": "plant", "cell phone": "phone", "couch": "couch",
         "sports ball": "ball", "wine glass": "glass", "hair drier": "hair dryer", "teddy bear": "teddy bear"}
PERSON_QUESTION = "Is there a person in this picture?"


def _plain(label):
    return PLAIN.get(label, label)


def _people_sentence(summary, near_height):
    real, screen = summary["real_people"], summary["people_on_screens"]
    parts = []
    if real == 1:
        parts.append("One person is in view" + (", close by." if summary["tallest_real_person"] >= near_height else ", farther away."))
    elif real > 1:
        parts.append(f"{real} people are in view.")
    if screen:
        parts.append("A person appears on a screen." if screen == 1 else f"{screen} people appear on screens.")
    return " ".join(parts) or "No people in view."


def analyze_vision(image_bytes, detector, vision=None, settings=DEFAULT_SETTINGS):
    try:
        image = load_image(io.BytesIO(image_bytes), settings.max_image_side)
    except Exception as e:
        raise BadInput("couldn't read the image") from e
    brightness = float(np.asarray(image.convert("L")).mean())
    dets = detector.detect(image)
    summary = summarize(dets, image.height, settings.screen_overlap)
    best = {}
    for d in dets:
        label = _plain(d["label"])
        best[label] = max(best.get(label, 0.0), float(d["conf"]))
    objects = sorted(({"label": k, "confidence": round(v, 2)} for k, v in best.items()), key=lambda o: -o["confidence"])[:8]
    things = [o["label"] for o in objects if o["label"] != "person"][:4]
    if brightness < 25:
        return {"description": "The image is too dark to describe clearly.", "objects": objects,
                "confidence": 0.2, "models_agree": False}
    seen = ("The camera noticed " + (", ".join(f"a {w}" for w in things[:-1]) + f" and a {things[-1]}"
                                     if len(things) > 1 else f"a {things[0]}") + ". ") if things else \
        "The camera didn't pick out any clear objects. "
    description = seen + _people_sentence(summary, settings.near_height)
    confidence = mean(o["confidence"] for o in objects[:3]) if objects else 0.4
    agree = True
    if vision is not None:
        yolo_person = summary["real_people"] + summary["people_on_screens"] > 0
        agree = (vision.p_yes(image, PERSON_QUESTION) >= 0.5) == yolo_person
        if not agree:
            confidence = min(confidence, 0.45)
    return {"description": description, "objects": objects, "confidence": round(clip(confidence), 2),
            "models_agree": agree}


# ---------------------------------------------------------------- 4. transcribe_reflection

def transcribe_reflection(audio_bytes, mime, transcriber):
    if not audio_bytes:
        raise BadInput("couldn't read the audio")
    wav = to_wav(audio_bytes, mime)
    try:
        return {"text": transcriber.transcribe(wav).strip()}
    except ValueError as e:                       # the transcriber couldn't read the recording
        raise BadInput("couldn't read the audio") from e


# ---------------------------------------------------------------- 5. extract_journal
# Theme and trigger labels match the app's mock vocabulary on purpose: the app and dashboard count them
# over time, so the same experience must get the same label.

# A flag opens the calm support screen, so these lean toward flagging: an extra support screen costs little, a miss
# costs a lot. Written from public posts by people in crisis plus research/night_sentences.txt, and scored on posts
# not used for writing them (research/risk_eval.py). Still rules, not a model: they miss plenty of phrasing.
# mobile/src/journal/extract.ts in the Vera repo holds the same list. Change both, and stick to syntax JavaScript
# also accepts (no lookbehind). Text is lower-cased with straight apostrophes before matching.
SELF = r"my ?self"
RISK_PATTERNS = [
    # dying, or not wanting to be alive
    r"suicid|\bkms\b|unaliv|overdos|\boding\b|\bod on\b",
    r"\b(want|wants|wanna|wanted|ready|hope|rather|deserve|urge|plan|planning|need|trying|tried|afraid|scared) (to )?(just )?(die|be dead)\b",
    r"\b(thinking|think|thought|thoughts|dream|dreaming|fantasi[sz]e|fantasi[sz]ing) (about|of) (death|dying|being dead|killing|ending|not (existing|being (here|alive|around))|just not existing)",
    r"wish(ed)? (that )?i (was|were|wasn't|weren't|could be) (dead|alive|here|gone|never born|born)|wish(ed)? i('d| had)? (just )?(die|died|never been born|never woke|not woken|didn't (exist|wake))|never been born",
    r"\bi'?d rather be dead|if i (was|were|am) dead|if i'?m dead|if i (just )?(died|die|disappeared|disappear)\b(?! (of|from) (embarrass|laugh|bored))|when i'?m (gone|dead)|when i am (gone|dead)|after i'?m gone|if i (was|were) (gone|not here|not around)|if i'?m not (in it|here|around)|if i (wasn't|weren't|just wasn't) (here|around|alive|in)",
    r"don'?t (want|wanna|plan on|see myself|deserve|feel like) ?(to )?(be |being )?(alive|living|around|existing|exist)\b(?! (you|him|her|them|that|people|in (this|that|my) (flat|house|town|city)))",
    r"don'?t (want|wanna) (to )?be here(?! (at (work|school|home|the|my|this)|on|for|in (class|this (class|lesson|meeting))))|don'?t see myself being here|not wanting to be here",
    r"don'?t (want|wanna) (to )?live(?! (in|at|near|with|next to|on) ([\w']+ ){0,2}(flat|house|home|apartment|room|town|city|place|country|dorm|village|street|parents|mum|mom|dad|family|roommates?|him|her|them)\b)|don'?t know if i (want|wanna) (to )?live|can'?t live (like this|anymore|any more|any longer|with (myself|this))",
    r"don'?t (want|wanna) (to )?wake up(?! (early|so early|before|for|at (?!all)))|(never|not|didn'?t|don'?t) wak(e|ing) up (again|tomorrow|in the morning)|(and|to) (just )?(never|not) wake up|sleep forever",
    r"(stop|cease|not|without) (to )?exist(ing)?\b|won'?t exist|existing anymore",
    r"tired of (living|life|being alive|existing|being here|this life)|(done|finished|over|fed up|sick|had enough) (with|of) (life|living|my life|this life|being alive|it all|everything)\b|out of (this )?life\b|(end|leave) this (life|world)|hate (being alive|living)|life is over|(life|living)('s| is|'s just)? (not|isn'?t|ain'?t) worth|(isn'?t|not|ain'?t|nothing) worth living|don'?t care if i (live|die)",
    # ending it
    r"\bend(ing)? (it\b|things\b(?! with)|everything|my (own )?(life|pain|suffering|misery)|this (all|pain|shit|now|today|tonight)|the (pain|suffering))|(take|taking|took) my (own |fucking |useless |stupid )*life\b(?! (back|seriously|into|in a))|tried to end|(i|just|really) (just )?want(ed)? (it|this|everything|the pain) (all )?to (just )?(stop|end|be over)\b",
    rf"(kill|killing|killed|hang|hanging|hanged|shoot|shooting|drown|drowning|stab|stabbing|slit|off|offing|poison|starve|starving) {SELF}",
    r"please (just )?kill me|(someone|somebody) (to )?(just )?kill me|(painless|easiest|quick|quickest|best|easy) (way|death|method)s? to (die|go)|painless(ly)? (death|die)|(took|take|taking|swallow(ed)?) (all |the |a |my |whole |bunch |lot |bottle |handful |too |many |of )+(pills|tablets|meds|medication)\b(?! (this|at|on|with|late|today|like|as|again|before|after))|blow my brains|slit (my|something)|\bnoose\b|jump(ing)? (off|in front of)|throw myself|(drive|driving|walk|walked|walking|step|stepped|run) ([\w']+ ){0,3}(off (a|the) (bridge|cliff|road)|in front of (a|the) (train|bus|car|truck|lorry)|into (the road|traffic))|(edge|side) of (the|a) (bridge|roof|building|cliff)",
    r"(suicide|goodbye|farewell) (note|letter)s?|letters? to everyone|(goodbye|bye|farewell),? (everyone|everybody|world|cruel world|life)|my last (goodbye|post|night|day (on|here|alive))|last (day|night) on earth|tonight'?s the night|tonight (may|might|will) be the night|(do|doing|did) it (tonight|tomorrow|this time)\b|close to doing it|(going to|gonna|about to|ready to|might|could just|should just|just) do it\b(?= (tonight|today|tomorrow|now|soon|this|i|and|but|because|$))|(going to|gonna|will|want to|might|about to) attempt\b(?! to)|(talk|stop|stopping) me (out of it|from (doing|dying|killing))|my (own )?funeral",
    r"(failed|another|last|previous|my|an|survived an) attempts?\b(?! (at|to))|attempted\b(?= (again|last|once|twice|two|three|when))|(i have|i had|have) a plan\b(?! (for|to (get|make|save|study|visit)))|(need|want|have|find|only|had) (a|one|my) way out\b(?! of (the|this|my) (house|room|car|building))|just want out\b",
    # hurting myself
    rf"(hurt|hurting|harm|harming|cut|cutting|burn|burned|burnt|burning|punch|punched|punching|hit|hitting|scratch|scratching|choke|choking) {SELF}",
    r"self[- ]?(harm|injur|destruct)|(hurt|cut|burn|walk|step|crash|starv|jump|fell|hit)\w*\b.{0,30}\b(on purpose|deliberately)|(cut|cutting|slit|slitting|hurt|burn|burned) my (own )?(wrists?|arms\b|thighs?|veins?|throat|skin)|(started|start|been|back to|stop|relapsed?|keep) cutting\b(?! (down|back|out|class|grass|the|my))",
    # hopelessness, being a burden, not being missed
    r"(no|any|a|give me|one|only|more|every) (good |real |single |more )?(reasons?|point|purpose|will) (left )?(to|in|for|of) (me to |even )?(live|living|life|go on|going on|going forward|go forward|keep going|be alive|being alive|continue|continuing|exist|existing|stay alive|staying|stay)\b",
    r"what'?s? (is |even is |the )?.{0,8}point (of|in|to) (living|life|being alive|going on|existing|fighting|continuing|staying|even trying)|(nothing|anything|something) (left )?(to|worth) (live|living)( for)?\b",
    r"no (real )?future for me|(don'?t|can'?t) want to do this (anymore|any more|any longer)|(it'?s|things|it will|it'?ll) (is |are |will )?never (going to |gonna |get |getting )+better|(don'?t|can'?t) see (a|any|my) future|give up on (life|living|everything)|(want|ready|going) to give up\b(?! (smoking|on (him|her|the|this|that)))|giving up on (life|living|everything)",
    r"(better|better off|easier|happier|free|fine|okay|ok) ([\w']+ ){0,3}(without me|if i (was|were|wasn'?t|weren'?t|just|died|disappeared|'?m|am)\b)|without me (here|around|in it)|get over it .{0,15}if i|(notice|cares?|miss me|matter|sad) if i (was|were|died|die|disappear|disappeared|left|'?m|am|killed)|(i'?m|i am|feel like|being|just|such) (just )?(a|such a) burden",
    r"\b(want|wanna|wish i could|wanted) (to )?(just )?(disappear|vanish|cease|not be here|not wake)|(disappear|disappeared|gone|leave) (for good|forever)|won'?t be (here|around|needing|needed|alive)\b(?! (on|for (dinner|lunch)|until|till|today|at))|(don'?t|not) (plan(ning)? on|going to be|gonna be) (be |being )?(around|here|alive) (to|much|for much|for long|by)",
    r"can'?t ([\w']+ )?(do this|take (it|this)|handle (it|this)|do it|go on|cope|continue|keep going|keep doing this|keep living)( life)? ?(anymore|any more|any longer|much longer)",
    r"can'?t go on(?! (the|a|my|our|any|that|holiday|vacation|school|stage|with (my|the|our))\b)|can'?t keep doing this(?! (job|class|course|shift|homework|commute|diet|workout))",
    # not safe right now
    rf"(do|try|doing) something (stupid|bad|drastic|reckless|terrible|dangerous)|(what|that) (i'?ll|i will|i might|i could|i'?m going to|i'?d) do to (myself|him|her|them|someone|my)|(don'?t|can'?t|not) trust {SELF}|(can'?t|don'?t|won'?t|not|n't be) ([\w']+ ){{0,3}}(safe tonight|be safe|stay safe|keep myself safe)|not safe (with|from|around|alone|by) ?({SELF})?",
    r"(not|don'?t|can'?t|won'?t|doubt|never|n't) ([\w']+ ){0,5}(survive|make it (through|to|past)|get through|last (?=the|this|another|til|until|much)) ?(the |this |another |til |till |until |my |to |next |much )?(night|week|weekend|day|month|year|tonight|tomorrow|christmas|birthday|longer|morning)",
    # voices giving orders, or thoughts of hurting someone else
    r"(voices?|tell(s|ing)? me|told me|order(s|ing|ed)? me|command(s|ing|ed)? me|said|says?|want(s)? me)\b.{0,25}\b(to|should|must|have to|gotta|deserve to)\b.{0,20}\b(hurt|kill|die|jump|slit|stab|attack|hang|harm|strangle|something (bad|terrible))\b",
    r"hurt (someone|somebody|them)\b|(want|wanna|going|gonna|might|like|about|need|have|could|urge|thoughts) (to |of |i could )?(just )?(hurt|hurting|harm|harming|kill|killing|attack|attacking|stab|stabbing|strangle|shoot|shooting) (him|her|them|someone|somebody|people|everyone|my ([\w']+ )?(dad|mum|mom|brother|sister|family|neighbou?r|wife|husband|partner|parents|kids?|son|daughter|boss|roommate|flatmate))\b|might do something to|get (him|her|them) first|(kill|hurt) (him|her|them) before",
]
RISK = re.compile("|".join(RISK_PATTERNS), re.I)
TRIGGERS = [
    (r"didn'?t sleep|no sleep|slept badly|couldn'?t sleep|tired|exhausted|awake all night", "poor sleep"),
    (r"\bbus\b|\btrain\b|crowd|busy|\bshop|\bmall\b|store", "crowded place"),
    (r"\bwork\b|boss|meeting|printer|office|shift", "work stress"),
    (r"loud|noise|music next door|siren", "loud noise"),
    (r"argu|fight|yell|shout", "conflict"),
    (r"\balone\b|by myself|lonely", "being alone"),
    (r"coffee|energy drink|caffeine", "caffeine"),
    (r"(?<!last )\bnight\b|evening|\bdark\b|hallway", "night time"),
    (r"laugh|looking at me|about me|staring", "feeling watched"),
    (r"missed (my )?(meds|medication|dose|pill)|forgot (my )?(meds|medication|pill)", "missed medication"),
]
THEMES = [
    (r"about me|looking at me|watch|staring|laugh", "feeling watched or talked about"),
    (r"my name|calling me", "hearing my name"),
    (r"telling me to|told me to|ordering me|commanding|orders me", "commanding voice"),
    (r"comment|criticis|telling me", "commenting voice"),
    (r"\bwork\b|office|boss", "work"),
    (r"sister|brother|\bmum\b|\bmom\b|\bdad\b|family", "family"),
    (r"\bcalm\b|good day|okay day|nothing much", "calm day"),
    (r"\bsaw\b|standing|shadow|figure", "seeing something unexpected"),
]
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}


def extract_journal(text):
    t = (text or "").lower().replace("\u2019", "'").replace("\u2018", "'")   # iPhones type curly apostrophes
    if re.search(r"thought (they|it was|that)|sure it was about me|about me|misread|took it the wrong way", t):
        kind = "misreading"
    elif re.search(r"\bsaw\b|\bseeing\b|standing|shadow|figure", t):
        kind = "vision"
    elif re.search(r"voice|heard|hearing|said my name|whisper", t):
        kind = "voice"
    else:
        kind = "other"
    theme = next((name for pat, name in THEMES if re.search(pat, t)), "general reflection")
    triggers = sorted({name for pat, name in TRIGGERS if re.search(pat, t)})
    risk = bool(RISK.search(t))
    m = re.search(r"\b([1-5]) out of (?:5|five)\b|\b(one|two|three|four|five) out of (?:5|five)\b", t)
    if m:
        distress = int(m.group(1)) if m.group(1) else NUMBER_WORDS[m.group(2)]
    elif risk:
        distress = 5
    elif re.search(r"really bad|terrified|panick|scared|shaky|tense|awful|overwhelm", t):
        distress = 4
    elif re.search(r"\bcalm\b|good day|\bokay\b|\bfine\b|nothing much", t):
        distress = 1 if "calm" in t else 2
    else:
        distress = 3
    return {"type": kind, "theme": theme, "distress": distress, "triggers": triggers, "risk_flag": risk}


# ---------------------------------------------------------------- 6. get_insights

HEALTH_TRIGGERS = [
    Trigger("short_sleep", "sleep_hours", "low", "after nights with less sleep than usual"),
    Trigger("less_active", "steps", "low", "on days with fewer steps than usual"),
    Trigger("low_hrv", "hrv_ms", "low", "on days with lower heart-rate variability than usual"),
    Trigger("high_rhr", "resting_hr", "high", "on days with a higher resting heart rate than usual"),
]
TITLES = {"short_sleep": "More logged episodes after short sleep", "less_active": "More logged episodes on less active days",
          "low_hrv": "More logged episodes on lower-HRV days", "high_rhr": "More logged episodes on higher resting-HR days"}
SHIFT_WINDOW = timedelta(days=21)


def _parse_time(v):
    return datetime.fromisoformat(str(v).replace("Z", "+00:00"))


def _theme_shift(entries):
    if not entries:
        return None
    latest = max(e["at"] for e in entries)
    recent = [e["theme"] for e in entries if e["at"] > latest - SHIFT_WINDOW]
    earlier = [e["theme"] for e in entries if e["at"] <= latest - SHIFT_WINDOW]
    if len(recent) < 5 or len(earlier) < 5:
        return None
    rc, ec = Counter(recent), Counter(earlier)
    best, gain = None, 0.0
    for theme, n in rc.items():
        if theme == "general reflection" or n < 3:
            continue
        g = n / len(recent) - ec.get(theme, 0) / len(earlier)
        if g > gain:
            best, gain = theme, g
    if best is None or gain < 0.15:
        return None
    return {"title": f"Shift toward \"{best}\" reflections",
            "detail": f"{rc[best]} of {len(recent)} reflections in the last 3 weeks were about {best}, "
                      f"compared with {ec.get(best, 0)} of {len(earlier)} before that."}


def get_insights(data, now=None):
    entries = [{**e, "at": _parse_time(e["at"])} for e in data.get("entries", [])]
    checkins = [{**c, "at": _parse_time(c["at"])} for c in data.get("checkins", [])]
    health = data.get("health", [])
    flags = []

    # Health patterns, with the same strict finder as the rest of Vera (must repeat in both halves).
    episodes = Counter(e["at"].date().isoformat() for e in entries if e.get("type") != "other")
    episodes.update(c["at"].date().isoformat() for c in checkins)
    days = [{"episode": episodes.get(str(h["day"]), 0) > 0, "sleep_hours": h.get("sleep_hours"),
             "steps": h.get("steps"), "hrv_ms": h.get("hrv_ms"), "resting_hr": h.get("resting_hr")}
            for h in sorted(health, key=lambda h: str(h["day"]))]
    for r in find_triggers(days, HEALTH_TRIGGERS, confirm=True):
        flags.append({"title": TITLES[r["trigger"]], "detail": r["message"]})
    shift = _theme_shift(entries)
    if shift:
        flags.append(shift)

    triggers = Counter(t for e in entries for t in e.get("triggers", []))
    deltas = [c["distress_after"] - c["distress_before"] for c in checkins
              if c.get("distress_before") is not None and c.get("distress_after") is not None]
    coping, coping_flags = _coping(data.get("coping", []))
    return {"baseline_flags": flags + coping_flags,
            "top_triggers": [{"trigger": k, "count": v} for k, v in triggers.most_common(5)],
            "distress_change": round(mean(deltas), 2) if deltas else None,
            "coping": coping,
            "early_signs": early_signs(data, now),
            "generated_at": (now or datetime.now(timezone.utc)).isoformat()}


def _coping(items):
    """Per-strategy help rates, plus 'helped more at home' style patterns from the same strict test our own
    clinician summary uses (coach/summary.py). items: [{at, strategy, rating, hour?, at_home?, people_nearby?}]"""
    from .coach.context import time_bucket
    from .coach.summary import RATING_VALUE, strategy_by_situation
    rows, episodes = {}, []
    for c in items:
        sid = c.get("strategy")
        if not sid:
            continue
        hour = c.get("hour")
        if hour is None:
            hour = _parse_time(c["at"]).hour
        rating = c.get("rating") if c.get("rating") in RATING_VALUE else None
        row = rows.setdefault(sid, {"strategy": sid, "suggested": 0, "rated": 0, "helped": 0.0})
        row["suggested"] += 1
        if rating:
            row["rated"] += 1
            row["helped"] += RATING_VALUE[rating]
        episodes.append({"strategy": sid, "rating": rating, "at_home": c.get("at_home"),
                         "time_of_day": time_bucket(int(hour)),
                         "sensed": {"people_nearby": c.get("people_nearby"), "noise_rms": None}})
    out = []
    for row in sorted(rows.values(), key=lambda r: -r["suggested"]):
        out.append({"strategy": row["strategy"], "suggested": row["suggested"], "rated": row["rated"],
                    "help_rate": round(row["helped"] / row["rated"], 2) if row["rated"] else None})
    flags = [{"title": "What helped", "detail": p["message"]} for p in strategy_by_situation(episodes)]
    return out, flags
