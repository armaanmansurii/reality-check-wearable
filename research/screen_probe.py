"""Builds the real-vs-screen training set from COCO captions and trains the CLIP linear probe.

Data: phiyodr/coco2017 on Hugging Face (118,287 training photos, 5-7 captions each, image links to
images.cocodataset.org). Runs in Colab. See notebooks/week4_screen_classifier.ipynb.

Labels come from captions, so they're noisy: "a man on a tv screen" is labeled on-screen; a caption
about people with NO screen/picture words is labeled real. The notebook shows samples to check by eye.
"""
import re

PERSON = r"(man|men|woman|women|person|people|guy|girl|boy|lady|child|kid|player|anchor|newscaster|reporter|actor|face)"
SCREEN = r"(tv|t\.v\.|television|screen|monitor|computer screen|laptop screen|tablet|phone screen|display)"
ON_SCREEN = [
    re.compile(rf"\b{PERSON}\b[\w\s]{{0,20}}\b(on|in)\s+(a|the|an)?\s*(big |large |flat |small )?{SCREEN}\b", re.I),
    re.compile(rf"\b{SCREEN}\b\s+(showing|displaying|with|that shows|playing)\s+[\w\s]{{0,15}}\b{PERSON}\b", re.I),
]
NOT_REAL = re.compile(r"\b(tv|television|screen|monitor|laptop|computer|phone|tablet|picture|poster|photo|painting|"
                      r"statue|mannequin|mirror|reflection|drawing|cartoon|billboard|sign|magazine|video|game)\b", re.I)
HAS_PERSON = re.compile(rf"\b{PERSON}\b", re.I)
# captions about playing games or watching TV describe REAL people near a screen; too unclear to use
UNCLEAR = re.compile(r"\b(game|games|gaming|play|plays|playing|controller|wii|watch|watches|watching|"
                     r"in front of|looking at|sitting at)\b", re.I)


def label(captions):
    """'screen' if a caption clearly says a person is ON a screen, 'real' if people appear and no caption
    mentions screens or pictures at all, else None (skipped as unclear)."""
    hits = [c for c in captions if any(p.search(c) for p in ON_SCREEN)]
    if hits:
        return "screen" if any(not UNCLEAR.search(c) for c in hits) else None
    text = " ".join(captions)
    if HAS_PERSON.search(text) and not NOT_REAL.search(text):
        return "real"
    return None


def fit_probe(X_train, y_train, C=1.0):
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
    clf.fit(X_train, y_train)
    return clf


def probe_json(clf, model_name="openai/clip-vit-base-patch32", notes=""):
    return {"model": model_name, "coef": [round(float(v), 6) for v in clf.coef_[0]],
            "intercept": round(float(clf.intercept_[0]), 6), "notes": notes}
