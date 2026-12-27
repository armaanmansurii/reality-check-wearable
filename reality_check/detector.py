"""YOLO people-and-screens check (Fix 1 and Fix 2).

Finds every person and every screen (TV, laptop, phone). A person whose box sits mostly inside a
screen's box is counted as "on a screen". Also reports how tall the tallest real person is as a
share of the photo's height, for the distance check.
"""
import os

SCREEN_LABELS = {"tv", "laptop", "cell phone"}


def share_inside(inner, outer):
    """Fraction of box `inner` that lies inside box `outer`. Boxes are (x1, y1, x2, y2)."""
    w = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    h = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return w * h / area


def summarize(detections, image_height, screen_overlap):
    """detections: list of {"label", "box", "conf"}. Returns the people/screen summary used by logic.final_answer."""
    screens = [d for d in detections if d["label"] in SCREEN_LABELS]
    people = [d for d in detections if d["label"] == "person"]
    real, on_screen = [], []
    for p in people:
        inside = any(share_inside(p["box"], s["box"]) >= screen_overlap for s in screens)
        (on_screen if inside else real).append(p)
    tallest = max(((p["box"][3] - p["box"][1]) / image_height for p in real), default=0.0)
    return {"real_people": len(real), "people_on_screens": len(on_screen),
            "screens": len(screens), "tallest_real_person": round(tallest, 2)}


class PeopleScreenDetector:
    def __init__(self, weights="yolo11s.pt", confidence=0.35, screen_overlap=0.8):
        # Without this, ultralytics answers an unreadable photo by trying to pip install a package mid-request (~9 s).
        os.environ["YOLO_AUTOINSTALL"] = "false"  # read when ultralytics is first imported
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.confidence = confidence
        self.screen_overlap = screen_overlap

    def detect(self, image):
        r = self.model(image, conf=self.confidence, verbose=False)[0]
        return [{"label": self.model.names[int(c)], "box": b, "conf": round(float(s), 2)}
                for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]

    def summary(self, image):
        return summarize(self.detect(image), image.height, self.screen_overlap)
