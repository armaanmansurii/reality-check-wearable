"""Our own trained camera model: is the person in this photo real, or on a TV / computer / phone screen?

How it's built (notebooks/week4_screen_classifier.ipynb, Colab):
  1. COCO captions (118k photos) are searched for photos of people ON screens ("a man on a tv screen")
     and photos of real people with no screen words. Caption labels are noisy, so a sample is checked by eye.
  2. CLIP (openai/clip-vit-base-patch32) turns each photo into 512 numbers.
  3. A logistic regression learns real vs. on-screen from those numbers (a "linear probe").
  4. It's compared against zero-shot CLIP (no training, just text prompts) and tested on our own photos.
The result is a small JSON file (512 weights + 1 bias) saved as reality_check/models/screen_probe.json.

At run time the quick check asks it only when a person AND a screen are both in view.
"""
import json
from pathlib import Path

import numpy as np

PROBE = Path(__file__).with_name("models") / "screen_probe.json"


class CLIPEmbedder:
    def __init__(self, model_name="openai/clip-vit-base-patch32"):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.model = CLIPModel.from_pretrained(model_name).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)

    def embed(self, image):
        with self.torch.no_grad():
            f = self.model.get_image_features(**self.processor(images=image, return_tensors="pt"))
        v = f[0].numpy()
        return v / np.linalg.norm(v)


class ScreenClassifier:
    def __init__(self, probe, embedder=None):
        """probe: dict with "coef" (list), "intercept" (float), "model" (CLIP name)."""
        self.coef = np.array(probe["coef"], np.float32)
        self.intercept = float(probe["intercept"])
        self.model_name = probe.get("model", "openai/clip-vit-base-patch32")
        self._embedder = embedder

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = CLIPEmbedder(self.model_name)
        return self._embedder

    def p_on_screen(self, image):
        z = float(self.embedder.embed(image) @ self.coef + self.intercept)
        return 1.0 / (1.0 + np.exp(-z))

    @classmethod
    def load(cls, path=PROBE, embedder=None):
        """Returns None if no trained probe has been added yet (the vision model is used instead)."""
        p = Path(path)
        if not p.exists():
            return None
        return cls(json.loads(p.read_text()), embedder=embedder)
