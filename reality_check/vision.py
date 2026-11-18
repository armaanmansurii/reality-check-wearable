"""Vision-language models that return the chance the answer is "yes".

Every model has the same method, `p_yes(image, question) -> float`, so they can be swapped by changing
Settings.vision_model. Heavy libraries are imported only when a model is created.
"""


def pick_device():
    """CUDA on Colab, Apple GPU (MPS) on a Mac laptop, otherwise CPU."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class BlipVQA:
    name = "BLIP VQA"

    def __init__(self, device=None):
        import torch
        from transformers import BlipForQuestionAnswering, BlipProcessor
        self.torch = torch
        self.device = device or pick_device()
        self.processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
        self.model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base").to(self.device).eval()
        tok = self.processor.tokenizer
        self.yes_id = tok.convert_tokens_to_ids("yes")
        self.no_id = tok.convert_tokens_to_ids("no")

    def p_yes(self, image, question):
        torch = self.torch
        inputs = self.processor(image, question, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=1, output_scores=True, return_dict_in_generate=True)
        logits = out.scores[0][0].float()
        return torch.stack([logits[self.yes_id], logits[self.no_id]]).softmax(0)[0].item()


class QwenVL:
    name = "Qwen2-VL 2B"
    PROMPT = "This photo was taken by a camera worn on someone's chest. {q} Answer yes or no."

    def __init__(self, device=None, prompt=None):
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        self.torch = torch
        self.device = device or pick_device()
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        model_id = "Qwen/Qwen2-VL-2B-Instruct"
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        tok = self.processor.tokenizer
        self.yes_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ["yes", "Yes"]})
        self.no_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ["no", "No"]})
        self.prompt = prompt or self.PROMPT

    def p_yes(self, image, question):
        torch = self.torch
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.prompt.format(q=question)}]}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits[0, -1].float()
        yes = torch.logsumexp(logits[self.yes_ids], 0)
        no = torch.logsumexp(logits[self.no_ids], 0)
        return torch.stack([yes, no]).softmax(0)[0].item()


def load_vision_model(name="blip", device=None):
    name = name.lower()
    if name == "blip":
        return BlipVQA(device)
    if name == "qwen":
        return QwenVL(device)
    raise ValueError(f"Unknown vision model: {name!r} (use 'blip' or 'qwen')")
