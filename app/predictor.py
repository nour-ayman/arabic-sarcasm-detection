"""Loads the trained Phase 2 model and scores one tweet at a time."""
import re
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.phase2 import config
from src.phase2.model import MarbertClassifier
from src.phase2.preprocessing_v2 import clean_v3

MODEL_DIR = Path(__file__).resolve().parent / "model"
MODEL_FILE = MODEL_DIR / "sentiment_seed42.pt"
BASE_DIR = MODEL_DIR / "marbert_files"  # el tokenizer w el config, aashan el app yeshtaghal men gheir net ba3d awel marra
ARABIC = re.compile(r"[\u0621-\u064A]")


class Predictor:
    def __init__(self, model_file=MODEL_FILE, base=None):
        if not Path(model_file).exists():
            raise FileNotFoundError(f"Model file not found: {model_file}")

        # awel marra benazzel el tokenizer w el config (hagat soghayara) w ne7fazhom ganb el model
        source = base or (BASE_DIR if (BASE_DIR / "config.json").exists() else config.MODEL_NAME)
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        self.model = MarbertClassifier(source, use_sentiment=True, pretrained=False)
        if base is None and source == config.MODEL_NAME:
            self.tokenizer.save_pretrained(BASE_DIR)
            self.model.bert.config.save_pretrained(BASE_DIR)

        # el model metsayev 16-bit aashan hagmo ye'el, fa benraga3o 32-bit 3ashan el CPU
        state = torch.load(model_file, map_location="cpu", weights_only=True)
        self.model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
        self.model.eval()

    @torch.no_grad()
    def predict(self, tweet):
        """Return the cleaned text and the probability of sarcasm (0 to 1)."""
        # lazem nafs el cleaning ely el model etdarrab 3aleh bel zabt
        cleaned = clean_v3(tweet)
        if not ARABIC.search(cleaned):
            raise ValueError("Please write the tweet in Arabic letters.")
        batch = self.tokenizer(cleaned, truncation=True, max_length=config.MAX_LEN, return_tensors="pt")
        logits, _ = self.model(batch["input_ids"], batch["attention_mask"])
        return {"cleaned": cleaned, "prob": round(torch.softmax(logits, dim=1)[0, 1].item(), 4)}
