"""Shared Phase 2 training loop. Every role uses it, so results stay comparable."""
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from transformers.utils import logging as hf_logging

from src.evaluation import compute_metrics
from src.phase2 import config
from src.phase2.losses import weighted_ce
from src.phase2.model import MarbertClassifier

hf_logging.set_verbosity_error()
SENTIMENTS = {"NEG": 0, "NEU": 1, "POS": 2}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_class_weights(train_df, device):
    n_neg, n_pos = (train_df["label"] == 0).sum(), (train_df["label"] == 1).sum()
    return torch.tensor([1.0, n_neg / n_pos], dtype=torch.float32, device=device)


def make_loader(df, text_col, tokenizer, shuffle):
    encodings = tokenizer(df[text_col].fillna("").tolist(), truncation=True, max_length=config.MAX_LEN)
    rows = [
        (ids, label, SENTIMENTS[sent])
        for ids, label, sent in zip(encodings["input_ids"], df["label"].tolist(), df["sentiment"])
    ]

    # kol batch tool-ha 3ala ad atwal tweet feeha bas, w da asra' keteer men tool sabet
    def collate(batch):
        ids, labels, sents = zip(*batch)
        padded = tokenizer.pad({"input_ids": list(ids)}, return_tensors="pt")
        return padded["input_ids"], padded["attention_mask"], torch.tensor(labels), torch.tensor(sents)

    return DataLoader(rows, batch_size=config.BATCH_SIZE, shuffle=shuffle, collate_fn=collate)


# betragga3 ehtemal el sarcasm lekol tweet (men 0 le 1)
@torch.no_grad()
def predict_probs(model, loader, device):
    model.eval()
    probs = []
    for ids, mask, _, _ in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits, _ = model(ids.to(device), mask.to(device))
        probs.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu())
    return torch.cat(probs).numpy()


def train_one(name, train_df, val_df, text_col, tokenizer, device, seed=42, epochs=config.EPOCHS,
              lr=config.LR, dropout=config.DROPOUT, pooling="cls", sentiment_weight=0.0,
              loss_fn=None, on_epoch=None, test_df=None, model_path=None):
    """Train once and return (metrics, val probabilities, test probabilities) from the best validation epoch."""
    set_seed(seed)
    train_loader = make_loader(train_df, text_col, tokenizer, shuffle=True)
    val_loader = make_loader(val_df, text_col, tokenizer, shuffle=False)

    model = MarbertClassifier(config.MODEL_NAME, pooling, dropout, sentiment_weight > 0).to(device)
    class_weights = get_class_weights(train_df, device)
    criterion = loss_fn(class_weights) if loss_fn else weighted_ce(class_weights)
    sentiment_criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)
    steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(config.WARMUP * steps), steps)
    # mixed precision: arkam 16-bit badal 32 aashan el GPU yeb'a asra'
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    keep_model = test_df is not None or model_path is not None
    best, best_probs, best_state, test_probs = None, None, None, None
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for ids, mask, labels, sents in train_loader:
            labels, sents = labels.to(device), sents.to(device)
            optimizer.zero_grad()
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits, sent_logits = model(ids.to(device), mask.to(device))
            loss = criterion(logits.float(), labels)
            if sentiment_weight > 0:
                loss = loss + sentiment_weight * sentiment_criterion(sent_logits.float(), sents)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            # law el khatwa et3adet (overflow) el scheduler mayetharraksh
            if scaler.get_scale() >= scale:
                scheduler.step()
            total_loss += loss.item() * len(labels)

        probs = predict_probs(model, val_loader, device)
        metrics = compute_metrics(val_df["label"], (probs >= 0.5).astype(int), "MARBERTv2", name, "val")
        if best is None or metrics["F1_sarc"] > best["F1_sarc"]:
            best, best_probs = {**metrics, "best_epoch": epoch}, probs
            if keep_model:
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        message = f"{name} | seed {seed} | Epoch {epoch}/{epochs} | Loss: {total_loss / len(train_df):.4f} | Val F1_sarc: {metrics['F1_sarc']:.4f}"
        print(message + (on_epoch() if on_epoch else ""))

    # benraga3 ahsan epoch, w ba3daha bas ben7seb el test (mabye2asarsh 3ala el tadreeb aw el ekhteyar)
    if keep_model:
        model.load_state_dict(best_state)
    if test_df is not None:
        test_probs = predict_probs(model, make_loader(test_df, text_col, tokenizer, shuffle=False), device)
    if model_path is not None:
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in best_state.items()}, model_path)

    del model, optimizer
    torch.cuda.empty_cache()
    return best, best_probs, test_probs


def run_all(experiments, seeds, train_df, val_df, text_col, out_dir, test_df=None, model_dir=None):
    """Run every experiment for every seed, save after each one, and skip finished ones."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "results.csv"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)

    rows = pd.read_csv(csv_path).to_dict("records") if csv_path.exists() else []
    done = {(r["features"], r["seed"], r["text_col"]) for r in rows}
    todo = [(name, s) for s in seeds for name in experiments if (name, s, text_col) not in done]
    print(f"Done: {len(done)} | To run: {len(todo)}")

    total_epochs = sum(experiments[name].get("epochs", config.EPOCHS) for name, _ in todo)
    start, finished = time.time(), 0

    # bye7seb el wa't el fadel men motawaset wa't el epochs ely khelset
    def time_left():
        nonlocal finished
        finished += 1
        minutes = (time.time() - start) / finished * (total_epochs - finished) / 60
        return f" | Fadel: ~{minutes:.0f} min"

    for name, seed in todo:
        model_path = Path(model_dir) / f"{name}_seed{seed}.pt" if model_dir else None
        metrics, probs, test_probs = train_one(
            name, train_df, val_df, text_col, tokenizer, device, seed=seed, on_epoch=time_left,
            test_df=test_df, model_path=model_path, **experiments[name])
        if test_probs is not None:
            np.save(out_dir / f"test_probs_{text_col}_{name}_seed{seed}.npy", test_probs)
        np.save(out_dir / f"probs_{text_col}_{name}_seed{seed}.npy", probs)
        rows.append({**metrics, "seed": seed, "text_col": text_col})
        pd.DataFrame(rows).to_csv(csv_path, index=False)
    return pd.DataFrame(rows)


def load_probs(out_dir, text_col, name, seed, split="val"):
    prefix = "test_probs" if split == "test" else "probs"
    return np.load(Path(out_dir) / f"{prefix}_{text_col}_{name}_seed{seed}.npy")
