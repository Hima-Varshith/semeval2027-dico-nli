"""DeBERTa-v3 fine-tuning (configuration v1). Needs torch and transformers.

The model only ever sees the two texts: no IDs, reversal links or row counts.
"""
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSequenceClassification, DataCollatorWithPadding,
                          get_linear_schedule_with_warmup)

from .labels import ID2LABEL, LABEL2ID, LABELS

CONFIG = {
    "model_name": "microsoft/deberta-v3-base",
    "max_length": 64,
    "batch_size": 32,
    "learning_rate": 2e-5,
    "epochs": 5,
    "warmup_ratio": 0.1,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
}
SEEDS = [17, 18, 19, 20, 21]


def set_seed(seed):
    """Seed every random number generator that affects training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def encode_pairs(text1, text2, tokenizer, max_length=CONFIG["max_length"]):
    """Tokenize ordered pairs (text1 first). The ONLY inputs are the two lists of strings."""
    return tokenizer(list(text1), list(text2), truncation=True, max_length=max_length)


class PairDataset(Dataset):
    """Pre-tokenized ordered pairs, plus integer labels when available."""
    def __init__(self, text1, text2, tokenizer, labels=None, max_length=CONFIG["max_length"]):
        self.encodings = encode_pairs(text1, text2, tokenizer, max_length)
        self.labels = None if labels is None else [LABEL2ID[label] for label in labels]

    def __len__(self):
        return len(self.encodings["input_ids"])

    def __getitem__(self, i):
        item = {key: values[i] for key, values in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = self.labels[i]
        return item


def make_loader(dataset, tokenizer, shuffle, seed, batch_size):
    """Seeded shuffling for training (reproducible batch order); fixed order otherwise."""
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator,
                      collate_fn=DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt"))


def load_model(model_name, revision=None):
    """Pretrained encoder + a new, randomly initialised 4-label head, in float32."""
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, revision=revision, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID,
        ignore_mismatched_sizes=True)
    model = model.float()        # the base checkpoint is stored in float16; we train in float32
    assert all(p.dtype == torch.float32 for p in model.parameters()), "model is not float32"
    return model


def make_optimizer(model, learning_rate, weight_decay):
    """AdamW; no weight decay on biases and LayerNorm weights (all 1-dimensional parameters)."""
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}], lr=learning_rate)


def model_inputs(batch, device):
    """Only the tokenizer outputs go into the model; labels are kept out."""
    return {k: batch[k].to(device) for k in ("input_ids", "attention_mask", "token_type_ids") if k in batch}


@torch.no_grad()
def predict_logits(model, dataset, tokenizer, device, batch_size=64):
    """Logits for every item of a dataset, in dataset order. Shape (len(dataset), 4)."""
    model.eval()
    loader = make_loader(dataset, tokenizer, shuffle=False, seed=0, batch_size=batch_size)
    chunks = [model(**model_inputs(b, device)).logits.float().cpu() for b in loader]
    return torch.cat(chunks).numpy()


def train_one_run(seed, config, train_dataset, tokenizer, device, revision=None):
    """Fine-tune a fresh model with one seed; the final epoch is the model we report."""
    set_seed(seed)
    model = load_model(config["model_name"], revision).to(device)
    loader = make_loader(train_dataset, tokenizer, shuffle=True, seed=seed, batch_size=config["batch_size"])
    optimizer = make_optimizer(model, config["learning_rate"], config["weight_decay"])
    total_steps = len(loader) * config["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(config["warmup_ratio"] * total_steps), num_training_steps=total_steps)
    history = []
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        start, losses = time.time(), []
        for batch in loader:
            logits = model(**model_inputs(batch, device)).logits
            loss = F.cross_entropy(logits, batch["labels"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"])
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            losses.append(loss.item())
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "seconds": round(time.time() - start, 1)})
    return model, history
