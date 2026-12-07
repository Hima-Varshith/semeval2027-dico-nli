"""Turning saved logits into labels.

Every model is scored on both input orders, (text1, text2) and (text2, text1).
`combine_orders` merges the two views; with logit averaging the two orders'
scores are exact mirror images, so predictions are consistent by construction
(except NEG, which the official scorer never counts as consistent).
"""
import numpy as np
import pandas as pd

from .labels import ID2LABEL, LABELS, NEG_ID, REV_PERMUTATION

P = REV_PERMUTATION
LOGIT_COLUMNS = [f"logit_{label}" for label in LABELS]
METHODS = ["raw", "prob_avg", "logit_avg", "joint"]


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def combine_orders(original, swapped, method="logit_avg"):
    """Scores for (text1, text2) using both input orders.

    original: (N, 4) logits for (text1, text2); swapped: (N, 4) logits for (text2, text1).
    joint decoding gives exactly the same argmax as logit averaging.
    """
    if method == "raw":
        return original
    if method == "prob_avg":
        return 0.5 * (softmax(original) + softmax(swapped)[:, P])
    if method == "logit_avg":
        return 0.5 * (original + swapped[:, P])
    if method == "joint":
        return log_softmax(original) + log_softmax(swapped)[:, P]
    raise ValueError(f"unknown method: {method}")


def predict_with_neg_threshold(original, swapped, threshold):
    """Logit averaging, then NEG if P(NEG) > threshold, otherwise the best of BWD / EQ / FWD."""
    probs = softmax(combine_orders(original, swapped, "logit_avg"))
    best_relation = probs[:, :NEG_ID].argmax(axis=1)
    return np.where(probs[:, NEG_ID] > threshold, NEG_ID, best_relation)


def ids_to_labels(ids):
    return [ID2LABEL[int(i)] for i in ids]


def save_logits(instance_ids, logits_original, logits_swapped, path):
    """Write the standard 2 x N logit file: one row per (instance, input order)."""
    frames = []
    for order, logits in [("original", logits_original), ("swapped", logits_swapped)]:
        df = pd.DataFrame(np.asarray(logits), columns=LOGIT_COLUMNS)
        df.insert(0, "input_order", order)
        df.insert(0, "instance_id", list(instance_ids))
        frames.append(df)
    pd.concat(frames, ignore_index=True).to_csv(path, index=False)
    return path


def load_logits(path, instance_ids=None):
    """Return (instance_ids, original (N, 4), swapped (N, 4)), optionally reordered to instance_ids."""
    df = pd.read_csv(path)
    original = df[df["input_order"] == "original"].set_index("instance_id")
    swapped = df[df["input_order"] == "swapped"].set_index("instance_id")
    ids = list(original.index) if instance_ids is None else list(instance_ids)
    return ids, original.loc[ids, LOGIT_COLUMNS].to_numpy(), swapped.loc[ids, LOGIT_COLUMNS].to_numpy()
