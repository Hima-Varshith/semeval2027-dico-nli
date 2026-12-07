"""Scoring: the official scorer, an independent re-implementation, and a pair-level bootstrap.

Every headline number comes from the unmodified official scorer (`official_scores`).
`our_scores` and `scores_from_weights` re-implement the same three metrics so that
they can be checked against the official code and reused inside the bootstrap.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .labels import LABELS, REVERSE

METRICS = ["weighted_f1", "soft_cons", "hard_cons"]
BUCKETS = ["A: correct + consistent", "B: consistent but wrong",
           "C: half correct", "D: wrong + inconsistent"]
LABEL_INDEX = {label: i for i, label in enumerate(LABELS)}
N_BOOT = 2000
SEED = 17


def write_predictions(instance_ids, labels, path):
    """Write a submission-format CSV: exactly two columns, instance_id,label."""
    pd.DataFrame({"instance_id": list(instance_ids), "label": list(labels)}).to_csv(path, index=False)
    return path


def official_scores(prediction_path, reference_path, official_dir):
    """Run the unmodified official scorer (from a clone of the task repo) and return its three scores."""
    official_dir = str(Path(official_dir).resolve())
    if official_dir not in sys.path:
        sys.path.insert(0, official_dir)
    from evaluation_functions import score_files  # official code, imported unchanged
    report = score_files(str(reference_path), str(prediction_path), write_outputs=False)
    return {"weighted_f1": report.weighted_f1, "soft_cons": report.soft_cons, "hard_cons": report.hard_cons}


def pair_table(reference, predictions):
    """One row per reversible pair: gold and predicted labels for both directions, plus its bucket."""
    gold = dict(zip(reference["instance_id"], reference["label"]))
    pred = dict(zip(predictions["instance_id"], predictions["label"]))
    linked = reference[reference["reverse_pair_id"] != ""]
    first = linked[linked["instance_id"] < linked["reverse_pair_id"]]     # keep each pair once
    pairs = pd.DataFrame({"id_a": first["instance_id"].values, "id_b": first["reverse_pair_id"].values})
    for side in ["a", "b"]:
        pairs[f"gold_{side}"] = pairs[f"id_{side}"].map(gold)
        pairs[f"pred_{side}"] = pairs[f"id_{side}"].map(pred)
    pairs["n_correct"] = ((pairs["pred_a"] == pairs["gold_a"]).astype(int)
                          + (pairs["pred_b"] == pairs["gold_b"]).astype(int))
    pairs["consistent"] = (pairs["pred_a"].isin(REVERSE.keys())
                           & (pairs["pred_b"] == pairs["pred_a"].map(REVERSE)))
    pairs["bucket"] = np.select(
        [pairs["n_correct"] == 2, pairs["consistent"], pairs["n_correct"] == 1],
        BUCKETS[:3], default=BUCKETS[3],
    )
    return pairs


def our_scores(reference, predictions):
    """Weighted F1, SoftCons and HardCons, computed independently of the official code."""
    merged = reference[["instance_id", "label"]].merge(
        predictions, on="instance_id", suffixes=("_gold", "_pred"), validate="one_to_one")
    assert len(merged) == len(reference), "every reference instance needs exactly one prediction"
    pairs = pair_table(reference, predictions)
    return {
        "weighted_f1": float(f1_score(merged["label_gold"], merged["label_pred"], labels=LABELS,
                                      average="weighted", zero_division=0)),
        "soft_cons": float(pairs["consistent"].mean()),
        "hard_cons": float((pairs["n_correct"] == 2).mean()),
    }


def unit_table(reference, predictions):
    """One row per source pair (the bootstrap unit): 4x4 confusion counts and, if reversible, its outcome."""
    pred = dict(zip(predictions["instance_id"], predictions["label"]))
    rows = reference[["instance_id", "pair_id", "label"]].copy()
    rows["pred"] = rows["instance_id"].map(pred)
    assert rows["pred"].notna().all(), "missing predictions"
    rows["cell"] = rows["label"].map(LABEL_INDEX) * 4 + rows["pred"].map(LABEL_INDEX)
    pair_ids = np.sort(rows["pair_id"].unique())
    conf = (pd.crosstab(rows["pair_id"], rows["cell"])
            .reindex(index=pair_ids, columns=range(16), fill_value=0).to_numpy())
    pairs = pair_table(reference, predictions)
    pairs.index = pairs["id_a"].map(dict(zip(reference["instance_id"], reference["pair_id"])))
    pairs = pairs.reindex(pair_ids)                        # NEG units get NaN
    return {
        "pair_ids": pair_ids,
        "conf": conf,                                       # (n_units, 16)
        "reversible": pairs["consistent"].notna().to_numpy(),
        "soft": pairs["consistent"].astype(float).to_numpy(),
        "hard": (pairs["n_correct"] == 2).astype(float).to_numpy(),
    }


def scores_from_weights(units, weights):
    """Official scores when unit i is counted weights[..., i] times. weights: (n_units,) or (B, n_units)."""
    w = np.atleast_2d(weights).astype(float)                         # (B, n)
    conf = (w @ units["conf"]).reshape(-1, 4, 4)                     # (B, gold, pred)
    tp = np.diagonal(conf, axis1=1, axis2=2)
    support = conf.sum(axis=2)
    predicted = conf.sum(axis=1)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    weighted_f1 = (support * f1).sum(axis=1) / support.sum(axis=1)
    rev = units["reversible"]
    w_rev = w[:, rev]
    soft = (w_rev @ units["soft"][rev]) / w_rev.sum(axis=1)
    hard = (w_rev @ units["hard"][rev]) / w_rev.sum(axis=1)
    return np.stack([weighted_f1, soft, hard], axis=1)               # (B, 3)


def bootstrap_weights(n_units, n_boot=N_BOOT, seed=SEED):
    """Each row: how many times each source pair is drawn when resampling n_units pairs with replacement."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_units, np.full(n_units, 1 / n_units), size=n_boot)


def mean_scores(unit_list, weights):
    """Scores averaged over seeds (a list of unit tables), for every row of weights."""
    return np.mean([scores_from_weights(u, weights) for u in unit_list], axis=0)


def compare(units_a, units_b, weights):
    """Paired bootstrap of A minus B (lists of per-seed unit tables, same resamples for both)."""
    ones = np.ones(weights.shape[1])
    point_diff = (mean_scores(units_a, ones) - mean_scores(units_b, ones))[0]
    boot_diff = mean_scores(units_a, weights) - mean_scores(units_b, weights)
    low, high = np.percentile(boot_diff, [2.5, 97.5], axis=0)
    return pd.DataFrame({"diff": point_diff, "ci_low": low, "ci_high": high,
                         "P(A not better)": (boot_diff <= 0).mean(axis=0)}, index=METRICS)
