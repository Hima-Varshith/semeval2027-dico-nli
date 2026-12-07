"""Re-score the selected system from the committed logits. No GPU or training needed.

    python scripts/reproduce_results.py --official-dir official_repo

Steps:
  1. raw / logit averaging / NEG threshold on the five dev seeds, scored with the official scorer
  2. re-select the NEG threshold on the training out-of-fold logits
  3. paired source-pair bootstrap: threshold vs. averaging, averaging vs. raw
  4. the five-seed logit ensemble (computed after the fact, reported separately)
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from dico_nli import OFFICIAL_COMMIT, OFFICIAL_REPO_URL
from dico_nli.data import data_path, load_csv
from dico_nli.decoding import combine_orders, ids_to_labels, load_logits, predict_with_neg_threshold
from dico_nli.evaluation import (bootstrap_weights, compare, official_scores, our_scores,
                                 unit_table, write_predictions)

ROOT = Path(__file__).resolve().parents[1]
LOGITS = ROOT / "outputs" / "logits"
SEEDS = [17, 18, 19, 20, 21]
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.05), 2)


def get_official_repo(path):
    """Use only the recorded official checkout; never silently score with another revision."""
    path = Path(path).resolve()
    if not path.exists():
        subprocess.run(["git", "clone", "-q", OFFICIAL_REPO_URL, str(path)], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "-q", OFFICIAL_COMMIT], check=True)
    if not (path / "evaluation_functions").is_dir():
        raise RuntimeError(f"Official scorer is missing from {path}")
    try:
        top = subprocess.run(["git", "-C", str(path), "rev-parse", "--show-toplevel"],
                             check=True, capture_output=True, text=True).stdout.strip()
        head = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                              check=True, capture_output=True, text=True).stdout.strip()
        changed = subprocess.run(["git", "-C", str(path), "status", "--porcelain", "--",
                                  "evaluation_functions", "final_data"],
                                 check=True, capture_output=True, text=True).stdout.strip()
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Could not verify the official checkout at {path}") from exc
    if Path(top).resolve() != path:
        raise RuntimeError(f"{path} is not the root of the official Git checkout")
    if head != OFFICIAL_COMMIT:
        raise RuntimeError(f"Official checkout is at {head}; expected {OFFICIAL_COMMIT}")
    if changed:
        raise RuntimeError("Official scorer or data files have local changes; use a clean checkout")
    return path


def decode(original, swapped, method):
    if method == "neg_threshold":
        return ids_to_labels(predict_with_neg_threshold(original, swapped, 0.75))
    return ids_to_labels(combine_orders(original, swapped, method).argmax(axis=1))


def select_threshold(official_dir):
    """Pick the NEG threshold on training OOF predictions with (WF1 + HardCons) / 2."""
    reference = load_csv(data_path(official_dir, "train", "reference"))
    frames = [pd.read_csv(LOGITS / f"train_deberta_base_oof_fold{k}.csv") for k in range(5)]
    with tempfile.TemporaryDirectory() as tmp:
        merged = Path(tmp) / "oof.csv"
        pd.concat(frames).to_csv(merged, index=False)
        ids, original, swapped = load_logits(merged, reference["instance_id"])

    def objective(labels):
        s = our_scores(reference, pd.DataFrame({"instance_id": ids, "label": labels}))
        return (s["weighted_f1"] + s["hard_cons"]) / 2

    argmax = objective(decode(original, swapped, "logit_avg"))
    sweep = {t: objective(ids_to_labels(predict_with_neg_threshold(original, swapped, t))) for t in THRESHOLDS}
    best = max(sweep, key=sweep.get)
    return best, sweep, argmax


def score_committed_systems(official_dir, dev_ref_path):
    """Rescore committed five-seed predictions and compare with the recorded table."""
    systems = {
        "Base full": "dev_deberta_base_neg_threshold_seed{seed}.csv",
        "NLI full": "dev_nli_deberta_base_v1_neg_threshold_seed{seed}.csv",
        "Consistency full": "dev_cons_deberta_base_lam0p1_v1_neg_threshold_seed{seed}.csv",
        "Base + NLI ensemble": "dev_part1_nli_prob_ensemble_v1_seed{seed}.csv",
    }
    prediction_dir = ROOT / "outputs" / "predictions"
    rows = []
    for system, template in systems.items():
        for seed in SEEDS:
            path = prediction_dir / template.format(seed=seed)
            rows.append({"system": system, **official_scores(path, dev_ref_path, official_dir)})
    metrics = ["weighted_f1", "soft_cons", "hard_cons"]
    actual = pd.DataFrame(rows).groupby("system", sort=False)[metrics].mean()
    recorded = pd.read_csv(ROOT / "outputs" / "results" / "course_summary_metrics.csv")
    recorded = recorded.set_index("system").loc[actual.index, metrics]
    if not np.allclose(actual.to_numpy(), recorded.to_numpy(), rtol=0, atol=0.000051):
        raise AssertionError("Committed prediction scores differ from course_summary_metrics.csv")
    return actual


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--official-dir", default=ROOT / "official_repo")
    args = parser.parse_args()
    official_dir = get_official_repo(args.official_dir)
    dev_ref_path = data_path(official_dir, "dev", "reference")
    dev_ref = load_csv(dev_ref_path)
    out = Path(tempfile.mkdtemp())

    # 1. decoding ablation on dev
    rows, units = [], {}
    for method in ["raw", "logit_avg", "neg_threshold"]:
        units[method] = []
        for seed in SEEDS:
            ids, original, swapped = load_logits(LOGITS / f"dev_deberta_base_seed{seed}.csv", dev_ref["instance_id"])
            path = write_predictions(ids, decode(original, swapped, method), out / f"{method}_{seed}.csv")
            rows.append({"method": method, "seed": seed, **official_scores(path, dev_ref_path, official_dir)})
            units[method].append(unit_table(dev_ref, load_csv(path)))
    table = pd.DataFrame(rows).groupby("method", sort=False).mean().drop(columns="seed")
    print("Dev, five-seed means (official scorer):\n" + table.round(4).to_string() + "\n")

    # 2. threshold selection on training OOF logits
    best, sweep, argmax = select_threshold(official_dir)
    print(f"OOF objective: argmax {argmax:.4f} | best threshold {best} -> {sweep[best]:.4f}")
    print("OOF objective by threshold:", {float(t): round(v, 4) for t, v in sweep.items()}, "\n")

    # 3. paired comparisons
    W = bootstrap_weights(len(units["raw"][0]["pair_ids"]))
    print("Threshold minus averaging:\n" + compare(units["neg_threshold"], units["logit_avg"], W).round(4).to_string())
    print("Averaging minus raw:\n" + compare(units["logit_avg"], units["raw"], W).round(4).to_string() + "\n")

    # 4. seed ensemble (post hoc)
    logits = [load_logits(LOGITS / f"dev_deberta_base_seed{s}.csv", dev_ref["instance_id"]) for s in SEEDS]
    original = np.mean([o for _, o, _ in logits], axis=0)
    swapped = np.mean([s for _, _, s in logits], axis=0)
    path = write_predictions(dev_ref["instance_id"], decode(original, swapped, "neg_threshold"), out / "ensemble.csv")
    print("Five-seed logit ensemble + threshold 0.75:",
          {k: round(v, 4) for k, v in official_scores(path, dev_ref_path, official_dir).items()})

    # 5. independently rescore the later systems from their committed prediction files.
    saved = score_committed_systems(official_dir, dev_ref_path)
    print("\nCommitted five-seed systems (official scorer):\n" + saved.round(4).to_string())


if __name__ == "__main__":
    main()
