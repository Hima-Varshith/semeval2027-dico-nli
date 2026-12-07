import numpy as np
import pandas as pd
import pytest

from conftest import OFFICIAL_DIR, ROOT, needs_official
from dico_nli.data import data_path, load_csv
from dico_nli.evaluation import (bootstrap_weights, compare, official_scores, our_scores,
                                 scores_from_weights, unit_table)

PREDICTIONS = ROOT / "outputs" / "predictions"
COMMITTED = ["dev_deberta_base_seed17.csv", "dev_deberta_base_logit_avg_seed17.csv",
             "dev_deberta_base_neg_threshold_seed17.csv", "dev_heuristic_longer.csv", "dev_random.csv"]


@pytest.fixture(scope="module")
def dev_ref():
    return load_csv(data_path(OFFICIAL_DIR, "dev", "reference"))


@needs_official
@pytest.mark.parametrize("name", COMMITTED)
def test_our_scores_match_official(dev_ref, name):
    path = PREDICTIONS / name
    official = official_scores(path, data_path(OFFICIAL_DIR, "dev", "reference"), OFFICIAL_DIR)
    ours = our_scores(dev_ref, load_csv(path))
    units = unit_table(dev_ref, load_csv(path))
    weighted = scores_from_weights(units, np.ones(len(units["pair_ids"])))[0]
    for i, metric in enumerate(["weighted_f1", "soft_cons", "hard_cons"]):
        assert ours[metric] == pytest.approx(official[metric], abs=1e-12)
        assert weighted[i] == pytest.approx(official[metric], abs=1e-12)


@needs_official
def test_bootstrap_properties(dev_ref):
    units = unit_table(dev_ref, load_csv(PREDICTIONS / "dev_deberta_base_neg_threshold_seed17.csv"))
    n = len(units["pair_ids"])
    W = bootstrap_weights(n, n_boot=200)
    ones = np.ones(n)
    # scores are ratios, so doubling every weight changes nothing
    assert np.allclose(scores_from_weights(units, 2 * ones), scores_from_weights(units, ones))
    # a system compared with itself differs by exactly zero
    assert np.allclose(compare([units], [units], W)[["diff", "ci_low", "ci_high"]].to_numpy(), 0)
    # same seed, same resamples
    assert (bootstrap_weights(n, n_boot=200) == W).all()
    # a perfect system scores 1.0 in every resample
    perfect = unit_table(dev_ref, dev_ref[["instance_id", "label"]])
    assert np.allclose(scores_from_weights(perfect, W), 1.0)


@needs_official
def test_neg_on_reversible_pair_is_inconsistent(dev_ref):
    preds = dev_ref[["instance_id", "label"]].copy()
    preds["label"] = "NEGATIVE_OTHER"
    scores = our_scores(dev_ref, preds)
    assert scores["soft_cons"] == 0 and scores["hard_cons"] == 0
