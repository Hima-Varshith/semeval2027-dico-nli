import pandas as pd

from dico_nli.data import canonical, make_folds, validate_reference
from dico_nli.labels import REV_PERMUTATION


def small_reference():
    rows = []
    for k, (t1, t2, label) in enumerate([("a black dog", "a dog", "FORWARD_ENTAILMENT"),
                                         ("a big house", "a large house", "EQUIVALENCE")]):
        pid = f"dico_phrasis_{k:07d}"
        rev = {"FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT"}.get(label, label)
        rows.append([f"{pid}__en-en__original", pid, "en", "en", t1, t2, f"{pid}__en-en__flipped", label])
        rows.append([f"{pid}__en-en__flipped", pid, "en", "en", t2, t1, f"{pid}__en-en__original", rev])
    pid = "dico_phrasis_0000009"
    rows.append([f"{pid}__en-en__original", pid, "en", "en", "a cat", "a car", "", "NEGATIVE_OTHER"])
    cols = ["instance_id", "pair_id", "text1_lang", "text2_lang", "text1", "text2", "reverse_pair_id", "label"]
    return pd.DataFrame(rows, columns=cols)


def test_valid_reference_passes():
    assert validate_reference(small_reference()) == []


def test_validator_catches_errors():
    bad_label = small_reference()
    bad_label.loc[1, "label"] = "FORWARD_ENTAILMENT"
    assert any("reversed label" in p for p in validate_reference(bad_label))

    unknown = small_reference()
    unknown.loc[0, "label"] = "ENTAILMENT"
    assert any("invalid labels" in p for p in validate_reference(unknown))

    blank = small_reference()
    blank.loc[2, "text2"] = " "
    assert any("blank" in p for p in validate_reference(blank))

    rev_neg = small_reference()
    rev_neg.loc[0, "reverse_pair_id"] = ""
    assert validate_reference(rev_neg)


def test_canonical_is_order_independent():
    assert canonical("a dog", "a black dog", "BACKWARD_ENTAILMENT") == \
        canonical("a black dog", "a dog", "FORWARD_ENTAILMENT")


def test_reversal_permutation():
    assert REV_PERMUTATION == [2, 1, 0, 3]


def test_folds_keep_pairs_together():
    rows = pd.DataFrame({"pair_id": [f"p{i // 2}" for i in range(200)],
                         "label": ["EQUIVALENCE", "FORWARD_ENTAILMENT"] * 100})
    rows["fold"] = make_folds(rows)
    assert (rows.groupby("pair_id")["fold"].nunique() == 1).all()
    assert sorted(rows["fold"].unique()) == [0, 1, 2, 3, 4]
