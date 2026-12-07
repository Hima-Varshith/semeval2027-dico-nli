import numpy as np
import pytest

from dico_nli.decoding import combine_orders, predict_with_neg_threshold
from dico_nli.labels import NEG_ID, REV_PERMUTATION

P = np.array(REV_PERMUTATION)
rng = np.random.default_rng(17)
A = rng.normal(0, 3, size=(20_000, 4))   # logits for (text1, text2)
B = rng.normal(0, 3, size=(20_000, 4))   # logits for (text2, text1)


def test_logit_avg_is_mirror_symmetric():
    forward = combine_orders(A, B, "logit_avg")
    backward = combine_orders(B, A, "logit_avg")
    assert np.allclose(backward, forward[:, P])


def test_logit_avg_predictions_are_consistent():
    a = combine_orders(A, B, "logit_avg").argmax(axis=1)
    b = combine_orders(B, A, "logit_avg").argmax(axis=1)
    assert (b == P[a]).all()


def test_joint_decoding_matches_logit_avg():
    assert (combine_orders(A, B, "joint").argmax(1) == combine_orders(A, B, "logit_avg").argmax(1)).all()


def test_pairs_that_already_agree_keep_their_label():
    # if both orders already give mirrored labels, averaging cannot change them
    a, b = A.argmax(1), B.argmax(1)
    agree = b == P[a]
    assert (combine_orders(A, B, "logit_avg").argmax(1)[agree] == a[agree]).all()


@pytest.mark.parametrize("t", [0.1, 0.3, 0.5, 0.75, 0.9])
def test_threshold_rule_is_consistent(t):
    a = predict_with_neg_threshold(A, B, t)
    b = predict_with_neg_threshold(B, A, t)
    assert ((a == NEG_ID) == (b == NEG_ID)).all()
    assert ((a == NEG_ID) | (b == P[a])).all()


def test_threshold_extremes():
    assert (predict_with_neg_threshold(A, B, 1.0) != NEG_ID).all()
    assert (predict_with_neg_threshold(A, B, 0.0) == NEG_ID).all()


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        combine_orders(A, B, "max")
