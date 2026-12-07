"""Label order and the reversal mapping.

The order is alphabetical and must never change: logits, the reversal
permutation and the NEG-threshold rule all index labels by position.
"""

LABELS = ["BACKWARD_ENTAILMENT", "EQUIVALENCE", "FORWARD_ENTAILMENT", "NEGATIVE_OTHER"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}

# Official reversal mapping. NEGATIVE_OTHER deliberately has no entry.
REVERSE = {
    "EQUIVALENCE": "EQUIVALENCE",
    "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
}

# Reversal as a permutation of label positions: swaps BWD (0) and FWD (2).
REV_PERMUTATION = [LABEL2ID[REVERSE.get(label, label)] for label in LABELS]
NEG_ID = LABEL2ID["NEGATIVE_OTHER"]

assert REV_PERMUTATION == [2, 1, 0, 3]
assert NEG_ID == 3
