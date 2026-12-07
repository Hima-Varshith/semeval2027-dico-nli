"""Loading and validating the official DiCo-NLI files."""
from pathlib import Path

import pandas as pd

from .labels import LABELS, REVERSE

ID_PATTERN = r"^(dico_phrasis_\d{7})__en-en__(original|flipped)$"
REFERENCE_COLUMNS = ["instance_id", "pair_id", "text1_lang", "text2_lang",
                     "text1", "text2", "reverse_pair_id", "label"]


def data_path(official_dir, split, kind, track="track1"):
    """Path of one official file, e.g. data_path('official_repo', 'dev', 'reference')."""
    return Path(official_dir) / "final_data" / split / f"dico_nli_{split}_{track}_{kind}.csv"


def load_csv(path):
    """Read an official CSV with every column as a plain string (no NaN conversion)."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def normalize(text):
    """Lowercase and collapse whitespace. Only for duplicate detection, never for model input."""
    return " ".join(text.lower().split())


def canonical(text1, text2, label):
    """Write a pair in alphabetical order, reversing the label if the texts are swapped."""
    a, b = normalize(text1), normalize(text2)
    if a <= b:
        return a, b, label
    return b, a, REVERSE.get(label, label)


def validate_reference(df):
    """Return a list of problems in one official reference table (empty list = valid)."""
    problems = []
    for col in ["instance_id", "pair_id", "text1", "text2", "label"]:
        if (df[col].str.strip() == "").any():
            problems.append(f"blank values in {col}")
    if not df["label"].isin(LABELS).all():
        problems.append("invalid labels: " + str(sorted(set(df["label"]) - set(LABELS))))
    if df["instance_id"].duplicated().any():
        problems.append("duplicate instance_id")
        return problems  # pair checks are meaningless if IDs are not unique
    prefix = df["instance_id"].str.extract(ID_PATTERN)[0]
    if prefix.isna().any() or (prefix != df["pair_id"]).any():
        problems.append("instance_id does not match the expected pattern / pair_id")
    by_id = df.set_index("instance_id")
    rows = df[df["reverse_pair_id"] != ""]
    if not rows["reverse_pair_id"].isin(by_id.index).all():
        problems.append("reverse_pair_id points to a missing instance")
        return problems
    partners = by_id.loc[rows["reverse_pair_id"]]
    if (partners["reverse_pair_id"].values != rows["instance_id"].values).any():
        problems.append("reverse links are not reciprocal")
    if ((partners["text1"].values != rows["text2"].values)
            | (partners["text2"].values != rows["text1"].values)).any():
        problems.append("reversed rows do not swap text1/text2")
    if (partners["label"].values != rows["label"].map(REVERSE).values).any():
        problems.append("reversed rows do not have the reversed label")
    no_rev = df[df["reverse_pair_id"] == ""]
    if (no_rev["label"] != "NEGATIVE_OTHER").any():
        problems.append("a reversible label has no reverse_pair_id")
    return problems


def make_folds(rows, n_folds=5, seed=17):
    """Assign every training row a fold; both directions of a source pair always share a fold."""
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.empty(len(rows), dtype=int)
    for k, (_, held_out) in enumerate(splitter.split(rows, rows["label"], groups=rows["pair_id"])):
        fold[held_out] = k
    return fold
