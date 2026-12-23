# Directional Consistency in Fine-Grained NLI (SemEval-2027 Task 2, English)

Abhirama Karthikeya Mullapudi and Hima Varshith Reddy Paduru, University of Colorado Boulder
(CSCI/LING 5832 Natural Language Processing)

This repository contains our system for Track 1 (English) of
[SemEval-2027 Task 2: DiCo-NLI](https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/)
([Official GitHub Repository](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI)).
Given an ordered pair of short phrases, a system predicts one of four relations:

| Label | Meaning | Example |
| --- | --- | --- |
| `FORWARD_ENTAILMENT` | text1 implies text2 | "a black dog" → "a dog" |
| `BACKWARD_ENTAILMENT` | text2 implies text1 | "a dog" → "a black dog" |
| `EQUIVALENCE` | both directions hold | "a large house" → "a big house" |
| `NEGATIVE_OTHER` | none of the above | "a black dog" → "a white cat" |

Reversible pairs appear in both orders, and the task checks that the two predictions agree
with each other (FWD ↔ BWD, EQ ↔ EQ). Systems are scored with **Weighted F1**,
**SoftCons** (are the two directions compatible?) and **HardCons** (are both directions correct?).

## Results (English dev, official scorer)

| System | Runs | WF1 | SoftCons | HardCons |
| --- | ---: | ---: | ---: | ---: |
| Length-only heuristic | 1 | 0.4666 | 1.0000 | 0.6137 |
| Length + containment + overlap | 1 | 0.5692 | 0.9025 | 0.6245 |
| DeBERTa-v3-base, raw | 5 | 0.8185 | 0.8838 | 0.8310 |
| + both-order logit averaging | 5 | 0.8248 | 0.9278 | 0.8614 |
| **+ NEG threshold 0.75 (selected system)** | 5 | 0.8245 | 0.9639 | 0.8881 |
| NLI-pretrained DeBERTa, full decoding | 5 | 0.8399 | 0.9422 | 0.8823 |
| Consistency-regularized DeBERTa, full decoding | 5 | 0.8250 | 0.9588 | 0.8874 |
| Zero-shot Qwen3-4B, order averaged | 1 | 0.5929 | 0.9603 | 0.7040 |
| Base + NLI ensemble (exploratory) | 5 | 0.8445 | 0.9473 | 0.8895 |

Five-seed rows are means over seeds 17–21. The NEG threshold is chosen on training
out-of-fold predictions, never on dev. Improvements are only claimed when the 95% paired
bootstrap interval (2,000 resamples of source pairs) excludes zero. These are development
results; the official test set has not been released yet.

## Repository layout

```
dico_nli_track1.ipynb        full workflow with saved outputs (data checks → models → error analysis)
EXPERIMENTS.md               methods, decisions, artifact map and reproducibility limits
SEMEVAL_SUBMISSION.md         future official submission checklist
docs/archive/                original handoffs and chronological decision log
src/dico_nli/
    labels.py                label order and the reversal mapping
    data.py                  loading, validation, duplicate keys, grouped folds
    decoding.py              both-order logit averaging, NEG threshold, logit files
    evaluation.py            official scorer wrapper, pair-level analysis, paired bootstrap
    training.py              DeBERTa fine-tuning (configuration used for the reported runs)
scripts/reproduce_results.py re-scores the selected system from the committed logits
tests/                       unit tests (decoding, data validation, metrics vs. official scorer)
outputs/                     committed logits, predictions, run configs and result tables
```

Committed logits and prediction CSVs cover the base DeBERTa, NLI DeBERTa, consistency-trained
DeBERTa, and their ensemble. See [`EXPERIMENTS.md`](EXPERIMENTS.md) for the experiment decisions,
artifact inventory, and details behind the results.

## Reproducing the results

No GPU is needed to reproduce the primary decoding or rescore the committed dev predictions:

```bash
pip install -e ".[test]"
git clone https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI.git official_repo
git -C official_repo checkout 2c3e909bfa263a583976d30e2f3fcfc43fedff20
pytest
python scripts/reproduce_results.py --official-dir official_repo
```

The script decodes the committed dev logits (raw, averaged, thresholded), scores them with the
unmodified official scorer, re-selects the threshold on the training out-of-fold logits, and
runs the paired bootstrap comparisons. It also checks the committed NLI, consistency, and
ensemble predictions against the recorded five-seed means. It verifies that the official
repository is at the pinned commit with unchanged scorer and data files.

To retrain, open `dico_nli_track1.ipynb`. Section 0 fetches the pinned official data; the run-choice
cell before Section 12 sets CPU/GPU and a folder for model files. Install the training extras with
`pip install -e ".[train]"` (versions used for the reported runs are in `requirements.txt`).
Trained weights are not stored in the repository. The base DeBERTa runs did not record the exact
checkpoint revision, so retraining may give slightly different weights; the later experiments
pin their model revisions.

Only `text1` and `text2` are ever given to a model. IDs, reverse links and row counts are used
only for validation, fold assignment and scoring, because the file layout reveals some NEG labels.

## References

- Apaolaza Larraya et al. (2026). Assessing Logical Coherence of LLMs via Fine-Grained NLI. LREC 2026. https://aclanthology.org/2026.lrec-1.423/
- Official task repository: https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI

## License

Code is MIT licensed (see `LICENSE`). The DiCo-NLI data belongs to the task organizers; get it from the official repository.
