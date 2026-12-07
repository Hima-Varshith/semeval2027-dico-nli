# SemEval-2027 Task 2: DiCo-NLI

Course project for **CSCI/LING 5832 Natural Language Processing**, University of Colorado Boulder.

## Course team

- Hima Varshith Reddy Paduru
- Abhirama Karthikeya Mullapudi

## Task

This repository studies [SemEval-2027 Task 2: DiCo-NLI](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI)
(Directional Consistency in Fine-Grained Natural Language Inference).

**Scope:** Track 1 (English).

Given an ordered pair of short phrases, a system predicts one of four labels:

| Label | Meaning | Example |
| --- | --- | --- |
| `FORWARD_ENTAILMENT` | premise implies hypothesis | "a black dog" → "a dog" |
| `BACKWARD_ENTAILMENT` | hypothesis implies premise | "a dog" → "a black dog" |
| `EQUIVALENCE` | both imply each other | "a large house" → "a big house" |
| `NEGATIVE_OTHER` | any other relation | "a black dog" → "a white cat" |

Reversible relation pairs appear in both orders; `NEGATIVE_OTHER` items need not have a reverse partner. Systems are scored on **Weighted F1**, **SoftCons** (are the two directions of a reversible pair compatible?) and **HardCons** (are both directions correct?).

## Current course results

Our objective is to improve phrase-pair classification while preserving directional consistency. On **English Track 1 dev**, we compared a fine-tuned DeBERTa system, an NLI-pretrained backbone, consistency-loss training, a zero-shot LLM, and an exploratory probability ensemble. The primary system uses DeBERTa-v3-base, both-order logit averaging, and a train-OOF-selected NEG threshold of `0.75`.

| System | Weighted F1 | SoftCons | HardCons |
| --- | ---: | ---: | ---: |
| Primary DeBERTa system (five-seed mean) | 0.8245 | **0.9639** | 0.8881 |
| Exploratory DeBERTa + NLI ensemble (five-seed mean) | **0.8445** | 0.9473 | **0.8895** |

The ensemble's paired HardCons interval versus the primary system includes zero, while SoftCons falls; it did not replace the primary system. These are **development**, not official test, results. See the full eight-system table in [`outputs/results/course_summary_metrics.csv`](outputs/results/course_summary_metrics.csv).

## Start here

- [`companion.ipynb`](companion.ipynb): the complete workflow, saved outputs, and section summaries. A run-choice cell before Section 12 covers CPU/GPU and a user-selected backup folder; reading saved results needs no GPU.
- [`part1_handoff.md`](part1_handoff.md) and [`part2_handoff.md`](part2_handoff.md): historical and final handoff notes, including methods, results, constraints, and reproduction guidance.
- [`part2_experiment_log.md`](part2_experiment_log.md): chronological decisions, configurations, paired comparisons, and issue history.
- [`SEMEVAL_SUBMISSION.md`](SEMEVAL_SUBMISSION.md): future official test-time checklist. The official test submission has not been made.

## Using the results

- **Read the findings:** open the saved notebook outputs or the three `course_*.csv` tables. No training or GPU is needed.
- **Rescore saved systems:** use the committed dev predictions for the primary DeBERTa, NLI DeBERTa, consistency-trained DeBERTa, and their ensemble in `outputs/predictions/` with the pinned official scorer. The train OOF and dev logits used to derive these predictions are also committed. The consistency full and ensemble CSVs were regenerated from saved logits using the notebook's fixed rules; their scores match the recorded results. Qwen's per-example CSVs are not included.
- **Reproduce experiments:** set the notebook to `reproduce` mode and run the relevant cells. They write generated CSVs to `outputs/logits/`, `outputs/predictions/`, and `outputs/results/` in the project folder on the machine running the kernel. Git does not commit those new files automatically.
- **Run models on new data:** download the pinned public backbones, follow the notebook's training settings, and save the resulting trained weights in a folder you choose. The repository contains settings and reported results, not final trained weight files. Encoder training can run on CPU slowly; the recorded LLM inference requires a suitable GPU.

**Reproducibility note:** The primary DeBERTa runs retain their configurations, seeds, predictions, and logits, but their exact pretrained checkpoint revision was not pinned and their final trained weights were not saved. Their predictions can be rescored; retraining may produce different weights. The later model comparisons use pinned source revisions.

The notebook pins the official task repository to commit `2c3e909bfa263a583976d30e2f3fcfc43fedff20`; its local checkout is ignored by Git.

## References

- Assessing Logical Consistency in Fine-Grained NLI (LREC 2026): https://lrec.elra.info/lrec2026-main-423
