# DiCo-NLI English Track 1 — experiment handoff

**Course snapshot, 2026-12-06.** The workflow and comparisons in `companion.ipynb` are complete through Section 17. Official SemEval test submission and the course paper are separate next steps. The earlier methods are recorded in `part1_handoff.md`; `part2_experiment_log.md` preserves experiment decisions and issue history.

## Main result

| System | Runs | Weighted F1 | SoftCons | HardCons |
| --- | ---: | ---: | ---: | ---: |
| Primary DeBERTa-v3-base, both-order logit average, NEG threshold 0.75 | 5 | 0.8245 | **0.9639** | 0.8881 |
| NLI-pretrained DeBERTa | 5 | 0.8399 | 0.9422 | 0.8823 |
| Consistency-loss DeBERTa | 5 | 0.8250 | 0.9588 | 0.8874 |
| Zero-shot Qwen3-4B with order averaging | 1 | 0.5929 | 0.9603 | 0.7040 |
| Exploratory DeBERTa + NLI probability ensemble | 5 | **0.8445** | 0.9473 | **0.8895** |

These are official dev scores on the 660 English Track 1 items. The five-run entries are seed means for seeds 17–21; the LLM is one deterministic run. Small tracked extracts from saved notebook outputs are `outputs/results/course_summary_metrics.csv`, `course_paired_ensemble_vs_part1.csv`, and `course_error_summary.csv`. Detailed per-seed outputs and intervals remain in the notebook.

**Primary system:** DeBERTa-v3-base with both-order averaging and the OOF-selected NEG threshold. The ensemble has the largest mean Weighted F1, but its paired HardCons difference over this system is `+0.0014`, 95% interval `[-0.0210, 0.0233]`; SoftCons falls by `0.0166`, interval `[-0.0341, -0.0014]`. Our predeclared HardCons improvement rule therefore did not select it. The ensemble comparison is exploratory because earlier dev behavior motivated the model pairing, although its weight and threshold were selected only on train OOF.

## What was done

- **NLI-pretrained model (Section 12):** pinned `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` at `6f5cf0a2b59cabb106aca4c287eed12e357e90eb`. Replaced its three-label classifier with a four-label head, trained the fixed folds and five final seeds, and chose NEG threshold `0.70` on train OOF. Weighted F1 rose, but HardCons did not improve over the primary system.
- **Consistency-loss model (Section 13):** trained DeBERTa-v3-base with cross-entropy plus symmetric swapped-order KL. Fixed OOF selected weight `0.1` and NEG threshold `0.75`. HardCons did not improve over the primary system.
- **Zero-shot LLM (Section 14):** tested one fixed, example-free prompt with `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`. Scored A/B/C/D next-token logits for both phrase orders; no task fine-tuning. Order averaging repaired much of its directional consistency, but classification remained below the primary system.
- **Exploratory ensemble (Section 15):** predeclared a five-weight probability mixture of the primary and NLI-pretrained models. Fixed train OOF chose NLI weight `0.75` and NEG threshold `0.65` before dev scoring. Paired source-pair bootstrap used 2,000 draws, seed 17. Removing eight dev source pairs sharing seven normalized train text keys left the same tradeoff: ensemble `0.8409/0.9459/0.8867`, primary system `0.8204/0.9630/0.8852`.
- **Section 16:** quantified persistent row errors and reversible-pair inconsistency across four systems and five seeds. The ensemble reduced true NEG rows called a relation from `50.2` to `40.0` per seed but increased real relations called NEG from `20.0` to `29.2`. Forty-three rows were wrong in all systems and seeds, spanning 33 source pairs with at least one persistent error. Qualitative examples and gold-label ambiguities are in the notebook; these selected examples are diagnostic, not prevalence estimates.

## Experimental contract

- Model input is exactly `text1` and `text2`. IDs, reverse links, source-pair size, and other dataset metadata are never prediction features.
- Label order is `BACKWARD_ENTAILMENT`, `EQUIVALENCE`, `FORWARD_ENTAILMENT`, `NEGATIVE_OTHER`; reversible mapping is `[2, 1, 0, 3]`. NEG is excluded from SoftCons reversal checks.
- Keep fixed grouped folds in `outputs/train_folds.csv`; select thresholds, loss weights, and ensemble weight on train OOF, not dev. Report the official scorer and five seeds for trained configurations. Do not train on trial, PhrasIS, or SemEval-2016 iSTS data.
- Save both input orders in the established two-row-per-instance logit format. Use distinct system names/configs and do not overwrite earlier outputs.
- `part2_error_*_v1.csv` inventory files have an invalid NEG-reversal consistency count; use the corrected `_v2` files and the official-score assertions in Section 16.1.

## Reproducing and locating artifacts

1. Clone the [official task repository](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI) under ignored `official_repo/` and check out `2c3e909bfa263a583976d30e2f3fcfc43fedff20`. The notebook setup cell performs this when network access is available. Keep the official scorer unmodified.
2. For a **CPU review**, open `companion.ipynb` and read the saved result outputs, summaries, and compact CSVs without executing anything. To run the choice cell before Section 12, use a working Python environment with PyTorch and choose `review` plus `cpu` (the defaults). The current local `.venv` launcher failed to start during packaging; a fresh CPU environment or connected Colab CPU kernel may be needed. Do not execute historical training, memory-probe, or LLM cells just to inspect results.
3. To **reproduce** an experiment, set `DICO_RUN_MODE=reproduce`, choose `DICO_DEVICE=auto|cpu|cuda`, and set `DICO_BACKUP_ROOT` to a folder you control before the relevant section. It can be a local folder, external volume, or an already mounted cloud folder; the notebook does not mount an account automatically. `DICO_PROJECT_ROOT` and `DICO_MODEL_ROOT` are optional path overrides. Base-size encoder training can use CPU but will be slow; GPU-only memory probes and the four-billion-parameter LLM require CUDA. Keep the fixed scientific settings above.
   - Recorded Colab package versions include torch `2.14.1+cu130`, transformers `5.24.0`, pandas `2.2.3`, scikit-learn `1.6.1`, sentencepiece `0.2.3`, protobuf `6.33.6`, and accelerate `1.16.0`. The notebook preflight prints the active versions. The primary model's original backbone revision was not pinned, which limits exact retraining equivalence.
4. The selected backup folder receives `pretrained/`, `checkpoints/`, and `artifacts/` subfolders. Large weights and detailed logits are not committed. The original Colab run used a Drive folder, but that historical copy is incomplete: Section 12 NLI weights were found, while Section 13 trained weights and some later CSVs were missing. The saved notebook outputs and compact tracked CSVs preserve the reported results. Public pretrained model revisions and settings can be retrieved again; missing **trained** weights require rerunning those configurations before new inference. The audit is in `part2_experiment_log.md`.

## What remains

- **Course:** review this package and then draft the research paper to the course rubric. No additional training was needed to finalize the comparative result.
- **Official SemEval:** test inputs were not public in this snapshot. The primary system's final weights were not saved, so a test-time model must be retrained and saved when compute is available. Follow `SEMEVAL_SUBMISSION.md`; do not claim an official test result yet.
