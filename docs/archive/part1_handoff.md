# DiCo-NLI Track 1: Part 1 handoff

*From: Abhiram (Part 1 owner). To: teammate taking over Part 1 and continuing Part 2.*
*Date: 2026-12-02. Status: notebook Sections 0–11 complete; Section 12 onward not started.*

Read this whole document before running or changing anything. It explains:

- what the notebook does, section by section;
- what we found;
- which decisions are binding, and why;
- exactly what to do next, and how.

Everything here was verified by running the code. The numbers are real outputs from the notebook.

**Companion documents in the project knowledge base:**

- `claude/decision_log.md`: project-wide decisions D-01 … D-09.
- `claude/part1_notebook_progress.md`: the running progress log with all Part 1 decisions (1–36).
- `claude/phase1_initial_investigation.md`: the task investigation.
- `Official Task Description`: a copy of the official README.

---

## 0. The short version

### The current best system (dev, 5 seeds, official scorer)

**DeBERTa-v3-base, fine-tuned with config v1 + logit averaging over both input orders + a NEG threshold of 0.75**

| Weighted F1 | SoftCons | HardCons [95% CI] |
|---|---|---|
| **0.825 ± 0.003** | **0.964 ± 0.013** | **0.888 ± 0.008** [0.853, 0.919] |

The same model with plain argmax predictions scored 0.819 / 0.884 / 0.831. Both improvements were applied **after training, with no retraining**, and both were statistically significant on HardCons in paired tests.

### The 12 rules you must not break

| # | Rule | Why it matters |
|---|---|---|
| 1 | **The model input is `text1` and `text2` only.** Never feed `instance_id`, `pair_id`, `reverse_pair_id`, the `original/flipped` suffix, group sizes or row counts to a model or a rule | The file layout reveals NEG perfectly: NEG rows are single and have no reverse link. A model that sees it learns the file format, not language. That would be invalid, and arguably a deceptive submission |
| 2 | **Never choose anything on dev.** Thresholds, hyperparameters, epochs and checkpoints are chosen on **out-of-fold (OOF) predictions** from the fixed folds in `outputs/train_folds.csv`. Dev is used **once** per pre-declared comparison, for evaluation | Dev has only 277 reversible pairs (±4–5 points uncertainty). Choosing on it inflates our numbers |
| 3 | **Pre-declare** every comparison and every selection rule **before** looking at results. Write it in the progress doc first | Prevents trying many things and reporting the winner |
| 4 | **Five seeds (17, 18, 19, 20, 21) for every reported configuration. Report all five.** Re-run a seed only after a crash or a NaN loss, and record that | One seed is luck (seed 17 was the best seed; it overstated HardCons by 0.7 points) |
| 5 | **Claims use the paired bootstrap** (`compare`): "A is better than B" only if the 95% CI of A − B lies entirely above 0. Overlapping individual CIs mean nothing | Section 6 explains why |
| 6 | **Reported numbers come from the unmodified official scorer**, imported from the pinned commit `2c3e909` | Our own metric code is for analysis only; it's tested to match the official scorer exactly |
| 7 | **Train in float32.** `load_model()` calls `.float()` and asserts it. Don't remove that | The DeBERTa-v3 checkpoint loads as float16 in recent transformers; pure float16 training silently fails |
| 8 | **Changing `CONFIG` requires a new `SYSTEM` name** | `run_seeds` skips any seed whose output files exist. Reusing a name after changing the config silently mixes two different systems |
| 9 | **Always save logits for both input orders** (`save_run` / `save_logits`) | Averaging, the threshold, ensembling and error analysis all run on saved logits, with no retraining |
| 10 | **Never reorder `LABELS`.** It's alphabetical: BWD = 0, EQ = 1, FWD = 2, NEG = 3. `REV_PERMUTATION = [2, 1, 0, 3]` and the threshold code (`probs[:, :3]`) depend on it | Asserts will catch a reorder, but don't try |
| 11 | **No training on trial data, PhrasIS or SemEval-2016 iSTS data** | Official rules and contamination risk (decision log D-02) |
| 12 | **Submissions go through `write_predictions` only**: exactly two columns (`instance_id,label`), one row per instance, exact label strings | The official scorer rejects the *whole file* for any violation (Section 4) |

---

## 1. Task recap (only what you need)

- **Input:** an ordered pair of short phrases, `(text1, text2)`. `text1` plays the premise, `text2` the hypothesis.
- **Output:** one of four labels:

| Label | Meaning | Example |
|---|---|---|
| `FORWARD_ENTAILMENT` (FWD) | text1 ⇒ text2 only; **text1 is more specific** | "Japanese PM Shinzo Abe" → "Abe" |
| `BACKWARD_ENTAILMENT` (BWD) | text2 ⇒ text1 only; **text2 is more specific** | "Conservatives" → "Conservative opposition" |
| `EQUIVALENCE` (EQ) | Both directions | "revokes" ↔ "to repeal" |
| `NEGATIVE_OTHER` (NEG) | Any other relation (opposition, similar, related, unrelated) | "to hospital" / "from hospital" |

- **Reversal mapping (Rev):** EQ → EQ, FWD → BWD, BWD → FWD. **NEG has no reverse** officially.
- **Official scores**, all three reported, none primary:
  - **Weighted F1:** per-label F1 weighted by gold support, over all instances, NEG included.
  - **SoftCons:** over reversible gold pairs only; a pair counts if the prediction for (a, b) is EQ/FWD/BWD **and** the prediction for (b, a) = Rev of it. Gold is ignored. **NEG predicted on a reversible pair always fails SoftCons, even NEG in both orders.**
  - **HardCons:** over reversible gold pairs only; both directions must be correct (paired accuracy).
- **The four buckets** we use to read results, per reversible pair:

| Bucket | Meaning |
|---|---|
| **A** | Correct + consistent (= HardCons) |
| **B** | Consistent but wrong |
| **C** | Half correct (always inconsistent) |
| **D** | Wrong and inconsistent (usually NEG predicted on a real pair) |

---

## 2. Environment and how to run

| Item | Value |
|---|---|
| Official repo | `https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI`, **pinned at commit `2c3e909`** (full hash `2c3e909bfa263a583976d30e2f3fcfc43fedff20`). Cell 0.2 clones and checks it out |
| Notebook seed | `SEED = 17`. Multi-seed runs use `SEEDS = [17, 18, 19, 20, 21]` |
| Model | `microsoft/deberta-v3-base` (184,425,220 parameters) |
| Where the runs were done | Apple MacBook Pro (24 GB), PyTorch on **MPS**. ~32–33 s per training epoch, **~3 min per run** |
| Colab | Works too: Runtime → T4 GPU. Re-run Sections 0–7 first (~1 min). Cell 8.2 mounts Drive, and `backup_outputs()` copies `outputs/` to Drive after each run, because Colab deletes local files on disconnect. If `sentencepiece` is missing, `!pip install sentencepiece` and restart the runtime |
| Libraries | pandas, numpy, scikit-learn, torch, transformers, sentencepiece. Record the exact versions you use; Cell 7.2 prints them. The final versions get pinned in `requirements.txt` (Section 15) |
| Harmless warnings | "Redirects are currently not supported in MacOs"; "unauthenticated requests to the HF Hub"; and the transformers **load report**. UNEXPECTED `lm_predictions.*` and `mask_predictions.*` are the pretraining heads (discarded); MISSING `pooler.*` and `classifier.*` are our new head (expected). **If `deberta.encoder.*` or `deberta.embeddings.*` ever shows as MISSING, stop: the body didn't load** |

**Getting the notebook and outputs:**

- Get `01_part1_baseline.ipynb` and the whole `outputs/` folder from Abhiram: logits, predictions, results, folds and run configs. **Model weights were not saved** (by design; see decision 20).
- Without `outputs/`, Sections 9–11 must be re-trained (5 seeds + 5 folds ≈ 30 min on a Mac).

**Order of execution:** always run the notebook top to bottom from Section 0. Later sections use variables defined earlier (`data`, `dev_rows`, `train_rows`, `tokenizer`, `W`, `CONFIG`, and so on).

---

## 3. What each notebook section does

Each section follows the same pattern: a markdown explanation → short code cells → an interpretation cell → `assert` checks. The asserts are our tests; they later become pytest tests.

### Section 0: Setup

- Clones the official repo and checks out commit `2c3e909` (Cell 0.2). Sets the seeds, pandas display options and paths (Cell 0.3).
- `data_path(split, kind)` builds file paths. Kinds: `participant_labeled`, `reference`, `submission_template`.

### Section 1: Load and verify the schema

- `load_csv(path)` reads **every column as a string** with `keep_default_na=False` and UTF-8. Never use plain `pd.read_csv` on these files: phrases like "NA" or "None" would turn into NaN.
- Verified columns:
  - `participant_labeled`: `instance_id, pair_id, text1_lang, text2_lang, text1, text2, label`
  - `reference`: the same plus `reverse_pair_id`, before `label`
  - `submission_template`: `instance_id, label`, with `label` empty
- `reference` = `participant_labeled` + `reverse_pair_id`, same rows, same order. **We only load `reference`.**
- Rows without `reverse_pair_id` are exactly the NEG rows (478 in train, 106 in dev).

### Section 2: Data validation

- `instance_id` format: `dico_phrasis_<7 digits>__en-en__<original|flipped>`; the prefix equals `pair_id`. Validated by regex.
- **Structure:** every reversible source pair has exactly 2 rows (original + flipped); every NEG pair has exactly 1 row (original only).

| Split | Reversible pairs | NEG pairs | Rows |
|---|---|---|---|
| Train | 1,282 | 478 | 3,042 |
| Dev | 277 | 106 | 660 |

- **Reversal validation (Cell 2.7):** every flipped row exactly swaps text1/text2, has label = Rev(partner label), shares the `pair_id` and split, and its reverse link points back. All pass.
- **Leakage:** no `pair_id` is shared between train and dev. But **7 source pairs have the same text in both** (8 dev `pair_id`s; 6 of them reversible, about 2% of dev).
- **Duplicates:** 30 texts appear more than once in train (65 source pairs). **1 conflicting label:** "South Africans / South Africa" is labelled BWD once and NEG once.
- **The key helper `canonical(text1, text2, label)`** puts a pair in alphabetical text order and **applies Rev to the label if it swaps**. Without it, the same fact written in two orders looks like a conflict. (A first draft without it produced 21 false conflicts.)
- **`validate_reference(df)`** returns a list of problems (empty means valid). Cell 2.11 injects 5 kinds of errors and checks every one is caught. This becomes the data module's validator.

### Section 3: Exploration

**Labels.** In instances, NEG is 16%; in source pairs it's the **largest class (27%)**, because reversible pairs are written twice. Weighted F1 counts instances. Train and dev distributions match within ~0.5 points.

**Lengths.** The median pair is 6 words in total (max 21 words / 108 characters). With the DeBERTa tokenizer: mean **9.34 tokens** per pair, **max 26**, 1.06 subword tokens per word. **`MAX_LENGTH = 64`**, with an assert that no train/dev pair is ever truncated.

**Shortcuts:**

- "The longer phrase is the more specific one" is right on **77%** of FWD/BWD rows.
- Word containment explains 44% of entailments.
- 54% of entailments and 93% of EQ pairs need knowledge beyond word overlap.
- 51% of NEG pairs have equal length ("swap one word" pairs).

**Gold labels follow annotator conventions, not strict logic.** Example: numerals. "Children" → "Four children" is labelled FWD, but "Palestinian militant / 2 Palestinian Militants" is BWD. Some labels are debatable.

**Important finding: the final release rewrites part of the source data.** Of the 297 trial pairs that reappear in train/dev, **47 (16%) have different text, with the same label.** The edits:

- typo fixes;
- extra modifiers ("pedestrian sidewalk");
- **definitional paraphrases** ("a canine with black fur", "the adult male", "rail-transport terminal");
- **quantifiers** ("every", "any", "all forms of"; "every" appears 14 times in the final data and never in the trial data).

Expect the hidden test set to look similar. **Trial data:** 164 of its 461 source pairs appear in neither train nor dev, so they may be in the test set. **Never train on trial data.**

### Section 4: The official scorer, our re-implementation, and the four buckets

- `official_scores(prediction_path, reference_path=DEV_REFERENCE)` runs the **unmodified** official `score_files` and returns the three scores.
- `write_predictions(instance_ids, labels, path)` writes the submission format. **The only writer in the project.**
- `our_scores(reference_df, predictions_df)` and `pair_table(reference_df, predictions_df)`, plus `BUCKETS`: our own implementation, **verified equal to the official scorer to 1e-12** on 7 very different systems. `pair_table` gives one row per reversible pair, with gold and predicted labels for both directions and the pair's bucket.
- **Hand-checked toy example:** 11 instances give Weighted F1 0.457, SoftCons 0.6, HardCons 0.4.
- **Diagnostic systems on dev:**

| System | WF1 | SoftCons | HardCons | Lesson |
|---|---|---|---|---|
| Constant EQ | 0.110 | 1.000 | 0.314 | SoftCons alone can be gamed |
| "Direction-blind" (gold with every BWD → FWD) | 0.616 | 0.314 | 0.314 | Weighted F1 alone hides direction blindness |
| "Always backwards" | 0.424 | 1.000 | 0.314 | Same Soft/HardCons as constant EQ: all three scores are needed |

  The diagnostics built from gold labels are **never** listed as baselines.
- **What the official scorer rejects:** missing rows, duplicate rows, unknown IDs, invalid or lowercase labels, extra columns. Any error rejects the whole file. It accepts shuffled rows and labels with surrounding spaces.

### Section 5: Trivial and heuristic baselines

- Features: `longer` and `containment` are **directional** (they mirror when the inputs swap); `overlap` (Jaccard, 3 bins) is **symmetric**. Classifier: a lookup table of the majority training label for each feature combination, fit on **train only**.

| Baseline (dev) | WF1 | SoftCons | HardCons [95% CI] |
|---|---|---|---|
| Length rule | 0.467 | 1.000 | 0.614 [0.558, 0.668] |
| Length + containment | identical to the length rule | | |
| Length + containment + overlap | 0.569 | 0.903 | 0.625 [0.562, 0.681] |

- **Lookup tables trained on mirrored data with mirrored features are consistent by construction**, except for NEG predictions and asymmetric fallbacks. The backoff for unseen cells must itself be mirrored, so we back off to the length rule.
- **Slices:** `outputs/dev_shortcut_slices.csv` marks 170 *shortcut-easy* and 107 *shortcut-hard* dev pairs (those the length rule gets wrong; 59 of the 87 EQ pairs are hard). **Use it for diagnosis only, never as a headline number**: it's defined by one baseline's mistakes, so reporting on it is partly circular.
- The baseline table is saved to `outputs/results/dev_baselines.csv`.

### Section 6: The evaluation harness

- **The unit of resampling is the source pair (`pair_id`), not the instance.** The two directions of a pair have correlated errors, so resampling instances gives intervals that are too narrow.
- `unit_table(reference, predictions)` gives one row per source pair, with its 4 × 4 confusion counts and its Soft/Hard outcomes.
- `scores_from_weights(units, weights)` computes all three official scores for any number of bootstrap resamples at once (multinomial weights, one matrix product). With all weights equal to 1 it reproduces the official scores exactly.
- `bootstrap_weights(n_units)`: **B = 2000**, seed 17, a fixed resample matrix `W`.
- `summarize(point, boot)`: 95% percentile CIs. The bootstrap SE of HardCons matched the analytic √(p(1−p)/n) (0.029 = 0.029).
- `compare(units_a_list, units_b_list, W)`: the **paired** bootstrap of A − B. Both arguments are **lists** (one unit table per seed); seeds are averaged inside each resample. Pairing cut the SE of a difference from 0.041 to 0.027 for two different heuristics; it helps far more for variants of one model.
- `evaluate_runs(prediction_paths)`: per-seed official scores, the mean, the seed std, min/max, and the bootstrap CI of the seed mean. It asserts our numbers equal the official ones.
- `results_row(system, prediction_paths, notes)`: **the single entry point that produces one row of the results table.** Every system goes through it.
- **Edge case:** when a score is exactly 1.0 the percentile CI collapses to [1, 1]. Report the "rule of three" bound (≥ 1 − 3/n) instead.
- Five tests (Cell 6.10) prove the harness: scale invariance, a perfect system, self-comparison = 0, reproducibility, and "weight 0 = removing the pair".

### Section 7: Tokenization and the dataset

- `LABEL2ID` / `ID2LABEL` (alphabetical order). `REV_PERMUTATION = [LABEL2ID[REVERSE.get(l, l)] for l in LABELS] = [2, 1, 0, 3]`; on a `(B, 4)` array, Rev is `x[:, REV_PERMUTATION]`.
- **DeBERTa-v3 facts, verified:**
  - `[PAD]` = 0, `[CLS]` = 1, `[SEP]` = 2, `[UNK]` = 3;
  - **case-sensitive** vocabulary of 128,100 pieces;
  - hidden 768, 12 layers, 12 heads;
  - **`type_vocab_size = 0`**: `token_type_ids` are produced but ignored. The model knows the order of the pair only from `[SEP]` and relative positions.
- `encode_pairs(text1, text2, tokenizer)` takes **only the two text lists**, so the model input cannot contain IDs.
- `PairDataset(text1, text2, tokenizer, labels=None)` tokenizes once. Items contain only `input_ids`, `attention_mask`, `token_type_ids` and optionally `labels`.
- `collator = DataCollatorWithPadding(tokenizer)` does **dynamic padding**. Measured: 28,505 real tokens per epoch vs. 51,218 processed (1.8×), against 778,752 (27×) for fixed 256-token padding.
- `make_loader(dataset, shuffle, seed, batch_size=32)`: training shuffle is seeded and reproducible; **dev is never shuffled**, so prediction *i* is always `dev_rows` row *i*. Train has 96 batches per epoch, dev 21.
- `dev_swapped_ds` holds every dev pair as (text2, text1), **including NEG rows**. Test 5 proves our own swap equals the file's reversed row token for token, so **averaging needs no `pair_id` or reversed rows**.

### Section 8: Fine-tuning DeBERTa-v3-base (seed 17)

- `load_model()`: pretrained body + new head (pooler 768→768 + GELU, classifier 768→4). **It converts to float32 and asserts it.** The checkpoint loads as float16 in recent transformers, and pure float16 AdamW updates (~1e-4 relative size) get rounded to zero.
- `set_seed(seed)` seeds Python, NumPy, torch and cudnn determinism.
- **`CONFIG`, training config v1, fixed in advance:**

```python
CONFIG = {"model_name": "microsoft/deberta-v3-base", "max_length": 64, "batch_size": 32,
          "learning_rate": 2e-5, "epochs": 5, "warmup_ratio": 0.1,
          "weight_decay": 0.01, "max_grad_norm": 1.0}
```

  AdamW with no weight decay on 1-D parameters (biases, LayerNorm), linear warm-up for 10% then linear decay, gradient clipping 1.0, float32. **The reported model is the final epoch.** Dev scores are logged each epoch for monitoring only.
- `make_optimizer(model, lr, weight_decay)`, `train_one_run(seed, config, train_dataset, eval_dataset=None, eval_rows=None)`: a plain, readable training loop. **The loss is computed explicitly** (`F.cross_entropy(logits, labels)`), not inside the model. This is the hook for the consistency loss.
- `model_inputs(batch)` passes only the tokenizer outputs to the model; labels never go in.
- `predict_logits(model, dataset)` returns `(N, 4)` logits in dataset order. `logits_to_labels(scores)` takes the argmax and converts to label strings.
- **Overfit-32 sanity test (Cell 8.8)** must pass before any new training setup: loss 1.326 → 0.029 in 40 steps (lr 5e-5), accuracy 1.0. The loss went **below log 2 = 0.693**, the barrier an order-blind model can't cross on mirrored data (a tiny order-blind test model plateaued exactly at log 2).
- Initial loss **1.324 ≈ log 4 = 1.386**, as expected for an untrained head.
- `save_run(...)` writes `config.json` and `history.csv` to `outputs/runs/<system>_seed<seed>/`, logits for both orders to `outputs/logits/dev_<system>_seed<seed>.csv`, and predictions to `outputs/predictions/dev_<system>_seed<seed>.csv`. A round-trip test checks the logits load back exactly.
- **Seed 17:** WF1 0.820 [0.782, 0.854], SoftCons 0.892, HardCons 0.838 [0.793, 0.878]. Buckets A 0.838 / B 0.054 / C 0.040 / D 0.069.
- **Our own swapped inputs reproduce the official SoftCons exactly** (0.8917 = 0.8917).

**Seed 17's 30 inconsistent pairs, exactly:**

| Group | Pairs | Notes |
|---|---|---|
| NEG in both orders | 17 | 9 of them EQ paraphrases: "on a beach / at a shoreline", "of bribing / to pay off", "A ginger and white cat / A orange and white cat", "Martial Arts Schools / martial arts clubs", … |
| EQ in one order, one-way entailment in the other | 6 | All half-correct |
| NEG in one order only | 6 | |
| Direction flip | **1** | A numeral pair |

**The model has learned direction.** Its problems are NEG and EQ-vs-entailment.

### Section 9: Five seeds (17–21)

- `run_seeds(system, seeds, config)` is **resumable**: it skips seeds whose files exist (hence rule 8). `free_memory()` releases GPU memory between runs.

| DeBERTa-v3-base, config v1, raw | Mean ± std | Range | 95% CI of the mean |
|---|---|---|---|
| Weighted F1 | 0.819 ± 0.003 | 0.815–0.821 | [0.784, 0.850] |
| SoftCons | 0.884 ± 0.011 | 0.870–0.895 | [0.851, 0.913] |
| HardCons | 0.831 ± 0.005 | 0.823–0.838 | [0.788, 0.869] |

- **Seed noise is ~20× smaller than data uncertainty** (HardCons std 0.005 vs. CI ±0.04). SoftCons is the most seed-sensitive score.
- **Mean learning curve:** dev loss lowest at epoch 3, then rises slightly (over-confidence on errors) while scores stay flat. The seed spread shrinks to its minimum at epoch 5 (HardCons std 0.036 → 0.005).
- **Pre-declared comparison (a)**, paired, 5 seeds: DeBERTa beats the length rule (WF1 +0.352, HardCons +0.217) and length + containment + overlap (WF1 +0.249 [0.197, 0.301], HardCons +0.206 [0.145, 0.272]). SoftCons vs. the overlap heuristic: no evidence of a difference.
- **Seed agreement:** 83% of dev rows get the same label from all seeds. **489 rows are correct in 5/5 seeds, 73 in 0/5 (robust failures), 98 unstable (1–4/5).**
- **The inconsistency profile is stable across seeds:** "NEG in both orders" is always the largest group (13–18 pairs); direction flips 0–3.
- **16 pairs are inconsistent in all 5 seeds:** 7 EQ paraphrases plus entailment pairs, several with debatable gold ("with a black top and a necklace / with a big necklace", "a sheep / at barn animals").
- **Cell 9.8, a reproducibility check (re-train seed 17 and compare), has NOT been run yet. Run it.** It takes ~3 minutes.

### Section 10: Averaging and joint decoding (post hoc, no training)

- `combine_orders(original_logits, swapped_logits, method)` with `method` in `"raw"`, `"prob_avg"`, `"logit_avg"`, `"joint"`. The swapped view is translated with `[:, P]` (P = `REV_PERMUTATION`).
  - `prob_avg` = ½[softmax(z₁) + softmax(z₂)[:, P]], an arithmetic mean.
  - `logit_avg` = ½[z₁ + z₂[:, P]], a geometric mean.
  - `joint` = log_softmax(z₁) + log_softmax(z₂)[:, P]: the most probable consistent label pair.
- **Proved and tested on 100,000 random logit pairs:**
  1. Every combination rule is **consistent by construction**, except NEG (P leaves NEG fixed; the scorer counts NEG on a reversible pair as inconsistent).
  2. **Joint decoding ≡ logit averaging**: identical predictions always, because the log-normaliser is a constant.
  3. When the two orders already agree, every method keeps that answer. **So A and B pairs never change, and HardCons and SoftCons can only rise.** Weighted F1 can move either way.
- `method_paths(method, seed)` gives prediction files `dev_deberta_base_<method>_seed<seed>.csv`.

| 5 seeds | WF1 | SoftCons | HardCons [CI] | A / B / C / D |
|---|---|---|---|---|
| Raw | 0.819 ± 0.003 | 0.884 ± 0.011 | 0.831 ± 0.005 [0.788, 0.869] | 0.831 / 0.053 / 0.053 / 0.063 |
| Prob averaging | 0.824 | 0.928 | 0.862 ± 0.007 | 0.862 / 0.066 / 0 / 0.072 |
| **Logit averaging** (= joint) | **0.825 ± 0.003** | **0.928 ± 0.009** | **0.861 ± 0.007** [0.821, 0.896] | 0.861 / 0.066 / 0 / 0.072 |

- **(b) logit averaging vs. raw** (paired): HardCons **+0.030 [0.019, 0.044]**, SoftCons **+0.044 [0.029, 0.060]**, WF1 +0.006 [−0.001, 0.015] (n.s.).
- **(c) logit vs. probability averaging:** they differ on one pair in one seed, which isn't significant. **Logit averaging is the default** (pre-declared rule).
- **Bucket transitions** (1,385 pair-seeds):
  - A 1,151 → all A; B 73 → all B (the theorem, confirmed on real data);
  - C 74 → **42 A**, 17 B, 15 D. When the two views disagree, **the more confident one is right ~71% of the time**;
  - D 87 → 85 D, 2 B.
- **After averaging, the only remaining inconsistency is "NEG in both orders"** (17–23 pairs per seed).
- Per-label F1 rises slightly for every label (NEG 0.616 → 0.628).

### Section 11: The NEG threshold

**11A: out-of-fold (OOF) predictions.**

- `make_folds(rows)` uses `StratifiedGroupKFold(5, shuffle=True, random_state=17)`, **grouped by `pair_id`** (both directions of a pair always share a fold) and stratified by label. The assignment is saved in **`outputs/train_folds.csv`. This file is fixed: reuse it for every cross-validated choice.** Folds have 608–609 rows each.
- `run_cross_validation(config)`: for each fold k, train on the other 4 folds (seed 17, the same `CONFIG`), predict the held-out fold in both orders, and save `outputs/logits/train_deberta_base_oof_fold<k>.csv`. Resumable; ~2.5 min per fold on a Mac.
- `load_oof()` returns OOF logits (original, swapped) for all 3,042 train rows in `train_rows` order.
- **Sanity:** OOF raw 0.813 / 0.893 / 0.837; averaged 0.819 / 0.933 / 0.863. That's **close to dev**, so OOF behaves like unseen data (no leakage). The averaging gain **replicates on train** (+0.026 HardCons).

**11B: choose the threshold on OOF only, evaluate once on dev.**

- `predict_with_neg_threshold(original, swapped, t)`: logit averaging, softmax, then **NEG if P(NEG) > t**, otherwise the best of BWD/EQ/FWD. **Consistent by construction for every t**: P(NEG) is identical for both orders after averaging. Tested on 100,000 random pairs.
- Averaged P(NEG) on OOF:
  - median 0.616 for NEG items vs. 0.007 for real pairs;
  - but 19% of NEG items have P(NEG) ≤ 0.05 (no threshold can catch them);
  - 164 real-pair rows have P(NEG) > 0.5;
  - P(NEG) never exceeds 0.95.
- **Pre-declared objective:** (Weighted F1 + HardCons) / 2 on OOF. SoftCons is excluded because it can be maximised by never predicting NEG. The threshold is adopted only if it **strictly beats argmax on OOF**.
- **Sweep result:** best t = **0.75** (objective 0.8486 vs. argmax 0.8413) → **adopted**. The objective is flat for t in 0.55–0.80, so the choice is robust. Argmax behaves like t ≈ 0.45–0.5.
- **(e) threshold vs. argmax on dev** (paired, 5 seeds, both averaged):

| | Difference | 95% CI |
|---|---|---|
| HardCons | **+0.027** | [0.015, 0.040] |
| SoftCons | **+0.036** | [0.022, 0.052] |
| Weighted F1 | −0.000 | [−0.012, 0.012] |

  OOF had predicted +0.029 HardCons, so the choice transferred. D halved (0.072 → 0.036); B rose 0.066 → 0.076.
- **Assumption to report:** the threshold lowers NEG recall. It's appropriate if the test set's NEG share is similar to train/dev (~16%).
- **Optional cell not yet run (11.8b):** per-label F1 for `logit_avg` vs. `neg_threshold`, to show the NEG-recall trade-off.

---

## 4. Files and formats (the contracts)

```text
outputs/
  train_folds.csv                         instance_id, pair_id, fold   ← FIXED, reuse everywhere
  dev_shortcut_slices.csv                 id_a, id_b, gold_a, slice    (diagnostic only)
  toy_reference.csv                       Section 4 hand example
  predictions/
    dev_<system>_seed<seed>.csv           submission format: instance_id,label
    dev_heuristic_*.csv, dev_constant.csv, ...   baselines / diagnostics
    train_deberta_base_oof_<method>.csv   OOF predictions
  logits/
    dev_<system>_seed<seed>.csv           instance_id, input_order, logit_BACKWARD_ENTAILMENT,
                                          logit_EQUIVALENCE, logit_FORWARD_ENTAILMENT, logit_NEGATIVE_OTHER
    train_<system>_oof_fold<k>.csv        same format, held-out fold only
  runs/<system>_seed<seed>/config.json    config + seed + official commit + library versions
  runs/<system>_seed<seed>/history.csv    per-epoch train/dev loss and scores
  results/dev_baselines.csv               baselines table
  results/dev_results.csv                 the growing results table (one row per system; re-running replaces the row)
```

**Logits file format (the shared contract):** 2 × N rows, one per (instance, input order). `input_order` is `original` = the model saw (text1, text2), or `swapped` = it saw (text2, text1). The four logit columns are in `LABELS` order. **Every model, including the consistency-loss and LLM systems, must write this format** so Sections 10–14 work unchanged.

**System names in use:**

| Name | Meaning |
|---|---|
| `deberta_base` | Config v1, raw predictions |
| `deberta_base_prob_avg`, `deberta_base_logit_avg`, `deberta_base_joint` | Post-hoc combinations |
| `deberta_base_neg_threshold` | Logit averaging + t = 0.75 |
| `deberta_base_oof` | The 5 cross-validation fold models |

---

## 5. All results (dev, official scorer)

| System | Seeds | Weighted F1 | SoftCons | HardCons [95% CI] | A / B / C / D |
|---|---|---|---|---|---|
| Constant EQ | — | 0.110 | 1.000 | 0.314 | |
| Random | — | 0.278 | 0.191 | 0.065 | |
| Length rule | — | 0.467 | 1.000 | 0.614 [0.558, 0.668] | 0.614 / 0.386 / 0 / 0 |
| Length + containment + overlap | — | 0.569 | 0.903 | 0.625 [0.562, 0.681] | 0.625 / 0.278 / 0 / 0.097 |
| DeBERTa-v3-base, raw | 5 | 0.819 ± 0.003 | 0.884 ± 0.011 | 0.831 ± 0.005 [0.788, 0.869] | 0.831 / 0.053 / 0.053 / 0.063 |
| + logit averaging | 5 | 0.825 ± 0.003 | 0.928 ± 0.009 | 0.861 ± 0.007 [0.821, 0.896] | 0.861 / 0.066 / 0 / 0.072 |
| **+ NEG threshold 0.75 (current best)** | 5 | **0.825 ± 0.003** | **0.964 ± 0.013** | **0.888 ± 0.008 [0.853, 0.919]** | **0.888 / 0.076 / 0 / 0.036** |

**Paired comparisons done (pre-declared):**

| Comparison | HardCons | SoftCons | Weighted F1 |
|---|---|---|---|
| (a) DeBERTa raw vs. length + containment + overlap | **+0.206** [0.145, 0.272] | −0.019 (n.s.) | **+0.249** [0.197, 0.301] |
| (b) Logit averaging vs. raw | **+0.030** [0.019, 0.044] | **+0.044** [0.029, 0.060] | +0.006 (n.s.) |
| (c) Joint decoding vs. averaging | identical by proof; logit vs. prob averaging n.s. | | |
| (e) NEG threshold 0.75 vs. argmax (both averaged) | **+0.027** [0.015, 0.040] | **+0.036** [0.022, 0.052] | −0.000 (n.s.) |

**For context only:** the pilot paper's DeBERTa-v3-base reported 0.75 / 0.84 / 0.79. That setup was different (7 labels, no reversed pairs in training, different splits), so the numbers **are not comparable**. Never claim we "beat the pilot".

---

## 6. Key findings (what we learned)

1. **The task's hard part isn't direction; it's NEG and paraphrase.** DeBERTa almost never confuses FWD and BWD (0–3 direction flips per seed). It fails on (i) real pairs it calls NEG, especially **EQ paraphrases with different words or prepositions**, and (ii) deciding whether a pair is EQ or one-way.
   - **Hypothesis:** the model over-learned "one changed word or preposition → NEG", a surface pattern common among true NEG pairs.
2. **Consistency can be fixed post hoc, for free, with guarantees.** Averaging the two input orders is consistent by construction, never breaks a correct pair, and gave +3 HardCons points.
3. **NEG is the remaining lever.** After averaging, every inconsistency is "NEG in both orders". A threshold chosen on OOF data recovered another +2.7 HardCons points.
4. **The model's confidence is informative.** When the two views disagree, the more confident one is right ~71% of the time. That's why averaging helps, and it's evidence that seed ensembling may help too.
5. **Data uncertainty dominates.** On dev, HardCons is uncertain by ±4–5 points, while seed noise is ±0.5. Paired tests are essential; more seeds add little.
6. **Gold labels contain noise and conventions** (numerals; "a sheep / at barn animals"). Some "errors" are label problems. Error analysis must separate them.
7. **The final data was rewritten** (paraphrases, quantifiers). Expect the test set to reward paraphrase knowledge and punish word-overlap shortcuts.

---

## 7. Decisions (binding unless explicitly changed and recorded)

Project-level decisions D-01 … D-09 are in `claude/decision_log.md`. Part 1 decisions, grouped:

**Data and inputs**

- (1) Train on the data as released: keep the duplicates and the conflicting pair, and report them.
- (2) Report official dev numbers **plus** a dev-without-train-overlap sensitivity number (not yet done; see §8).
- (3) Model input = `text1`, `text2` exactly as written: **no lowercasing or normalization** (`normalize()` is only for finding duplicates).
- (4, 15) `MAX_LENGTH = 64`; no truncation on train/dev (asserted); on test, truncation is a logged safety net only.
- (5) No class weighting by default.

**Evaluation**

- (7) All reported numbers come from the unmodified official scorer.
- (8) One `write_predictions`; logits stored separately from submissions (see also rule 12 in §0).
- (9) Reference baselines: the length rule; length + containment + overlap. Gold-derived systems are diagnostics only.
- (10) The shortcut-hard slice is diagnostic only.
- (11) The swap test is a standard check for every model.
- (12) Protocol: unit = source pair; B = 2000; bootstrap seed 17; 95% percentile CIs; report seed mean ± std plus the CI of the seed mean; "better" only if the paired CI excludes 0.
- (13) Pre-declared comparisons: (a) ✅, (b) ✅, (c) ✅, **(d) consistency loss (2 × 2, see §8)**, (e) ✅, **(f) seed ensemble vs. single models**, plus the backbone comparisons.
- (14) Prediction files are named `{split}_{system}_seed{seed}.csv`; every system is evaluated through `results_row`.

**Training**

- (16) Batch size 32, dynamic padding. Batch size belongs to the hyperparameter grid.
- (17, 20) Save logits for both orders for every run. Save weights **only for finalists**.
- (18) Training config v1 (see §3, Section 8), fixed in advance; the final epoch is reported.
- (19) The loss is computed explicitly in the training loop.
- (21) The overfit-32 test runs before any new training setup.
- (22) Always float32.
- (25) Seed policy: all 5 seeds reported.
- (26) A new `CONFIG` needs a new `SYSTEM` name.

**Decoding (the standard pipeline)**

- (28, 29) Joint decoding ≡ logit averaging; **logit averaging is the default**.
- (30) Averaging uses our own swapped input; no `pair_id` is needed, and it works on the test set and on NEG rows.
- (31) Every model is reported **raw and averaged**.
- (32) Decision parameters are chosen on **OOF logits** from the fixed folds, never on train-fit logits or dev.
- (34) NEG-threshold objective = (WF1 + HardCons) / 2 on OOF; adopted only if it strictly beats argmax. For base: **t = 0.75**.
- (35) `train_folds.csv` is fixed and reused.
- (36) **The standard decoding pipeline = logit averaging + a NEG threshold chosen on that backbone's own OOF logits.** Every new backbone needs its own 5 OOF fold runs; **thresholds do not transfer between models.**

**Scope and priorities**

- (6, 33) The NLI-intermediate backbone is Section 12's **top priority** (paraphrase knowledge).
- (23) The NEG analysis is first-class.
- (24) The base model was used for method development; other backbones come in Section 12. **No fine-tuning of decoder-only models.**
- (27) Seed ensembling is pre-declared as comparison (f).

---

## 8. What to do next, step by step

### 8.0 Before anything else

1. Run the notebook top to bottom once and confirm your numbers match §5. Sections 0–7 and the post-hoc cells in 10–11 should match exactly; trained models should match within GPU noise if you re-train.
2. **Run Cell 9.8**, the reproducibility check: re-train seed 17 and compare its logits with the saved run. Record the max logit difference and the label agreement. It tells us whether the seed fully controls a run on your hardware.
3. Optionally run Cell 11.8b (per-label F1, threshold vs. argmax) and record it.
4. **Open the GitHub issue to the organizers** (not done yet). Ask about:
   - (i) whether the test file includes `pair_id`, and whether NEG items again appear only once;
   - (ii) whether the 164 trial pairs absent from train/dev overlap the test set;
   - (iii) whether SemEval-2016 iSTS counts as "related public data";
   - (iv) submission limits;
   - (v) **the rewriting we found** (47 of 297 trial pairs rewritten in the final data): how was the final data built, and is the test set built the same way?

   Report the NEG file-structure artifact. **Don't exploit it.**

### 8.1 Section 12: backbone comparison (the main remaining work)

**The general procedure for every new backbone.** Follow it exactly.

1. **Pre-declare** in the progress doc: the backbone, `SYSTEM` name, `CONFIG`, and what it will be compared against.
2. **Verify the checkpoint on the Hugging Face Hub**: it exists, its tokenizer, its licence, what data it was trained on (that's external data and must be documented). We deliberately did **not** name specific checkpoints from memory.
3. Load the tokenizer from **the same checkpoint name**. Re-check `MAX_LENGTH` (no truncation) and the special-token IDs. Rebuild `train_ds`, `dev_ds` and `dev_swapped_ds` with that tokenizer.
4. Make sure `load_model()` loads in **float32** and the load report is sane: only head weights MISSING.
5. **Run the overfit-32 test (Cell 8.8).** It must pass.
6. **Run the 5 OOF fold models** on `train_folds.csv`, with a new `OOF_SYSTEM` name. Choose **this backbone's own NEG threshold** on its OOF logits with the same objective and adoption rule as Section 11.
7. **Train the 5 dev seeds** (17–21) with `run_seeds`.
8. Report **raw**, **logit-averaged**, and **logit-averaged + its own threshold** via `results_row`.
9. **Compare with the current best** (base + averaging + t = 0.75) using `compare`, paired, 5 seeds each. The primary criterion, pre-declared: **seed-mean HardCons with the full decoding pipeline**; better only if the 95% CI excludes 0. Report all three scores.
10. Save everything (logits, configs, histories). Update the progress doc.

**Priority 1: an NLI-intermediate DeBERTa-v3-base** (a DeBERTa-v3 checkpoint already fine-tuned on large NLI data, MNLI-style).

- **Why:** the largest and most persistent error group is paraphrase-EQ pairs called NEG. That's knowledge 1,282 training pairs can't teach.
- **Adapting the head:** such checkpoints have a **3-label head** (entailment / neutral / contradiction). Load with `num_labels=4, id2label=ID2LABEL, label2id=LABEL2ID, ignore_mismatched_sizes=True`. That **re-initialises** the classifier for our 4 labels while keeping the NLI-trained body. Check the load report: the classifier will show as mismatched or newly initialised, which is expected. Don't try to map MNLI labels onto ours; the label schemes don't correspond.
- **Documentation:** the NLI training data is **external data**. Record it in the submission metadata and the paper.
- Keep config v1 at first (same lr/epochs), so only the backbone changes. Tune only through the grid (below) if needed.

**Priority 2: DeBERTa-v3-large** (~435M parameters).

- **Compute:** ~3× base per run. It may fit on a 24 GB Mac in float32, but it's slow; a Colab T4 is more practical (back up to Drive). 10 runs (5 OOF + 5 seeds) ≈ several hours.
- Large models are **less stable** on small data. Some seeds may collapse (predict one class). The seed policy still applies: report them, and re-run only on a crash or NaN.
- A large model likely needs a **lower learning rate** (e.g. 1e-5). Choose it only through the grid.

**Priority 3: large + NLI-intermediate**, only if priorities 1 and 2 each help.

**Optional:** one different encoder family (e.g. RoBERTa-large or ELECTRA-large) as a robustness check that our methods aren't DeBERTa-specific.

**Seed ensembling: pre-declared comparison (f).**

- Ensemble = average the **logits** of the 5 seeds (for both orders), then apply logit averaging over the orders and the threshold.
- **An open decision you must pre-declare before running:** which threshold to use for the ensemble. Ensemble probabilities are smoother, and our OOF has only one seed per fold. Options:
  - (i) reuse the single-model OOF threshold, documented as an approximation (cheapest);
  - (ii) report the ensemble with argmax **and** with the single-model threshold;
  - (iii) run 5 seeds per fold for a proper ensemble OOF (25 runs).

  Recommendation: (ii).
- Compare `compare([ensemble_units], single_model_units_list, W)`. The ensemble is one system, with no seed std.

**The hyperparameter grid** (use only if a backbone clearly needs it, e.g. large).

- **Pre-declare the grid and the selection metric before running.** A reasonable small grid: learning rate {1e-5, 2e-5, 3e-5} × epochs {3, 5}, batch 32 fixed.
- Select on **OOF** (the 5 fixed folds, seed 17): the mean OOF objective with logit averaging (or OOF HardCons; decide in advance). **Never select on dev.**
- Cost: configs × 5 fold runs.
- The chosen config then gets its own OOF threshold and 5 dev seeds, as above.

### 8.2 Part 2 work (originally the teammate's) and how it connects

**(d) The consistency loss: a 2 × 2 comparison.**

- **The question is not "does it beat raw (0.831)?" but "does it beat base + logit averaging + threshold (0.888)?"** Averaging is free and guaranteed; a training-time loss must beat it to be worth it.
- **Recommended implementation** (simple; uses our existing pieces):
  - in `train_one_run`, for each batch, also build the **swapped batch** (text2, text1). The simplest way is to tokenize a swapped dataset in parallel; Section 7's test 5 shows our swap equals the file's reversed rows.
  - Add `λ · D(p(x), P·p(x_swapped))`, e.g. a symmetric KL, to the cross-entropy. Index the swapped probabilities with `[:, REV_PERMUTATION]`.
  - This needs **no pair batching** and also covers NEG rows (NEG stays NEG under P).
  - Cost: about 2× the forward passes.
  - Choose λ from a small pre-declared set **on OOF**.
- **Watch for collapse towards constant EQ** if λ is too large. Constant EQ is perfectly consistent.
- **Report the full 2 × 2:** {cross-entropy, + consistency loss} × {raw, logit averaging + its own OOF threshold}. 5 seeds each; same folds.

**Zero-shot LLM probe.**

- Document the model, access type (open-weight or API), and the exact prompt.
- Run **both orders** for every dev row.
- If label log-probabilities are available, write them in the logits format and apply `combine_orders`. If not, report raw labels and the swap-consistency rate.
- Evaluate through `write_predictions` + `results_row`.

**Classical ML baseline.** Use asymmetric features (signed length difference, containment in each direction, WordNet hypernymy). Train on train, choose anything on the folds, report via `results_row`.

### 8.3 Section 13: the final results table

One table from `outputs/results/dev_results.csv`, covering:

- the baselines;
- every backbone, raw / averaged / averaged + threshold;
- the ensemble;
- the consistency loss (2 × 2);
- the LLM.

Plus the paired comparisons that answer each pre-declared question, and the **dev-without-train-overlap** sensitivity number (decision 2): re-score with the 8 overlapping dev `pair_id`s removed.

### 8.4 Section 14: error analysis (on the best system)

- Start from the **73 dev rows wrong in all 5 seeds** and the **16 pairs inconsistent in all 5 seeds**; recompute them for the best system.
- Mark every error as **"model wrong"**, **"gold debatable"** or **"gold likely wrong"**. This sets the realistic ceiling.
- Group errors by phenomenon:
  - paraphrase / synonym;
  - preposition change;
  - numerals;
  - quantifiers ("every", "any");
  - named entities and world knowledge;
  - plural/singular;
  - rewritten items;
  - headline vs. caption style.
- Report scores on the **shortcut-hard slice** as a diagnostic.
- **Identity test:** feed (A, A) for training-split phrases and check the prediction is EQ. With logit averaging, the FWD and BWD scores of an identical pair are exactly equal. If those two tied scores are the highest, `argmax` silently breaks the tie towards BWD (index 0). So **count ties explicitly** rather than trusting the label. A well-trained model should give EQ. Report separately; **never train on identity pairs.**
- **Calibration check** (optional): is a 90%-confident prediction right 90% of the time?

### 8.5 Section 15: notebook → scripts, tests, CI

Turn the notebook into simple modules. Suggested layout; keep it simple:

```text
src/dico/
  data.py        load_csv, data_path, validate_reference, canonical, encode_pairs, PairDataset, make_folds
  evaluation.py  official_scores, our_scores, pair_table, unit_table, scores_from_weights,
                 bootstrap_weights, compare, evaluate_runs, results_row, write_predictions
  model.py       load_model (float32), make_optimizer, train_one_run, predict_logits
  decoding.py    softmax, log_softmax, combine_orders, predict_with_neg_threshold, REV_PERMUTATION
  io.py          save_logits, load_logits, save_run
scripts/
  train.py       --config configs/<name>.yaml --seeds 17 18 19 20 21   (resumable; refuses to skip if the saved config differs)
  cross_validate.py
  decode.py      raw / averaged / threshold predictions from saved logits
  evaluate.py    results_row + paired comparisons
  predict_test.py
configs/deberta_base_v1.yaml
tests/           every notebook assert becomes a pytest test
```

**Tests to port:**

| Test | From |
|---|---|
| Schema + file relationships | 1.4, 1.5 |
| Validator catches injected errors | 2.11 |
| `our_scores` == official on 7 systems | 4.6 |
| Harness tests | 6.10 |
| Allowed keys, label round trip, padding, swap structure, swap == file's reversed row | 7.9 |
| float32 assert | 8.4 |
| Overfit-32 (integration, slow) | 8.8 |
| Logits round trip | 8.10 |
| Consistency-by-construction, joint == logit averaging, agreement preserved | 10.3 |
| Threshold consistency for every t | 11.6 |
| Folds grouped by `pair_id` | 11.2 |

**CI (GitHub Actions):** lint, then the unit tests on CPU, and the official scorer run on a small prediction file. The slow overfit test runs manually or nightly. Pin versions in `requirements.txt`. Use feature branches with PR review by the other teammate.

### 8.6 The test set and submission (evaluation window: Jan 10 – Jan 31, 2027)

1. **Model weights are not saved yet.** For the finalist system, re-train with weight saving (or train once more and save), using the exact final `CONFIG` and seeds. Decide (and pre-declare) whether the final model trains on **train only** (consistent with the OOF-chosen threshold) or **train + dev** (more data, but the threshold becomes approximate). **Recommendation: train only, unless there's a pre-declared reason otherwise.**
2. When the test file arrives:
   - validate its columns, **don't assume them**;
   - check there are no labels;
   - check the IDs are unique.
   **Don't use its ID structure.**
3. Build the test dataset and the swapped test dataset; assert no truncation, or log any.
4. `predict_logits` in both orders → `combine_orders(..., "logit_avg")` → `predict_with_neg_threshold(..., t)` with **the finalist's own OOF threshold** → `write_predictions`.
5. Validate the file with the official validator; check one row per test instance, exactly two columns and exact labels.
6. Do a dry run on CodaBench **before** the window, with the dev data.
7. Record all submission metadata: open-weight, encoder-only, external data (if the NLI checkpoint is used), fine-tuning, ensembling, prompts (LLM).

### 8.7 Track 4 (stretch)

The go/no-go gate is **Dec 27**. It would need a multilingual encoder (e.g. mDeBERTa-v3 or XLM-R), its own folds, its own OOF threshold, and the same pipeline. All the consistency machinery is language-independent. **Don't start it before the English system is final.**

---

## 9. Pitfalls checklist

- [ ] Did you load data with `load_csv` (strings, `keep_default_na=False`)?
- [ ] Does anything in the model input or decision rule use IDs, suffixes, group sizes or `reverse_pair_id`? **It must not.**
- [ ] Did you choose anything (threshold, lr, epochs, λ) by looking at dev? **Redo it on OOF.**
- [ ] Did you write the comparison and selection rule in the progress doc **before** running?
- [ ] Five seeds, all reported?
- [ ] New `CONFIG` → new `SYSTEM` name?
- [ ] Model in float32? Load report sane (only head weights missing)?
- [ ] Overfit-32 test passed for the new setup?
- [ ] Logits saved for **both** orders, in the standard format?
- [ ] Numbers from the official scorer; claims from the paired `compare`?
- [ ] Every system reported raw **and** with the decoding pipeline (averaging + its own OOF threshold)?
- [ ] For a new backbone, did you choose **its own** threshold on **its own** OOF logits?
- [ ] Results added via `results_row`, and the progress doc updated?
- [ ] Submission written only with `write_predictions` and checked by the official validator?

---

## 10. Short glossary

| Term | Meaning |
|---|---|
| **Rev / `REV_PERMUTATION`** | The reversal mapping EQ→EQ, FWD↔BWD; as an index list [2, 1, 0, 3] on label positions |
| **Swapped input** | (text2, text1), built by us for every row; equals the file's reversed row for reversible pairs |
| **Logit averaging** | ½(z(a,b) + P·z(b,a)); consistent by construction; = joint decoding |
| **OOF (out-of-fold) predictions** | Predictions for each training row from a model that didn't train on it (5-fold CV, grouped by source pair) |
| **NEG threshold** | Predict NEG only if the averaged P(NEG) > t (base: 0.75) |
| **Buckets A/B/C/D** | Correct + consistent / consistent but wrong / half correct / wrong + inconsistent |
| **Paired bootstrap** | Resample source pairs; score both systems on the same resamples; look at the CI of the difference |
| **Seed std vs. CI** | Training randomness of one run vs. data uncertainty of the seed mean |
| **Config v1** | lr 2e-5, batch 32, 5 epochs, 10% warm-up + linear decay, weight decay 0.01, clip 1.0, fp32 |

*If anything here conflicts with what you see when running the notebook, stop and resolve it before continuing. Record every new decision in `claude/part1_notebook_progress.md` (and project-wide ones in `claude/decision_log.md`) before acting on it.*