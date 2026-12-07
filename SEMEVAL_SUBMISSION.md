# Future SemEval submission checklist — English Track 1

**Status (2026-12-06): preparation only.** The public release has train/dev data, but no official test inputs or hidden test labels. The [task page](https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/) currently lists the evaluation window as 10–31 January 2027. Check the task page and CodaBench again when the window opens; submission limits and final instructions may change.

## Before test data arrives

- [ ] Freeze the finalist and decoding recipe before any test evaluation. Current primary: DeBERTa-v3-base with both-order logit averaging and train-OOF NEG threshold `0.75`. Report the exploratory DeBERTa+NLI ensemble separately.
- [ ] Decide and document whether the final model trains on **train only** (the earlier handoff recommendation, consistent with its OOF threshold) or train+dev. Decide the seed/submission policy before seeing test outcomes. Do not choose a seed from dev performance.
- [ ] Retrain and **save** the required finalist weight checkpoint(s); existing runs saved logits and predictions but not the primary system's final weights. Preserve exact model/config/tokenizer versions, training seed, label order, epoch policy, and checkpoint provenance. Copy weights to persistent storage and verify they reload.
- [ ] Build a test inference script from the stable notebook functions. It must use only `text1` and `text2` as model inputs. Keep the official repository pinned for validation; keep local paths configurable.
- [ ] Run a dry test with public dev or trial-format inputs. Validate the generated file with the official validator/scorer and optionally the CodaBench development phase. Do not train on trial data.

## When official test inputs are released

- [ ] Read the actual test schema. Check required text columns, unique `instance_id` values, row count, and missing values; do not assume dev counts or that reverse metadata is available.
- [ ] Tokenize `(text1, text2)` and our own swapped `(text2, text1)` for **every** test row. Record any truncation. Never infer labels from IDs, reverse links, row order, or group sizes.
- [ ] Save logits for both input orders. Apply the frozen reversal mapping and logit-average rule, then the finalist's fixed OOF NEG threshold. Do not tune a threshold from test feedback.
- [ ] Write exactly one `instance_id,label` row per test instance through the project's prediction writer. Labels must be one of `EQUIVALENCE`, `FORWARD_ENTAILMENT`, `BACKWARD_ENTAILMENT`, `NEGATIVE_OTHER`. Validate uniqueness, coverage, order independence, CSV columns, and the exact label strings.
- [ ] Submit the final selected CSV to the official CodaBench phase within the announced limit. Record submission time, version, checkpoint hashes, config, and platform response. Do not treat a development-phase format check as an official test result.

## System description and provenance

- [ ] If aiming for the official ranking, submit the required system description paper under SemEval instructions. The task page currently says the paper is required for ranked inclusion.
- [ ] Report all three official metrics together: Weighted F1, SoftCons, HardCons. Document the scorer/version, model choices, folds, seeds, decoding, exploratory comparisons, and any external pretrained data or models. Disclose any LLM prompts or ensembling if used in a submitted system.
- [ ] Keep `EXPERIMENTS.md` and the course paper separate from the submission CSV. Update this checklist when official test instructions are published.

### Official system paper details

- [ ] Finalize the team name before submission and use the title format `Team Name at SemEval-2027 Task 2: Descriptive Title`.
- [ ] Keep a single-task system paper within **5 pages of main content for initial submission** or **6 pages for camera-ready**; references, acknowledgments, and appendices do not count toward these limits.
- [ ] Verify and use the official ACL 2027 LaTeX style files for SemEval-2027, including any SemEval-specific formatting instructions, before submission.
- [ ] Include both authors—Hima Varshith Reddy Paduru and Abhirama Karthikeya Mullapudi—and confirm each author's affiliation and author order before submission. The README identifies the University of Colorado Boulder as the course-project affiliation. Cite the official DiCo-NLI task-description paper once available; use a clearly marked placeholder citation until the organizers publish it.
- [ ] Include the public project repository URL in the paper: [https://github.com/abhiram17-1289/semeval2027-dico-nli-group3](https://github.com/abhiram17-1289/semeval2027-dico-nli-group3).
- [ ] Verify final deadlines, paper requirements, and organizer instructions against [SemEval's paper requirements](https://semeval.github.io/paper-requirements.html) and the current task announcements before submission.

**References:** [official task and rules](https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/), [official repository](https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI), [`EXPERIMENTS.md`](EXPERIMENTS.md), and the [archived experiment records](docs/archive/README.md).
