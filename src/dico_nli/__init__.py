"""Reusable code for the DiCo-NLI English Track 1 experiments.

The notebook `dico_nli_track1.ipynb` walks through every experiment; this
package holds the parts that are reused and tested:

- `labels`      label order and the reversal mapping
- `data`        loading and validating the official CSV files
- `decoding`    both-order logit averaging and the NEG threshold
- `evaluation`  official scorer wrapper, pair-level analysis, bootstrap
- `training`    DeBERTa fine-tuning (needs torch + transformers)
"""

OFFICIAL_REPO_URL = "https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI.git"
OFFICIAL_COMMIT = "2c3e909bfa263a583976d30e2f3fcfc43fedff20"
