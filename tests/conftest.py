import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_DIR = Path(os.environ.get("DICO_OFFICIAL_DIR", ROOT / "official_repo"))

needs_official = pytest.mark.skipif(not (OFFICIAL_DIR / "evaluation_functions").is_dir(),
                                    reason="official repo not cloned (set DICO_OFFICIAL_DIR)")
