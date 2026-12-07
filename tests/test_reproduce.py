import subprocess

import pytest

from conftest import OFFICIAL_DIR, needs_official
from scripts.reproduce_results import get_official_repo


def test_existing_wrong_official_commit_is_rejected(tmp_path):
    repo = tmp_path / "official_repo"
    scorer = repo / "evaluation_functions"
    scorer.mkdir(parents=True)
    (scorer / "__init__.py").write_text("", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=Test",
                    "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false",
                    "commit", "-qm", "unrelated commit"], check=True)

    with pytest.raises(RuntimeError, match="expected"):
        get_official_repo(repo)


@needs_official
def test_modified_official_scorer_is_rejected(tmp_path):
    repo = tmp_path / "official_repo"
    subprocess.run(["git", "clone", "-q", str(OFFICIAL_DIR), str(repo)], check=True)
    assert get_official_repo(repo) == repo.resolve()
    with (repo / "evaluation_functions" / "metrics.py").open("a", encoding="utf-8") as file:
        file.write("\n# local change\n")

    with pytest.raises(RuntimeError, match="local changes"):
        get_official_repo(repo)
