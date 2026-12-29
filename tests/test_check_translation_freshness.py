import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "ci" / "check_translation_freshness.py"
)
SPEC = importlib.util.spec_from_file_location("check_translation_freshness", MODULE_PATH)
assert SPEC and SPEC.loader
freshness = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = freshness
SPEC.loader.exec_module(freshness)

DOCS_CONFIG = {
    "sourceDir": "docs",
    "translationDir": "website/i18n/{locale}/docusaurus-plugin-content-docs/current",
    "excludedPrefixes": ["docs/generated/"],
    "locales": {"ja": {}, "ko": {}},
}
TUTORIALS_CONFIG = {
    "sourceDir": "tutorials",
    "sourcePatterns": ["tutorials/0*/README.md", "pcie_host/tutorials/0*/README.md"],
    "translationPath": "{sourceDirectory}/i18n/{locale}/{sourceBasename}",
    "locales": {"ja": {}, "ko": {}},
}
PAGE = "docs/guide.md"
TUTORIAL = "tutorials/001_run/README.md"


def ja(path: str) -> str:
    return f"website/i18n/ja/docusaurus-plugin-content-docs/current/{path[5:]}"


def ko(path: str) -> str:
    return f"website/i18n/ko/docusaurus-plugin-content-docs/current/{path[5:]}"


class Repo:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.git("init", "-q", "-b", "develop")
        self.git("config", "user.email", "test@example.com")
        self.git("config", "user.name", "Test")
        self.git("config", "commit.gpgsign", "false")

    def git(self, *args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=self.root, check=True, capture_output=True, text=True
        ).stdout.strip()

    def commit_files(self, message: str, files: dict) -> str:
        for path, text in files.items():
            target = self.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", message)
        return self.git("rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    repo = Repo(tmp_path)
    repo.commit_files(
        "baseline",
        {
            "sima-i18n.config.json": json.dumps(DOCS_CONFIG),
            "sima-i18n.tutorials.json": json.dumps(TUTORIALS_CONFIG),
            freshness.SCRIPT_PATH: "# script\n",
            PAGE: "English\n",
            ja(PAGE): "Japanese\n",
            ko(PAGE): "Korean\n",
            TUTORIAL: "English\n",
            "tutorials/001_run/i18n/ja/README.md": "Japanese\n",
            "tutorials/001_run/i18n/ko/README.md": "Korean\n",
        },
    )
    repo.git("checkout", "-q", "-b", "feature")
    return repo


def pr(repo: Repo) -> list:
    return freshness.check_pr(repo.root, freshness.load_scopes(repo.root), "develop", "HEAD")


def drift(repo: Repo) -> list:
    since = freshness.cutover(repo.root, "HEAD")
    return freshness.check_drift(repo.root, freshness.load_scopes(repo.root), since, "HEAD")


def test_maps_pages_with_the_sima_i18n_layouts(repo: Repo) -> None:
    docs, tutorials = freshness.load_scopes(repo.root)
    assert docs.target(PAGE, "ja") == ja(PAGE)
    assert tutorials.target("pcie_host/tutorials/024_x/README.md", "ko") == (
        "pcie_host/tutorials/024_x/i18n/ko/README.md"
    )
    assert not docs.is_source("docs/generated/api.md")
    assert not docs.is_source("docs/image.png")
    assert not tutorials.is_source("tutorials/001_run/run.cpp")
    assert not tutorials.is_source("tutorials/001_run/i18n/ja/README.md")


def test_pr_passes_when_every_translation_changes(repo: Repo) -> None:
    repo.commit_files(
        "update guide", {PAGE: "English v2\n", ja(PAGE): "Japanese v2\n", ko(PAGE): "Korean v2\n"}
    )
    assert pr(repo) == []


def test_pr_names_each_page_and_locale_left_behind(repo: Repo) -> None:
    repo.commit_files("update", {PAGE: "English v2\n", ja(PAGE): "Japanese v2\n", TUTORIAL: "v2\n"})
    assert pr(repo) == [
        f"{PAGE}: ko translation not updated (expected a change to {ko(PAGE)})",
        f"{TUTORIAL}: ja translation not updated "
        "(expected a change to tutorials/001_run/i18n/ja/README.md)",
        f"{TUTORIAL}: ko translation not updated "
        "(expected a change to tutorials/001_run/i18n/ko/README.md)",
    ]


def test_pr_accepts_an_acknowledgement_in_any_branch_commit(repo: Repo) -> None:
    repo.commit_files("fix typo\n\nI18n-Unchanged: docs/guide.md", {PAGE: "English.\n"})
    repo.commit_files("unrelated", {"src/a.cpp": "int a;\n"})
    assert pr(repo) == []


def test_pr_rejects_wildcard_or_unknown_acknowledgements(repo: Repo) -> None:
    repo.commit_files("typo\n\nI18n-Unchanged: docs/*", {PAGE: "English.\n"})
    problems = pr(repo)
    assert problems[0].startswith("I18n-Unchanged: docs/* is not an English page path")
    assert any("ja translation not updated" in problem for problem in problems)


def test_pr_ignores_changes_merged_into_develop_by_others(repo: Repo) -> None:
    repo.git("checkout", "-q", "develop")
    repo.commit_files("someone else's English-only edit", {PAGE: "English v2\n"})
    repo.git("checkout", "-q", "feature")
    repo.commit_files("code", {"src/a.cpp": "int a;\n"})
    assert pr(repo) == []
    repo.git("merge", "-q", "--no-edit", "develop")
    assert pr(repo) == []


def test_pr_requires_translations_for_a_new_page(repo: Repo) -> None:
    repo.commit_files("new page", {"docs/new.md": "New\n", ja("docs/new.md"): "新\n"})
    assert pr(repo) == [
        f"docs/new.md: ko translation not updated (expected a change to {ko('docs/new.md')})"
    ]


def test_pr_skips_deleted_pages(repo: Repo) -> None:
    repo.git("rm", "-q", PAGE)
    repo.git("commit", "-q", "-m", "remove page")
    assert pr(repo) == []


def test_pr_compares_with_the_branch_it_came_from(repo: Repo) -> None:
    repo.git("checkout", "-q", "-b", "main", "develop")
    repo.commit_files("hotfix English-only edit on main", {PAGE: "English hotfix\n"})
    repo.git("checkout", "-q", "-b", "hotfix")
    repo.commit_files("code", {"src/a.cpp": "int a;\n"})
    root = repo.root
    assert freshness.closest_base(root, ["develop", "main"], "HEAD") == "main"
    assert freshness.main(["--repo-root", str(root), "pr", "--base", "develop", "main"]) == 0
    assert freshness.main(["--repo-root", str(root), "pr", "--base", "develop"]) == 1


def test_drift_treats_history_before_the_cutover_as_fresh(repo: Repo) -> None:
    assert drift(repo) == []


def test_drift_reports_english_changes_without_translation_updates(repo: Repo) -> None:
    english = repo.commit_files("English-only edit", {PAGE: "English v2\n"})
    repo.commit_files("Korean catches up", {ko(PAGE): "Korean v2\n"})
    assert drift(repo) == [
        f"{PAGE}: ja translation ({ja(PAGE)}) is older than the English change in {english[:12]}"
    ]


def test_drift_accepts_same_commit_updates_and_acknowledgements(repo: Repo) -> None:
    repo.commit_files(
        "together", {PAGE: "English v2\n", ja(PAGE): "Japanese v2\n", ko(PAGE): "Korean v2\n"}
    )
    repo.commit_files("typo\n\n* typo\n\nI18n-Unchanged: docs/guide.md\n\nmore", {PAGE: "v2.\n"})
    assert drift(repo) == []


def test_drift_still_reports_an_older_unacknowledged_change(repo: Repo) -> None:
    english = repo.commit_files("English-only edit", {PAGE: "English v2\n"})
    repo.commit_files("typo\n\nI18n-Unchanged: docs/guide.md", {PAGE: "English v2.\n"})
    problems = drift(repo)
    assert len(problems) == 2
    assert all(english[:12] in problem for problem in problems)


def test_main_exit_codes(repo: Repo, capsys) -> None:
    repo.commit_files("English-only edit", {PAGE: "English v2\n"})
    root = str(repo.root)
    assert freshness.main(["--repo-root", root, "pr", "--base", "develop"]) == 1
    assert "I18n-Unchanged" in capsys.readouterr().out
    assert freshness.main(["--repo-root", root, "drift"]) == 0
    assert freshness.main(["--repo-root", root, "drift", "--strict"]) == 1
