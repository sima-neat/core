#!/usr/bin/env python3
"""Check that translations keep up with their English pages, using Git history.

Two modes:

``pr``
    Blocking check for a branch. CI runs on push and cannot see which branch a
    pull request targets, so the script compares the branch with whichever
    ``--base`` it is closest to (``develop``, ``main`` or a release branch).
    For every English page the branch adds or changes since that merge base,
    each locale's translation must change on the branch too. A page whose English edit does not affect
    the translations (a typo fix, say) is exempted by a line in any commit
    message on the branch::

        I18n-Unchanged: docs/getting-started/index.md

    The path must be an exact English page path: no wildcards or directories.

``drift``
    Non-blocking report for ``develop``. For every English page, take the
    newest commit after the cutover that changed it and is not acknowledged
    with ``I18n-Unchanged``. The page is stale in a locale unless a commit at
    or after that one changed the translation. Commits before the cutover
    count as fresh: the source-hash manifests verified them.

English pages and their translations are mapped with the same configuration
files the shared ``sima-i18n`` tool reads: ``sima-i18n.config.json`` for the
documentation site and ``sima-i18n.tutorials.json`` for tutorial READMEs.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import posixpath
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Set, Tuple

SCRIPT_PATH = "scripts/ci/check_translation_freshness.py"
CONFIG_FILES = ("sima-i18n.config.json", "sima-i18n.tutorials.json")
ACK_RE = re.compile(r"^I18n-Unchanged:[ \t]*(\S+)[ \t]*$", re.MULTILINE)
DEFAULT_EXTENSIONS = (".md", ".mdx")


@dataclass(frozen=True)
class Scope:
    """One sima-i18n configuration: which files are English pages and where
    each locale's translation of a page lives."""

    name: str
    locales: Tuple[str, ...]
    source_dir: str
    extensions: Tuple[str, ...]
    excluded_prefixes: Tuple[str, ...]
    source_patterns: Tuple[str, ...]
    translation_dir: Optional[str]
    translation_path: Optional[str]

    @classmethod
    def load(cls, config_path: Path) -> "Scope":
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        return cls(
            name=config_path.name,
            locales=tuple(raw["locales"]),
            source_dir=raw["sourceDir"].rstrip("/"),
            extensions=tuple(raw.get("extensions", DEFAULT_EXTENSIONS)),
            excluded_prefixes=tuple(raw.get("excludedPrefixes", ())),
            source_patterns=tuple(raw.get("sourcePatterns", ())),
            translation_dir=raw.get("translationDir"),
            translation_path=raw.get("translationPath"),
        )

    def is_source(self, path: str) -> bool:
        if self.source_patterns:
            return any(_glob_match(path, pattern) for pattern in self.source_patterns)
        return (
            path.startswith(self.source_dir + "/")
            and posixpath.splitext(path)[1] in self.extensions
            and not any(path.startswith(prefix) for prefix in self.excluded_prefixes)
        )

    def target(self, path: str, locale: str) -> str:
        if self.translation_path:
            return (
                self.translation_path.replace("{sourceDirectory}", posixpath.dirname(path))
                .replace("{sourceBasename}", posixpath.basename(path))
                .replace("{locale}", locale)
            )
        assert self.translation_dir is not None, f"{self.name}: no translation layout"
        root = self.translation_dir.replace("{locale}", locale)
        return posixpath.join(root, path[len(self.source_dir) + 1 :])


def _glob_match(path: str, pattern: str) -> bool:
    """Match one path segment per pattern segment, as sima-i18n globs do."""
    parts, pattern_parts = path.split("/"), pattern.split("/")
    return len(parts) == len(pattern_parts) and all(
        fnmatch.fnmatchcase(part, glob) for part, glob in zip(parts, pattern_parts)
    )


def load_scopes(root: Path) -> List[Scope]:
    return [Scope.load(root / name) for name in CONFIG_FILES if (root / name).exists()]


def scope_for(scopes: Sequence[Scope], path: str) -> Optional[Scope]:
    return next((scope for scope in scopes if scope.is_source(path)), None)


def git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "core.quotePath=false", *args],
        cwd=root, check=True, capture_output=True, text=True,
    ).stdout


def acknowledged(message: str) -> Set[str]:
    return set(ACK_RE.findall(message))


def commits(root: Path, rev_range: str, *paths: str) -> List[Tuple[str, str, List[str]]]:
    """(sha, message, changed paths) for each commit in the range, newest first."""
    out = git(
        root, "log", "--topo-order", "--no-renames", "--name-only",
        "--format=%x00%H%x01%B%x01", rev_range, "--", *paths,
    )
    result = []
    for record in out.split("\0")[1:]:
        sha, message, files = record.split("\x01", 2)
        result.append((sha, message, [line for line in files.splitlines() if line]))
    return result


def validate_acks(scopes: Sequence[Scope], acks: Iterable[str]) -> List[str]:
    return [
        f"I18n-Unchanged: {path} is not an English page path. Name one page, "
        "exactly as Git shows it (no wildcards or directories)."
        for path in sorted(set(acks))
        if scope_for(scopes, path) is None
    ]


def closest_base(root: Path, bases: Sequence[str], head: str) -> str:
    """The base the branch has the fewest commits on top of: its parent branch."""
    return min(
        bases, key=lambda base: int(git(root, "rev-list", "--count", f"{base}..{head}"))
    )


def check_pr(root: Path, scopes: Sequence[Scope], base: str, head: str) -> List[str]:
    changed: Set[str] = set()
    english: List[str] = []
    out = git(root, "diff", "--no-renames", "--name-status", f"{base}...{head}")
    for line in out.splitlines():
        status, path = line.split("\t", 1)
        if status.startswith("D"):
            continue
        changed.add(path)
        if scope_for(scopes, path):
            english.append(path)

    acks: Set[str] = set()
    for _, message, _ in commits(root, f"{base}..{head}"):
        acks |= acknowledged(message)

    problems = validate_acks(scopes, acks)
    for path in sorted(english):
        if path in acks:
            continue
        scope = scope_for(scopes, path)
        assert scope is not None
        missing = [
            locale for locale in scope.locales if scope.target(path, locale) not in changed
        ]
        for locale in missing:
            problems.append(
                f"{path}: {locale} translation not updated "
                f"(expected a change to {scope.target(path, locale)})"
            )
    return problems


def cutover(root: Path, ref: str) -> str:
    out = git(root, "log", "--diff-filter=A", "--format=%H", ref, "--", SCRIPT_PATH)
    shas = out.split()
    if not shas:
        raise SystemExit(f"{SCRIPT_PATH} is not in the history of {ref}; pass --since")
    return shas[-1]


def is_ancestor(root: Path, older: str, newer: str) -> bool:
    return (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", older, newer], cwd=root
        ).returncode
        == 0
    )


def check_drift(root: Path, scopes: Sequence[Scope], since: str, ref: str) -> List[str]:
    history = commits(root, f"{since}..{ref}")
    pages = [
        path
        for path in git(root, "ls-tree", "-r", "--name-only", ref).splitlines()
        if scope_for(scopes, path)
    ]
    problems = []
    for page in sorted(pages):
        scope = scope_for(scopes, page)
        assert scope is not None
        latest = next(
            (
                sha
                for sha, message, files in history
                if page in files and page not in acknowledged(message)
            ),
            None,
        )
        if latest is None:
            continue
        for locale in scope.locales:
            target = scope.target(page, locale)
            updates = [sha for sha, _, files in history if target in files]
            if not any(sha == latest or is_ancestor(root, latest, sha) for sha in updates):
                problems.append(
                    f"{page}: {locale} translation ({target}) is older than the "
                    f"English change in {latest[:12]}"
                )
    return problems


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    sub = parser.add_subparsers(dest="mode", required=True)
    pr = sub.add_parser("pr", help="blocking check of a branch against its merge base")
    pr.add_argument(
        "--base", required=True, nargs="+",
        help="refs the branch may be based on; the closest one is used",
    )
    pr.add_argument("--head", default="HEAD")
    drift = sub.add_parser("drift", help="non-blocking stale-translation report")
    drift.add_argument("--ref", default="HEAD")
    drift.add_argument("--since", help="cutover commit (default: commit that added this script)")
    drift.add_argument("--strict", action="store_true", help="exit 1 when stale pages exist")
    args = parser.parse_args(argv)

    root = args.repo_root.resolve()
    scopes = load_scopes(root)
    if args.mode == "pr":
        base = closest_base(root, args.base, args.head)
        print(f"Comparing {args.head} with {base}.")
        problems = check_pr(root, scopes, base, args.head)
        for problem in problems:
            print(f"::error::{problem}")
        if problems:
            print(
                "\nUpdate each listed translation in this branch. If an English edit "
                "does not change what the translations say, add a line like this to "
                "a commit message on the branch, once per page:\n"
                "  I18n-Unchanged: docs/path/to/page.md"
            )
            return 1
        print("Every changed English page has updated or acknowledged translations.")
        return 0

    since = git(root, "rev-parse", args.since).strip() if args.since else cutover(root, args.ref)
    problems = check_drift(root, scopes, since, args.ref)
    for problem in problems:
        print(f"::warning::{problem}")
    print(f"{len(problems)} stale translation(s) since {since[:12]}.")
    return 1 if problems and args.strict else 0


if __name__ == "__main__":
    sys.exit(main())
