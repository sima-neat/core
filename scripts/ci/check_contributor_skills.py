#!/usr/bin/env python3
"""Check contributor skill discovery and metadata in a Core checkout."""

import subprocess
from pathlib import Path

import yaml


SKILLS = (
    "core-fix-bug",
    "core-add-feature",
    "core-update-docs",
    "core-update-tests",
    "core-review-pr",
)


def check_link(root: Path, path: Path, target: Path):
    link = root / path
    entry = subprocess.check_output(
        ["git", "ls-files", "--stage", "--", path], cwd=root, text=True
    )
    if not entry.startswith("120000 ") or not link.is_symlink():
        raise SystemExit(f"{path}: expected a tracked Git symlink (mode 120000)")
    if link.readlink() != target:
        raise SystemExit(f"{path}: expected the relative target {target}")


def check_skill(root: Path, name: str):
    path = Path("agents/skills", name, "SKILL.md")
    skill = root / path
    if not skill.is_file():
        raise SystemExit(f"{path}: expected a readable contributor skill")

    lines = skill.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] != "---" or "---" not in lines[1:]:
        raise SystemExit(f"{path}: expected YAML frontmatter")
    end = lines.index("---", 1)
    frontmatter = "\n".join(lines[1:end])
    try:
        metadata = yaml.safe_load(frontmatter)
        # Mapping nodes preserve duplicate keys.
        mapping = yaml.compose(frontmatter, Loader=yaml.SafeLoader)
    except yaml.YAMLError as error:
        raise SystemExit(f"{path}: invalid YAML frontmatter: {error}") from None

    if not isinstance(metadata, dict) or metadata.get("name") != name:
        raise SystemExit(f"{path}: expected name: {name}")
    description = metadata.get("description")
    if not isinstance(description, str) or not description.strip():
        raise SystemExit(f"{path}: expected a nonempty description")
    keys = [key.value for key, _ in mapping.value]
    if keys.count("name") != 1 or keys.count("description") != 1:
        raise SystemExit(f"{path}: expected one name and one description in the frontmatter")


def main():
    root = Path(__file__).resolve().parents[2]
    if (root / "CLAUDE.md").read_bytes() != b"@AGENTS.md\n":
        raise SystemExit("CLAUDE.md must contain only the @AGENTS.md import")

    for discovery in (Path(".agents/skills"), Path(".claude/skills")):
        directory = root / discovery
        if not directory.is_dir() or directory.is_symlink():
            raise SystemExit(f"{discovery}: expected a directory for individual skill links")
        for name in SKILLS:
            check_link(root, discovery / name, Path("../../agents/skills", name))

    for name in SKILLS:
        check_skill(root, name)

    print(f"Checked CLAUDE.md, discovery links, and metadata for {len(SKILLS)} contributor skills")


if __name__ == "__main__":
    main()
