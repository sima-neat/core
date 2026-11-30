#!/usr/bin/env python3
"""Check the contributor skill layout in a Core checkout."""

import subprocess
from pathlib import Path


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


def main():
    root = Path(__file__).resolve().parents[2]
    if (root / "CLAUDE.md").read_bytes() != b"@AGENTS.md\n":
        raise SystemExit("CLAUDE.md must contain only the @AGENTS.md import")

    check_link(root, Path(".agents/skills"), Path("../agents/skills"))
    claude_skills = root / ".claude/skills"
    if not claude_skills.is_dir() or claude_skills.is_symlink():
        raise SystemExit(".claude/skills: expected a directory for individual skill links")

    for name in SKILLS:
        check_link(root, Path(".claude/skills", name), Path("../../agents/skills", name))
        path = Path("agents/skills", name, "SKILL.md")
        skill = root / path
        if not skill.is_file() or not skill.read_text(encoding="utf-8").strip():
            raise SystemExit(f"{path}: expected a readable contributor skill")

    print(f"Checked CLAUDE.md and discovery links for {len(SKILLS)} contributor skills")


if __name__ == "__main__":
    main()
