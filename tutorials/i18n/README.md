# Tutorial localization

Tutorial translations are owned beside each tutorial instead of editing the
generated Docusaurus pages.

For every supported locale, add:

```text
tutorials/001_run_your_first_model/
└── i18n/
    └── ja/
        └── README.md
```

PCIe tutorials use the same layout below `pcie_host/tutorials/`.

Copy the English `README.md` as the starting point. Translate the title and
prose, but retain these level-two headings in English because the generator uses
them as schema keys: `Metadata`, `Concept`, `Learning Process`, `Walkthrough`,
`Run`, and `In Practice`. Retain walkthrough `{#step-...}` anchors, code spans,
commands, paths, links, and fenced code exactly. Metadata keys, `Category`,
`Difficulty`, and `Labels` are canonical; only `Estimated Read Time` may have a
localized value.

Repeated generated text is translated once in `<locale>.json`. Optional landing
copy belongs in `<locale>/heading.mm`. A locale is generated only when all
tutorial folders contain its localized README, so the published tutorial area
never silently mixes translated and English pages.

When a branch changes an English tutorial README, CI requires the same branch
to change that tutorial's translation in every locale. If an English edit does
not change what the translations say, such as a typo fix, add a line naming
the README to a commit message on the branch:

```text
I18n-Unchanged: tutorials/001_run_your_first_model/README.md
```

There is no hash manifest to update. `scripts/ci/check_translation_freshness.py`
runs the branch check, and reports translations that fall behind on `develop`.

To create protected translation drafts with the same Ollama workflow used by
the rest of the site, run:

```bash
npm --prefix website run translate:i18n-tutorials -- \
  --locale ja \
  --local \
  --write
```

Omit `--local` to use the configured SSH host. The shared CLI reads
`sima-i18n.tutorials.json`, preserves tutorial schema headings, metadata,
commands, code, links, and walkthrough anchors, and writes each result into its
tutorial folder. Treat the generated files as drafts
until a native technical reviewer approves them.
