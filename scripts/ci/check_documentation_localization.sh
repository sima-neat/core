#!/usr/bin/env bash
# Validate committed documentation and tutorial translations before publication.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${repo_root}"

npm --prefix website run check:i18n-complete
python3 tools/generate_tutorial_docs.py --repo-root .
# Fail when committed generated tutorial files differ from the tutorial sources.
git diff --exit-code -- \
  docs/develop-apps/tutorials \
  docs/images/minimal-example-flow.svg \
  website/static/img/tutorials \
  website/src/generated \
  ':(glob)website/i18n/*/docusaurus-plugin-content-docs/current/develop-apps/tutorials/**'
npm --prefix website run check:i18n-navigation
