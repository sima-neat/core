#!/usr/bin/env bash
set -euo pipefail

# Without a usable model, unit_model_infer_output_name_test skips model loading.
model="${SIMA_RESNET50_TAR:-}"
if [[ -z "$model" ]]; then
  directory="$(mktemp -d "${RUNNER_TEMP:-/tmp}/model-browser.XXXXXX")"
  model="$(python3 scripts/ci/prepare_model_browser_fixture.py \
    --id resnet_50 --variant w8a8 --output "$directory")"
fi
if [[ ! -f "$model" || ! -r "$model" || ! -s "$model" ]]; then
  echo "Expected a readable, nonempty ResNet-50 package file: $model" >&2
  exit 1
fi

# CTest starts in the installed tests directory, not the checkout.
model="$(realpath -e -- "$model")"
[[ "$model" != *$'\n'* && "$model" != *$'\r'* ]]
printf 'SIMA_RESNET50_TAR=%s\n' "$model" >> "$GITHUB_ENV"
