from __future__ import annotations

import os
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_MODEL_PATH_CACHE: dict[str, Path] = {}

# CI prepares these Model Browser packages before the tests start and sets the variables.
MODEL_FIXTURES = {
    "SIMA_RESNET50_TAR": ("resnet_50", "w8a8"),
    "SIMA_YOLO_TAR": ("yolov8s", "w8a8"),
    "SIMA_DETR_RESNET50_TAR": ("detr_resnet_50", "w8a8_mixed"),
    "SIMA_RF_DETR_BACKBONE_TAR": ("rf_detr_small", "w8a16_w16a16", "backbone"),
    "SIMA_RF_DETR_DECODER_TAR": ("rf_detr_small", "w8a16_w16a16", "decoder"),
    "SIMA_CLIP_TEXT_ENCODER_TAR": ("clip_vit_b_16", "w16a16", "text_encoder"),
    "SIMA_CLIP_IMAGE_ENCODER_TAR": ("clip_vit_b_16", "w16a16", "image_encoder"),
}


def _existing_file(path: Path) -> Path | None:
  return path if path.is_file() and path.stat().st_size > 0 else None


def resolve_model_tar(name: str) -> Path:
  """Return the model archive named by `name`, else by SIMA_MODEL_TAR. Never downloads."""
  if name in _MODEL_PATH_CACHE:
    return _MODEL_PATH_CACHE[name]

  for env_name in (name, "SIMA_MODEL_TAR"):
    env_value = os.environ.get(env_name, "")
    if env_value:
      env_path = _existing_file(Path(env_value))
      if env_path is None:
        pytest.fail(f"{env_name}={env_value} is not a non-empty file")
      _MODEL_PATH_CACHE[name] = env_path
      return env_path

  model_id, variant, *component = MODEL_FIXTURES[name]
  stem = "_".join([model_id, variant, *component])
  pytest.fail(
      f"{name} is not set. Set it, or SIMA_MODEL_TAR, to the {stem}_mpk.tar.gz "
      f"from 'sima-cli models download --id {model_id} --variant {variant}'."
  )


def fixture_model_path(name: str) -> Path:
  return resolve_model_tar(name)


def has_strict_mpk_json(path: Path) -> bool:
  try:
    with tarfile.open(path, "r:gz") as tar:
      return any(Path(member.name).name.endswith("_mpk.json") for member in tar.getmembers())
  except tarfile.TarError:
    return False


def strict_model_tar_path(name: str) -> Path:
  path = fixture_model_path(name)
  if not has_strict_mpk_json(path):
    pytest.fail(f"real model fixture lacks required *_mpk.json strict contract: {path}")
  return path
