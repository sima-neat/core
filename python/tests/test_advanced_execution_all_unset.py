"""A fresh GraphOptions and ModelOptions read None for seven advanced_execution fields.

GraphOptions.h says of GraphOptions.advanced_execution "Default is all-unset", and Model.h says
of Model::Options.advanced_execution, bound as pyneat.ModelOptions, "All-unset by default". Each
field is a std::optional, which the binding returns as None when unset. A fresh GraphOptions()
and a fresh ModelOptions() each read None for preprocess_target, postprocess_target,
preprocess_async, inference_async, inference_output_buffers, defer_output_cache_sync and
internal_queue_depth. The eighth field, prepared_runner, holds the retired
PreparedRunnerOptions and is not read here.

Needs no fixtures.
"""
import pytest

import pyneat as pn

UNSET = None
FIELDS = (
    "preprocess_target",
    "postprocess_target",
    "preprocess_async",
    "inference_async",
    "inference_output_buffers",
    "defer_output_cache_sync",
    "internal_queue_depth",
)
OWNERS = (pn.GraphOptions, pn.ModelOptions)


def _name(owner):
  return owner.__name__


@pytest.mark.parametrize("owner", OWNERS, ids=_name)
def test_default_advanced_execution_fields_read_none(owner):
  execution = owner().advanced_execution
  assert {field: getattr(execution, field) for field in FIELDS} == dict.fromkeys(FIELDS, UNSET)
