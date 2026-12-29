"""Every writable property that reads None on a fresh object also accepts None.

None is the unset value of an optional field, so assigning it must restore the default. The
binding module is searched for such properties, which covers a later field that defaults to None.

Needs no fixtures.
"""
import types

import pyneat as pn

BINDINGS = pn._pyneat_core

# Their getters return a reference into the optional, so clearing would destroy an object
# Python may still hold. They keep refusing None until the getter returns a copy.
RETURNED_BY_REFERENCE = {
    (pn.Semantic, "image"),
    (pn.Semantic, "audio"),
    (pn.Semantic, "tokens"),
    (pn.Semantic, "text"),
    (pn.Semantic, "byte_stream"),
    (pn.Semantic, "tess"),
    (pn.Semantic, "encoded"),
    (pn.Semantic, "quant"),
    (pn.Semantic, "detection"),
    (pn.Semantic, "feature"),
    (pn.Semantic, "preprocess"),
    (pn.TensorConstraint, "device"),
    (pn.TensorConstraint, "preferred_device"),
    (pn.PullError, "report"),
    (pn.AdvancedExecutionOptions, "prepared_runner"),
    (pn.InputOptions, "preprocess_meta"),
}
# A callback, not an optional value.
CALLBACKS = {(pn.RunOptions, "on_input_drop")}
# The walk must reach these, so an empty or partial walk cannot pass.
REQUIRED = {
    (pn.QueueOptions, "max_buffers"),
    (pn.BenchmarkOptions, "original_width"),
    (pn.BenchmarkOptions, "original_height"),
    (pn.BenchmarkOptions, "resize_mode"),
    (pn.AdvancedExecutionOptions, "preprocess_target"),
    (pn.AdvancedExecutionOptions, "postprocess_target"),
    (pn.Sample, "tensor"),
}


def _is_bound(member):
  if isinstance(member, types.ModuleType):
    return member.__name__.startswith(BINDINGS.__name__ + ".")
  return isinstance(member, type) and member.__module__.startswith(BINDINGS.__name__)


def _bound_classes():
  pending = [BINDINGS]
  seen = set()
  while pending:
    scope = pending.pop()
    if scope in seen:
      continue
    seen.add(scope)
    pending.extend(member for member in vars(scope).values() if _is_bound(member))
  return [scope for scope in seen if isinstance(scope, type)]


def test_writable_properties_accept_their_unset_value():
  accepted = set()
  refused = set()
  for cls in _bound_classes():
    names = [name for name, member in vars(cls).items()
             if isinstance(member, property) and member.fset is not None]
    if not names:
      continue
    try:
      instance = cls()
    except TypeError:  # needs constructor arguments
      continue
    for name in names:
      field = (cls, name)
      if field in CALLBACKS or getattr(instance, name) is not None:
        continue
      try:
        setattr(instance, name, None)
      except TypeError:
        refused.add(field)
        continue
      assert getattr(instance, name) is None, f"{cls.__qualname__}.{name}"
      accepted.add(field)

  assert refused == RETURNED_BY_REFERENCE
  assert REQUIRED <= accepted
