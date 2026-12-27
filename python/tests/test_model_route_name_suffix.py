"""ModelRouteOptions.name_suffix reaches the model's element names in the backend.

The Model page of the docs lists name_suffix as the route option that disambiguates generated
element names. On ResNet-50 every neatprocessmla element of model.graph(route) carries "_det"
before its trailing element number, and a later route without the option carries no suffix.

Needs SIMA_RESNET50_TAR.
"""
import re

import model_fixture_helpers as model_fixtures
import pyneat

SUFFIX = "_det"
MLA_NAME = re.compile(r"\bneatprocessmla name=(\S+)")
# Element numbers are allocated per build, so the two routes are compared without them.
ELEMENT_NUMBER = re.compile(r"_\d+$")


def _mla_names(model, route):
  return MLA_NAME.findall(model.graph(route).describe_backend())


def _stem(name):
  return ELEMENT_NUMBER.sub("", name)


def test_resnet50_route_name_suffix_reaches_mla_element_names():
  model = pyneat.Model(str(model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR")))

  suffixed = pyneat.ModelRouteOptions()
  suffixed.name_suffix = SUFFIX
  with_suffix = _mla_names(model, suffixed)
  # The plain route comes second: the suffix must stay with its own route, not with the Model.
  plain = _mla_names(model, pyneat.ModelRouteOptions())

  assert plain, "model.graph() has no neatprocessmla element"
  assert not any(SUFFIX in name for name in plain), plain
  assert [_stem(name) for name in with_suffix] == [_stem(name) + SUFFIX for name in plain], (
      with_suffix, plain)
