"""ModelRouteOptions.name_suffix is appended to the model's element names in the backend.

The Model page of the docs lists name_suffix as the route option that disambiguates generated
element names. On ResNet-50 every neatprocessmla element of model.graph(route) is named after
its stage plus "_det", and a later route without the option on the same Model carries no suffix.

Needs SIMA_RESNET50_TAR.
"""
import re

import model_fixture_helpers as model_fixtures
import pyneat

SUFFIX = "_det"
MLA_NAME = re.compile(r"\bneatprocessmla name=(\S+)")


def _mla_names(model, route):
  return MLA_NAME.findall(model.graph(route).describe_backend())


def test_resnet50_route_name_suffix_reaches_mla_element_names():
  model = pyneat.Model(str(model_fixtures.strict_model_tar_path("SIMA_RESNET50_TAR")))

  suffixed = pyneat.ModelRouteOptions()
  suffixed.name_suffix = SUFFIX
  with_suffix = _mla_names(model, suffixed)
  # The plain route comes second: the suffix must stay with its own route, not with the Model.
  plain = _mla_names(model, pyneat.ModelRouteOptions())

  assert plain, "model.graph() has no neatprocessmla element"
  assert not any(name.endswith(SUFFIX) for name in plain), plain
  assert with_suffix == [name + SUFFIX for name in plain], (with_suffix, plain)
