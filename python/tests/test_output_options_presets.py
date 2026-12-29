"""OutputOptions presets set the documented buffering and clock fields, and reach the appsink.

OutputOptions() has max_buffers 4, drop False and sync False. latest() keeps one buffer and drops,
every_frame(n) keeps n buffers without dropping and clocked(n) keeps n, drops and syncs to the
clock. Without an argument every_frame keeps 30 and clocked keeps 1, as in the C++ header. Every
preset leaves combine_policy None_ and placement Auto. A clocked(3) Output gives an appsink with
sync=true max-buffers=3 drop=true.

Needs no model package.
"""
import pytest

import pyneat as pn


@pytest.mark.parametrize("make,max_buffers,drop,sync", [
    (pn.OutputOptions, 4, False, False),
    (pn.OutputOptions.latest, 1, True, False),
    (pn.OutputOptions.every_frame, 30, False, False),
    (lambda: pn.OutputOptions.every_frame(7), 7, False, False),
    (pn.OutputOptions.clocked, 1, True, True),
    (lambda: pn.OutputOptions.clocked(3), 3, True, True),
])
def test_output_options_preset_fields(make, max_buffers, drop, sync):
  options = make()
  assert (options.max_buffers, options.drop, options.sync) == (max_buffers, drop, sync)
  assert options.combine_policy == pn.CombinePolicy.None_
  assert options.placement == pn.OutputPlacement.Auto


def test_output_options_clocked_reaches_appsink():
  graph = pn.Graph()
  graph.custom_with_role(
      "videotestsrc num-buffers=1 is-live=false ! "
      "video/x-raw,format=RGB,width=16,height=16,framerate=1/1",
      pn.InputRole.Source,
  )
  graph.add(pn.nodes.output(pn.OutputOptions.clocked(3)))
  # Property order in the fragment is not part of the preset contract.
  appsink = graph.describe_backend().split("appsink", 1)[1].split()
  assert {"sync=true", "max-buffers=3", "drop=true"} <= set(appsink)
