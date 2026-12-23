"""A non-Bundle Sample reads as one logical item through len, iteration and index 0.

docs/develop-apps/development-workflow/core_types.mdx says "A non-bundle sample behaves like one
logical item". include/pipeline/GraphOptions.h says Sample::size() "Any non-empty non-Bundle
Sample reports 1" and operator[] "For non-Bundle Samples only index 0 is meaningful".
python/src/module.cpp binds __len__ to size() and __bool__ to !empty().

Needs no fixtures; the text sample is built in process, with no model or device.
"""
import pyneat as pn

PORT = "metadata"
TEXT = "{}"


def _text_sample():
  return pn.make_text_sample(PORT, TEXT)


def test_non_bundle_sample_has_one_logical_item():
  sample = _text_sample()
  # GraphOptions.h: "Any non-empty non-Bundle Sample reports 1."
  assert len(sample) == 1


def test_non_bundle_sample_iterates_as_one_item():
  # core_types.mdx: "A non-bundle sample behaves like one logical item".
  assert [item.port_name for item in _text_sample()] == [PORT]


def test_non_bundle_sample_index_zero_reads_the_item():
  # GraphOptions.h: "For non-Bundle Samples only index 0 is meaningful."
  assert _text_sample()[0].port_name == PORT
