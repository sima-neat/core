from __future__ import annotations

import json
import struct
import tarfile
from pathlib import Path

import pytest

pyneat = pytest.importorskip("pyneat")


def _quantize(name: str, sequence: int, shape: list[int], scale: float, zp: int) -> dict:
    elements = 1
    for dim in shape:
        elements *= dim
    return {
        "name": f"quantize_{name}",
        "sequence": sequence,
        "processor": "EV74",
        "type": "sgpProcess",
        "config_params": {
            "kernel": "quantization_transform",
            "desired_batch_size": 1,
            "actual_batch_size": 1,
            "params": {
                "channel_params": [[scale, zp]],
                "num_bits": 8,
                "rounding": "TONEAREST",
                "input_shapes": [shape],
                "output_shapes": [shape],
                "output_data_type": "int8",
            },
        },
        "input_nodes": [
            {"name": name, "size": elements * 4, "logical_shape": shape, "logical_dtype": "FP32"}
        ],
        "output_nodes": [
            {
                "name": f"quantize_{name}",
                "size": elements,
                "logical_shape": shape,
                "logical_dtype": "INT8",
            }
        ],
    }


def _topology_elf(ifm_extent: int, ofm_extent: int) -> bytes:
    # Synthetic MLA topology evidence for planning only, not an executable program.
    names = b"\0.shstrtab\0data.ifm.b0\0data.ofm.b0\0"
    sections_offset = (64 + len(names) + 7) & ~7
    count = 4
    header = b"\x7fELF\x02\x01\x01" + bytes(9)
    header += struct.pack("<HHIQQQIHHHHHH", 1, 183, 1, 0, 0, sections_offset, 0, 64, 0, 0, 64,
                          count, 1)
    tensors_offset = sections_offset + count * 64
    sections = bytes(64)
    sections += struct.pack("<IIQQQQIIQQ", 1, 3, 0, 0, 64, len(names), 0, 0, 1, 0)
    sections += struct.pack("<IIQQQQIIQQ", 11, 0x71BA0002, 0, 0, tensors_offset, 16, 0, 0, 0, 0)
    sections += struct.pack("<IIQQQQIIQQ", 23, 0x71BA0002, 0, 0, tensors_offset + 16, 16, 0, 0,
                            0, 0)
    padding = bytes(sections_offset - 64 - len(names))
    return header + names + padding + sections + struct.pack("<QQQQ", ifm_extent, 1, ofm_extent, 1)


@pytest.fixture(scope="module")
def mixed_model_path(tmp_path_factory) -> Path:
    # Synthetic three-input model: an RGB image and two tensors packed into one MLA input.
    root = tmp_path_factory.mktemp("per_input_preprocess")
    plugins = [
        _quantize("image", 1, [1, 4, 4, 3], 0.5, 3),
        _quantize("aux_a", 2, [1, 4, 4, 1], 0.25, -7),
        _quantize("aux_b", 3, [1, 4, 4, 1], 0.125, 1),
    ]
    plugins.append(
        {
            "name": "MLA_0_ifm_pack_transform",
            "sequence": 4,
            "processor": "EV74",
            "type": "sgpProcess",
            "config_params": {
                "kernel": "pack_transform",
                "desired_batch_size": 1,
                "actual_batch_size": 1,
                "params": {
                    "input_shapes": [[1, 4, 4, 3], [1, 4, 4, 1], [1, 4, 4, 1]],
                    "output_shapes": [[1, 80]],
                },
            },
            "input_nodes": [plugin["output_nodes"][0] for plugin in plugins],
            "output_nodes": [
                {
                    "name": "MLA_0_ifm_pack_transform",
                    "size": 80,
                    "logical_shape": [1, 80],
                    "logical_dtype": "INT8",
                }
            ],
        }
    )
    plugins.append(
        {
            "name": "MLA_0",
            "sequence": 5,
            "processor": "MLA",
            "type": "sgpProcess",
            "config_params": {
                "desired_batch_size": 1,
                "actual_batch_size": 1,
                "number_of_quads_to_user": 1,
                "input_types": [{"scalar": "int8", "shape": [1, 80]}],
                "output_types": [{"scalar": "int8", "shape": [1, 16]}],
            },
            "resources": {"executable": "synthetic.elf"},
            "input_nodes": plugins[-1]["output_nodes"],
            "output_nodes": [
                {"name": "scores", "size": 16, "logical_shape": [1, 16], "logical_dtype": "INT8"}
            ],
        }
    )
    manifest = {
        "name": "synthetic_mixed_inputs",
        "input_nodes": [
            {"name": "image", "size": 192},
            {"name": "aux_a", "size": 64},
            {"name": "aux_b", "size": 64},
        ],
        "plugins": plugins,
    }
    (root / "etc").mkdir()
    (root / "share").mkdir()
    (root / "etc" / "synthetic_mixed_inputs_mpk.json").write_text(json.dumps(manifest))
    (root / "share" / "synthetic.elf").write_bytes(_topology_elf(80, 16))
    archive = root.parent / "synthetic_mixed_inputs.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(root, arcname=".")
    return archive


def _image_entry() -> "pyneat.PreprocessOptions":
    entry = pyneat.PreprocessOptions()
    entry.resize.enable = pyneat.AutoFlag.On
    return entry


def test_preprocess_by_input_is_a_mutable_map():
    options = pyneat.ModelOptions()
    assert len(options.preprocess_by_input) == 0
    options.preprocess_by_input["image"] = _image_entry()
    assert list(options.preprocess_by_input.keys()) == ["image"]
    options.preprocess_by_input["image"].resize.width = 640
    assert options.preprocess_by_input["image"].resize.width == 640
    assert options.preprocess_by_input["image"].resize.enable == pyneat.AutoFlag.On
    del options.preprocess_by_input["image"]
    assert "image" not in options.preprocess_by_input


@pytest.mark.parametrize("remove", ["del", "clear", "replace"])
def test_an_entry_outlives_its_removal(remove):
    options = pyneat.ModelOptions()
    entries = options.preprocess_by_input
    entries["image"] = _image_entry()
    entry = entries["image"]
    resize = entry.resize
    resize.width = 320
    if remove == "del":
        del entries["image"]
    elif remove == "clear":
        entries.clear()
    else:
        options.preprocess_by_input = {"image": _image_entry()}
    # Entries made after the removal would take the freed memory.
    others = [pyneat.ModelOptions() for _ in range(64)]
    for other in others:
        other.preprocess_by_input["image"] = _image_entry()
    assert (entry.resize.width, resize.width) == (320, 320)
    resize.width = 640
    assert entry.resize.width == 640
    assert [other.preprocess_by_input["image"].resize.width for other in others] == [0] * 64
    assert list(entries.keys()) == (["image"] if remove == "replace" else [])
    if remove == "replace":
        assert entries["image"].resize.width == 0
        options.preprocess_by_input = options.preprocess_by_input
        assert list(options.preprocess_by_input.keys()) == ["image"]


def test_unknown_input_name_is_refused(mixed_model_path):
    options = pyneat.ModelOptions()
    options.preprocess_by_input["picture"] = _image_entry()
    with pytest.raises(pyneat.NeatError) as caught:
        pyneat.Model(str(mixed_model_path), options)
    assert caught.value.error_code == pyneat.ERROR_OPTION_OUT_OF_RANGE
    assert "use one of 'image', 'aux_a', 'aux_b'" in str(caught.value)


def test_listed_input_takes_an_image(mixed_model_path):
    options = pyneat.ModelOptions()
    options.preprocess_by_input["image"] = _image_entry()
    model = pyneat.Model(str(mixed_model_path), options)
    specs = model.input_specs()
    assert len(specs) == 3
    assert model.graph().inputs() == ["image", "aux_a", "aux_b"]
    assert list(specs[0].shape) == [-1, -1, 3]
    with pytest.raises(pyneat.NeatError) as caught:
        model.preprocess()
    assert caught.value.error_code == pyneat.ERROR_PIPELINE_SHAPE
    assert "push the inputs" in str(caught.value)
