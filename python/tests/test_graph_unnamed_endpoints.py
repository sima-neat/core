import json

import numpy as np
import pytest

import pyneat


def _frame(value):
    return pyneat.Tensor.from_numpy(
        np.full((24, 32, 3), value, dtype=np.uint8),
        copy=True,
        image_format=pyneat.PixelFormat.RGB,
        memory=pyneat.TensorMemory.CPU,
    )


def test_unnamed_fan_out_outputs_get_unique_names():
    graph = pyneat.Graph("fan_out")
    source = pyneat.nodes.input("in")
    for _ in range(3):
        graph.connect(source, pyneat.nodes.output())
    names = ["output", "output_2", "output_3"]
    assert graph.outputs() == names

    run = graph.build()
    try:
        assert run.output_names() == names
        for value in range(1, 11):
            assert run.push("in", [_frame(value)])
            for name in names:
                out = run.pull_tensors(name, 5000)
                assert len(out) == 1
                assert int(out[0].to_numpy().flat[0]) == value
    finally:
        run.close()


@pytest.mark.parametrize("graph_name", ["", "fan_out"])
def test_saved_unnamed_outputs_drain_every_accepted_frame(graph_name, tmp_path):
    graph = pyneat.Graph(graph_name)
    source = pyneat.nodes.input("in")
    for _ in range(3):
        graph.connect(source, pyneat.nodes.output(pyneat.OutputOptions.every_frame(1)))
    path = str(tmp_path / "fan_out.neat.json")
    graph.save(path)
    loaded = pyneat.Graph.load(path)
    names = ["output", "output_2", "output_3"]
    assert loaded.outputs() == names

    options = pyneat.RunOptions()
    options.queue_depth = 1
    options.overflow_policy = pyneat.OverflowPolicy.Block
    run = loaded.build(options)
    try:
        assert run.output_names() == names
        accepted = [v for v in range(1, 11) if run.try_push("in", [_frame(v)])]
        assert accepted
        for value in accepted:
            for name in names:
                out = run.pull_tensors(name, 5000)
                assert len(out) == 1
                assert int(out[0].to_numpy().flat[0]) == value
        assert run.push("in", [_frame(11)])
        for name in names:
            out = run.pull_tensors(name, 5000)
            assert len(out) == 1
            assert int(out[0].to_numpy().flat[0]) == 11
        assert not run.last_error()
    finally:
        run.close()


def test_output_connected_before_its_input_keeps_its_name():
    graph = pyneat.Graph("downstream_first")
    queue = pyneat.nodes.queue()
    graph.connect(queue, pyneat.nodes.output())
    graph.connect(pyneat.nodes.input("first"), queue)
    graph.connect(pyneat.nodes.input("second"), pyneat.nodes.output())
    assert graph.outputs() == ["output", "output_2"]
    _check_branch_values(graph)


@pytest.mark.parametrize("label", ["", "output"])
def test_saved_wrapped_output_keeps_its_branch(label, tmp_path):
    wrapped = pyneat.Graph(label)
    wrapped.add(pyneat.nodes.queue())
    wrapped.add(pyneat.nodes.output())
    graph = pyneat.Graph()
    graph.connect(pyneat.nodes.input("first" if label else "second"), wrapped)
    graph.connect(pyneat.nodes.input("second" if label else "first"), pyneat.nodes.output())
    path = str(tmp_path / "wrapped.neat.json")
    graph.save(path)
    loaded = pyneat.Graph.load(path)
    assert loaded.outputs() == (["output", "output_2"] if label else ["output_2", "output"])
    _check_branch_values(loaded)


def _check_branch_values(graph):
    names = ["output", "output_2"]
    run = graph.build()
    try:
        assert run.output_names() == names
        for value, name in enumerate(["first", "second"], start=1):
            assert run.push(name, [_frame(value)])
        for value, name in enumerate(names, start=1):
            out = run.pull_tensors(name, 5000)
            assert len(out) == 1
            assert int(out[0].to_numpy().flat[0]) == value
    finally:
        run.close()


def _wrapped_input(label, endpoint=""):
    wrapper = pyneat.Graph(label)
    wrapper.add(pyneat.nodes.input(endpoint) if endpoint else pyneat.nodes.input())
    return wrapper


@pytest.mark.parametrize("left_name,right_name", [("", ""), ("camera", ""), ("", "camera")])
def test_saved_wrapped_inputs_keep_their_branches(left_name, right_name, tmp_path):
    left = _wrapped_input("left", left_name)
    right = _wrapped_input("right", right_name)
    graph = pyneat.Graph("parent")
    graph.connect(left, pyneat.nodes.output("left_out"))
    graph.connect(right, pyneat.nodes.output("right_out"))
    graph.connect(left, pyneat.nodes.output("left_copy"))

    # Explicit names come first in discovery, regardless of the connection order.
    names = ["camera", "left"] if right_name else [left_name or "left", "right"]
    path = str(tmp_path / "branches.neat.json")
    for _ in range(2):
        assert graph.inputs() == names
        graph.save(path)
        graph = pyneat.Graph.load(path)
        assert graph.inputs() == names
        run = graph.build()
        try:
            assert run.input_names() == sorted(names)
            assert run.push(left_name or "left", [_frame(19)])
            assert run.push(right_name or "right", [_frame(211)])
            for output, value in [("left_out", 19), ("right_out", 211), ("left_copy", 19)]:
                out, = run.pull_tensors(output, 5000)
                assert np.all(out.to_numpy(copy=True) == value)
                del out
        finally:
            run.close()


def test_saved_input_wrapper_keeps_suffix_position(tmp_path):
    # A disconnected Input collection lets the first port retain its explicit label.
    path = tmp_path / "ports.neat.json"
    path.write_text(json.dumps({
        "version": 2,
        "graph_name": "ports",
        "nodes": [{"kind": "Input", "endpoint": "camera"}, {"kind": "Input"}],
        "edges": [],
    }))
    graph = pyneat.Graph()
    graph.connect(pyneat.Graph.load(str(path)), pyneat.nodes.output("camera"))
    assert graph.inputs() == ["camera", "ports_1"]
    graph.save(str(path))
    assert pyneat.Graph.load(str(path)).inputs() == ["camera", "ports_1"]


def test_saved_nested_input_aliases(tmp_path):
    wrapper = pyneat.Graph("outer")
    wrapper.connect(_wrapped_input("inner"), pyneat.nodes.input())
    graph = pyneat.Graph()
    graph.connect(wrapper, pyneat.nodes.output("out"))
    assert graph.inputs() == ["inner", "outer"]
    path = str(tmp_path / "aliases.neat.json")
    graph.save(path)
    restored = pyneat.Graph.load(path)
    assert restored.inputs() == graph.inputs()
    run = restored.build()
    try:
        assert run.input_names() == ["inner", "outer"]
        for value, name in enumerate(restored.inputs(), start=1):
            assert run.push(name, [_frame(value)])
            out, = run.pull_tensors("out", 5000)
            assert np.all(out.to_numpy(copy=True) == value)
            del out
    finally:
        run.close()


def test_reject_invalid_saved_input_wrappers(tmp_path):
    graph = pyneat.Graph()
    graph.connect(_wrapped_input("camera"), pyneat.nodes.output("result"))
    path = tmp_path / "wrapper.neat.json"
    graph.save(str(path))
    original = json.loads(path.read_text())
    for change in ({"start": -1}, {"end": 0}, {"end": 2}, {"end": 3}, {"start": 0.5},
                   {"name": " "}, {"user_named": 1}):
        entry = dict(original["input_wrappers"][0], **change)
        path.write_text(json.dumps(dict(original, input_wrappers=[entry])))
        with pytest.raises(pyneat.NeatError) as refusal:
            pyneat.Graph.load(str(path))
        assert refusal.value.error_code == "io.parse"
        assert "input_wrappers" in refusal.value.repro_note
