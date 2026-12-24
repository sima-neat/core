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
                out = run.pull_result(name, 5000).value()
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
                out = run.pull_result(name, 5000).value()
                assert len(out) == 1
                assert int(out[0].to_numpy().flat[0]) == value
        assert run.push("in", [_frame(11)])
        for name in names:
            out = run.pull_result(name, 5000).value()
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
            out = run.pull_result(name, 5000).value()
            assert len(out) == 1
            assert int(out[0].to_numpy().flat[0]) == value
    finally:
        run.close()
