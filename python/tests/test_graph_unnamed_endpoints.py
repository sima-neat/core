import numpy as np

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


def test_output_connected_before_its_input_keeps_its_name():
    graph = pyneat.Graph("downstream_first")
    queue = pyneat.nodes.queue()
    graph.connect(queue, pyneat.nodes.output())
    graph.connect(pyneat.nodes.input("first"), queue)
    graph.connect(pyneat.nodes.input("second"), pyneat.nodes.output())
    names = ["output", "output_2"]
    assert graph.outputs() == names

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
