import numpy as np

import pyneat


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
            frame = pyneat.Tensor.from_numpy(
                np.full((24, 32, 3), value, dtype=np.uint8),
                copy=True,
                image_format=pyneat.PixelFormat.RGB,
                memory=pyneat.TensorMemory.CPU,
            )
            assert run.push("in", [frame])
            for name in names:
                out = run.pull_tensors(name, 5000)
                assert len(out) == 1
                assert int(out[0].to_numpy().flat[0]) == value
    finally:
        run.close()
