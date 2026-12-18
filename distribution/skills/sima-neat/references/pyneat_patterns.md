# pyneat Patterns

Use this reference when the user asks for Python application code with Neat.

## Primary reference locations

- Core Python package source:
  - `/neat-resources/core-src/python/pyneat` in eLxr SDK setups
  - `core/python/pyneat` in repo checkouts
- Core Python tutorials:
  - `core/tutorials/*/*.py`
- Apps Python examples:
  - `/neat-resources/apps-src/examples/**/python/main.py` in eLxr SDK setups
  - `apps/examples/**/python/main.py` in repo checkouts

## Preferred generation patterns

- Start with public `pyneat` only.
- For an import smoke test, see [pyneat_hello.py](../templates/pyneat_hello.py).
- For image/model flows, use `pyneat.ModelOptions()` and
  `pyneat.Tensor.from_numpy(..., image_format=pyneat.PixelFormat.RGB)` for RGB arrays.
- For graphs fed by the application, add `pyneat.nodes.input(input_options)` and
  `pyneat.nodes.output()` around any processing nodes. Call `graph.build([tensor])`
  and submit tensors or samples in a list, even for a single input. For source
  graphs, call `graph.build()` and pull without pushing.
- Pass `pyneat.RunOptions()` to `graph.build(...)` when you need to configure
  output memory or the overflow policy for `try_push()`.

## Runtime assumptions

- On DevKit, activate `$HOME/pyneat/bin/activate`.
- In SDK workflows, `dk /workspace/path/to/script.py` can run Python scripts on the connected DevKit and will try to activate `pyneat`.

## Avoid

- Importing private implementation modules directly unless the task is explicitly about binding internals.
- Assuming `pyneat` and C++ APIs are perfectly one-to-one; confirm against Python tutorials/examples first.
