# Minimal SiMa Neat App

Use the [sync starter](../templates/graph_sync_main.cpp) for a model-free
`Input` → `Output` graph that sends one tensor and checks the result.
For separate submission and retrieval, use the
[async starter](../templates/graph_async_main.cpp).

Copy the chosen starter to `main.cpp` and copy the template
[`CMakeLists.txt`](../templates/CMakeLists.txt) into the same directory.
Build in an environment with the Neat development package installed:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

On the DevKit, run `./build/neat_app`. From the SDK, follow the
[SDK runtime instructions](build_test.md#sdk-runtime) to run the ARM64 binary
on the DevKit. Both starters report success after they receive an output.
