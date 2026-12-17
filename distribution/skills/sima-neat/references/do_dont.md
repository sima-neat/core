# Do and Don't

## Do

- Use C++20.
- Include only public headers.
- Keep pipeline assembly explicit and readable.
- Validate assumptions (format, shape, pull status).
- Provide runnable build/test commands with generated code.
- Prefer existing DevKit runtime and shared assets.
- Check hardware/plugin prerequisites for specialized flows (`element_exists(...)`).
- Report missing required plugins. Skip an optional feature only when the application can run without it.

## Don't

- Don't use private/internal headers.
- Don't hardcode environment-specific plugin paths unless requested.
- Don't assume all outputs are tensor-only; handle bundles when applicable.
- Don't ignore timeout/closed/error branches in async pull loops.
- Don't bypass `find_package(SimaNeat REQUIRED)` in CMake examples.
- Don't set `caps_override` unless you need to supply the complete caps string.
- Don't mix stream metadata keys inconsistently in multistream joins/schedulers.
- Don't attempt `install_neat_framework.sh` unless the user explicitly asked for install/setup.
- Don't assume `pyneat` is needed for C++ tasks.
