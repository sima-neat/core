# Tensor and Sample Contracts

`Tensor` essentials:

- Carries dtype/layout/shape/device/storage metadata.
- Prefer explicit shape/layout assumptions in code.
- Validate expected dimensions before inference/postprocess.

`Sample` essentials:

- `SampleKind::Tensor` carries one tensor in `sample.tensor`.
- `SampleKind::TensorSet` carries a flat list of tensors at one logical output in `sample.tensors`.
- `SampleKind::Bundle` carries nested samples in `sample.fields`.
- Metadata such as `stream_id`, `frame_id`, `pts_ns`, and `port_name` identifies streams, frames, and ports when available.

Input rules:

- Pass a `TensorList` (one tensor per ingress) or a `Sample` to input-driven build, run, or push calls, not a bare tensor.
- To send a bundle as one event, build the `Run` with a representative `TensorList` (for a model, one tensor per input in `Model::input_specs()` order), then submit a batch whose only item is the bundle: C++ `Sample batch; batch.push_back(std::move(bundle));`, Python `[bundle]`. Do not use that batch as a model's build seed. This also works for a model-free pass-through graph (tutorial 010).
- In C++, a bare bundle on an ordinary linear input is split into one event per field; a model route takes its fields together. PyNeat refuses a bare `Sample` and wants a list.
- `graph.run(...)` is for ordinary tensor requests; with a bundle it can return only the first output field.
- Match `InputOptions` to the payload format and shape. For dynamic inputs, set max dimensions to bound pushes, not to set caps.

Output handling:

- Check `sample.kind` before reading `sample.tensor`, `sample.tensors`, or `sample.fields`.
- For a bundle, inspect each field's kind and use its routing metadata, when present, to select the field you need. `payload_tag` describes the format, not the field's identity.

Defensive checks to generate:

- Null/empty tensor checks before processing.
- Dtype/layout assertions before reinterpretation.
- Timeout and closed-state handling for `pull(...)`.
