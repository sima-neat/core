# Proposal: change MLA priority per model

A detector and a vision-language model share one process. The application
can favor the detector without restarting either model. Proposed C++ API:

```cpp
Model::Options options;
options.advanced_execution.mla_priority = 10;  // optional initial value
Model detector(path, options);
auto runner = detector.build();

runner.set_mla_priority(0);  // lower numbers run first
auto result = runner.run(frame);
runner.set_mla_priority(std::nullopt);  // restore 10
```

Use the same setter on `Model` for `model.run()` and on live GenAI models.
Each independently built runner keeps its own setting. In Python, reset with
`None`. Omitting priority preserves current behavior.

The setting persists across inputs, so `run`, `push` and `pull` need no new
arguments. Each MLA job takes the priority at submission, not at `push`.
Already submitted jobs keep theirs. Report unsupported or denied changes
rather than silently ignoring them.
