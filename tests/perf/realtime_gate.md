# Realtime shared device gate performance scenario

`runtime_graph_realtime_gate` runs in the standard Modalix performance matrix. It sends DSP-backed input tensors through four named input-to-Cast-to-DSP-output paths with `RunPreset::Realtime`, an unset `queue_depth`, and zero-copy outputs. The startup qualification holds four device-backed samples across separate outputs, confirms the next pull times out at four loans, then releases a sample from another output and confirms progress.

The measured phase offers 200 samples/s across the four inputs while pulling at a fixed 100 samples/s. The emitter reports queue-inclusive p50/p95 latency, throughput, and input/output drops. It requires input drops under this overload and zero output drops. Run the complete gate with `scripts/ci/run_perf_regression_gate.sh` on the guarded Modalix performance runner; the scenario needs DSP Cast support and is not a host-only test.
