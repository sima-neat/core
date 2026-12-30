"""Time main-thread PyNeat pulls using the actual output queue notification.

Build the test-only observer with the Platform SDK compiler and run with the
matching ARM64 Python package. Scope the observer to this single process.

    $CC -O2 -std=c11 -fPIC -shared queue_notify.c -ldl -pthread -o queue_notify.so
    LD_PRELOAD="$PWD/queue_notify.so" python3 python_wait_latency.py

The queued case verifies availability before timing the pull. The 203 ms
identity delay puts delivery just after the first 200 ms signal check.
JSON lines report monotonic nanoseconds, including actual arrival times.
"""

import argparse
import contextlib
import ctypes
import json
import math
import threading
import time

import numpy as np
import pyneat as pn

clock = time.monotonic_ns


def stats(times):
    values = sorted(times)
    n = len(values)
    return {"count": n, "p50_ns": values[math.ceil(n * .50) - 1],
            "p99_ns": values[math.ceil(n * .99) - 1], "max_ns": values[-1]}


def emit(**row):
    print(json.dumps(row), flush=True)


def calibrate(run):
    probe = ctypes.PyDLL(None)
    if not hasattr(probe, "queue_start"):
        raise RuntimeError("Load queue_notify.so as described in this test's module docstring")
    for name in ["queue_start", "queue_matched", "queue_end", "queue_reset",
                 "queue_signals", "queue_notification_ns"]:
        fn = getattr(probe, name)
        fn.argtypes = ()
        fn.restype = ctypes.c_uint64 if name in ("queue_signals", "queue_notification_ns") else None
    probe.queue_matched.restype = ctypes.c_int
    probe.queue_start()
    try:
        for timeout in (30, 70):
            status, _, error = run.pull_status(timeout)
            if status != pn.PullStatus.Timeout or not probe.queue_matched():
                raise RuntimeError(f"empty pull did not identify one stable Core queue: {status} {error.message}")
    finally:
        probe.queue_end()
    return probe


@contextlib.contextmanager
def pipeline(connected, delay_ms):
    data = np.full((24, 32, 3), 71, dtype=np.uint8)
    tensor = pn.Tensor.from_numpy(data, copy=True, image_format=pn.PixelFormat.RGB,
                                  memory=pn.TensorMemory.CPU)
    options = pn.InputOptions()
    options.payload_type = pn.PayloadType.Image
    options.format = pn.Format.RGB
    options.width, options.height, options.depth = 32, 24, 3
    options.max_width, options.max_height, options.max_depth = 32, 24, 3
    options.memory_policy = pn.InputMemoryPolicy.SystemMemory
    opts = pn.RunOptions()
    opts.queue_depth = 1
    opts.overflow_policy = pn.OverflowPolicy.Block
    opts.output_memory = pn.OutputMemory.Owned
    opts.startup_preflight = False
    graph = pn.Graph("pull_latency")
    source = pn.Graph("input") if connected else graph
    sink = pn.Graph("output") if connected else graph
    source.add(pn.nodes.input("input", options) if connected else pn.nodes.input(options))
    if delay_ms:
        source.custom(f"identity sleep-time={delay_ms * 1000}")
    output = pn.OutputOptions.every_frame(1)
    sink.add(pn.nodes.output("output", output) if connected else pn.nodes.output(output))
    if connected:
        graph.connect(source, sink)
    run = graph.build(opts) if connected else graph.build([tensor], opts)
    try:
        if list(run.input_names()) != (["input"] if connected else []):
            raise RuntimeError("wrong topology")
        yield run, [tensor]
    finally:
        run.close()


@contextlib.contextmanager
def busy_thread(active):
    stop = threading.Event()
    started = threading.Event()

    def spin():
        x = 1
        started.set()
        while not stop.is_set():
            x = (x * 1664525 + 1013904223) & 0xffffffff

    if active:
        thread = threading.Thread(target=spin, daemon=True)
        thread.start()
        if not started.wait(5):
            raise TimeoutError("busy thread failed to start")
    try:
        yield
    finally:
        if active:
            stop.set()
            thread.join(5)
            if thread.is_alive():
                raise TimeoutError("busy thread failed to stop")


def pulls(args):
    for connected in (False, True):
        route = "connected" if connected else "linear"
        for delay_ms in (0, 203):
            if args.mode == "queued" and delay_ms or args.mode == "wake" and not delay_ms:
                continue
            with pipeline(connected, delay_ms) as (run, payload):
                push = ((lambda: run.try_push("input", payload)) if connected
                        else (lambda: run.try_push(payload)))
                pull = run.pull
                if not push() or run.pull(5000) is None:
                    raise RuntimeError("could not prime the pipeline")
                probe = calibrate(run)
                reader, count = probe.queue_notification_ns, probe.queue_signals
                if not push() or run.pull(5000) is None or count() != 1 or not reader():
                    raise RuntimeError("one input did not produce exactly one queue notification")
                if run.pull_status(10)[0] != pn.PullStatus.Timeout or count() != 1:
                    raise RuntimeError("idle queue produced an unexpected notification")
                expected = 1
                for busy in ((False, True) if delay_ms else (False,)):
                    n = args.samples if delay_ms else 10000
                    warmup = 5 if delay_ms else 100
                    latencies = []
                    arrivals = []
                    pushes = []
                    with busy_thread(busy):
                        for i in range(-warmup, n):
                            old = reader()
                            expected += 1
                            pushed_at = clock()
                            if not push():
                                raise RuntimeError("try_push refused: " + run.last_error())
                            push_ns = clock() - pushed_at
                            if not delay_ms:
                                limit = clock() + 5_000_000_000
                                while count() < expected:
                                    if clock() > limit:
                                        raise TimeoutError("missing queue notification")
                                    time.sleep(0)
                            start = clock()
                            sample = pull()
                            end = clock()
                            if sample is None:
                                raise RuntimeError("empty pull: " + run.last_error())
                            del sample
                            ready = reader()
                            if count() != expected or ready <= old or ready > end:
                                raise RuntimeError("missing, duplicate, stale or misattributed notification")
                            if delay_ms and ready < start:
                                raise RuntimeError("arrival preceded pull, check workload")
                            if not delay_ms and ready > start:
                                raise RuntimeError("output was not queued at pull entry")
                            if i < 0:
                                continue
                            if delay_ms:
                                arrivals.append(ready - start)
                                latencies.append(end - ready)
                            else:
                                latencies.append(end - start)
                                pushes.append(push_ns)
                    if pushes:
                        emit(label=args.label, route=route, metric="try_push", **stats(pushes))
                    metric = "notify_to_return" if delay_ms else "queued_pull"
                    emit(label=args.label, route=route, metric=metric, busy=busy,
                         requested_delay_ms=delay_ms, warmup=warmup, **stats(latencies),
                         arrival_after_entry=stats(arrivals) if arrivals else None)

                probe.queue_reset()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("all", "queued", "wake"), default="all")
    parser.add_argument("--label", default="local")
    parser.add_argument("--samples", type=int, default=100)
    args = parser.parse_args()
    if args.samples < 100:
        parser.error("at least 100 samples are required for p99")
    pulls(args)
