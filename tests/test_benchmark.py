from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

from src.engine import measure_trial
from src.ontology import (
    Experiment, Hardware, Model, PRECISIONS, Protocol, Workload,
    compare, comparison_issues, percentile, summarize, validate_trial,
)
from src.results import Results


def experiment():
    return Experiment(
        Model("example", "a" * 40, "llama"), PRECISIONS["fp16"],
        Hardware("GPU", "uuid", 10_000, "driver", "cuda"),
        Workload("b" * 64, 32, 3), Protocol(2, 1, "eager"), (("torch", "test"),),
    )


def trial():
    return dict(elapsed_s=1.5, generated_tokens=3, throughput_tps=2.0,
                ttft_ms=200.0, itl_median_ms=400.0, peak_allocated_bytes=4000,
                peak_reserved_bytes=6000, device_used_after_bytes=None)


class TestOntology(TestCase):
    def test_precision_only(self):
        a = experiment()
        b = replace(a, precision=PRECISIONS["nf4"])
        self.assertEqual(comparison_issues(a, b), [])
        self.assertNotEqual(a.key, b.key)
        summary = summarize(a, [trial(), trial()])
        self.assertEqual(compare(a, b, summary, summary)["throughput_change_pct"], 0)

    def test_mismatches(self):
        a = experiment()
        for field, value in (
            ("model", replace(a.model, revision="c" * 40)),
            ("hardware", replace(a.hardware, gpu_uuid="different")),
            ("workload", replace(a.workload, prompt_sha256="d" * 64)),
            ("protocol", replace(a.protocol, warmups=2)),
            ("versions", (("torch", "different"),)),
        ):
            with self.subTest(field=field):
                b = replace(a, **{field: value}, precision=PRECISIONS["nf4"])
                self.assertEqual(comparison_issues(a, b), [field])
                with self.assertRaisesRegex(ValueError, field):
                    compare(a, b, {}, {})

    def test_invalid_metrics(self):
        a = experiment()
        for change in (
            {"generated_tokens": 2}, {"throughput_tps": 50},
            {"elapsed_s": float("nan")}, {"ttft_ms": -1},
            {"peak_allocated_bytes": 7000}, {"peak_reserved_bytes": 11_000},
            {"device_used_after_bytes": -1},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_trial(a, trial() | change)

    def test_incomplete_and_percentile(self):
        with self.assertRaises(ValueError):
            summarize(experiment(), [trial()])
        self.assertAlmostEqual(percentile([1, 2, 3], .95), 2.9)
        self.assertEqual(percentile([7], .95), 7)

    def test_resume(self):
        exp = experiment()
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "trials.json")
            r = Results(path)
            r.record(exp, 0, trial())
            r = Results(path)
            self.assertEqual(r.pending(exp), [1])
            with self.assertRaises(ValueError):
                r.record(exp, 0, trial())
            r.record(exp, 1, trial())
            self.assertEqual(Results(path).pending(exp), [])
            rows, comparisons = r.export([("fp16", exp)], tmp)
            self.assertEqual(rows[0]["throughput_tps_median"], 2)
            self.assertTrue(Path(tmp, "summary.csv").exists())
            self.assertEqual(comparisons, [])
            self.assertEqual(r.pending(replace(exp, precision=PRECISIONS["nf4"])), [0, 1])


class Tensor:
    def __init__(self, n):
        self.shape = (1, n)
        self.n = n

    def numel(self):
        return self.n


class TestTiming(TestCase):
    def test_real_count_and_separate_stream(self):
        calls, ticks = [], iter([1., 2.5, 3., 3.2, 3.6, 4.0])

        def generate(streamer=None):
            calls.append("streamed" if streamer else "ordinary")
            if streamer:
                streamer.put(Tensor(32))
                for _ in range(3):
                    streamer.put(Tensor(1))
                streamer.end()
            return Tensor(35)

        measurement = measure_trial(
            generate, 32, lambda: calls.append("sync"),
            {"reset": lambda: calls.append("reset"), "read": lambda: {
                "peak_allocated_bytes": 4000, "peak_reserved_bytes": 6000,
                "device_used_after_bytes": None,
            }}, clock=lambda: next(ticks),
        )
        self.assertEqual(measurement["generated_tokens"], 3)
        self.assertEqual(measurement["throughput_tps"], 2)
        self.assertAlmostEqual(measurement["ttft_ms"], 200)
        self.assertAlmostEqual(measurement["itl_median_ms"], 400)
        self.assertEqual(calls, ["sync", "reset", "ordinary", "sync", "sync", "streamed", "sync"])
        validate_trial(experiment(), measurement)

    def test_stream_count_mismatch_rejected(self):
        def generate(streamer=None):
            if streamer:
                streamer.put(Tensor(32))
                streamer.put(Tensor(1))
            return Tensor(35)
        with self.assertRaises(ValueError):
            measure_trial(generate, 32, lambda: None,
                          {"reset": lambda: None, "read": lambda: {} })


if __name__ == "__main__":
    main()
