import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main, skipUnless
import importlib.util
import subprocess
import sys

from benchmark_analysis.artifacts import (
    DEFAULT_RESULTS, load_conditions, redact_device, summaries, write_reports,
)
from benchmark_analysis.recommendation import Requirements, recommend


class TestPublicArtifact(TestCase):
    def setUp(self):
        self.conditions = load_conditions(DEFAULT_RESULTS)

    def test_saved_results_exact(self):
        self.assertEqual(len(self.conditions), 6)
        self.assertEqual(sum(len(c.trials) for c in self.conditions), 18)
        self.assertEqual({c.experiment.hardware.gpu_uuid for c in self.conditions}, {'redacted-single-device-1'})
        rows, comparisons = summaries(self.conditions)
        self.assertEqual(len(comparisons), 4)
        self.assertNotIn('gpu_uuid', rows[0])
        r = next(r for r in rows if r['mode'] == 'nf4' and r['input_tokens'] == 256)
        self.assertAlmostEqual(r['throughput_tps_median'], 23.515786389543706)
        self.assertAlmostEqual(r['ttft_ms_median'], 58.148987000095076)
        self.assertEqual(r['peak_allocated_bytes_median'], 868431360)

    def test_redaction_preserves_metrics(self):
        with TemporaryDirectory() as temp:
            path = Path(temp, 'redacted.json')
            raw = [replace(c, experiment=replace(c.experiment,
                hardware=replace(c.experiment.hardware, gpu_uuid='GPU-private-test'))) for c in self.conditions]
            redacted = redact_device(raw, path)
            self.assertNotIn('GPU-private-test', path.read_text())
            self.assertEqual([c.trials for c in raw], [c.trials for c in redacted])
            self.assertEqual([c.summary for c in raw], [c.summary for c in redacted])
            self.assertNotEqual(raw[0].experiment.key, redacted[0].experiment.key)

    def modified(self, fn):
        with TemporaryDirectory() as temp:
            data = json.loads(DEFAULT_RESULTS.read_text())
            row = next(iter(data['experiments'].values()))
            fn(data, row)
            p = Path(temp, 'changed.json')
            p.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_conditions(p)

    def test_reject_invalid_results(self):
        cases = [
            lambda d, r: r['trials'].pop('0'),
            lambda d, r: r['trials'].update({'01': r['trials'].pop('1')}),
            lambda d, r: r['trials']['0'].update({'throughput_tps': 999}),
            lambda d, r: r['experiment']['hardware'].update({'gpu_name': 'other'}),
            lambda d, r: d.update({'matrix_key': 'bad'}),
            lambda d, r: r['trials']['0'].update({'unknown_field': 'private'}),
        ]
        for case in cases:
            with self.subTest(case=case):
                self.modified(case)

    def test_reports_stdlib(self):
        with TemporaryDirectory() as temp:
            rows, comps = write_reports(self.conditions, temp)
            self.assertEqual(len(rows), 6)
            self.assertEqual(len(comps), 4)
            self.assertTrue(Path(temp, 'summary.csv').is_file())
            self.assertTrue(Path(temp, 'comparisons.csv').is_file())

    @skipUnless(importlib.util.find_spec('matplotlib'), 'Optional Matplotlib dependency')
    def test_plots(self):
        from benchmark_analysis.plotting import plot_results
        with TemporaryDirectory() as temp:
            plot_results(self.conditions, temp)
            for name in ('benchmark_metrics', 'benchmark_tradeoff'):
                self.assertTrue(Path(temp, name+'.svg').read_text().startswith('<?xml'))
                self.assertEqual(Path(temp, name+'.png').read_bytes()[:8], b'\x89PNG\r\n\x1a\n')


class TestRecommendation(TestCase):
    def setUp(self):
        self.conditions = load_conditions(DEFAULT_RESULTS)

    def test_budget_and_latency(self):
        _, modes, choice = recommend(self.conditions, Requirements(256, 32, 4))
        self.assertEqual(choice.mode, 'fp16')
        self.assertEqual(len(modes), 3)
        _, modes, choice = recommend(self.conditions, Requirements(256, 32, 2, min_tps=20, max_ttft_ms=80))
        self.assertEqual(choice.mode, 'nf4')
        self.assertTrue(choice.eligible)
        self.assertTrue(any(c.mode == 'fp16' and not c.eligible for c in modes))
        _, modes, choice = recommend(self.conditions, Requirements(256, 32, 1))
        self.assertIsNone(choice)
        self.assertTrue(all(c.reasons for c in modes))

    def test_no_extrapolation(self):
        for req in [Requirements(1024, 32, 2), Requirements(256, 64, 2), Requirements(256, 32, 100)]:
            with self.subTest(req=req), self.assertRaises(ValueError):
                recommend(self.conditions, req)

    def test_invalid_constraints(self):
        for budget in [-1, 0, float('nan'), float('inf')]:
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                Requirements(256, 32, budget)
        with self.assertRaises(ValueError):
            Requirements(256, 32, 4, headroom_pct=-1)

    def test_missing_device_telemetry(self):
        conditions = [replace(c, trials=tuple({**t, 'device_used_after_bytes': None} for t in c.trials))
                      if c.mode == 'nf4' else c for c in self.conditions]
        _, modes, choice = recommend(conditions, Requirements(256, 32, 2))
        self.assertIsNone(choice)
        self.assertIn('Incomplete device-memory telemetry', next(c for c in modes if c.mode == 'nf4').reasons[0])

    def test_thresholds_use_worst_observed_trial(self):
        _, modes, _ = recommend(self.conditions, Requirements(256, 32, 4))
        fp = next(c for c in modes if c.mode == 'fp16')
        self.assertLess(fp.minimum_tps, fp.median_tps)
        threshold = (fp.minimum_tps + fp.median_tps)/2
        _, modes, _ = recommend(self.conditions, Requirements(256, 32, 4, min_tps=threshold))
        self.assertFalse(next(c for c in modes if c.mode == 'fp16').eligible)

    def test_cli_json_and_failure(self):
        script = Path(__file__).resolve().parents[1] / 'analyze.py'
        cmd = [sys.executable, str(script), 'recommend', '--input-tokens', '256', '--output-tokens', '32', '--json']
        good = subprocess.run(cmd+['--vram-gib', '2'], capture_output=True, text=True)
        self.assertEqual(good.returncode, 0, good.stderr)
        self.assertEqual(json.loads(good.stdout)['recommended'], 'nf4')
        bad = subprocess.run(cmd+['--vram-gib', '1'], capture_output=True, text=True)
        self.assertEqual(bad.returncode, 2)
        self.assertIsNone(json.loads(bad.stdout)['recommended'])


if __name__ == '__main__':
    main()
