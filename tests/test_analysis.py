import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main, skipUnless
import importlib.util

from benchmark_analysis.artifacts import (
    DEFAULT_RESULTS, load_conditions, redact_device, summaries, write_reports,
)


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


if __name__ == '__main__':
    main()
