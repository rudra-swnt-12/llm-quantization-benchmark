"""Read complete benchmark artifacts without importing GPU dependencies."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import csv
import json
from pathlib import Path

from src.ontology import (
    Experiment, Hardware, METRIC_UNITS, Model, PRECISIONS, Precision, Protocol,
    SCHEMA_VERSION, Workload, compare, comparison_issues, fingerprint, summarize,
)
from src.results import atomic_text

DEFAULT_RESULTS = Path(__file__).resolve().parents[1] / 'data' / 'tinyllama-t4-2026-12-27.json'
GIB = 2**30


@dataclass(frozen=True)
class Condition:
    mode: str
    experiment: Experiment
    trials: tuple[dict, ...]

    @property
    def summary(self):
        return summarize(self.experiment, list(self.trials))


def _experiment(raw):
    return Experiment(
        Model(**raw['model']), Precision(**raw['precision']), Hardware(**raw['hardware']),
        Workload(**raw['workload']), Protocol(**raw['protocol']),
        tuple(tuple(pair) for pair in raw['versions']),
    )


def group_conditions(conditions):
    if not conditions:
        raise ValueError('No complete experiments')
    first = conditions[0].experiment
    groups = {}
    for condition in conditions:
        exp = condition.experiment
        # Across prompts, hardware, model, versions, protocol, output length,
        # batch size and decoding must all match; within a prompt, so must IDs.
        issues = [x for x in comparison_issues(first, exp) if x != 'workload']
        if issues or (exp.workload.max_new_tokens, exp.workload.batch_size, exp.workload.decoding) != (
            first.workload.max_new_tokens, first.workload.batch_size, first.workload.decoding
        ):
            raise ValueError('Artifact mixes incompatible experiments')
        group = groups.setdefault(exp.workload.input_tokens, [])
        if group and comparison_issues(group[0].experiment, exp):
            raise ValueError('Artifact mixes prompt identities at the same length')
        if any(x.mode == condition.mode for x in group):
            raise ValueError('Duplicate precision for one workload')
        group.append(condition)
    modes = {c.mode for c in conditions}
    if any({c.mode for c in group} != modes for group in groups.values()):
        raise ValueError('Incomplete precision/prompt matrix')
    return groups


def load_conditions(path: Path | str) -> tuple[Condition, ...]:
    """Reject incomplete, malformed, incompatible or unrecognized result data."""
    try:
        raw = json.loads(Path(path).read_text())
        if raw['schema_version'] != SCHEMA_VERSION or raw['metric_units'] != METRIC_UNITS:
            raise ValueError('Unsupported results schema')
        conditions = []
        for key, row in raw['experiments'].items():
            exp = _experiment(row['experiment'])
            mode = next((m for m, p in PRECISIONS.items() if p == exp.precision), None)
            if not mode or key != exp.key or row['experiment'] != json.loads(json.dumps(asdict(exp))):
                raise ValueError('Invalid experiment precision, metadata or key')
            trials = row['trials']
            if set(trials) != {str(i) for i in range(exp.protocol.trials)}:
                raise ValueError('Missing or invalid trial indices')
            ordered = tuple(trials[str(i)] for i in range(exp.protocol.trials))
            if any(set(t) != set(METRIC_UNITS) for t in ordered):
                raise ValueError('Unexpected trial fields')
            summarize(exp, list(ordered))
            conditions.append(Condition(mode, exp, ordered))
        if raw['matrix_key'] != fingerprint([(c.mode, c.experiment.key) for c in conditions]):
            raise ValueError('Experiment matrix key does not match records')
        result = tuple(conditions)
        group_conditions(result)
        return result
    except (AttributeError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError('Malformed benchmark artifact') from exc


def redact_device(conditions, path):
    """Export a single-device archive with new keys and no physical GPU UUID.

    This is for sharing/analysis, not for resuming a live GPU checkpoint.
    """
    group_conditions(conditions)
    sanitized = [replace(c, experiment=replace(c.experiment,
        hardware=replace(c.experiment.hardware, gpu_uuid='redacted-single-device-1')))
        for c in conditions]
    payload = {
        'schema_version': SCHEMA_VERSION,
        'metric_units': METRIC_UNITS,
        'matrix_key': fingerprint([(c.mode, c.experiment.key) for c in sanitized]),
        'experiments': {c.experiment.key: {'experiment': asdict(c.experiment),
            'trials': {str(i): trial for i, trial in enumerate(c.trials)}} for c in sanitized},
    }
    atomic_text(Path(path), lambda f: json.dump(payload, f, indent=2, allow_nan=False))
    return load_conditions(path)


def summaries(conditions):
    """Recompute all statistics from the raw trials; never trust a cached CSV."""
    groups = group_conditions(conditions)
    rows, comparisons = [], []
    for c in conditions:
        e = c.experiment
        rows.append({'experiment_key': e.key, 'mode': c.mode, 'model_id': e.model.id,
            'model_revision': e.model.revision, 'gpu': e.hardware.gpu_name,
            'input_tokens': e.workload.input_tokens, 'output_tokens': e.workload.max_new_tokens,
            **c.summary})
    for prompt, group in sorted(groups.items()):
        base = next((c for c in group if c.mode == 'fp16'), None)
        if base:
            comparisons.extend({'mode': c.mode, 'input_tokens': prompt,
                **compare(base.experiment, c.experiment, base.summary, c.summary)}
                for c in group if c.mode != 'fp16')
    return rows, comparisons


def write_reports(conditions, output_dir):
    output_dir = Path(output_dir)
    rows, comparisons = summaries(conditions)
    for name, data in [('summary.csv', rows), ('comparisons.csv', comparisons)]:
        fields = list(data[0]) if data else ['mode', 'input_tokens', 'throughput_change_pct',
             'peak_allocated_savings_bytes', 'ttft_change_pct']
        def write(f):
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(data)
        atomic_text(output_dir / name, write)
    return rows, comparisons
