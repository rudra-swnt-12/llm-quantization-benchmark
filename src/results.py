"""Atomic per-trial persistence and ontology-validated summaries."""
from dataclasses import asdict
import csv
import json
import os
from pathlib import Path
import tempfile

from src.ontology import METRIC_UNITS, SCHEMA_VERSION, compare, summarize, validate_trial


def atomic_text(path: Path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8", newline="") as tmp:
        name = tmp.name
        try:
            write(tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            os.unlink(name)
            raise
    try:
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


class Results:
    def __init__(self, path, matrix_key=None):
        self.path = Path(path)
        self.data = (
            json.loads(self.path.read_text()) if self.path.exists() else
            {"schema_version": SCHEMA_VERSION, "metric_units": METRIC_UNITS, "matrix_key": matrix_key, "experiments": {}}
        )
        if self.data.get("schema_version") != SCHEMA_VERSION or self.data.get("metric_units") != METRIC_UNITS:
            raise ValueError("Unsupported results schema")
        if self.data.get("matrix_key") != matrix_key:
            raise ValueError("Checkpoint belongs to a different experiment matrix; use a new output directory")

    def get(self, experiment):
        row = self.data["experiments"].get(experiment.key)
        if row is None:
            return {}
        # Normalize tuples/lists after JSON roundtrip.
        if row["experiment"] != json.loads(json.dumps(asdict(experiment))):
            raise ValueError("Checkpoint metadata does not match experiment key")
        trials = row["trials"]
        if any(not str(i).isdigit() or not 0 <= int(i) < experiment.protocol.trials for i in trials):
            raise ValueError("Invalid checkpoint trial index")
        for trial in trials.values():
            validate_trial(experiment, trial)
        return trials

    def pending(self, experiment):
        completed = self.get(experiment)
        return [i for i in range(experiment.protocol.trials) if str(i) not in completed]

    def record(self, experiment, ordinal, trial):
        validate_trial(experiment, trial)
        if ordinal not in self.pending(experiment):
            raise ValueError("Trial is duplicate or out of bounds")
        row = self.data["experiments"].setdefault(
            experiment.key, {"experiment": json.loads(json.dumps(asdict(experiment))), "trials": {}}
        )
        row["trials"][str(ordinal)] = trial
        atomic_text(self.path, lambda f: json.dump(self.data, f, indent=2, allow_nan=False))

    def export(self, experiments, output_dir):
        rows, comparisons, baselines = [], [], {}
        complete = []
        for mode, exp in experiments:
            trials = self.get(exp)
            if self.pending(exp):
                continue
            summary = summarize(exp, list(trials.values()))
            complete.append((mode, exp, summary))
            flat = {
                "experiment_key": exp.key, "mode": mode, "model_id": exp.model.id,
                "model_revision": exp.model.revision, "gpu": exp.hardware.gpu_name,
                "gpu_uuid": exp.hardware.gpu_uuid, "input_tokens": exp.workload.input_tokens,
                "output_tokens": exp.workload.max_new_tokens,
            }
            rows.append({**flat, **summary})
            if mode == "fp16":
                baselines[exp.workload] = (exp, summary)
        for mode, exp, summary in complete:
            if mode != "fp16" and exp.workload in baselines:
                baseline, base = baselines[exp.workload]
                comparisons.append({
                    "mode": mode, "input_tokens": exp.workload.input_tokens,
                    **compare(baseline, exp, base, summary),
                })
        output_dir = Path(output_dir)
        for name, data in (("summary.csv", rows), ("comparisons.csv", comparisons)):
            if not data:
                continue

            def write_csv(f):
                writer = csv.DictWriter(f, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)

            atomic_text(output_dir / name, write_csv)
        return rows, comparisons
