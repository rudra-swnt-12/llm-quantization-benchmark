"""Versioned vocabulary and comparison rules for inference experiments.

The ontology is intentionally lightweight: explicit entities, relations and
constraints, with no knowledge-graph service or external validation library.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from statistics import median


SCHEMA_VERSION = 2
METRIC_UNITS = {
    "elapsed_s": "second",
    "generated_tokens": "token",
    "throughput_tps": "token/second",
    "ttft_ms": "millisecond",
    "itl_median_ms": "millisecond",
    "peak_allocated_bytes": "byte",
    "peak_reserved_bytes": "byte",
    "device_used_after_bytes": "byte",
}


@dataclass(frozen=True)
class Model:
    id: str
    revision: str
    architecture: str

    def __post_init__(self):
        if not self.id or len(self.revision) != 40 or any(
            c not in "0123456789abcdef" for c in self.revision
        ):
            raise ValueError("Model must identify an immutable 40-character revision")


@dataclass(frozen=True)
class Precision:
    weight_format: str
    compute_dtype: str
    method: str


PRECISIONS = {
    "fp16": Precision("fp16", "fp16", "none"),
    "int8": Precision("int8", "mixed_int8_fp16", "llm_int8"),
    "nf4": Precision("nf4", "fp16", "bitsandbytes_nf4"),
}


@dataclass(frozen=True)
class Hardware:
    gpu_name: str
    gpu_uuid: str
    total_memory_bytes: int
    driver_version: str
    cuda_version: str

    def __post_init__(self):
        if not self.gpu_uuid or self.total_memory_bytes <= 0:
            raise ValueError("GPU identity and capacity must be known")


@dataclass(frozen=True)
class Workload:
    prompt_sha256: str
    input_tokens: int
    max_new_tokens: int
    batch_size: int = 1
    decoding: str = "greedy_fixed_length"

    def __post_init__(self):
        if self.input_tokens <= 0 or self.max_new_tokens < 2 or self.batch_size != 1:
            raise ValueError("Require positive prompt, >=2 output tokens, batch size 1")
        if len(self.prompt_sha256) != 64:
            raise ValueError("Prompt token hash required")


@dataclass(frozen=True)
class Protocol:
    trials: int
    warmups: int
    attention: str
    seed: int = 42
    metric_version: str = "separate_streaming_v1"
    implementation_sha256: str = "unspecified"

    def __post_init__(self):
        if self.trials < 1 or self.warmups < 1:
            raise ValueError("At least one trial and warmup required")


@dataclass(frozen=True)
class Experiment:
    model: Model
    precision: Precision
    hardware: Hardware
    workload: Workload
    protocol: Protocol
    versions: tuple[tuple[str, str], ...]

    @property
    def key(self) -> str:
        return fingerprint(asdict(self))


def fingerprint(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def comparison_issues(left: Experiment, right: Experiment) -> list[str]:
    """Quantization is the only allowed experimental variable."""
    return [
        name for name in ("model", "hardware", "workload", "protocol", "versions")
        if getattr(left, name) != getattr(right, name)
    ]


def validate_trial(experiment: Experiment, trial: dict) -> None:
    if not METRIC_UNITS.keys() <= trial.keys():
        raise ValueError("Missing required metrics")
    if type(trial.get("generated_tokens")) is not int or (
        trial["generated_tokens"] != experiment.workload.max_new_tokens
    ):
        raise ValueError("Generated token count differs from fixed-length workload")
    for name in ("elapsed_s", "throughput_tps", "ttft_ms", "itl_median_ms"):
        value = trial.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid metric: {name}")
    expected = trial["generated_tokens"] / trial["elapsed_s"]
    if not math.isclose(expected, trial["throughput_tps"], rel_tol=1e-9):
        raise ValueError("Throughput does not match actual tokens/time")
    for name in ("peak_allocated_bytes", "peak_reserved_bytes", "device_used_after_bytes"):
        value = trial.get(name)
        if name == "device_used_after_bytes" and value is None:
            continue
        if type(value) is not int or not 0 <= value <= experiment.hardware.total_memory_bytes:
            raise ValueError(f"Invalid memory metric: {name}")
    if trial["peak_allocated_bytes"] > trial["peak_reserved_bytes"]:
        raise ValueError("Allocated memory cannot exceed reserved memory")


def percentile(values: list[float], q: float) -> float:
    """Linear interpolation, including the one-element case."""
    if not values or not 0 <= q <= 1:
        raise ValueError("Nonempty values and quantile in [0, 1] required")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def summarize(experiment: Experiment, trials: list[dict]) -> dict:
    if len(trials) != experiment.protocol.trials:
        raise ValueError("Incomplete trial set")
    for trial in trials:
        validate_trial(experiment, trial)
    result = {"trials": len(trials)}
    for name in METRIC_UNITS:
        values = [t[name] for t in trials if t[name] is not None]
        result[f"{name}_median"] = median(values) if values else None
        result[f"{name}_p95"] = percentile(values, .95) if values else None
    return result


def compare(baseline: Experiment, candidate: Experiment, base: dict, other: dict) -> dict:
    issues = comparison_issues(baseline, candidate)
    if issues:
        raise ValueError("Incomparable experiments: " + ", ".join(issues))
    if baseline.precision == candidate.precision:
        raise ValueError("Comparison requires distinct precision configurations")
    if base["trials"] != baseline.protocol.trials or other["trials"] != candidate.protocol.trials:
        raise ValueError("Incomplete experiment summaries")
    return {
        "throughput_change_pct": 100 * (other["throughput_tps_median"] / base["throughput_tps_median"] - 1),
        "peak_allocated_savings_bytes": base["peak_allocated_bytes_median"] - other["peak_allocated_bytes_median"],
        "ttft_change_pct": 100 * (other["ttft_ms_median"] / base["ttft_ms_median"] - 1),
    }
