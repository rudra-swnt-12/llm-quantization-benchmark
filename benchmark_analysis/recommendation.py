"""Constraint-based precision selection from one measured experiment matrix."""
from dataclasses import dataclass
import math

from benchmark_analysis.artifacts import GIB, group_conditions

MEMORY_NOTE = ('Memory estimate = maximum observed reserved memory or device-used-after snapshot, '
    'plus headroom; device peak and load-time peak were not measured. '
    'This is not an OOM guarantee or a latency SLA. Recommendations apply only to the measured '
    'model revision, device, software, prompt identity/length, output length and batch size.')


@dataclass(frozen=True)
class Requirements:
    input_tokens: int
    output_tokens: int
    vram_gib: float
    min_tps: float | None = None
    max_ttft_ms: float | None = None
    max_itl_ms: float | None = None
    headroom_pct: float = 10.0

    def __post_init__(self):
        if type(self.input_tokens) is not int or type(self.output_tokens) is not int or self.input_tokens < 1 or self.output_tokens < 2:
            raise ValueError('Input tokens must be positive and output tokens at least two')
        if self.vram_gib is None:
            raise ValueError('vram_gib must be finite and positive')
        for name in ('vram_gib', 'min_tps', 'max_ttft_ms', 'max_itl_ms'):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0):
                raise ValueError(f'{name} must be finite and positive')
        if isinstance(self.headroom_pct, bool) or not isinstance(self.headroom_pct, (int, float)) or not math.isfinite(self.headroom_pct) or not 0 <= self.headroom_pct <= 100:
            raise ValueError('headroom_pct must be between 0 and 100')


@dataclass(frozen=True)
class Candidate:
    mode: str
    trials: int
    median_tps: float
    minimum_tps: float
    median_ttft_ms: float
    max_ttft_ms: float
    max_trial_median_itl_ms: float
    memory_budget_estimate_gib: float | None
    reasons: tuple[str, ...]

    @property
    def eligible(self):
        return not self.reasons


def recommend(conditions, requirements: Requirements):
    """Rank eligible modes by median throughput, without extrapolating.

    All requested latency/throughput thresholds must pass every observed trial.
    ITL uses each trial's median, not an unmeasured per-token worst case.
    """
    groups = group_conditions(conditions)
    selected = groups.get(requirements.input_tokens)
    if not selected or selected[0].experiment.workload.max_new_tokens != requirements.output_tokens:
        available = ', '.join(f'{p}/{g[0].experiment.workload.max_new_tokens}' for p, g in sorted(groups.items()))
        raise ValueError(f'Workload not measured; available input/output lengths: {available}. No extrapolation.')
    exp = selected[0].experiment
    if requirements.vram_gib > exp.hardware.total_memory_bytes / GIB:
        raise ValueError('VRAM budget exceeds measured hardware capacity; use matching benchmark data')
    candidates = []
    for c in selected:
        summary = c.summary
        min_tps = min(t['throughput_tps'] for t in c.trials)
        max_ttft = max(t['ttft_ms'] for t in c.trials)
        max_itl = max(t['itl_median_ms'] for t in c.trials)
        memory = None
        reasons = []
        if all(t['device_used_after_bytes'] is not None for t in c.trials):
            observed = max(max(t['peak_reserved_bytes'], t['device_used_after_bytes']) for t in c.trials)
            memory = observed / GIB * (1 + requirements.headroom_pct/100)
            if memory > requirements.vram_gib:
                reasons.append(f'Observed memory estimate {memory:.3f} GiB exceeds {requirements.vram_gib:.3f} GiB budget')
        else:
            reasons.append('Incomplete device-memory telemetry; cannot assess VRAM budget')
        if requirements.min_tps is not None and min_tps < requirements.min_tps:
            reasons.append(f'Minimum observed throughput {min_tps:.2f} < {requirements.min_tps:.2f} tokens/s')
        if requirements.max_ttft_ms is not None and max_ttft > requirements.max_ttft_ms:
            reasons.append(f'Maximum observed TTFT {max_ttft:.2f} > {requirements.max_ttft_ms:.2f} ms')
        if requirements.max_itl_ms is not None and max_itl > requirements.max_itl_ms:
            reasons.append(f'Maximum trial median ITL {max_itl:.2f} > {requirements.max_itl_ms:.2f} ms')
        candidates.append(Candidate(c.mode, len(c.trials), summary['throughput_tps_median'], min_tps,
            summary['ttft_ms_median'], max_ttft, max_itl, memory, tuple(reasons)))
    eligible = sorted((c for c in candidates if c.eligible),
        key=lambda c: (-c.median_tps, c.median_ttft_ms, c.memory_budget_estimate_gib, c.mode))
    return exp, candidates, eligible[0] if eligible else None
