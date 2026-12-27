"""Reproduce benchmark reports and recommend a precision from saved measurements."""
from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path
import sys

from benchmark_analysis.artifacts import DEFAULT_RESULTS, load_conditions, redact_device, write_reports
from benchmark_analysis.recommendation import MEMORY_NOTE, Requirements, recommend


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    report = sub.add_parser('report', help='Recompute CSVs and generate plots without CUDA')
    report.add_argument('--results', type=Path, default=DEFAULT_RESULTS)
    report.add_argument('--output-dir', type=Path, default=Path('reports'))
    report.add_argument('--no-plots', action='store_true', help='Write only CSVs (stdlib only)')
    redact = sub.add_parser('redact', help='Copy a complete checkpoint for sharing, without its GPU UUID')
    redact.add_argument('results', type=Path)
    redact.add_argument('destination', type=Path)
    choose = sub.add_parser('recommend', help='Choose among measured precision configurations')
    choose.add_argument('--results', type=Path, default=DEFAULT_RESULTS)
    choose.add_argument('--input-tokens', type=int, required=True)
    choose.add_argument('--output-tokens', type=int, required=True)
    choose.add_argument('--vram-gib', type=float, required=True, help='Usable GPU memory budget in GiB')
    choose.add_argument('--min-tps', type=float)
    choose.add_argument('--max-ttft-ms', type=float)
    choose.add_argument('--max-itl-ms', type=float, help='Limit on each trial’s median inter-token latency')
    choose.add_argument('--headroom-pct', type=float, default=10.0)
    choose.add_argument('--json', action='store_true', help='Machine-readable recommendation and rejection reasons')
    args = parser.parse_args(argv)
    try:
        conditions = load_conditions(args.results)
        if args.command == 'redact':
            if args.results.resolve() == args.destination.resolve() or args.destination.exists():
                raise ValueError('Choose a new destination; original artifacts are never overwritten')
            redact_device(conditions, args.destination)
            print(f'Redacted analysis archive: {args.destination}; not a resumable checkpoint')
        elif args.command == 'recommend':
            requirements = Requirements(args.input_tokens, args.output_tokens, args.vram_gib,
                args.min_tps, args.max_ttft_ms, args.max_itl_ms, args.headroom_pct)
            exp, candidates, best = recommend(conditions, requirements)
            if args.json:
                print(json.dumps({'model': asdict(exp.model),
                    'gpu': exp.hardware.gpu_name, 'driver': exp.hardware.driver_version,
                    'cuda': exp.hardware.cuda_version, 'versions': dict(exp.versions),
                    'protocol': asdict(exp.protocol), 'workload': asdict(exp.workload),
                    'requirements': asdict(requirements), 'recommended': best.mode if best else None,
                    'candidates': [{**asdict(c), 'eligible': c.eligible} for c in candidates],
                    'limitations': MEMORY_NOTE}, indent=2, allow_nan=False))
            else:
                print(f'{exp.model.id} ({exp.model.revision[:12]}) | {exp.hardware.gpu_name} | '
                    f'{args.input_tokens}/{args.output_tokens} input/output tokens | batch 1')
                print(f'VRAM budget: {args.vram_gib:g} GiB (+{args.headroom_pct:g}% headroom on observed use)')
                for c in candidates:
                    mem = f'{c.memory_budget_estimate_gib:.3f} GiB' if c.memory_budget_estimate_gib is not None else 'unknown'
                    print(f'{c.mode.upper():5} {c.median_tps:6.2f} tok/s (median) | '
                        f'{mem} est. | {"eligible" if c.eligible else "; ".join(c.reasons)}')
                print(f'Recommendation: {best.mode.upper() if best else "no measured mode meets all constraints"}')
                print(MEMORY_NOTE)
            return 0 if best else 2
        else:
            rows, _ = write_reports(conditions, args.output_dir)
            if not args.no_plots:
                try:
                    from benchmark_analysis.plotting import plot_results
                    plot_results(conditions, args.output_dir)
                except ImportError as exc:
                    raise ValueError('Install matplotlib (python -m pip install matplotlib) or use --no-plots') from exc
            print(f'Wrote {len(rows)} conditions, {sum(r["trials"] for r in rows)} trials to {args.output_dir}')
        return 0
    except (ValueError, OSError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
