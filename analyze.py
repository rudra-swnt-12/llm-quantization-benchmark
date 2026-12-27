"""Reproduce benchmark reports from saved measurements."""
from argparse import ArgumentParser
from pathlib import Path
import sys

from benchmark_analysis.artifacts import DEFAULT_RESULTS, load_conditions, redact_device, write_reports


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
    args = parser.parse_args(argv)
    try:
        conditions = load_conditions(args.results)
        if args.command == 'redact':
            if args.results.resolve() == args.destination.resolve() or args.destination.exists():
                raise ValueError('Choose a new destination; original artifacts are never overwritten')
            redact_device(conditions, args.destination)
            print(f'Redacted analysis archive: {args.destination}; not a resumable checkpoint')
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
