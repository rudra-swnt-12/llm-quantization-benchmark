"""Matplotlib visualizations of the original measured trials; CPU only."""
from pathlib import Path

from benchmark_analysis.artifacts import GIB, summaries


def plot_results(conditions, output_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows, _ = summaries(conditions)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    lookup = {(r['mode'], r['input_tokens']): r for r in rows}
    raw = {(c.mode, c.experiment.workload.input_tokens): c.trials for c in conditions}
    prompts = sorted({r['input_tokens'] for r in rows})
    modes = [m for m in ('fp16', 'int8', 'nf4') if any(r['mode'] == m for r in rows)]
    colors = dict(zip(('fp16', 'int8', 'nf4'), ('#4878CF', '#E49B35', '#27A883')))
    first = conditions[0].experiment
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout='constrained')
    metrics = [
        ('peak_allocated_bytes_median', 'Peak allocated GPU memory', 'GiB (lower is better)', GIB),
        ('throughput_tps_median', 'Generation throughput', 'Tokens/s (higher is better)', 1),
        ('ttft_ms_median', 'Time to first token', 'ms (lower is better)', 1),
        ('itl_median_ms_median', 'Median inter-token latency', 'ms (lower is better)', 1),
    ]
    for ax, (key, title, ylabel, scale) in zip(axes.flat, metrics):
        for j, mode in enumerate(modes):
            v = [lookup[mode, p][key] / scale for p in prompts]
            bars = ax.bar([i+(j-(len(modes)-1)/2)*.24 for i in range(len(prompts))], v,
                width=.22, color=colors[mode], label=mode.upper())
            ax.bar_label(bars, fmt='%.2f' if scale > 1 else '%.1f', padding=3)
        ax.set(title=title, ylabel=ylabel, xticks=list(range(len(prompts))),
               xticklabels=[f'{p} input tokens' for p in prompts])
        ax.set_ylim(0, ax.get_ylim()[1]*1.12)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.25)
        ax.legend(loc='upper right', fontsize=9)
    fig.suptitle(f'{first.model.id.split("/")[-1]} on {first.hardware.gpu_name} | '+
        ' vs '.join(m.upper() for m in modes)+f'\nMedian of {first.protocol.trials} trials per condition; '
        f'{first.workload.max_new_tokens} output tokens, batch size {first.workload.batch_size}', fontsize=14)
    with matplotlib.rc_context({'svg.fonttype':'none','svg.hashsalt':'quantization-report-v1'}):
        fig.savefig(output_dir/'benchmark_metrics.svg', bbox_inches='tight', metadata={'Date':None})
    fig.savefig(output_dir/'benchmark_metrics.png', dpi=180, bbox_inches='tight')
    plt.close(fig)

    fig, axes = plt.subplots(1, len(prompts), figsize=(6*len(prompts), 4.5), layout='constrained',
                            sharex=True, sharey=True, squeeze=False)
    for ax, prompt in zip(axes.flat, prompts):
        for mode in modes:
            r, trials = lookup[mode, prompt], raw[mode, prompt]
            ax.scatter([t['peak_allocated_bytes']/GIB for t in trials],
                       [t['throughput_tps'] for t in trials], color=colors[mode], s=35, alpha=.6)
            ax.scatter(r['peak_allocated_bytes_median']/GIB, r['throughput_tps_median'],
                color=colors[mode], s=140, marker='D', edgecolor='black', linewidth=.6, label=mode.upper())
        ax.set(title=f'{prompt} input tokens', xlabel='Peak allocated GPU memory (GiB)', ylabel='Throughput (tokens/s)')
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle('Memory vs throughput | diamonds = medians, dots = individual trials')
    with matplotlib.rc_context({'svg.fonttype':'none','svg.hashsalt':'quantization-report-v1'}):
        fig.savefig(output_dir/'benchmark_tradeoff.svg', bbox_inches='tight', metadata={'Date':None})
    fig.savefig(output_dir/'benchmark_tradeoff.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
