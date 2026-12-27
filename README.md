# LLM Quantization Benchmark

A single-GPU inference benchmark for comparing FP16, LLM.int8 and NF4 on the
same model. It records actual generation speed, latency, memory pressure and
experiment metadata rather than assuming that smaller weights always mean
faster inference.

## Run

Use a CUDA-enabled Linux environment with one physical GPU. Colab is suitable
when a free GPU is available. No paid API calls or model training are required.

```bash
git clone https://github.com/rudra-swnt-12/llm-quantization-benchmark.git
cd llm-quantization-benchmark
python -m pip install -r requirements-colab.txt
python main.py
```

The Colab requirements preserve the installed CUDA-enabled PyTorch. For a
different environment install the appropriate PyTorch build first.

Default model: TinyLlama-1.1B-Chat. Default matrix: FP16 / INT8 / NF4,
32 / 256 input tokens, 32 generated tokens, one warmup and five trials each.
The model revision is resolved to an immutable Hugging Face commit.

```bash
python main.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --modes fp16 int8 nf4 --prompt-lengths 32 256 --new-tokens 32 \
  --trials 5 --output-dir benchmark_results
```

Each completed trial is saved atomically in `trials.json`, then
`summary.csv` and `comparisons.csv` are generated from complete experiments.
Repeating the identical command skips completed trials. A new GPU, software
version, source revision or workload requires a different output directory;
results from incompatible runs are never silently combined. Preserve the
output folder externally if the Colab VM may be deleted.

## Benchmark ontology

`src/ontology.py` defines related entities and constraints:

| Entity | Fields |
|---|---|
| Model | Checkpoint ID, immutable revision, architecture |
| Precision | Weight representation, compute dtype, quantization method |
| Hardware | GPU name and UUID, memory capacity, driver and CUDA versions |
| Workload | Exact prompt-token hash, input/output length, batch size, decoding |
| Protocol | Trial/warmup counts, attention implementation, seed, source fingerprint |
| Metrics | Explicit names, units and numerical invariants |

An experiment identifies one model, precision, hardware, workload and
protocol. A quantization comparison is permitted only when all other
entities and package versions match. Rules also reject incomplete trials,
invalid memory values and throughput inconsistent with actual token counts.
The ontology is implemented as frozen Python dataclasses and deterministic
constraints, not a graph database or another language model.

## Measurement methodology

- Batch size one, greedy fixed-length generation; prompt token IDs are
  deterministic and shared across precision modes.
- GPU synchronization brackets ordinary generation; tokens/s uses the actual
  number of new tokens. Warmup is excluded.
- First-token latency (TTFT) and median inter-token latency (ITL) are measured
  in a separate streamed pass with a token-ID callback and no text decoding,
  avoiding callback overhead in the ordinary throughput measurement.
- Peak allocated/reserved bytes are PyTorch allocator high-water marks for
  the ordinary measured generation, including the already loaded model;
  they are not peak total device memory. NVML gives a separate device-wide
  snapshot after generation; unavailable telemetry is null.
- The summary includes medians and interpolated p95 values. A five-trial p95
  is descriptive, not a reliable production tail-latency estimate.

Quantization modes run sequentially to avoid keeping several models in GPU
memory. There is no CPU offloading or automatic switching to a different
model. This is a controlled single-device feasibility measurement, not a
full serving benchmark: clocks, background GPU work, thermal state and run
order can still affect results. It does not evaluate output quality or
claim model-family-wide speedups. NF4 refers to the weight representation;
its configured compute dtype is FP16. LLM.int8 uses mixed INT8/FP16 math.

## Example v2 result (27 Dec 2026)

Actual Colab Tesla T4 run: TinyLlama-1.1B-Chat-v1.0, model revision
`fe8a4ea1ffedaf415f4da2f062534de366a451e6`. Python 3.13.18,
PyTorch 2.14.1+cu130, CUDA 13.0, NVIDIA driver 580.82.07,
Transformers 4.57.6, Accelerate 1.12.0, bitsandbytes 0.49.2.
Each row is the median of three trials, after one warmup per measurement
method, with 32 generated tokens per pass.

<p align="center">
  <img src="assets/benchmark_metrics.svg" alt="FP16, INT8 and NF4 GPU memory, generation throughput, time to first token and inter-token latency at 32 and 256 input tokens" width="850">
</p>

| Precision | Prompt tokens | Median tok/s | TTFT (ms) | ITL (ms) | Peak allocated (GiB) | Device used after (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | 32 | 31.89 | 33.49 | 30.35 | 2.059 | 2.756 |
| FP16 | 256 | 31.07 | 37.28 | 30.66 | 2.086 | 2.768 |
| INT8 | 32 | 10.42 | 149.17 | 94.27 | 1.171 | 1.863 |
| INT8 | 256 | 10.06 | 132.19 | 98.28 | 1.196 | 1.875 |
| NF4 | 32 | 23.22 | 56.09 | 42.06 | 0.792 | 1.627 |
| NF4 | 256 | 23.52 | 58.15 | 41.10 | 0.809 | 1.637 |

On this small workload NF4 reduced peak PyTorch allocation by approximately
61%, but ordinary throughput was 24–27% lower than FP16. INT8 also reduced
memory and was slower. This demonstrates a memory/latency tradeoff; it is not
evidence of a general quantization speedup. These results use a fixed run
order on one GPU and one model; they do not assess output quality.

### Memory–throughput trade-off

<p align="center">
  <img src="assets/benchmark_tradeoff.svg" alt="Peak allocated memory versus generation throughput for three precision configurations, showing all individual trials and medians" width="850">
</p>

Each dot represents a measured trial; diamonds are condition medians.
Both figures were rendered with Matplotlib in Colab from the saved 18 GPU
trials. The scatter plots show the speed/memory trade-off and variation
between runs without implying statistical significance.

## Reproduce the figures (CPU only)

The [saved T4 trial artifact](data/tinyllama-t4-2026-12-27.json) contains all
18 actual measurements from the example above. The physical GPU UUID was
replaced by a single-run alias and experiment keys were recomputed. All trial
values, model revision, workload, protocol, and software metadata are unchanged.
This archive is for analysis, not resuming a benchmark on a GPU.

```bash
python -m pip install matplotlib
python analyze.py report --output-dir reports
```

This validates the artifact, recalculates `summary.csv` and `comparisons.csv`
from individual trials, and recreates both charts as PNG and SVG. Use
`--no-plots` for CSV-only analysis with just the Python standard library. No
model downloads, CUDA, or PyTorch are required. To analyze a new completed
benchmark, add `--results path/to/trials.json`; to make a shareable copy with the
physical GPU identifier redacted, use:

```bash
python analyze.py redact benchmark_results/trials.json shareable-results.json
```

## Choose a precision from measured constraints

The recommender uses the experiment ontology to restrict comparison to the
same model revision, hardware, software, and measured workload. It ranks
eligible precision configurations by median generation throughput, rejects any
that exceed the memory budget or fail a requested observed speed/latency limit,
and explains why each option is accepted or rejected.

```bash
python analyze.py recommend --input-tokens 256 --output-tokens 32 \
  --vram-gib 2 --min-tps 20 --max-ttft-ms 80
```

Using the saved **Tesla T4** results (256 input tokens, 32 generated tokens,
batch size 1), with the default 10% memory headroom:

| Usable VRAM budget | Additional constraints | Recommendation |
|---|---|---|
| 4 GiB | None | FP16 (fastest measured median) |
| 2 GiB | At least 20 tok/s; TTFT at most 80 ms | NF4 |
| 1 GiB | None | No measured configuration satisfies the budget |

The memory estimate uses the larger of the peak PyTorch reserved memory and
the post-generation NVML device-memory snapshot across measured trials, plus
configurable headroom (`--headroom-pct`). It is **not** a measurement of peak
total device memory, a model-loading peak, or a guarantee against OOM. These
are usable-memory budget scenarios on the measured T4, not claims about
other GPUs. Missing NVML observations prevent memory-qualified recommendations.
Speed and TTFT thresholds are checked against all observed trials; optional
`--max-itl-ms` checks each trial's median inter-token latency. Three trials
cannot establish a production SLA. Unmeasured lengths are rejected rather than
extrapolated. Output quality is not assessed. Add `--json` for machine-readable
results; no eligible mode exits with code 2.

## Tests

```bash
python -m unittest discover -s tests -v
```

The CPU tests use synthetic tokens/timing and verify comparability,
measurement accounting, summary statistics and resumability. A real CUDA run
is required to validate model loading and report hardware results.

## Historical experiment

The original FP16/NF4 TinyLlama experiment on a Tesla T4 is retained below.
Its reported throughput assumed 50 new tokens, and memory was a post-
generation device snapshot, so it should not be compared directly with v2.

<details>
<summary>View the original benchmark graph</summary>

<p align="center">
  <img src="assets/results_graph.png" alt="Historical benchmark results" width="600">
</p>
</details>
