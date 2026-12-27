"""Run repeatable single-GPU LLM quantization benchmarks."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

from src.engine import InferenceEngine
from src.monitor import hardware_identity, device_monitor
from src.ontology import Experiment, Hardware, Model, PRECISIONS, Protocol, Workload, fingerprint
from src.results import Results


def parse_args(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--revision", default="main", help="HF revision resolved to an immutable SHA")
    parser.add_argument("--modes", nargs="+", choices=PRECISIONS, default=list(PRECISIONS))
    parser.add_argument("--prompt-lengths", nargs="+", type=int, default=[32, 256])
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark_results"))
    args = parser.parse_args(argv)
    if args.trials < 1 or args.warmups < 1 or args.new_tokens < 2 or min(args.prompt_lengths) < 1:
        parser.error("Positive trials, warmups and prompt lengths, and >=2 output tokens required")
    if len(set(args.modes)) != len(args.modes) or len(set(args.prompt_lengths)) != len(args.prompt_lengths):
        parser.error("Duplicate modes and prompt lengths are not permitted")
    return args


def main(argv=None):
    args = parse_args(argv)
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoConfig

    # Resolve once, then use the identical immutable model/tokenizer revision.
    revision = HfApi().model_info(args.model, revision=args.revision).sha
    config = AutoConfig.from_pretrained(args.model, revision=revision)
    hw = Hardware(**hardware_identity(torch))
    model = Model(args.model, revision, config.model_type)
    root = Path(__file__).resolve().parent
    source_hash = fingerprint({str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest()
                               for p in [root / "main.py", *sorted((root / "src").glob("*.py"))]})
    protocol = Protocol(args.trials, args.warmups, "eager", implementation_sha256=source_hash)
    versions = tuple(sorted(
        [("python", platform.python_version()), ("platform", platform.machine())] +
        [(p, version(p)) for p in ("torch", "transformers", "accelerate", "bitsandbytes", "huggingface-hub")]
    ))
    torch.manual_seed(protocol.seed)
    engine = InferenceEngine(args.model, revision, torch)
    prompts = {}
    for n in args.prompt_lengths:
        ids = engine.prompt_ids(n)
        if n + args.new_tokens > getattr(config, "max_position_embeddings", float("inf")):
            raise ValueError("Requested sequence exceeds model context window")
        workload = Workload(sha256(json.dumps(ids).encode()).hexdigest(), len(ids), args.new_tokens)
        prompts[n] = (ids, workload)
    experiments = [
        (mode, Experiment(model, PRECISIONS[mode], hw, workload, protocol, versions))
        for mode in args.modes for _, workload in prompts.values()
    ]
    results = Results(args.output_dir / "trials.json",
                      matrix_key=fingerprint([(mode, exp.key) for mode, exp in experiments]))
    try:
        with device_monitor(hw.gpu_uuid) as snapshot:
            for mode in args.modes:
                tasks = [(exp, results.pending(exp)) for m, exp in experiments if m == mode]
                tasks = [(exp, pending) for exp, pending in tasks if pending]
                if not tasks:
                    print(f"{mode}: already complete", flush=True)
                    continue
                print(f"Loading {mode} on {hw.gpu_name} ({revision[:12]})", flush=True)
                engine.load_model(mode)
                try:
                    for exp, pending in tasks:
                        ids, _ = prompts[exp.workload.input_tokens]

                        def record(i, trial):
                            results.record(exp, i, trial)
                            print(f"{mode} prompt={len(ids)} trial={i+1}: "
                                  f"{trial['throughput_tps']:.2f} tok/s", flush=True)

                        engine.run(ids, args.new_tokens, args.warmups, pending, snapshot, record)
                finally:
                    engine.unload()
                results.export(experiments, args.output_dir)
    finally:
        engine.unload()
    rows, comparisons = results.export(experiments, args.output_dir)
    print(json.dumps({"summary": rows, "comparisons": comparisons}, indent=2))
    return rows, comparisons


if __name__ == "__main__":
    main()
