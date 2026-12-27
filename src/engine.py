"""GPU workload runner. Pure timing helpers also support CPU mock tests."""
from contextlib import nullcontext
import gc
from statistics import median
import time


class TokenClock:
    """Record token availability on the host, without decoding text."""

    def __init__(self, clock=time.perf_counter):
        self.clock = clock
        self.seen_prompt = False
        self.timestamps = []

    def put(self, value):
        if not self.seen_prompt:
            self.seen_prompt = True
            return
        if value.numel() != 1:
            raise ValueError("Streaming metrics require one token per callback (batch=1)")
        self.timestamps.append(self.clock())

    def end(self):
        pass


def measure_trial(generate, input_tokens, sync, memory, clock=time.perf_counter,
                  context=nullcontext):
    """Use separate ordinary/streamed generations so callbacks do not inflate TPS."""
    with context():
        sync()
        memory["reset"]()
        start = clock()
        output = generate()
        sync()
        stop = clock()
        generated = int(output.shape[-1] - input_tokens)
        mem = memory["read"]()
        del output
        if generated < 1 or stop <= start:
            raise ValueError("Generation must emit tokens and have positive latency")

        streamer = TokenClock(clock)
        sync()
        streaming_start = clock()
        streamed = generate(streamer=streamer)
        sync()
        if len(streamer.timestamps) != generated or streamed.shape[-1] - input_tokens != generated:
            raise ValueError("Streaming and nonstreaming token counts disagree")
        if generated < 2:
            raise ValueError("At least two tokens are required for inter-token latency")
        gaps = [b - a for a, b in zip(streamer.timestamps, streamer.timestamps[1:])]
        return {
            "elapsed_s": stop - start,
            "generated_tokens": generated,
            "throughput_tps": generated / (stop - start),
            "ttft_ms": 1000 * (streamer.timestamps[0] - streaming_start),
            "itl_median_ms": 1000 * median(gaps),
            **mem,
        }


class InferenceEngine:
    def __init__(self, model_id, revision, torch):
        from transformers import AutoTokenizer
        self.torch = torch
        self.model_id, self.revision = model_id, revision
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = None
        self.device = torch.device("cuda:0")

    def load_model(self, mode):
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        self.unload()
        kwargs = {
            "revision": self.revision, "torch_dtype": self.torch.float16,
            "device_map": {"": 0}, "attn_implementation": "eager",
        }
        if mode == "int8":
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        elif mode == "nf4":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=self.torch.float16,
            )
        elif mode != "fp16":
            raise ValueError(f"Unknown precision {mode}")
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs).eval()
        if any(p.device.type != "cuda" for p in self.model.parameters()):
            self.unload()
            raise RuntimeError("Model parameters must all reside on CUDA; offloading is not comparable")
        if mode != "fp16" and not getattr(self.model, "is_loaded_in_8bit" if mode == "int8" else "is_loaded_in_4bit", False):
            self.unload()
            raise RuntimeError(f"Model was not loaded in requested {mode} precision")

    def unload(self):
        self.model = None
        gc.collect()
        self.torch.cuda.empty_cache()

    def prompt_ids(self, n):
        text = "Reliable benchmarks measure inference latency, throughput and memory. "
        seed = self.tokenizer.encode(text, add_special_tokens=False)
        if not seed:
            raise RuntimeError("Tokenizer produced no tokens")
        return (seed * ((n + len(seed) - 1) // len(seed)))[:n]

    def generate_fn(self, ids, new_tokens):
        inputs = self.torch.tensor([ids], dtype=self.torch.long, device=self.device)
        mask = self.torch.ones_like(inputs)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        if pad_id is None:
            raise RuntimeError("Tokenizer requires pad or EOS token")
        model = self.model

        def generate(**kwargs):
            return model.generate(
                input_ids=inputs, attention_mask=mask, max_new_tokens=new_tokens,
                min_new_tokens=new_tokens, do_sample=False, num_beams=1,
                use_cache=True, pad_token_id=pad_id, return_dict_in_generate=False,
                **kwargs,
            )
        return generate

    def run(self, ids, new_tokens, warmups, trials, snapshot, on_trial):
        torch = self.torch
        generate = self.generate_fn(ids, new_tokens)
        try:
            with torch.inference_mode():
                for _ in range(warmups):
                    generate()
                    generate(streamer=TokenClock())
                torch.cuda.synchronize()

            def memory_read():
                return {
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
                    "device_used_after_bytes": snapshot(),
                }

            for ordinal in trials:
                measurement = measure_trial(
                    generate, len(ids), torch.cuda.synchronize,
                    {"reset": torch.cuda.reset_peak_memory_stats, "read": memory_read},
                    context=torch.inference_mode,
                )
                on_trial(ordinal, measurement)
        finally:
            del generate
