import time
import torch
from src.monitor import get_vram_usage
from transformers import AutoModelForCausalLM, AutoTokenizer


# Wrapped NVIDIA-specific dependencies in a try-except block.
try:
    from transformers import BitsAndBytesConfig
    import bitsandbytes as bnb
    HAS_BNB = True
except ImportError:
    HAS_BNB = False
    print("bitsandbytes not found. Quantization will fail if attempted locally.")

class InferenceEngine:
    """
    Stateful engine for model loading and inference benchmarking.
    Designed to prevent VRAM fragmentation when switching model configurations.
    """
    def __init__(self, model_id):
        self.model_id = model_id
        # Tokenizers are CPU-bound and lightweight; safe to keep in memory.
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = None

    def load_model(self, quantization_type="fp16"):
        print(f"\n[INFO] Loading model in {quantization_type.upper()}...")

        # I noticed Python's GC is lazy. When swapping large models on the same GPU, so I intentionally deleted the object resulting in no CUDA cache.
        if self.model:
            del self.model
            torch.cuda.empty_cache()
        
        if quantization_type == "int4":
            if not HAS_BNB:
                raise ImportError("Cannot run INT4: bitsandbytes is missing (Are you on Mac?)")
            
            # We use NF4 because LLM weights follow a normal distribution.
            # Weights are stored in 4-bit, but dequantized to FP16 
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4"
            )
            
            # device_map="auto" relies on the 'Accelerate' library to optimally dispatch layers across available GPUs
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id, 
                quantization_config=bnb_config, 
                device_map="auto"
            )
        else:
            # Baseline FP16 Loading (Half Precision)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id, 
                torch_dtype=torch.float16, 
                device_map="auto"
            )

    def run_benchmark(self, prompt="The future of AI is", steps=1):
        if not self.model:
            raise ValueError("Model not loaded.")
        
        print(f"[INFO] Benchmarking...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(device)
        
        # The first inference pass triggers CUDA context initialization, kernel compilation, and memory allocation overhead.
        # I ran a dummy generation to ensure the benchmark measures steady state performance, not startup latency.
        _ = self.model.generate(**inputs, max_new_tokens=5)
        
        # Measure Tokens per second
        start_time = time.time()
        _ = self.model.generate(**inputs, max_new_tokens=50)
        end_time = time.time()
        
        latency = end_time - start_time
        tps = 50 / latency
        
        # Use our custom driver-level monitor (pynvml) for ground-truth VRAM usage
        vram = get_vram_usage()
        return {"tps": tps, "vram_gb": vram}