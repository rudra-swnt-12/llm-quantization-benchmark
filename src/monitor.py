import torch

def get_vram_usage():
    """
    Returns the VRAM usage in GB. Safe for non-NVIDIA machines.
    """
    try:
        # I used pynvml (NVIDIA Management Library) instead of torch.cuda.memory_allocated() because torch.cuda only tracks memory occupied by tensors. It misses the CUDA Context overhead and memory fragmentation. For accurate capacity planning, we have to query the driver directly.
        import pynvml
        pynvml.nvmlInit()
        
        # Handle index 0 assumes single GPU setup based on Google searches
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        
        return info.used / 1024**3
        
    except Exception:
        # This prevents the monitoring sidecar from crashing the application during local development cycles.
        return 0.0

def print_system_stats():
    """Prints initial GPU details."""
    print(f"HARDWARE DETECTED")
    if torch.cuda.is_available():
        print(f"Device: {torch.cuda.get_device_name(0)}")
        
        # Explicitly logging the CUDA version because quantization kernels are sensitive to driver version mismatches.
        print(f"CUDA Version: {torch.version.cuda}")
    else:
        print("Device: CPU/MPS (Mac) - Warning: Quantization requires NVIDIA GPU.")