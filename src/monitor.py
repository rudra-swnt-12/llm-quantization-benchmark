"""Single-GPU memory measurement; unavailable device telemetry is null."""
import subprocess
from contextlib import contextmanager


def hardware_identity(torch):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Benchmark requires exactly one visible CUDA GPU")
    props = torch.cuda.get_device_properties(0)
    # Single physical GPU as well; refuse ambiguous NVML/device index mapping.
    result = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    ).strip().splitlines()
    if len(result) != 1:
        raise RuntimeError("Expected a single physical GPU for unambiguous measurement")
    uuid, driver = (value.strip() for value in result[0].split(","))
    return {
        "gpu_name": props.name,
        "gpu_uuid": uuid,
        "total_memory_bytes": int(props.total_memory),
        "driver_version": driver,
        "cuda_version": str(torch.version.cuda),
    }


@contextmanager
def device_monitor(gpu_uuid):
    """Return a bytes-valued snapshot function, or None if NVML is unavailable."""
    nvml = None
    initialized = False
    handle = None
    try:
        try:
            import pynvml as nvml
            nvml.nvmlInit()
            initialized = True
            handle = nvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
        except Exception:
            pass

        def snapshot():
            if handle is None:
                return None
            try:
                return int(nvml.nvmlDeviceGetMemoryInfo(handle).used)
            except Exception:
                return None

        yield snapshot
    finally:
        if initialized:
            try:
                nvml.nvmlShutdown()
            except Exception:
                pass
