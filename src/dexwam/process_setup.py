"""Process-local cache setup before importing Accelerate or DeepSpeed."""
from functools import lru_cache
import os
from pathlib import Path
import socket
import tempfile


@lru_cache(maxsize=1)
def configure_triton_cache():
    """Avoid shared autotune temporary files across training processes."""
    root = Path(os.environ.get('TRITON_CACHE_DIR') or
                str(Path(tempfile.gettempdir()) / f'dexwam-triton-{os.getuid()}'))
    cache = root / f'{socket.gethostname()}-rank{os.environ.get("RANK", "0")}-pid{os.getpid()}'
    cache.mkdir(parents=True, exist_ok=True)
    os.environ['TRITON_CACHE_DIR'] = str(cache)
    return cache


def shutdown_distributed():
    """Release the process group after training and profiling have finished."""
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
