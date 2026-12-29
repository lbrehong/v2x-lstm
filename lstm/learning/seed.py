"""
Seeding utilities for reproducible PyTorch training.
"""

import os
import random

import numpy as np


def set_torch_seed(seed: int) -> None:
    """Seed Python/NumPy/PyTorch RNGs for reproducible PyTorch training."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Required by cuBLAS >= 10.2 for deterministic GEMM/RNN ops on CUDA.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)

    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if (
        hasattr(torch, "mps")
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        torch.mps.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        try:
            torch.use_deterministic_algorithms(True)
        except RuntimeError:
            pass
    except RuntimeError:
        # Some ops lack a deterministic implementation; best-effort only.
        pass
