"""
Seeding utilities for reproducible PyTorch training.
"""

import os
import random

import numpy as np


def set_torch_seed(seed: int) -> None:
    """Seed Python/NumPy/PyTorch RNGs for reproducible PyTorch training."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True)
    except RuntimeError:
        # Some ops lack a deterministic implementation; best-effort only.
        pass
