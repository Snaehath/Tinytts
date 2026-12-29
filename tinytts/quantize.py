"""8-bit weight storage for release checkpoints.

Weight matrices are stored as int8 with one scale per output channel (row). They are
expanded back to float32 when the model is loaded, so this halves the file size
compared with fp16 but does not change inference speed or memory use.
"""

from typing import Any, Dict

import torch


def quantize_state(state: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    """Tensors with >= 2 dims -> {"int8", "scale"}; everything else is kept as it is."""
    out: Dict[str, Any] = {}
    for name, w in state.items():
        if not w.is_floating_point() or w.ndim < 2:
            out[name] = w
            continue
        w = w.float()
        scale = w.abs().amax(dim=tuple(range(1, w.ndim)), keepdim=True).clamp(min=1e-8) / 127
        out[name] = {"int8": torch.round(w / scale).to(torch.int8), "scale": scale}
    return out


def restore_state(state: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """Float32 state dict from an fp16 or 8-bit checkpoint."""
    out = {}
    for name, v in state.items():
        if isinstance(v, dict):
            v = v["int8"].float() * v["scale"]
        out[name] = v.float() if v.is_floating_point() else v
    return out
