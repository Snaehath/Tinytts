"""Monotonic Alignment Search (Glow-TTS / Matcha-TTS).

The dynamic programme runs in a numba kernel on CPU in float32; this is ~100x faster
than a per-frame Python loop over GPU tensors and is never affected by autocast.
"""

import numba
import numpy as np
import torch


@numba.njit(cache=True, nogil=True)
def _mas_single(value: np.ndarray, t_x: int, t_y: int, out: np.ndarray) -> None:
    neg_inf = -1e9
    for y in range(t_y):
        for x in range(max(0, t_x + y - t_y), min(t_x, y + 1)):
            v_cur = neg_inf if x == y else value[x, y - 1]
            if x == 0:
                v_prev = 0.0 if y == 0 else neg_inf
            else:
                v_prev = value[x - 1, y - 1]
            value[x, y] += max(v_cur, v_prev)
    index = t_x - 1
    for y in range(t_y - 1, -1, -1):
        out[index, y] = 1
        if index != 0 and (index == y or value[index, y - 1] < value[index - 1, y - 1]):
            index -= 1


@numba.njit(cache=True, nogil=True, parallel=True)
def _mas_batch(values: np.ndarray, t_xs: np.ndarray, t_ys: np.ndarray, out: np.ndarray) -> None:
    for b in numba.prange(values.shape[0]):
        _mas_single(values[b], t_xs[b], t_ys[b], out[b])


@torch.no_grad()
def monotonic_alignment_search(log_p: torch.Tensor, text_lengths: torch.Tensor,
                               mel_lengths: torch.Tensor) -> torch.Tensor:
    """log_p [B, T_text, T_mel] -> hard monotonic alignment [B, T_text, T_mel] (0/1).

    Every text token receives at least one frame; requires mel_length >= text_length.
    """
    values = log_p.detach().float().cpu().numpy().copy()
    out = np.zeros(values.shape, dtype=np.float32)
    _mas_batch(values, text_lengths.cpu().numpy().astype(np.int64),
               mel_lengths.cpu().numpy().astype(np.int64), out)
    return torch.from_numpy(out).to(log_p.device)


def gaussian_log_likelihood(mu: torch.Tensor, mel: torch.Tensor) -> torch.Tensor:
    """Unit-variance Gaussian log-likelihood of every mel frame under every text prior.

    mu [B, C, T_text], mel [B, C, T_mel] -> [B, T_text, T_mel]  (computed in float32).
    """
    mu, mel = mu.float(), mel.float()
    c = mu.shape[1]
    const = -0.5 * c * np.log(2 * np.pi)
    return (const
            - 0.5 * (mu ** 2).sum(1).unsqueeze(-1)
            + torch.bmm(mu.transpose(1, 2), mel)
            - 0.5 * (mel ** 2).sum(1).unsqueeze(1))
