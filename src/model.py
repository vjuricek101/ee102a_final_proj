"""Linear 1D conv denoiser and its closed-form least-squares optimum."""
import numpy as np
import torch
from torch import nn
from numpy.lib.stride_tricks import sliding_window_view


class LinearDenoiser(nn.Module):
    """One bias-free Conv1d with odd kernel size K and same-length zero padding."""

    def __init__(self, k=31):
        super().__init__()
        if k % 2 == 0:
            raise ValueError("kernel size must be odd so the filter has a center tap")
        self.k = k
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        return self.conv(x.unsqueeze(1)).squeeze(1)

    def weights(self):
        return self.conv.weight.detach().cpu().numpy().reshape(-1).astype(np.float64)

    def impulse_response(self):
        """h[m] = w[K-1-m], because Conv1d is cross-correlation."""
        return self.weights()[::-1].copy()


def interior(a, k):
    """Drop the (k-1)/2 samples at each end that see zero padding."""
    e = k // 2
    return a[..., e:a.shape[-1] - e]


def least_squares_weights(noisy, clean, k=31, batch=256):
    """Solve R w = p for Conv1d weights over the interior samples."""
    r = np.zeros((k, k))
    p = np.zeros(k)
    for i in range(0, len(noisy), batch):
        x = np.asarray(noisy[i:i + batch], dtype=np.float64)
        y = interior(np.asarray(clean[i:i + batch], dtype=np.float64), k)
        win = sliding_window_view(x, k, axis=1)
        r += np.einsum("bnk,bnj->kj", win, win)
        p += np.einsum("bnk,bn->k", win, y)
    return np.linalg.solve(r, p)


def apply_weights(noisy, w):
    """Cross-correlate each row with w, same length, zero padded; matches LinearDenoiser."""
    k = len(w)
    x = np.pad(np.asarray(noisy, dtype=np.float64), ((0, 0), (k // 2, k // 2)))
    return np.einsum("bnk,k->bn", sliding_window_view(x, k, axis=1), w)


def interior_mse(model_out, clean, k):
    return torch.mean((interior(model_out, k) - interior(clean, k)) ** 2)
