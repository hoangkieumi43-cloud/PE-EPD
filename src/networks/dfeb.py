"""Deep Feature Extraction Block (DFEB).

DFEB is the BSS-anchored core of the Visual Mamba Block (VMB). It performs a
Bidirectional Serpentine Scanning (BSS) over the 2D feature map along both the
horizontal and vertical directions, adds multi-scale positional encodings, and
models long-range dependencies with the Mamba state-space model, as described
in Section III-B of the paper.
"""

import math
import numbers

import torch
import torch.nn as nn
from einops import rearrange

try:
    from mamba_ssm import Mamba
    _HAS_MAMBA = True
except Exception:  # pragma: no cover - mamba_ssm requires a CUDA toolchain
    _HAS_MAMBA = False


def positional_encoding(d_model, max_len=5000):
    """Sinusoidal positional encoding, device-agnostic."""
    pe = torch.zeros(max_len, d_model)
    position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2).float()
                         * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class BiasFreeLayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBiasLayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, layer_norm_type='WithBias'):
        super().__init__()
        if layer_norm_type == 'BiasFree':
            self.body = BiasFreeLayerNorm(dim)
        else:
            self.body = WithBiasLayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return _to_4d(self.body(_to_3d(x)), h, w)


def _to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def _to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class DFEB(nn.Module):
    """Deep Feature Extraction Block with Bidirectional Serpentine Scanning.

    Scans the feature map along horizontal (S_h) and vertical (S_v) serpentine
    orders, injects positional encodings, models each sequence with an
    independent Mamba SSM, and fuses the two traversals by summation.
    """

    def __init__(self, dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.dim = dim
        self.norm_h = nn.LayerNorm(dim)
        self.norm_v = nn.LayerNorm(dim)
        if not _HAS_MAMBA:
            raise ImportError(
                "mamba_ssm is required for DFEB. Install it from "
                "https://github.com/state-spaces/mamba")
        self.mamba_h = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
        self.mamba_v = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)

    def _serpentine_scan(self, x):
        """Apply BSS: reverse odd rows so the scan stays spatially connected.

        Args:
            x: (B, C, H, W)
        Returns:
            (B, N, C) sequence with N = H*W, plus (H, W) for un-scanning.
        """
        B, C, H, W = x.shape
        scanned = x.clone()
        scanned[:, :, 1::2, :] = x[:, :, 1::2, :].flip(-1)
        seq = scanned.reshape(B, C, H * W).transpose(-1, -2)  # (B, N, C)
        return seq, H, W

    def _serpentine_unscan(self, seq, H, W):
        """Invert the BSS scan back to (B, C, H, W)."""
        B, N, C = seq.shape
        out = seq.transpose(-1, -2).reshape(B, C, H, W)
        unscanned = out.clone()
        unscanned[:, :, 1::2, :] = out[:, :, 1::2, :].flip(-1)
        return unscanned

    def forward(self, x, pe):
        """Args:
            x: (B, C, H, W) feature map.
            pe: (N, C) positional encoding for the current scale.
        Returns: (B, C, H, W) refined feature map.
        """
        if x.dtype == torch.float16:
            x = x.type(torch.float32)
        B, C, H, W = x.shape
        assert C == self.dim
        n_tokens = H * W

        # Horizontal serpentine traversal.
        seq_h, _, _ = self._serpentine_scan(x)
        seq_h = seq_h + pe[:n_tokens, :]
        out_h = self.mamba_h(self.norm_h(seq_h))

        # Vertical serpentine traversal: transpose so columns become rows.
        x_v = x.transpose(-1, -2)
        seq_v, Ht, Wt = self._serpentine_scan(x_v)
        seq_v = seq_v + pe[:n_tokens, :]
        out_v = self.mamba_v(self.norm_v(seq_v))

        # Un-scan and fuse the two traversals.
        out_h = self._serpentine_unscan(out_h, H, W)
        out_v = self._serpentine_unscan(out_v, Ht, Wt).transpose(-1, -2)
        return out_h + out_v
