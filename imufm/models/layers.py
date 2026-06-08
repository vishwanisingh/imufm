"""Spatio-temporal graph convolution layers (Section 3.3.1, Eq. 9).

A graph convolution block first mixes information across joints using the
normalized skeleton adjacency, then convolves along time. This mirrors the
ST-GCN formulation of Yan et al. (ref. [63]) adapted to IMU joint signals.

For input features ``X`` of shape ``(N, C, T, V)``::

    X_out = sum_k  Phi_k( X (Lambda_k^{-1/2} A_k Lambda_k^{-1/2}) )        # spatial
    X_out = TemporalConv_{Kt x 1}( X_out )                                 # temporal

With a single spatial partition (``Ks = 1``) the sum collapses to one term,
which is the configuration used by default here.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SpatialGraphConv(nn.Module):
    """1x1 conv over joints, weighted by the normalized adjacency."""

    def __init__(self, in_channels: int, out_channels: int, num_partitions: int = 1):
        super().__init__()
        self.num_partitions = num_partitions
        # one 1x1 conv producing all partitions at once
        self.conv = nn.Conv2d(in_channels, out_channels * num_partitions, kernel_size=1)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        # x: (N, C, T, V) ; adjacency: (Ks, V, V) or (V, V)
        if adjacency.dim() == 2:
            adjacency = adjacency.unsqueeze(0)
        x = self.conv(x)                                   # (N, out*Ks, T, V)
        N, KC, T, V = x.shape
        Ks = self.num_partitions
        x = x.view(N, Ks, KC // Ks, T, V)
        # aggregate neighbours: sum_k x_k @ A_k
        x = torch.einsum("nkctv,kvw->nctw", x, adjacency.to(x.dtype))
        return x.contiguous()


class STGCNBlock(nn.Module):
    """Spatial graph conv -> temporal conv, with BN/ReLU and a residual path."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        temporal_kernel: int = 9,
        stride: int = 1,
        num_partitions: int = 1,
        dropout: float = 0.0,
        residual: bool = True,
    ):
        super().__init__()
        pad = (temporal_kernel - 1) // 2

        self.spatial = SpatialGraphConv(in_channels, out_channels, num_partitions)
        self.spatial_bn = nn.BatchNorm2d(out_channels)

        self.temporal = nn.Sequential(
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=(temporal_kernel, 1),
                stride=(stride, 1),
                padding=(pad, 0),
            ),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout),
        )
        self.relu = nn.ReLU(inplace=True)

        if not residual:
            self.residual = None
        elif in_channels == out_channels and stride == 1:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        res = 0.0 if self.residual is None else self.residual(x)
        out = self.relu(self.spatial_bn(self.spatial(x, adjacency)))
        out = self.temporal(out)
        return self.relu(out + res)
