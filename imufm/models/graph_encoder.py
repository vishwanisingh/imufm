"""Graph encoder for motion time series (Section 3.3.1).

Stacks several ST-GCN blocks over the SMPL skeleton graph and finishes with
graph average pooling across both the spatial (joint) and temporal axes, then a
linear projection into the shared embedding space (Section 3.3, Fig. 2).

The paper reports a compact encoder (~4.94M parameters, Appendix A.5); the
channel schedule below keeps the model in that ballpark while remaining
configurable.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..data.skeleton import normalized_adjacency, NUM_JOINTS
from .layers import STGCNBlock


class GraphEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 6,
        embed_dim: int = 512,
        channels: tuple[int, ...] = (64, 64, 128, 128, 256),
        temporal_kernel: int = 9,
        adjacency_alpha: float = 1e-3,
        dropout: float = 0.1,
    ):
        super().__init__()
        # fixed, normalized skeleton adjacency (Eq. 9), registered as a buffer
        A = normalized_adjacency(alpha=adjacency_alpha)            # (V, V)
        self.register_buffer("adjacency", A.unsqueeze(0))         # (1, V, V)

        self.input_bn = nn.BatchNorm1d(in_channels * NUM_JOINTS)

        blocks = []
        c_in = in_channels
        for i, c_out in enumerate(channels):
            # halve the temporal resolution at the deeper blocks
            stride = 2 if i in (2, 4) else 1
            blocks.append(
                STGCNBlock(
                    c_in,
                    c_out,
                    temporal_kernel=temporal_kernel,
                    stride=stride,
                    dropout=dropout,
                    residual=(i > 0),
                )
            )
            c_in = c_out
        self.blocks = nn.ModuleList(blocks)

        self.head = nn.Linear(channels[-1], embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode ``(N, C, T, V)`` IMU graphs into ``(N, embed_dim)``."""
        N, C, T, V = x.shape
        x = x.permute(0, 1, 3, 2).reshape(N, C * V, T)
        x = self.input_bn(x)
        x = x.reshape(N, C, V, T).permute(0, 1, 3, 2).contiguous()   # (N,C,T,V)

        for block in self.blocks:
            x = block(x, self.adjacency)

        # graph average pooling over time and joints (Section 3.3.1)
        x = x.mean(dim=(2, 3))                                       # (N, channels[-1])
        return self.head(x)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
