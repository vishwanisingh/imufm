"""UniMTS adapter (grounded in xiyuanzh/UniMTS model.py).

Integration: clone the repo as a submodule so we can import its encoder:
    benchmarking/external/UniMTS/   (git clone https://github.com/xiyuanzh/UniMTS)
    download UniMTS.pth from HF xiyuanz/UniMTS into that folder.

Verified facts from model.py / README:
  * encoder = ST_GCN_18(in_channels=6); 6 channels/joint = (acc_xyz, gyro_xyz)
  * skeleton has 22 joints; real sensors are scattered in, others zero-filled
  * forward(x) with x:(N, 6, T, V=22, M=1) -> embedding (N, 512, 1, 1)
  * accel normalized to m/s^2; first 10 s used; internal rate 20 Hz
  * graph tree -> head = joint 13, wrists = joints 17 and 21
    (confirm left/right against the repo's joint_assignment.png)

The graph-input builder below is pure numpy and unit-tested without torch.
"""
from __future__ import annotations

import numpy as np

from .base import ModelAdapter, resample_linear

N_JOINTS = 22
TARGET_RATE = 20.0
TARGET_SECONDS = 5.0
TARGET_T = int(TARGET_RATE * TARGET_SECONDS)   # 100

# Channel indices into our canonical group-major X = [accel(h,l,r) | angvel(h,l,r)]
# Each joint needs 6 channels in (acc_xyz, gyro_xyz) order.
HEAD6 = [0, 1, 2, 9, 10, 11]
LEFT6 = [3, 4, 5, 12, 13, 14]
RIGHT6 = [6, 7, 8, 15, 16, 17]
# (joint_id, channel_indices) — head, left wrist, right wrist
DEFAULT_MAP = [(13, HEAD6), (17, LEFT6), (21, RIGHT6)]


def build_graph_input(X: np.ndarray, native_rate: float,
                      joint_map=DEFAULT_MAP) -> np.ndarray:
    """X: (N, L, C>=18) canonical kinematics at native_rate.
    Returns (N, 6, TARGET_T, 22, 1) ready for ST_GCN_18, with the real joints
    placed and all others zero (the inference masking scheme)."""
    Xr = resample_linear(X, native_rate, TARGET_RATE)        # (N, L', C)
    n, Lr, _ = Xr.shape
    # fix temporal length to exactly TARGET_T (first 10 s; pad if short)
    if Lr >= TARGET_T:
        Xr = Xr[:, :TARGET_T, :]
    else:
        pad = np.zeros((n, TARGET_T - Lr, Xr.shape[2]), dtype=Xr.dtype)
        Xr = np.concatenate([Xr, pad], axis=1)
    out = np.zeros((n, 6, TARGET_T, N_JOINTS, 1), dtype=np.float32)
    for joint_id, ch6 in joint_map:
        # X[:, :, ch6] -> (N, T, 6) ; move to (N, 6, T)
        block = np.transpose(Xr[:, :, ch6], (0, 2, 1))
        out[:, :, :, joint_id, 0] = block
    return out


class UniMTSAdapter(ModelAdapter):
    name = "unimts"
    supports_zeroshot = True       # via the repo's CLIP text encoder
    supports_features = True
    supports_finetune = True

    def __init__(self, native_rate_hz, repo_dir, checkpoint,
                 joint_map=DEFAULT_MAP, device="cpu", **kw):
        super().__init__(native_rate_hz, **kw)
        self.repo_dir = repo_dir
        self.checkpoint = checkpoint
        self.joint_map = joint_map
        self.device = device
        self.model = None

    def load(self):
        import copy, sys, torch
        sys.path.insert(0, self.repo_dir)
        from model import ST_GCN_18           # noqa: from cloned repo
        self.model = ST_GCN_18(in_channels=6)
        state = torch.load(self.checkpoint, map_location=self.device)
        sd = state.get("model_state_dict", state)
        # keep only graph-encoder weights (drop text encoder / projections)
        enc = {k.replace("model.", ""): v for k, v in sd.items()
               if "st_gcn" in k or "edge_importance" in k
               or "data_bn" in k or k.startswith("A")}
        missing = self.model.load_state_dict(enc, strict=False)
        print(f"[unimts] loaded encoder (non-strict): {missing}")
        self.model.eval().to(self.device)
        self._orig_state = copy.deepcopy(self.model.state_dict())

    def _prep_numpy(self, X):
        return (build_graph_input(X, self.native_rate_hz, self.joint_map),)

    def _encode_tensor(self, xb):
        emb = self.model(xb)
        return emb.reshape(emb.size(0), -1)

    def extract_features(self, X: np.ndarray, batch_size=64) -> np.ndarray:
        import torch
        g = build_graph_input(X, self.native_rate_hz, self.joint_map)
        feats = []
        with torch.no_grad():
            for i in range(0, len(g), batch_size):
                xb = torch.from_numpy(g[i:i + batch_size]).to(self.device)
                emb = self.model(xb)                 # (b, 512, 1, 1)
                feats.append(emb.reshape(emb.size(0), -1).cpu().numpy())
        return np.concatenate(feats, 0)