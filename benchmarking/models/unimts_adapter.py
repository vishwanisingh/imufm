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
# 6-channel variant: accel_xyz + gyro_xyz per joint
HEAD6 = [0, 1, 2, 9, 10, 11]
LEFT6 = [3, 4, 5, 12, 13, 14]
RIGHT6 = [6, 7, 8, 15, 16, 17]
DEFAULT_MAP_6CH = [(13, HEAD6), (17, LEFT6), (21, RIGHT6)]

# 3-channel variant: accel_xyz only (for checkpoints trained without gyro)
HEAD3 = [0, 1, 2]
LEFT3 = [3, 4, 5]
RIGHT3 = [6, 7, 8]
DEFAULT_MAP_3CH = [(13, HEAD3), (17, LEFT3), (21, RIGHT3)]

DEFAULT_MAP = DEFAULT_MAP_6CH  # kept for backwards compatibility


def build_graph_input(X: np.ndarray, native_rate: float,
                      joint_map=DEFAULT_MAP_6CH,
                      in_channels: int = 6) -> np.ndarray:
    """X: (N, L, C>=18) canonical kinematics at native_rate.
    Returns (N, in_channels, TARGET_T, 22, 1) ready for ST_GCN_18."""
    Xr = resample_linear(X, native_rate, TARGET_RATE)        # (N, L', C)
    n, Lr, _ = Xr.shape
    if Lr >= TARGET_T:
        Xr = Xr[:, :TARGET_T, :]
    else:
        pad = np.zeros((n, TARGET_T - Lr, Xr.shape[2]), dtype=Xr.dtype)
        Xr = np.concatenate([Xr, pad], axis=1)
    out = np.zeros((n, in_channels, TARGET_T, N_JOINTS, 1), dtype=np.float32)
    for joint_id, ch_idx in joint_map:
        block = np.transpose(Xr[:, :, ch_idx], (0, 2, 1))   # (N, n_ch, T)
        out[:, :, :, joint_id, 0] = block
    return out


class UniMTSAdapter(ModelAdapter):
    name = "unimts"
    supports_zeroshot = True       # via the repo's CLIP text encoder
    supports_features = True
    supports_finetune = True

    def __init__(self, native_rate_hz, repo_dir, checkpoint,
                 joint_map=DEFAULT_MAP, device="cpu", pretrained=True, **kw):
        super().__init__(native_rate_hz, **kw)
        self.repo_dir = repo_dir
        self.checkpoint = checkpoint
        self.joint_map = joint_map
        self.device = device
        self.pretrained = pretrained
        self.is_scratch = not pretrained
        self.model = None

    def load(self):
        import copy, sys, torch
        sys.path.insert(0, self.repo_dir)
        from model import ST_GCN_18           # noqa: from cloned repo

        if self.pretrained:
            state = torch.load(self.checkpoint, map_location=self.device)
            sd = state.get("model_state_dict", state)
            enc = {k.replace("model.", "").removeprefix("acc."): v
                   for k, v in sd.items()
                   if "st_gcn" in k or "edge_importance" in k
                   or "data_bn" in k or k.startswith("A")}

            # Auto-detect in_channels from checkpoint's data_bn shape.
            # data_bn.weight has shape [in_channels * N_JOINTS].
            self._in_channels = 6  # default
            if "data_bn.weight" in enc:
                self._in_channels = int(enc["data_bn.weight"].shape[0]) // N_JOINTS
                print(f"[unimts] detected in_channels={self._in_channels} from checkpoint")

            self.model = ST_GCN_18(in_channels=self._in_channels)
            missing = self.model.load_state_dict(enc, strict=False)
            missing_named = [k for k in missing.missing_keys if "num_batches" not in k]
            print(f"[unimts] loaded encoder (non-strict, in_channels={self._in_channels})"
                  f"  missing={len(missing_named)} unexpected={len(missing.unexpected_keys)}")
        else:
            self._in_channels = 6
            self.model = ST_GCN_18(in_channels=6)
            print("[unimts] scratch init — random weights")

        self.model.eval().to(self.device)
        self._orig_state = copy.deepcopy(self.model.state_dict())

    def _top_parameters(self):
        """Last ST-GCN block for ft_last_block fine-tuning."""
        gcn_blocks = getattr(self.model, "st_gcn_networks", None)
        if gcn_blocks and len(gcn_blocks) > 0:
            return gcn_blocks[-1].parameters()
        blocks = list(self.model.children())
        return blocks[-1].parameters() if blocks else self.model.parameters()

    def _effective_joint_map(self):
        """Pick 3-ch or 6-ch joint map to match the loaded checkpoint."""
        in_ch = getattr(self, "_in_channels", 6)
        if in_ch == 3:
            return DEFAULT_MAP_3CH
        return self.joint_map

    def _build_graph(self, X):
        jmap = self._effective_joint_map()
        in_ch = getattr(self, "_in_channels", 6)
        return build_graph_input(X, self.native_rate_hz, jmap, in_channels=in_ch)

    def _prep_numpy(self, X):
        return (self._build_graph(X),)

    def _encode_tensor(self, xb):
        emb = self.model(xb)
        return emb.reshape(emb.size(0), -1)

    def extract_features(self, X: np.ndarray, batch_size=64) -> np.ndarray:
        import torch
        g = self._build_graph(X)
        feats = []
        with torch.no_grad():
            for i in range(0, len(g), batch_size):
                xb = torch.from_numpy(g[i:i + batch_size]).to(self.device)
                emb = self.model(xb)                 # (b, 512, 1, 1)
                feats.append(emb.reshape(emb.size(0), -1).cpu().numpy())
        return np.concatenate(feats, 0)