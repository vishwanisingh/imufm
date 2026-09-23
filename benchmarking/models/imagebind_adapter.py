"""ImageBind adapter (facebookresearch/ImageBind).

Verified from repo/paper/issue #66:
  * IMU input is a (B, 6, 2000) tensor = accel xyz + gyro xyz; the encoder
    REQUIRES exactly 2000 timesteps (5 s clip in the original Ego4D setup).
  * embeddings = model({ModalityType.IMU: x})[ModalityType.IMU]  -> (B, 1024)
  * weights via imagebind_  model.imagebind_huge(pretrained=True)
  * licence: CC-BY-NC 4.0 (non-commercial) -- fine for research, note for use.

Single-device encoder, so one tracker (default right hand) -> 6 channels.
Trained on head-mounted Ego4D IMU, so hand-tracker pose-derived kinematics
are out-of-distribution: expect this to be a weak baseline.
"""
from __future__ import annotations

import numpy as np

from .base import ModelAdapter, resample_linear

IMU_TIMESTEPS = 2000
# canonical group-major X = [accel(h,l,r) | angvel(h,l,r)]; 6ch = accel+gyro
TRACKER6 = {"head": [0, 1, 2, 9, 10, 11],
            "left": [3, 4, 5, 12, 13, 14],
            "right": [6, 7, 8, 15, 16, 17]}


def imagebind_prep(X: np.ndarray, native_rate: float, tracker: str = "right",
                   normalize: bool = True) -> np.ndarray:
    """Canonical (N, L, C) -> (N, 6, 2000) for ImageBind's IMU encoder."""
    sig = X[:, :, TRACKER6[tracker]]                      # (N, L, 6)
    # resample so the time axis is exactly IMU_TIMESTEPS
    dst_rate = native_rate * IMU_TIMESTEPS / sig.shape[1]
    sig = resample_linear(sig, native_rate, dst_rate)     # (N, ~2000, 6)
    if sig.shape[1] >= IMU_TIMESTEPS:
        sig = sig[:, :IMU_TIMESTEPS, :]
    else:
        pad = np.zeros((sig.shape[0], IMU_TIMESTEPS - sig.shape[1], 6), sig.dtype)
        sig = np.concatenate([sig, pad], axis=1)
    out = np.transpose(sig, (0, 2, 1))                    # (N, 6, 2000)
    if normalize:                                         # per-channel z-score
        mu = out.mean(axis=2, keepdims=True)
        sd = out.std(axis=2, keepdims=True) + 1e-8
        out = (out - mu) / sd
    return out.astype(np.float32)


class ImageBindAdapter(ModelAdapter):
    name = "imagebind"
    supports_zeroshot = True       # text branch (task-ID diagnostic only)
    supports_features = True
    supports_finetune = True

    def __init__(self, native_rate_hz, tracker="right", device="cpu",
                 pretrained=True, **kw):
        super().__init__(native_rate_hz, **kw)
        self.tracker = tracker
        self.device = device
        self.pretrained = pretrained
        self.is_scratch = not pretrained
        self.model = None
        self._MT = None

    def load(self):
        import copy, torch
        from imagebind.models import imagebind_model
        from imagebind.models.imagebind_model import ModalityType
        self._MT = ModalityType
        self.model = imagebind_model.imagebind_huge(pretrained=self.pretrained)
        if not self.pretrained:
            print("[imagebind] scratch init - random weights")
        self.model.eval().to(self.device)
        self._orig_state = copy.deepcopy(self.model.state_dict())

    def _top_parameters(self):
        """Last transformer block of the IMU modality trunk for ft_last_block.

        The IMU trunk is a SimpleTransformer whose direct children are
        [pre_transformer_layer, blocks (the actual transformer stack),
        post_transformer_layer] -- the first and last are zero-parameter
        norm/reshape wrappers (Sequential/EinOpsRearrange). Taking
        children()[-1] as if it were a flat block list silently grabbed the
        zero-param post_transformer_layer, so ft_last_block trained nothing
        beyond the head -- identical to ft_head_only. Pick the child with
        the most parameters (the real block stack) and take *its* last
        block instead.
        """
        try:
            # ImageBind stores per-modality trunks; IMU key is ModalityType.IMU
            imu_trunk = self.model.modality_trunks[self._MT.IMU]
            children = list(imu_trunk.children())
            if children:
                block_stack = max(children,
                                  key=lambda c: sum(p.numel() for p in c.parameters()))
                sub_blocks = list(block_stack.children())
                if sub_blocks:
                    return sub_blocks[-1].parameters()
                return block_stack.parameters()
        except (AttributeError, KeyError, TypeError):
            pass
        blocks = list(self.model.children())
        return blocks[-1].parameters() if blocks else self.model.parameters()

    def _prep_numpy(self, X):
        return (imagebind_prep(X, self.native_rate_hz, self.tracker),)

    def _encode_tensor(self, xb):
        return self.model({self._MT.IMU: xb})[self._MT.IMU]

    def extract_features(self, X: np.ndarray, batch_size=32) -> np.ndarray:
        import torch
        arr = imagebind_prep(X, self.native_rate_hz, self.tracker)
        feats = []
        with torch.no_grad():
            for i in range(0, len(arr), batch_size):
                xb = torch.from_numpy(arr[i:i + batch_size]).to(self.device)
                emb = self.model({self._MT.IMU: xb})[self._MT.IMU]   # (b, 1024)
                feats.append(emb.cpu().numpy())
        return np.concatenate(feats, 0)