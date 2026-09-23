"""BioBankSSL adapter (OxWearables/ssl-wearables).

Verified from the repo: models load via torch.hub, input is (N, 3, L) accel
xyz at 30 Hz (harnet5=150, harnet10=300, harnet30=900). The model is a
feature_extractor (SSL-pretrained) + an untrained classifier head; we use the
feature_extractor output as the embedding and let the unified probe handle
classification.                                                                                                              lies (see repo).

Only 3 accel channels from one tracker are used (the model is single-device).
"""
from __future__ import annotations

import numpy as np

from .base import ModelAdapter, resample_linear

TARGET_RATE = 30.0
WINDOWS = {"harnet5": 150, "harnet10": 300, "harnet30": 900}

# accel channel indices in canonical group-major X = [accel(h,l,r)|angvel...]
TRACKER_ACCEL = {"head": [0, 1, 2], "left": [3, 4, 5], "right": [6, 7, 8]}


class SSLWearablesAdapter(ModelAdapter):
    name = "sslwearables"
    supports_zeroshot = False      # no text head -> frozen probe is the left regime
    supports_features = True
    supports_finetune = True

    def __init__(self, native_rate_hz, variant="harnet5", tracker="left",
                 device="cpu", pretrained=True, **kw):
        super().__init__(native_rate_hz, **kw)
        self.variant = variant
        self.tracker = tracker
        self.device = device
        self.pretrained = pretrained
        self.is_scratch = not pretrained
        self.model = None

    def load(self):
        import copy, torch
        self.model = torch.hub.load("OxWearables/ssl-wearables", self.variant,
                                    class_num=5, pretrained=self.pretrained)
        self.model.eval().to(self.device)
        self._orig_state = copy.deepcopy(self.model.state_dict())

    def _top_parameters(self):
        """Last block of the feature extractor for freeze-trunk fine-tuning."""
        enc = getattr(self.model, "feature_extractor", self.model)
        blocks = list(enc.children())
        return blocks[-1].parameters() if blocks else enc.parameters()

    def _prep(self, X: np.ndarray) -> np.ndarray:
        """Canonical (N, L, C) -> (N, 3, target_len) accel @30Hz, one tracker."""
        acc = X[:, :, TRACKER_ACCEL[self.tracker]]        # (N, L, 3)
        acc = resample_linear(acc, self.native_rate_hz, TARGET_RATE)
        target = WINDOWS[self.variant]
        n, Lr, _ = acc.shape
        if Lr >= target:
            acc = acc[:, :target, :]
        else:
            pad = np.zeros((n, target - Lr, 3), dtype=acc.dtype)
            acc = np.concatenate([acc, pad], axis=1)
        return np.transpose(acc, (0, 2, 1))               # (N, 3, target)

    def _prep_numpy(self, X):
        return (self._prep(X),)

    def _encode_tensor(self, xb):
        extractor = getattr(self.model, "feature_extractor", self.model)
        f = extractor(xb.float())
        return f.reshape(f.size(0), -1)

    def _encoder_parameters(self):
        enc = getattr(self.model, "feature_extractor", self.model)
        return enc.parameters()

    def extract_features(self, X: np.ndarray, batch_size=64) -> np.ndarray:
        import torch
        arr = self._prep(X)
        # grab the SSL feature_extractor output, not the classifier logits
        extractor = getattr(self.model, "feature_extractor", None)
        feats = []
        with torch.no_grad():
            for i in range(0, len(arr), batch_size):
                xb = torch.from_numpy(arr[i:i + batch_size]).float().to(self.device)
                f = extractor(xb) if extractor is not None else self.model(xb)
                feats.append(f.reshape(f.size(0), -1).cpu().numpy())
        return np.concatenate(feats, 0)