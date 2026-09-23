"""MOMENT adapter (AutonLab/MOMENT-1-large via the momentfm package).

Verified from HF/repo/tutorials:
  * MOMENTPipeline.from_pretrained(..., model_kwargs={'task_name':'embedding'})
    then model.init()
  * input is (B, n_channels, seq_len) with seq_len EXACTLY 512 (pad shorter,
    truncate longer) plus an input_mask (B, 512): 1=observed, 0=pad
  * embedding mode -> output.embeddings, d=1024 for MOMENT-1-large
  * channel-independent: handles all channels; can take raw pose or kinematics

By default we feed whatever the runner passes (kinematics, for parity with the
other models). Pose is a reasonable alternative since MOMENT normalizes per
channel internally.
"""
from __future__ import annotations

import numpy as np

from .base import ModelAdapter, resample_linear

SEQ_LEN = 512


def moment_prep(X: np.ndarray, native_rate: float, fill: str = "upsample"):
    """Canonical (N, L, C) -> (x_enc (N, C, 512), input_mask (N, 512)).

    fill='upsample': resample the clip to exactly 512 samples (5 s -> 102.4 Hz),
        filling MOMENT's full context; mask is all-ones. Note the extra samples
        are linear interpolation, not real >25 Hz content.
    fill='pad': keep native 50 Hz (250 real samples for a 5 s clip), zero-pad to
        512 and mark the padding via input_mask (MOMENT's intended short-series path).
    """
    n, L, C = X.shape
    if fill == "upsample":
        dst = native_rate * SEQ_LEN / L                    # 50 * 512/250 = 102.4
        Xr = resample_linear(X, native_rate, dst)          # (N, ~512, C)
        if Xr.shape[1] >= SEQ_LEN:
            Xr = Xr[:, :SEQ_LEN, :]
        else:
            Xr = np.concatenate(
                [Xr, np.zeros((n, SEQ_LEN - Xr.shape[1], C), Xr.dtype)], axis=1)
        return np.transpose(Xr, (0, 2, 1)).astype(np.float32), \
            np.ones((n, SEQ_LEN), dtype=np.float32)
    # fill == 'pad'
    x = np.transpose(X, (0, 2, 1)).astype(np.float32)
    mask = np.zeros((n, SEQ_LEN), dtype=np.float32)
    if L >= SEQ_LEN:
        x = x[:, :, :SEQ_LEN]
        mask[:] = 1.0
    else:
        x = np.concatenate([x, np.zeros((n, C, SEQ_LEN - L), np.float32)], axis=2)
        mask[:, :L] = 1.0
    return x, mask


class MomentAdapter(ModelAdapter):
    name = "moment"
    supports_zeroshot = False      # no text head -> frozen probe is the left regime
    supports_features = True
    supports_finetune = True

    def __init__(self, native_rate_hz, model_id="AutonLab/MOMENT-1-large",
                 device="cpu", fill="upsample", pretrained=True, **kw):
        super().__init__(native_rate_hz, **kw)
        self.model_id = model_id
        self.device = device
        self.fill = fill
        self.pretrained = pretrained
        self.is_scratch = not pretrained
        self.model = None

    def load(self):
        import copy, torch
        from momentfm import MOMENTPipeline
        # enable_gradient_checkpointing defaults to True in momentfm, trading
        # training speed for lower memory use. Construct with it off - most
        # eval paths (probe, ft_head_only, ft_last_block) never build a
        # backward graph through the bulk of the encoder and don't need it -
        # ft_full turns it back on per-call via _set_gradient_checkpointing,
        # since that's the one mode that backprops through every block and
        # OOMs a 32GB GPU without it.
        self.model = MOMENTPipeline.from_pretrained(
            self.model_id,
            model_kwargs={"task_name": "embedding",
                         "enable_gradient_checkpointing": False})
        self.model.init()
        if not self.pretrained:
            # keep architecture, randomise all weights
            def _rand_init(m):
                if hasattr(m, "reset_parameters"):
                    m.reset_parameters()
            self.model.apply(_rand_init)
            print("[moment] scratch init - weights randomised")
        self.model.eval().to(self.device)
        self._orig_state = copy.deepcopy(self.model.state_dict())

    def _top_parameters(self):
        """Last transformer encoder block for ft_last_block fine-tuning.

        MOMENT's encoder is a HuggingFace T5Stack, which stores its blocks in
        `.block` (a ModuleList), not `.layers` -- the old `.layers` lookup
        always raised AttributeError and silently fell back to the last
        top-level child module, which for task_name="embedding" is
        self.head = nn.Identity() (zero parameters). That made ft_last_block
        train nothing from the encoder, identical to ft_head_only.
        """
        try:
            enc_blocks = self.model.encoder.block
            if enc_blocks and len(enc_blocks) > 0:
                return enc_blocks[-1].parameters()
        except AttributeError:
            pass
        blocks = list(self.model.children())
        return blocks[-1].parameters() if blocks else self.model.parameters()

    def _set_gradient_checkpointing(self, enabled: bool):
        try:
            if enabled:
                self.model.encoder.gradient_checkpointing_enable()
            else:
                self.model.encoder.gradient_checkpointing_disable()
        except AttributeError:
            pass

    def _prep_numpy(self, X):
        x_enc, mask = moment_prep(X, self.native_rate_hz, self.fill)
        return (x_enc, mask)

    def _encode_tensor(self, xb, mb):
        out = self.model(x_enc=xb, input_mask=mb)
        emb = out.embeddings
        if emb.ndim == 3:
            emb = emb.mean(dim=1)
        return emb

    def extract_features(self, X: np.ndarray, batch_size=16) -> np.ndarray:
        import torch
        x_enc, mask = moment_prep(X, self.native_rate_hz, self.fill)
        feats = []
        with torch.no_grad():
            for i in range(0, len(x_enc), batch_size):
                xb = torch.from_numpy(x_enc[i:i + batch_size]).to(self.device)
                mb = torch.from_numpy(mask[i:i + batch_size]).to(self.device)
                out = self.model(x_enc=xb, input_mask=mb)
                emb = out.embeddings                       # (b, d) or (b, C, d)
                if emb.ndim == 3:                          # mean over channels
                    emb = emb.mean(dim=1)
                feats.append(emb.cpu().numpy())
        return np.concatenate(feats, 0)