"""Common interface for every benchmarked model.

The benchmark only ever talks to a model through this contract, so adding a
new model = writing one subclass. Each adapter owns its own resampling and
reshaping (e.g. 50 Hz -> 30 Hz for ssl-wearables, channel->joint mapping for
UniMTS); the harness always hands it canonical (N, L, C) windows at the
native rate.
"""
from __future__ import annotations

import copy
from abc import ABC, abstractmethod

import numpy as np


class ModelAdapter(ABC):
    name: str = "base"
    # What the model can do, so the harness picks the right eval path.
    supports_zeroshot: bool = False     # e.g. UniMTS text alignment
    supports_features: bool = True      # frozen embedding extraction
    supports_finetune: bool = False
    is_scratch: bool = False            # True = random init; skip probe + few-shot
    plot_embeddings: bool = True        # False for non-learned features (e.g. handcrafted)

    def __init__(self, native_rate_hz: float, channel_names=None, **kwargs):
        self.native_rate_hz = native_rate_hz
        self.channel_names = channel_names
        self.cfg = kwargs

    @abstractmethod
    def load(self):
        """Download / instantiate weights. Called once before use."""

    @abstractmethod
    def extract_features(self, X: np.ndarray) -> np.ndarray:
        """X: (N, L, C) at native rate -> embeddings (N, D).

        The adapter is responsible for resampling/reshaping X to whatever the
        underlying model expects.
        """

    # -- optional capabilities; override when the model supports them --------

    def zero_shot(self, X: np.ndarray, label_texts: list[str]) -> np.ndarray:
        """Return predicted class indices for X given candidate label strings."""
        raise NotImplementedError(f"{self.name} has no zero-shot path")

    # -- fine-tune interface --------------------------------------------------
    # Adapters that support fine-tuning implement _prep_numpy + _encode_tensor.
    # fit_finetune / predict_proba / reset are generic and live here.

    def _prep_numpy(self, X: np.ndarray) -> tuple:
        """Preprocess canonical (N, L, C) -> tuple of numpy arrays for the model."""
        raise NotImplementedError(f"{self.name}: implement _prep_numpy for fine-tune")

    def _encode_tensor(self, *tensors) -> "torch.Tensor":
        """Forward pass through the encoder. Called with gradients enabled."""
        raise NotImplementedError(f"{self.name}: implement _encode_tensor for fine-tune")

    def _encoder_parameters(self):
        """Iterable of parameters to update during fine-tuning (default: all)."""
        return self.model.parameters()

    def _top_parameters(self):
        """Last child block of the encoder - override per adapter for ft_last."""
        blocks = list(self.model.children())
        return blocks[-1].parameters() if blocks else self.model.parameters()

    def _set_gradient_checkpointing(self, enabled: bool):
        """Override for adapters whose encoder supports it (no-op by default).

        Only matters for mode='full': head/last-block fine-tuning don't build
        a backward graph through the frozen bulk of the encoder regardless
        (autograd skips it once nothing upstream needs a gradient), so
        checkpointing would just add recompute cost with no memory benefit.
        """
        pass

    def fit_finetune(self, X: np.ndarray, y: np.ndarray,
                     seed: int = 42, n_epochs: int = 20,
                     lr: float = 1e-4, batch_size: int = 32,
                     epoch_log_fn=None, X_val=None, y_val=None,
                     mode: str = "full", patience: int | None = None):
        """Reset to pretrained weights, attach a linear head, train end-to-end.

        mode: 'full' = all encoder params, 'last' = last block only, 'head' = head only.
        patience: stop early after this many epochs with no val-metric improvement
            (only takes effect when X_val/y_val are given; otherwise runs n_epochs).
        """
        if not hasattr(self, "_orig_state"):
            raise RuntimeError(f"{self.name}.load() must be called before fit_finetune()")
        inputs = self._prep_numpy(X)
        inputs_val = self._prep_numpy(X_val) if X_val is not None else None
        y_val_np = np.asarray(y_val, dtype=np.int64) if y_val is not None else None
        self.model.load_state_dict(self._orig_state)
        self.model.train()
        # Always restore requires_grad before applying mode-specific freezing.
        for p in self._encoder_parameters():
            p.requires_grad_(True)
        if mode == "full":
            enc_params = list(self._encoder_parameters())
        elif mode == "last":
            # Freeze the full encoder, then selectively unfreeze the last block.
            for p in self._encoder_parameters():
                p.requires_grad_(False)
            enc_params = list(self._top_parameters())
            for p in enc_params:
                p.requires_grad_(True)
        elif mode == "head":
            # Keep encoder completely frozen; only the linear head trains.
            for p in self._encoder_parameters():
                p.requires_grad_(False)
            enc_params = []
        else:
            raise ValueError(f"Unknown finetune mode: {mode!r}")
        # Only 'full' backprops through the whole encoder, so only 'full'
        # benefits from trading recompute for the activation memory of every
        # block - head/last already skip that graph via requires_grad.
        self._set_gradient_checkpointing(mode == "full")
        try:
            self._head, self._classes = _ft_loop(
                enc_params, self._encode_tensor, inputs,
                np.asarray(y, dtype=np.int64), n_epochs, lr, batch_size, seed, self.device,
                epoch_log_fn=epoch_log_fn,
                inputs_val=inputs_val, y_val=y_val_np, patience=patience,
            )
        finally:
            self._set_gradient_checkpointing(False)
        # Restore requires_grad so subsequent calls (probe / next ft variant) work.
        for p in self._encoder_parameters():
            p.requires_grad_(True)
        self.model.eval()

    def predict_proba(self, X: np.ndarray, batch_size: int = 32) -> np.ndarray:
        """Return class probabilities (N, n_classes) using the fine-tuned model."""
        if not hasattr(self, "_head"):
            raise RuntimeError("fit_finetune() must be called before predict_proba()")
        import torch
        import torch.nn.functional as F
        inputs = self._prep_numpy(X)
        probs = []
        with torch.no_grad():
            for i in range(0, len(inputs[0]), batch_size):
                tb = tuple(torch.from_numpy(a[i:i + batch_size]).to(self.device)
                           for a in inputs)
                emb = self._encode_tensor(*tb)
                probs.append(F.softmax(self._head(emb), dim=-1).cpu().numpy())
        return np.concatenate(probs, 0)

    def reset(self):
        """Restore pretrained weights and drop any fine-tuned head."""
        if hasattr(self, "_orig_state"):
            self.model.load_state_dict(self._orig_state)
            self.model.eval()
        if hasattr(self, "_head"):
            del self._head
        if hasattr(self, "_classes"):
            del self._classes

    # -- legacy alias ---------------------------------------------------------
    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(1)


# ---------------------------------------------------------------------------

def _ft_loop(encoder_params, encode_fn, inputs, y,
             n_epochs, lr, batch_size, seed, device,
             epoch_log_fn=None, inputs_val=None, y_val=None, patience=None):
    """Train a linear head end-to-end with the encoder.

    encoder_params: iterable of nn.Parameter (from the encoder to fine-tune)
    encode_fn:      callable(*batch_tensors) -> (B, D) embedding tensor
    inputs:         tuple of numpy arrays (one per arg to encode_fn)
    y:              int64 label array
    inputs_val/y_val: optional held-out data; enables per-epoch val metrics
    patience:       stop after this many epochs with no val-metric improvement
        (requires inputs_val/y_val; a full ft_full run on a large encoder can
        otherwise burn its entire epoch budget well past convergence)
    Returns:        trained nn.Linear head (on device, in eval mode)
    """
    import torch
    import torch.nn as nn

    # Remap arbitrary label values (e.g. task ids 1..6) to contiguous 0..n_cls-1
    # indices - CrossEntropyLoss/bincount both assume 0-indexed class ids, which
    # breaks for any label space that isn't already 0/1 (e.g. task_recognition).
    classes = np.unique(y)
    n_cls = len(classes)
    y_idx = np.searchsorted(classes, y)
    counts = np.bincount(y_idx, minlength=n_cls).clip(1)
    cw = torch.tensor(len(y) / (n_cls * counts), dtype=torch.float32, device=device)

    with torch.no_grad():
        sample = tuple(torch.from_numpy(a[:1]).to(device) for a in inputs)
        d = int(encode_fn(*sample).shape[-1])

    torch.manual_seed(seed)
    head = nn.Linear(d, n_cls).to(device)
    nn.init.xavier_uniform_(head.weight)
    nn.init.zeros_(head.bias)

    opt = torch.optim.AdamW(list(encoder_params) + list(head.parameters()), lr=lr)
    loss_fn = nn.CrossEntropyLoss(weight=cw)

    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    val_idx = np.arange(len(y_val)) if y_val is not None else None
    y_val_idx = np.searchsorted(classes, y_val) if y_val is not None else None
    best_val_loss = float("inf")
    best_val_metric = -float("inf")  # for val_auc (higher = better)
    best_state = None                # saved head state at best epoch
    epochs_since_improve = 0

    head.train()
    for ep in range(n_epochs):
        rng.shuffle(idx)
        ep_loss = 0.0
        n_batches = 0
        for s in range(0, len(idx), batch_size):
            bi = idx[s:s + batch_size]
            tb = tuple(torch.from_numpy(a[bi]).to(device) for a in inputs)
            yb = torch.from_numpy(y_idx[bi]).to(device)
            emb = encode_fn(*tb)
            opt.zero_grad()
            loss = loss_fn(head(emb), yb)
            loss.backward()
            opt.step()
            ep_loss += loss.item()
            n_batches += 1
        avg_train = ep_loss / n_batches
        metrics = {"train_loss": avg_train}

        if inputs_val is not None and y_val is not None:
            head.eval()
            val_loss_sum = 0.0
            val_n_batches = 0
            all_probs = []
            with torch.no_grad():
                for s in range(0, len(val_idx), batch_size):
                    bi = val_idx[s:s + batch_size]
                    tb_v = tuple(torch.from_numpy(a[bi]).to(device) for a in inputs_val)
                    yb_v = torch.from_numpy(y_val_idx[bi]).to(device)
                    emb_v = encode_fn(*tb_v)
                    logits = head(emb_v)
                    val_loss_sum += loss_fn(logits, yb_v).item()
                    val_n_batches += 1
                    all_probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
            avg_val = val_loss_sum / val_n_batches
            metrics["val_loss"] = round(avg_val, 4)
            all_probs_np = np.concatenate(all_probs)
            val_auc = None
            try:
                from sklearn.metrics import roc_auc_score as _rauc
                if len(np.unique(y_val_idx)) >= 2:
                    val_auc = round(float(_rauc(y_val_idx, all_probs_np[:, 1])), 4)
                    metrics["val_auc"] = val_auc
            except (ValueError, ImportError):
                pass
            # Save best checkpoint: prefer highest val_auc, fall back to lowest val_loss
            if val_auc is not None:
                is_best = val_auc > best_val_metric
                if is_best:
                    best_val_metric = val_auc
                    best_state = {k: v.clone() for k, v in head.state_dict().items()}
            else:
                is_best = avg_val < best_val_loss
                if is_best:
                    best_val_loss = avg_val
                    best_state = {k: v.clone() for k, v in head.state_dict().items()}
            metrics["is_best"] = is_best
            epochs_since_improve = 0 if is_best else epochs_since_improve + 1
            head.train()

        val_str = (
            f"  val_loss={metrics['val_loss']:.4f}"
            + (f"  val_auc={metrics['val_auc']:.3f}" if "val_auc" in metrics else "")
            if "val_loss" in metrics else ""
        )
        print(f"    epoch {ep+1:>2d}/{n_epochs}  loss={avg_train:.4f}{val_str}")
        if epoch_log_fn is not None:
            epoch_log_fn(ep, metrics)
        if (patience is not None and inputs_val is not None and y_val is not None
                and epochs_since_improve >= patience and ep + 1 < n_epochs):
            print(f"    early stop: no val improvement in {patience} epochs")
            break

    # Restore best-epoch checkpoint so OOF predictions reflect the best epoch,
    # not the potentially over-fit final epoch.
    if best_state is not None:
        head.load_state_dict(best_state)

    head.eval()
    return head, classes


def resample_linear(X: np.ndarray, src_hz: float, dst_hz: float) -> np.ndarray:
    """Vectorized per-channel linear resample of (N, L, C) along the time axis.

    src_t/dst_t (both evenly-spaced linspace(0, 1, .)) are identical for every
    window and channel, so the interpolation weights can be computed once and
    applied to the whole (N, L, C) array in one shot. This used to be a
    per-window, per-channel Python loop calling np.interp - negligible for a
    handful of windows, but called on every fold's train/val/test split across
    every fine-tune regime/variant it adds up to millions of calls for a
    combo the size of "all", which dominated wall-clock time far more than
    the actual model compute.
    """
    if abs(src_hz - dst_hz) < 1e-6:
        return X
    n, L, c = X.shape
    new_L = max(1, int(round(L * dst_hz / src_hz)))
    if L == 1 or new_L == 1:
        # Degenerate case np.interp still handles but the index math below
        # (which divides by L-1/new_L-1) doesn't.
        out = np.empty((n, new_L, c), dtype=X.dtype)
        src_t = np.linspace(0.0, 1.0, L)
        dst_t = np.linspace(0.0, 1.0, new_L)
        for i in range(n):
            for ch in range(c):
                out[i, :, ch] = np.interp(dst_t, src_t, X[i, :, ch])
        return out
    # Position of each destination sample in source-index units, then the
    # two neighboring source indices and the blend weight between them -
    # exactly what np.interp does per-call, computed once for all (N, C).
    pos = np.linspace(0.0, 1.0, new_L) * (L - 1)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, L - 1)
    frac = (pos - lo).astype(X.dtype)
    return (X[:, lo, :] * (1.0 - frac)[None, :, None]
            + X[:, hi, :] * frac[None, :, None]).astype(X.dtype)
