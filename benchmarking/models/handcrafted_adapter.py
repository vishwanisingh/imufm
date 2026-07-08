"""Hand-crafted feature baseline.

Computes per-channel time-domain and frequency-domain statistics from raw
windows, then hands the feature matrix to the standard LR probe — no neural
network, no pretraining. Serves as a classical ML baseline to show how much
learned representations add over tried-and-tested engineered features.

Features per channel (18 total × n_channels):
  Time-domain : mean, std, min, max, median, p25, p75, IQR, RMS,
                zero-crossing rate, mean-abs-deviation, skewness, kurtosis
  Freq-domain : dominant frequency, spectral entropy,
                power in [0-1 Hz], [1-3 Hz], [3+ Hz]
"""
from __future__ import annotations

import numpy as np

from .base import ModelAdapter


def _channel_features(x: np.ndarray, fs: float) -> np.ndarray:
    """x: (L,) signal -> (18,) feature vector."""
    L = len(x)

    # --- time domain ---
    mean   = x.mean()
    std    = x.std()
    xmin   = x.min()
    xmax   = x.max()
    med    = np.median(x)
    p25    = np.percentile(x, 25)
    p75    = np.percentile(x, 75)
    iqr    = p75 - p25
    rms    = np.sqrt(np.mean(x ** 2))
    zcr    = ((x[:-1] * x[1:]) < 0).sum() / max(L - 1, 1)
    mad    = np.mean(np.abs(x - mean))
    # skewness and kurtosis (standardised, avoid div-by-zero)
    if std < 1e-10:
        skew = 0.0
        kurt = 0.0
    else:
        skew = float(np.mean(((x - mean) / std) ** 3))
        kurt = float(np.mean(((x - mean) / std) ** 4)) - 3.0

    # --- frequency domain ---
    fft_mag = np.abs(np.fft.rfft(x, n=L))
    freqs   = np.fft.rfftfreq(L, d=1.0 / fs)
    fft_mag[0] = 0.0                          # drop DC
    total_power = fft_mag.sum() + 1e-10
    dom_freq    = freqs[fft_mag.argmax()]
    # spectral entropy
    p_norm = fft_mag / total_power
    p_norm = np.where(p_norm > 0, p_norm, 1e-12)
    sp_ent = -float(np.sum(p_norm * np.log(p_norm)))
    # band powers
    pw_lo  = fft_mag[(freqs >= 0) & (freqs < 1)].sum() / total_power
    pw_mid = fft_mag[(freqs >= 1) & (freqs < 3)].sum() / total_power
    pw_hi  = fft_mag[freqs >= 3].sum() / total_power

    return np.array([
        mean, std, xmin, xmax, med, p25, p75, iqr, rms,
        zcr, mad, skew, kurt,
        dom_freq, sp_ent, pw_lo, pw_mid, pw_hi,
    ], dtype=np.float32)


def compute_features(X: np.ndarray, fs: float) -> np.ndarray:
    """X: (N, L, C) -> (N, 18*C) feature matrix."""
    N, L, C = X.shape
    out = np.empty((N, 18 * C), dtype=np.float32)
    for i in range(N):
        for c in range(C):
            out[i, c * 18:(c + 1) * 18] = _channel_features(X[i, :, c], fs)
    return out


class HandcraftedAdapter(ModelAdapter):
    """Classical feature engineering baseline — no neural network."""
    name = "handcrafted"
    supports_zeroshot = False
    supports_features = True
    supports_finetune = False   # no encoder to fine-tune
    plot_embeddings = False     # fixed hand-engineered stats, not a learned representation

    def __init__(self, native_rate_hz, **kw):
        super().__init__(native_rate_hz, **kw)

    def load(self):
        pass   # nothing to load

    def extract_features(self, X: np.ndarray, batch_size=None) -> np.ndarray:
        return compute_features(X, self.native_rate_hz)
