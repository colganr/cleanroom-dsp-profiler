"""
Cross-Platform Offline WAV-Pair & Hardware Re-Amping Backend (Windows / macOS / Linux).

Supports both mono and true-stereo `(input_wav, output_wav)` capture pairs with automatic
cross-correlation lag alignment so users on ANY OS can profile ANY VST3/CLAP/AAX plugin or
hardware rig rendered in any DAW.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
from ..stimulus import SR_DEFAULT, load_wav_stereo
from .base import ParamInfo, TargetBackend


class WavPairBackend(TargetBackend):
    """Wraps a pre-recorded mono or stereo `(input_wav, output_wav)` capture pair with lag alignment."""

    def __init__(self, input_wav: str | Path, output_wav: str | Path, max_lag: int = 4096):
        self.x_l, self.x_r, sr_in = load_wav_stereo(input_wav)
        self.y_raw_l, self.y_raw_r, sr_out = load_wav_stereo(output_wav)
        if sr_in != sr_out:
            raise ValueError(f"Sample rate mismatch: input={sr_in} Hz vs output={sr_out} Hz")
        self.sr = sr_in
        self.x_in = self.x_l
        self.y_raw = self.y_raw_l
        self.lag = self._estimate_lag(self.x_l, self.y_raw_l, max_lag=max_lag)
        self.y_aligned_l = self._apply_lag(self.y_raw_l, self.lag, len(self.x_l))
        self.y_aligned_r = self._apply_lag(self.y_raw_r, self.lag, len(self.x_r))
        self.y_aligned = self.y_aligned_l

    @staticmethod
    def _estimate_lag(x: np.ndarray, y: np.ndarray, max_lag: int = 4096) -> int:
        n = min(len(x), len(y), 2 * SR_DEFAULT)
        if n < 256:
            return 0
        nfft = 1 << (2 * n - 1).bit_length()
        X = np.fft.rfft(x[:n].astype(np.float64), nfft)
        Y = np.fft.rfft(y[:n].astype(np.float64), nfft)
        corr = np.fft.irfft(Y * np.conj(X), nfft)
        search = min(max_lag, n // 2)
        pos_corr = np.abs(corr[:search])
        return int(np.argmax(pos_corr))

    @staticmethod
    def _apply_lag(y: np.ndarray, lag: int, target_len: int) -> np.ndarray:
        out = np.zeros(target_len, dtype=np.float32)
        if lag >= 0:
            avail = min(target_len, max(0, len(y) - lag))
            if avail > 0:
                out[:avail] = y[lag : lag + avail]
        else:
            shift = -lag
            avail = min(target_len - shift, len(y))
            if avail > 0:
                out[shift : shift + avail] = y[:avail]
        return out

    def list_parameters(self) -> list[ParamInfo]:
        return []

    def set_param(self, pid: int, value: float) -> None:
        pass

    def get_param(self, pid: int) -> float:
        return 0.0

    def render_mono(self, x_in: np.ndarray) -> np.ndarray:
        n = min(len(x_in), len(self.y_aligned_l))
        out = np.zeros(len(x_in), dtype=np.float32)
        out[:n] = self.y_aligned_l[:n]
        return out

    def render_stereo(
        self,
        x_l: np.ndarray,
        x_r: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        n_req = len(x_l)
        n = min(n_req, len(self.y_aligned_l), len(self.y_aligned_r))
        ol = np.zeros(n_req, dtype=np.float32)
        or_ = np.zeros(n_req, dtype=np.float32)
        ol[:n] = self.y_aligned_l[:n]
        or_[:n] = self.y_aligned_r[:n]
        return ol, or_
