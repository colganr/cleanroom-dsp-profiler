"""
Strictly Held-Out Null-Test Verification, Multi-Resolution STFT & Scorecard Engine.

Computes unbiased verification metrics on strictly held-out audio segments:
  - Cross-correlation lag alignment (samples)
  - Waveform Correlation (%)
  - Raw Error-to-Signal Ratio (ESR dB)
  - Scale-Invariant ESR (dB) & optimal gain scalar
  - Output RMS Delta (dB)
  - Mean Spectral Error across 80 Hz - 6 kHz (dB)
  - Multi-Resolution STFT (`MR-STFT`) log-magnitude error across `[256, 512, 1024, 2048]` (dB)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import numpy as np


@dataclass(frozen=True)
class VerificationMetrics:
    label: str
    lag_samples: int
    corr_pct: float
    esr_raw_db: float
    esr_scaled_db: float
    scale_factor: float
    rms_delta_db: float
    spec_err_db: float
    mr_stft_db: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def compute_mr_stft_loss(
    y_ref: np.ndarray,
    y_test: np.ndarray,
    sr: int = 48_000,
    fft_sizes: tuple[int, ...] = (256, 512, 1024, 2048),
    f_min_hz: float = 60.0,
    f_max_hz: float = 12_000.0,
) -> float:
    """
    Computes Multi-Resolution STFT (`MR-STFT`) mean absolute log-magnitude error in dB across
    short-transient (`256`-pt) through narrowband-harmonic (`2048`-pt) Hann-windowed frames.

    Pure-NumPy (zero SciPy/PyTorch dependency); restricts evaluation to active spectral frames
    and bins inside `[f_min_hz, f_max_hz]` so silent pauses do not dominate the score.
    """
    a = np.asarray(y_ref, dtype=np.float64)
    b = np.asarray(y_test, dtype=np.float64)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    if n < 256:
        return 0.0

    # Global active magnitude threshold (-55 dB relative to signal RMS)
    rms_ref = math.sqrt(float(np.mean(a * a)) + 1e-18)
    errs: list[float] = []

    for nfft in fft_sizes:
        if n < nfft:
            continue
        hop = nfft // 4
        n_frames = 1 + (n - nfft) // hop
        if n_frames <= 0:
            continue
        win = np.hanning(nfft)
        idx = np.arange(nfft)[None, :] + (np.arange(n_frames) * hop)[:, None]
        fa = np.abs(np.fft.rfft(a[idx] * win[None, :], axis=1))
        fb = np.abs(np.fft.rfft(b[idx] * win[None, :], axis=1))

        freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)
        fmask = (freqs >= f_min_hz) & (freqs <= f_max_hz)
        if not np.any(fmask):
            continue
        fa_band = fa[:, fmask]
        fb_band = fb[:, fmask]
        floor = max(rms_ref * math.sqrt(nfft) * 0.01, 1e-7)
        active = fa_band > floor
        if not np.any(active):
            continue
        diff_db = np.abs(
            20.0 * np.log10((fa_band[active] + 1e-9) / (fb_band[active] + 1e-9))
        )
        errs.append(float(np.mean(diff_db)))

    return float(np.mean(errs)) if errs else 0.0


def compute_null_metrics(
    y_ref: np.ndarray,
    y_test: np.ndarray,
    sr: int = 48_000,
    label: str = "Held-Out Test",
    max_lag: int = 256,
    skip_samples: int = 2048,
) -> VerificationMetrics:
    """Aligns `y_test` to `y_ref` within `±max_lag` and computes full null-test + MR-STFT metrics."""
    r = np.asarray(y_ref, dtype=np.float64)
    t = np.asarray(y_test, dtype=np.float64)
    n = min(len(r), len(t))
    r, t = r[:n], t[:n]

    best_lag = 0
    best_score = -1.0
    s0 = min(skip_samples, n // 4)
    e0 = n - max_lag - 1
    if e0 > s0 + 512 and max_lag > 0:
        ref_seg = r[s0:e0]
        ref_norm = float(np.linalg.norm(ref_seg)) + 1e-12
        for lag in range(-max_lag, max_lag + 1):
            a0 = s0 + lag
            a1 = e0 + lag
            if a0 < 0 or a1 > n:
                continue
            cand = t[a0:a1]
            c = abs(float(np.dot(ref_seg, cand))) / (ref_norm * (float(np.linalg.norm(cand)) + 1e-12))
            if c > best_score:
                best_score = c
                best_lag = lag

    if best_lag >= 0:
        a = r[s0 : n - best_lag]
        b = t[s0 + best_lag : n]
    else:
        shift = -best_lag
        a = r[s0 + shift : n]
        b = t[s0 : n - shift]

    dot_ab = float(np.dot(a, b))
    norm_a = float(np.linalg.norm(a)) + 1e-12
    norm_b = float(np.linalg.norm(b)) + 1e-12
    corr_pct = (dot_ab / (norm_a * norm_b)) * 100.0

    esr_raw = float(np.sum((a - b) ** 2)) / max(float(np.sum(a ** 2)), 1e-12)
    esr_raw_db = 10.0 * math.log10(esr_raw + 1e-12)

    scale = dot_ab / max(float(np.dot(b, b)), 1e-12)
    esr_scaled = float(np.sum((a - scale * b) ** 2)) / max(float(np.sum(a ** 2)), 1e-12)
    esr_scaled_db = 10.0 * math.log10(esr_scaled + 1e-12)

    rms_a = math.sqrt(float(np.mean(a ** 2)) + 1e-15)
    rms_b = math.sqrt(float(np.mean(b ** 2)) + 1e-15)
    rms_delta_db = 20.0 * math.log10(rms_b / rms_a)

    # Spectral MAE over active bins in [80 Hz, 6000 Hz]
    fa = np.abs(np.fft.rfft(a)) + 1e-8
    fb = np.abs(np.fft.rfft(b)) + 1e-8
    freqs = np.fft.rfftfreq(len(a), d=1.0 / sr)
    mask = (freqs >= 80.0) & (freqs <= 6000.0) & (fa > np.max(fa) * 0.02)
    spec_err_db = float(np.mean(np.abs(20.0 * np.log10(fa[mask] / fb[mask])))) if np.any(mask) else 0.0

    mr_stft_db = compute_mr_stft_loss(a, b, sr=sr)

    return VerificationMetrics(
        label=label,
        lag_samples=int(best_lag),
        corr_pct=round(corr_pct, 3),
        esr_raw_db=round(esr_raw_db, 3),
        esr_scaled_db=round(esr_scaled_db, 3),
        scale_factor=round(scale, 5),
        rms_delta_db=round(rms_delta_db, 3),
        spec_err_db=round(spec_err_db, 3),
        mr_stft_db=round(mr_stft_db, 3),
    )


def format_scorecard_markdown(results: list[VerificationMetrics]) -> str:
    """Formats a list of verification metrics into a clean Markdown scorecard table."""
    lines = [
        "| Test Case (Strictly Held-Out) | Corr % | Raw ESR (dB) | Scaled ESR (dB) | Spec Err (dB) | MR-STFT (dB) | dRMS (dB) | Lag |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in results:
        lines.append(
            f"| {m.label} | **{m.corr_pct:.2f}%** | {m.esr_raw_db:.2f} | {m.esr_scaled_db:.2f} "
            f"| {m.spec_err_db:.2f} | {m.mr_stft_db:.2f} | {m.rms_delta_db:+.2f} | {m.lag_samples} |"
        )
    return "\n".join(lines)
