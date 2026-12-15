"""Clean-room unit & synthetic benchmark tests for v3.5 DSP profiler upgrades."""
from __future__ import annotations

import math
import numpy as np
from amp_profiler.backends.base import ParamInfo, TargetBackend
from amp_profiler.linear_bode import (
    build_hum_immune_multisine,
    build_kink_aware_knots,
    extract_empirical_opto_bulb_lut,
    measure_hum_immune_bode,
    measure_midband_linear_gain,
    sample_interactive_2d_gain_grid,
)
from amp_profiler.stimulus import generate_procedural_guitar_di
from amp_profiler.wavenet_profiler import (
    eval_residual_wavenet_amp,
    train_residual_wavenet_amp,
)


class _HummingFilterBackend(TargetBackend):
    """Synthetic clean-room tube preamp with loud -72 dBFS 60/120 Hz mains hum + 2-pot mixer."""

    def __init__(self, sr: int = 48_000):
        self.sr = int(sr)
        self.p0 = 0.5
        self.p1 = 0.0

    def list_parameters(self) -> list[ParamInfo]:
        return [
            ParamInfo(0, "Inst", 0.0, 1.0, 0.5),
            ParamInfo(1, "Mic", 0.0, 1.0, 0.0),
        ]

    def render_mono(self, x_in: np.ndarray) -> np.ndarray:
        yl, _ = self.render_stereo(x_in, x_in)
        return yl

    def set_param(self, pid: int, value: float) -> None:
        if pid == 0:
            self.p0 = float(value)
        elif pid == 1:
            self.p1 = float(value)

    def get_param(self, pid: int) -> float:
        return self.p0 if pid == 0 else self.p1

    def render_stereo(self, x_l: np.ndarray, x_r: np.ndarray | None = None):
        x = np.asarray(x_l, dtype=np.float64)
        n = len(x)
        # 1-pole high-shelf lead-lag + coupled 2-pot gain + loud -72 dBFS 60/120 Hz hum!
        gain = 0.25 + 1.5 * self.p0 + 0.8 * self.p1 + 0.4 * self.p0 * self.p1
        # Simple 1-pole LPF at 2.5 kHz
        a = 1.0 - math.exp(-2.0 * math.pi * 2500.0 / self.sr)
        y = np.empty(n, dtype=np.float64)
        st = 0.0
        for i in range(n):
            st += a * (x[i] * gain - st)
            y[i] = st
        t = np.arange(n, dtype=np.float64) / self.sr
        hum = 2.5e-4 * np.sin(2.0 * math.pi * 60.0 * t + 0.7) + 1.2e-4 * np.sin(2.0 * math.pi * 120.0 * t)
        out = (y + hum).astype(np.float32)
        return out, out.copy()


def test_hum_immune_multisine_and_midband_gain_and_2d_grid():
    be = _HummingFilterBackend(sr=48_000)
    bins, freqs, ms = build_hum_immune_multisine(n_fft=8192, sr=48_000, mains_hz=60.0)
    assert len(bins) >= 40
    # Verify NO tone sits within 7.5 Hz of 60/120/180/240/300 Hz
    for h in [60.0, 120.0, 180.0, 240.0, 300.0]:
        assert np.all(np.abs(freqs - h) >= 7.5)

    be.set_param(0, 0.5)
    be.set_param(1, 0.0)
    H = measure_hum_immune_bode(be, ms, bins, onset=0, amp=0.005)
    # Analytical 1-pole LPF transfer function H(w) = a / (1 - (1-a)*e^-jw) * 1.0
    a = 1.0 - math.exp(-2.0 * math.pi * 2500.0 / 48_000.0)
    w = 2.0 * np.pi * freqs / 48_000.0
    H_true = a / (1.0 - (1.0 - a) * np.exp(-1j * w))
    err_db = float(np.mean(np.abs(20.0 * np.log10(np.abs(H / H_true)))))
    err_deg = float(np.mean(np.abs(np.degrees(np.angle(H / H_true)))))
    assert err_db < 0.05, f"Hum-immune Bode mag error too high: {err_db:.4f} dB"
    assert err_deg < 0.35, f"Hum-immune Bode phase error too high: {err_deg:.4f} deg"

    # Midband 600 Hz linear gain probe + 2D interactive grid
    g600, _ = measure_midband_linear_gain(be, freq_hz=600.0, amp=0.002)
    h600_true = abs(a / (1.0 - (1.0 - a) * np.exp(-1j * 2.0 * math.pi * 600.0 / 48_000.0)))
    assert abs(20.0 * math.log10(g600 / h600_true)) < 0.05

    ks, grid = sample_interactive_2d_gain_grid(be, 0, 1, knots=(0.0, 0.5, 1.0), amp=0.002)
    assert grid.shape == (3, 3)
    assert grid[2, 2] > grid[2, 0] > grid[0, 0]

    knots = build_kink_aware_knots(default_val=0.476166, n_uniform=21)
    assert 0.5 in knots and any(abs(k - 0.476166) < 1e-5 for k in knots)


def test_empirical_opto_bulb_lut_extraction():
    sr_env = 1000.0
    t = np.arange(3000, dtype=np.float64) / sr_env
    true_rate = 5.4
    true_depth = 0.72
    lfo = (0.5 * (1.0 - np.cos(2.0 * math.pi * true_rate * t + 1.1))) ** 1.75
    env = 0.025 * (1.0 - true_depth * lfo)
    info = extract_empirical_opto_bulb_lut(env, env_sr=sr_env, lut_len=64)
    assert abs(info["rate_hz"] - true_rate) < 0.4
    assert abs(info["depth"] - true_depth) < 0.03
    assert info["bulb_lut"].shape == (64,)
    assert float(info["bulb_lut"].min()) <= 0.05 and float(info["bulb_lut"].max()) >= 0.95


def test_residual_wavenet_improves_physical_baseline():
    sr = 48_000
    x_tr = generate_procedural_guitar_di(duration_s=1.0, sr=sr, peak=0.25, seed=71).astype(np.float32)
    x_ev = generate_procedural_guitar_di(duration_s=0.6, sr=sr, peak=0.25, seed=72).astype(np.float32)

    def true_amp(x, g):
        drv = 2.0 + 12.0 * g
        # Physical base + unmodeled asymmetric sagged 2nd-stage blocking residual
        y_phys = np.tanh(drv * x) * 0.45
        # Unmodeled shifted dynamic harmonic residual (short causal memory)
        xm = np.roll(x, 3); xm[:3] = 0.0
        y_true = np.tanh(drv * x + 0.35 * np.tanh(drv * xm) - 0.12 * (drv * x) ** 2 / (1.0 + np.abs(drv * x))) * 0.45
        return y_phys.astype(np.float32), y_true.astype(np.float32)

    gains = [0.2, 0.5, 0.85]
    x_list, yp_list, yt_list = [], [], []
    for g in gains:
        yp, yt = true_amp(x_tr, g)
        x_list.append(x_tr); yp_list.append(yp); yt_list.append(yt)

    trained = train_residual_wavenet_amp(
        x_list, yp_list, yt_list, gains,
        channels=8, dilations=(1, 2, 4, 8, 16, 32), epochs=90, lr=8e-3, sr=float(sr),
    )
    assert trained["residual_mode"] is True

    # Held-out unseen DI at unseen interpolated gain g=0.65
    yp_ev, yt_ev = true_amp(x_ev, 0.65)
    y_hyb = eval_residual_wavenet_amp(
        x_ev, yp_ev, trained["flat_weights"],
        gain=0.65, channels=8, dilations=(1, 2, 4, 8, 16, 32), sr=float(sr),
    )
    trim = 256
    err_base = float(np.mean((yt_ev[trim:] - yp_ev[trim:]) ** 2))
    err_hyb = float(np.mean((yt_ev[trim:] - y_hyb[trim:]) ** 2))
    corr_base = float(np.corrcoef(yt_ev[trim:], yp_ev[trim:])[0, 1])
    corr_hyb = float(np.corrcoef(yt_ev[trim:], y_hyb[trim:])[0, 1])
    assert err_hyb < err_base * 0.25, f"Residual WaveNet failed to crush error: base={err_base:.6f} hyb={err_hyb:.6f}"
    assert corr_hyb > corr_base and corr_hyb > 0.99
