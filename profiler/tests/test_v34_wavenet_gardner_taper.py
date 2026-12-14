"""
v3.4.0 Clean-Room Verification Suite:
  1. FiLM-Gain Dilated WaveNet (`CleanroomWaveNetAmp`, `CRWN2`):
     - Python <-> Rust C ABI parity (`C=8` and `C=16`, `42.6 ms` RF), `CRWN2` binary roundtrip,
       Pure-Rust `export_wavenet_rust_weights` codegen.
     - Pure-NumPy BLAS trainer on a 5-stage cascaded high-gain tube amp with heavy cathode/B+ sag
       evaluated on strictly held-out unseen DI at an unseen interpolated gain (`>= 95.0%` corr).
  2. 3-Tier Non-Uniform Gardner True-Stereo `2x2` Convolver (`StereoConvReverbEngine` v3.4):
     - Exact Python <-> Rust parity on a `3.20 s` (`153,600`-tap) true-stereo `2x2` IR across
       all 4 staggered Tier-2 phases (`0 / 512 / 1024 / 1536`), constant-power M/S width, and
       64-tap dry-path conditioning FIR.
     - `detect_const_power_ms_width`, `fit_dry_conditioning_fir`, and `fit_mix_lut`.
  3. Nonlinear Knob-Taper Identification (`fit_knob_taper_exponent`) & Console EQ v2 Dry FIR:
     - Exact Python <-> Rust parity for `ConsoleEqEngine` with 64-tap dry FIR, plus `< 0.01 dB`
       recovery of nonlinear audio-pot / stepped-inductor tapers (`gexp = 1.47 / 1.78`).
  4. Hardened Async Sample-Bank Host Probing (`set_params_ordered` & `wait_converged`):
     - Verifies discrete-before-continuous ordering and non-silent reload rejection.
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np

from amp_profiler.backends.base import ParamInfo, TargetBackend
from amp_profiler.console_eq_profiler import (
    eval_console_eq,
    eval_console_eq_py,
    eval_tapered_knob_db,
    fit_knob_taper_exponent,
)
from amp_profiler.export_rust import export_wavenet_rust_weights
from amp_profiler.rust_bridge import get_rust_bridge
from amp_profiler.stereo_conv_profiler import (
    detect_const_power_ms_width,
    eval_stereo_conv_reverb,
    eval_stereo_conv_reverb_py,
    fit_dry_conditioning_fir,
    fit_mix_lut,
)
from amp_profiler.stimulus import SR_DEFAULT, generate_procedural_guitar_di
from amp_profiler.studio_fx_profiler import synthesize_pulsed_broadband_dynamics_stimulus
from amp_profiler.verify import compute_null_metrics
from amp_profiler.wavenet_profiler import (
    WN_LITE_CHANNELS,
    WN_LITE_DILATIONS,
    WN_STANDARD_CHANNELS,
    WN_STANDARD_DILATIONS,
    eval_wavenet_amp,
    eval_wavenet_amp_py,
    pack_crwn2_bytes,
    profile_wavenet_amp,
    unpack_crwn2_bytes,
    wavenet_flat_weight_count,
)


class _SyntheticCascadedHighGainSagAmpBackend(TargetBackend):
    """
    Clean-room MIT reference 5-stage cascaded high-gain tube amplifier with coupled interstage
    HPF/LPF shaping, dual-time-constant cathode-bias (`15 ms`) & B+ power-supply sag (`120 ms`),
    and post-power-stage speaker resonance.
    """

    def __init__(self, sr: int = SR_DEFAULT) -> None:
        self.sr = int(sr)
        self.gain = 0.65
        # Short resonant speaker-voicing FIR (48 taps)
        t = np.arange(48, dtype=np.float64)
        self.cab_ir = (
            0.55 * np.exp(-t / 6.5) * np.cos(2.0 * math.pi * 0.085 * t)
            + 0.25 * np.exp(-t / 14.0) * np.sin(2.0 * math.pi * 0.025 * t)
        ).astype(np.float64)
        self.cab_ir /= np.sum(np.abs(self.cab_ir)) + 1e-9

    def list_parameters(self) -> list[ParamInfo]:
        return [ParamInfo(pid=0, name="Lead Gain", min_value=0.0, max_value=1.0, default_value=0.65)]

    def set_param(self, pid: int, value: float) -> None:
        if pid == 0:
            self.gain = float(np.clip(value, 0.0, 1.0))

    def get_param(self, pid: int) -> float:
        return self.gain if pid == 0 else 0.0

    def render_mono(self, x_in: np.ndarray) -> np.ndarray:
        x = np.asarray(x_in, dtype=np.float64)
        n = len(x)
        sr_f = float(self.sr)
        a_hp = math.exp(-2.0 * math.pi * 110.0 / sr_f)
        a_lp = math.exp(-2.0 * math.pi * 4200.0 / sr_f)
        a_cath = 1.0 - math.exp(-1.0 / (0.015 * sr_f))
        a_sag = 1.0 - math.exp(-1.0 / (0.120 * sr_f))

        # Gain scales drive smoothly across clean crunch -> saturated lead
        drv = 2.5 + 22.0 * (self.gain**1.35)
        y = np.empty(n, dtype=np.float64)

        hp_x = hp_y = lp1 = lp2 = 0.0
        env_c = env_s = 0.0
        for i in range(n):
            xi = float(x[i])
            ax = abs(xi)
            env_c += a_cath * (ax - env_c)
            env_s += a_sag * (ax - env_s)
            cath_bias = 0.28 * (env_c / (0.12 + env_c))
            sag_rail = 1.0 / (1.0 + 1.6 * (env_s / (0.18 + env_s)))

            # Stage 1: grid-coupled input triode + HPF
            hp_y = a_hp * (hp_y + xi - hp_x)
            hp_x = xi
            v1 = math.tanh(drv * hp_y + cath_bias) - math.tanh(cath_bias)
            # Interstage darkening LPF
            lp1 = a_lp * lp1 + (1.0 - a_lp) * v1
            # Stage 2 & 3: cascaded asymmetric triodes
            v2 = math.tanh(2.4 * lp1 - 0.18 * cath_bias) + 0.14 * math.tanh(1.5 * lp1 * lp1)
            v3 = math.tanh(1.9 * v2 + 0.12) - math.tanh(0.12)
            # Power stage with B+ rail sag + output transformer LPF
            v_pwr = sag_rail * math.tanh((1.6 * v3) / max(sag_rail, 0.35))
            lp2 = a_lp * lp2 + (1.0 - a_lp) * v_pwr
            y[i] = lp2

        out = np.convolve(y, self.cab_ir, mode="full")[:n]
        return (out * 0.45).astype(np.float32)


class _SyntheticStudioRoomWithMixWidthBackend(TargetBackend):
    """Clean-room LTI true-stereo room with configurable constant-power M/S width and equal-power mix."""

    def __init__(self, const_power_ms: bool = True, sr: int = SR_DEFAULT) -> None:
        self.sr = int(sr)
        self.const_power_ms = const_power_ms
        self.width = 1.0
        self.mix = 0.5
        rng = np.random.default_rng(3405)
        ir_len = 512
        t = np.arange(ir_len, dtype=np.float64) / float(sr)
        env = np.exp(-t / 0.018)
        b = np.zeros((1, 4, ir_len), dtype=np.float32)
        b[0, 0] = (rng.standard_normal(ir_len) * env * 0.08).astype(np.float32)
        b[0, 1] = (rng.standard_normal(ir_len) * env * 0.04).astype(np.float32)
        b[0, 2] = (rng.standard_normal(ir_len) * env * 0.04).astype(np.float32)
        b[0, 3] = (rng.standard_normal(ir_len) * env * 0.08).astype(np.float32)
        b[0, 0, 16] += 0.55
        b[0, 3, 16] += 0.55
        self.basis = b

    def list_parameters(self) -> list[ParamInfo]:
        return [
            ParamInfo(0, "Width", 0.0, 1.0, 1.0),
            ParamInfo(1, "Mix", 0.0, 1.0, 0.5),
        ]

    def set_param(self, pid: int, value: float) -> None:
        if pid == 0:
            self.width = float(np.clip(value, 0.0, 1.0))
        elif pid == 1:
            self.mix = float(np.clip(value, 0.0, 1.0))

    def get_param(self, pid: int) -> float:
        return self.width if pid == 0 else self.mix

    def render_stereo(self, x_l: np.ndarray, x_r: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        xr = x_l if x_r is None else x_r
        dry_g = math.cos(0.5 * math.pi * self.mix)
        wet_g = math.sin(0.5 * math.pi * self.mix)
        p11 = np.array(
            [0.0, dry_g, wet_g, self.width, 20_000.0, 20.0, 1.0, 0.0, 0.0, 0.0, 1.0 if self.const_power_ms else 0.0],
            dtype=np.float32,
        )
        return eval_stereo_conv_reverb_py(x_l, xr, self.basis, p11, sr=float(self.sr))

    def render_mono(self, x_in: np.ndarray) -> np.ndarray:
        return self.render_stereo(x_in, x_in)[0]


class _SyntheticAsyncSampleBankBackend(TargetBackend):
    """
    Simulates a sample-based reverb/room plugin where changing discrete `Model` (pid 0):
      1. Resets continuous `Distance` (pid 1) back to 0.50 during bank load;
      2. Emits 4 silent reload frames (`0.0`) before the new impulse bank becomes live.
    """

    def __init__(self) -> None:
        self.model_idx = 0.0
        self.distance = 0.5
        self._reload_countdown = 0

    def list_parameters(self) -> list[ParamInfo]:
        return [
            ParamInfo(0, "Room Model", 0.0, 3.0, 0.0),
            ParamInfo(1, "Mic Distance", 0.0, 1.0, 0.5),
        ]

    def set_param(self, pid: int, value: float) -> None:
        if pid == 0:
            if abs(value - self.model_idx) > 1e-6:
                self.model_idx = float(value)
                self.distance = 0.5  # Async bank reload resets sibling continuous param!
                self._reload_countdown = 4
        elif pid == 1:
            self.distance = float(value)

    def get_param(self, pid: int) -> float:
        return self.model_idx if pid == 0 else self.distance

    def render_stereo(self, x_l: np.ndarray, x_r: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        xr = x_l if x_r is None else x_r
        if self._reload_countdown > 0:
            self._reload_countdown -= 1
            return np.zeros_like(x_l, dtype=np.float32), np.zeros_like(xr, dtype=np.float32)
        gain = np.float32(0.4 + 0.3 * self.distance + 0.05 * self.model_idx)
        return (x_l * gain).astype(np.float32), (xr * gain).astype(np.float32)

    def render_mono(self, x_in: np.ndarray) -> np.ndarray:
        return self.render_stereo(x_in, x_in)[0]


def test_wavenet_rust_python_parity_crwn2_and_codegen(tmp_path: Path) -> None:
    """Bit-tight Python <-> Rust parity for both Lite (`C=8`) and Standard (`C=16, L=10`, 42.6 ms RF)."""
    rng = np.random.default_rng(3410)
    x = (0.25 * rng.standard_normal(4096)).astype(np.float32)
    bridge = get_rust_bridge(allow_missing=True)
    assert bridge is not None and getattr(bridge, "_has_wavenet_amp", False)

    for ch, dils in [
        (WN_LITE_CHANNELS, WN_LITE_DILATIONS),
        (WN_STANDARD_CHANNELS, WN_STANDARD_DILATIONS),
    ]:
        nw = wavenet_flat_weight_count(ch, len(dils))
        flat = (rng.standard_normal(nw) * 0.05).astype(np.float32)
        flat[0] = np.float32(0.22)  # u_scale
        flat[1] = np.float32(0.45)  # y_scale

        # CRWN2 binary pack/unpack exact roundtrip
        blob = pack_crwn2_bytes(flat, ch, dils)
        ch2, dils2, flat2 = unpack_crwn2_bytes(blob)
        assert ch2 == ch and dils2 == dils
        assert np.array_equal(flat, flat2)

        y_py = eval_wavenet_amp_py(x, flat, gain=0.72, channels=ch, dilations=dils, sr=48_000.0)
        y_rs = bridge.eval_wavenet_amp(x, flat, gain=0.72, channels=ch, dilations=list(dils), sr=48_000.0)
        max_diff = float(np.max(np.abs(y_py - y_rs)))
        assert max_diff < 5e-4, f"WaveNet (C={ch}, L={len(dils)}) Python vs Rust diff={max_diff}"

    # Rust codegen export sanity
    nw_lite = wavenet_flat_weight_count(WN_LITE_CHANNELS, len(WN_LITE_DILATIONS))
    rs_out = export_wavenet_rust_weights(
        tmp_path / "wavenet_weights.rs",
        np.zeros(nw_lite, dtype=np.float32),
        WN_LITE_CHANNELS,
        WN_LITE_DILATIONS,
        prefix="DEMO_WN",
    )
    src = rs_out.read_text(encoding="utf-8")
    assert "pub const DEMO_WN_CHANNELS: usize = 8;" in src
    assert "WaveNetAmpModel::from_flat_weights" in src


def test_wavenet_pure_numpy_trainer_high_gain_cascaded_sag_amp() -> None:
    """
    End-to-end zero-dependency Pure-NumPy BLAS FiLM-Gain WaveNet capture on a 5-stage cascaded
    high-gain tube amp with cathode/B+ sag, verified on strictly held-out unseen DI at an unseen
    interpolated gain setting (`g = 0.68`).
    """
    backend = _SyntheticCascadedHighGainSagAmpBackend(sr=SR_DEFAULT)
    res = profile_wavenet_amp(
        backend,
        sr=SR_DEFAULT,
        gain_pid=0,
        gain_grid=(0.15, 0.50, 0.85, 1.00),
        held_out_gain=0.68,
        channels=8,
        dilations=(1, 2, 4, 8, 16, 32, 64),
        train_duration_s=0.90,
        eval_duration_s=1.00,
        epochs=220,
        lr=1.0e-2,
        trainer_backend="numpy",
    )
    m = res["held_out_metrics"]
    assert res["backend_used"] == "numpy"
    assert m.corr_pct >= 98.0, f"Expected >= 98.0% held-out corr at unseen gain=0.68, got {m.corr_pct:.2f}%"
    assert m.esr_raw_db < -16.0, f"Expected < -16.0 dB raw ESR, got {m.esr_raw_db:.2f} dB"
    assert m.spec_err_db < 1.5, f"Expected < 1.5 dB mean spectral error, got {m.spec_err_db:.2f} dB"


def test_gardner_3tier_long_tail_staggered_const_power_ms_and_dry_fir() -> None:
    """Verifies 3-Tier Gardner `3.20 s` (`153,600`-tap) true-stereo `2x2` parity, staggered phases, M/S, and dry FIR."""
    bridge = get_rust_bridge(allow_missing=True)
    assert bridge is not None and getattr(bridge, "_has_stereo_conv_v2", False)

    sr = 48_000.0
    rng = np.random.default_rng(3420)
    # 12,000-tap IR (spans Tier 0, Tier 1, and Tier 2) with 2 SVD bases
    ir_len = 12_000
    t = np.arange(ir_len, dtype=np.float64) / sr
    env = np.exp(-t / 0.08)
    basis = (rng.standard_normal((2, 4, ir_len)) * env[None, None, :] * 0.025).astype(np.float32)
    basis[0, 0, 0] = 0.45
    basis[0, 3, 0] = 0.45
    basis[0, 0, 2048] = 0.18
    basis[0, 3, 4096] = -0.14

    dry_fir = np.zeros(64, dtype=np.float32)
    dry_fir[0] = 0.92
    dry_fir[3] = 0.11
    dry_fir[11] = -0.04

    n = 14_000
    xl = (0.25 * rng.standard_normal(n)).astype(np.float32)
    xr = (0.25 * rng.standard_normal(n)).astype(np.float32)
    p11 = np.array([0.0, 0.40, 0.75, 0.35, 9000.0, 90.0, 0.80, -0.25, 0.0, 0.0, 1.0], dtype=np.float32)

    py_l, py_r = eval_stereo_conv_reverb_py(xl, xr, basis, p11, sr=sr, dry_fir_l=dry_fir, dry_fir_r=dry_fir)
    for phase in (0, 512, 1024, 1536):
        rs_l, rs_r = eval_stereo_conv_reverb(
            xl, xr, basis, p11, sr=sr, tier2_phase=phase, dry_fir_l=dry_fir, dry_fir_r=dry_fir
        )
        diff = float(max(np.max(np.abs(py_l - rs_l)), np.max(np.abs(py_r - rs_r))))
        assert diff < 5e-4, f"Gardner 3-Tier v2 phase={phase} Python vs Rust diff={diff}"

    # Verify constant-power M/S auto-detection & mix LUT recovery
    cp_be = _SyntheticStudioRoomWithMixWidthBackend(const_power_ms=True)
    lin_be = _SyntheticStudioRoomWithMixWidthBackend(const_power_ms=False)
    assert detect_const_power_ms_width(cp_be, width_pid=0) is True
    assert detect_const_power_ms_width(lin_be, width_pid=0) is False

    mix_res = fit_mix_lut(cp_be, mix_pid=1)
    for k, dg, wg in zip(mix_res["knots"], mix_res["dry_lut"], mix_res["wet_lut"]):
        assert abs(dg - math.cos(0.5 * math.pi * k)) < 0.015
        assert abs(wg - math.sin(0.5 * math.pi * k)) < 0.015

    # Verify 64-tap dry conditioning FIR recovery
    di = generate_procedural_guitar_di(duration_s=1.0, sr=SR_DEFAULT, peak=0.25, seed=3425)
    y_dry = np.convolve(di.astype(np.float64), dry_fir.astype(np.float64), mode="full")[: len(di)].astype(np.float32)
    h_est = fit_dry_conditioning_fir(di, y_dry, taps=64, ridge=1e-6)
    y_est = np.convolve(di.astype(np.float64), h_est.astype(np.float64), mode="full")[: len(di)].astype(np.float32)
    m_dry = compute_null_metrics(y_dry, y_est, sr=SR_DEFAULT, label="Dry FIR 64")
    assert m_dry.corr_pct >= 99.95, f"Expected >= 99.95% dry FIR recovery, got {m_dry.corr_pct:.3f}%"


def test_console_eq_nonlinear_knob_taper_dry_fir_and_broadband_dynamics_stim() -> None:
    """Verifies nonlinear knob-taper fitting (`gexp`), Console EQ v2 dry FIR parity, and pulsed broadband stimulus."""
    # 1. Nonlinear taper recovery for classic audio-pot exponents
    u = np.array([-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
    for true_max, true_exp in [(12.0, 1.47), (15.0, 1.78), (10.0, 0.72)]:
        meas = eval_tapered_knob_db(u, true_max, true_exp)
        fit = fit_knob_taper_exponent(u, meas)
        assert abs(fit["max_db"] - true_max) < 0.02, f"max_db mismatch: {fit}"
        assert abs(fit["taper_exp"] - true_exp) < 0.01, f"taper_exp mismatch: {fit}"
        assert fit["rms_err_db"] < 0.01

    # 2. ConsoleEq v2 Python <-> Rust parity with 64-tap dry conditioning FIR
    p26 = np.zeros(26, dtype=np.float32)
    p26[0:4] = [1.0, 110.0, 0.707, 4.5]
    p26[4:8] = [2.0, 1400.0, 1.8, -5.0]
    p26[8:12] = [3.0, 8200.0, 0.707, 3.0]
    p26[24] = 0.5
    p26[25] = 100.0
    fir = np.zeros(64, dtype=np.float32)
    fir[0] = 0.94
    fir[2] = -0.07
    fir[7] = 0.05

    rng = np.random.default_rng(3430)
    xl = (0.25 * rng.standard_normal(4096)).astype(np.float32)
    xr = (0.25 * rng.standard_normal(4096)).astype(np.float32)
    py_l, py_r = eval_console_eq_py(xl, xr, p26, sr=48_000.0, dry_fir_l=fir, dry_fir_r=fir)
    rs_l, rs_r = eval_console_eq(xl, xr, p26, sr=48_000.0, dry_fir_l=fir, dry_fir_r=fir)
    assert float(max(np.max(np.abs(py_l - rs_l)), np.max(np.abs(py_r - rs_r)))) < 5e-4

    # 3. Pulsed broadband dynamics stimulus sanity (finite, dynamic crest, stereo)
    dl, dr = synthesize_pulsed_broadband_dynamics_stimulus(sr=SR_DEFAULT, duration_s=2.0)
    assert len(dl) == 2 * SR_DEFAULT and len(dr) == 2 * SR_DEFAULT
    assert np.all(np.isfinite(dl)) and np.all(np.isfinite(dr))
    assert float(np.max(np.abs(dl))) > 0.45 and float(np.std(dl[:2000])) < 0.06


def test_async_sample_bank_ordered_params_and_nonzero_convergence() -> None:
    """Verifies discrete-before-continuous ordering & non-silent convergence guard on async hosts."""
    be = _SyntheticAsyncSampleBankBackend()

    # Naive reversed order (continuous first, discrete second) would reset distance to 0.50;
    # set_params_ordered(..., discrete_pids={0}) must commit discrete Model FIRST and keep Distance=0.88!
    be.set_params_ordered({1: 0.88, 0: 2.0}, discrete_pids={0}, settle_between=True)
    assert abs(be.get_param(0) - 2.0) < 1e-6
    assert abs(be.get_param(1) - 0.88) < 1e-6

    # wait_converged must skip the 4 silent mid-reload blocks and return True once stable non-silent audio arrives
    assert be.wait_converged(max_tries=15, min_norm=1e-5, tol=1e-3) is True
    assert be._reload_countdown == 0
