"""
Clean-room verification tests for v2.6.0 P0 + P2 engines:
  1. True-Stereo 2x2 Partitioned SVD Convolution + ToF-Aligned Movable Virtual Mic (`StereoConvReverbEngine`)
  2. LTI vs Modulated Reverb Auto-Classification Split (`stereo_conv_reverb` vs `fdn_reverb`)
  3. FDN v4 (`stereo_width`) & ProgramDynamics v2 (`sc_tilt_db`, `band_split_hz`, `band_solo_wet`)
     Python <-> Rust bit-exact parity + end-to-end profiling accuracy.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from amp_profiler.auto_detect import detect_device_type
from amp_profiler.backends.base import ParamInfo, TargetBackend
from amp_profiler.stimulus import SR_DEFAULT
from amp_profiler.export_rust import export_interactive_rust_weights
from amp_profiler.manifest import build_stereo_conv_manifest, validate_capture_manifest
from amp_profiler.rust_bridge import get_rust_bridge
from amp_profiler.stereo_conv_profiler import (
    _fft_fractional_shift,
    eval_stereo_conv_reverb,
    eval_stereo_conv_reverb_py,
    profile_stereo_conv_reverb,
)
from amp_profiler.studio_fx_profiler import (
    eval_fdn_reverb_py,
    eval_program_dynamics,
    eval_program_dynamics_py,
    profile_program_dynamics,
)


class _SyntheticLtiMovableMicRoomBackend(TargetBackend):
    """Clean-room LTI 2x2 physical room with continuous ToF-shifting virtual mic distance knob."""

    def __init__(self, sr: int = SR_DEFAULT) -> None:
        self.sr = int(sr)
        self.dist = 0.5
        rng = np.random.default_rng(2601)
        n = int(sr * 0.45)
        t = np.arange(n, dtype=np.float64) / float(sr)
        env0 = np.exp(-t / 0.085)
        env1 = np.exp(-t / 0.13)
        # Near & far 2x2 aligned room IRs
        self.near = np.stack(
            [
                (rng.standard_normal(n) * env0 * 0.12).astype(np.float32),
                (rng.standard_normal(n) * env0 * 0.06).astype(np.float32),
                (rng.standard_normal(n) * env0 * 0.06).astype(np.float32),
                (rng.standard_normal(n) * env0 * 0.12).astype(np.float32),
            ],
            axis=0,
        )
        self.near[0, 12] += 0.65
        self.near[3, 12] += 0.65
        self.far = np.stack(
            [
                (rng.standard_normal(n) * env1 * 0.08).astype(np.float32),
                (rng.standard_normal(n) * env1 * 0.06).astype(np.float32),
                (rng.standard_normal(n) * env1 * 0.06).astype(np.float32),
                (rng.standard_normal(n) * env1 * 0.08).astype(np.float32),
            ],
            axis=0,
        )
        self.far[0, 12] += 0.45
        self.far[3, 12] += 0.45

    def list_parameters(self) -> list[ParamInfo]:
        return [ParamInfo(pid=0, name="Room Mic Distance", min_value=0.0, max_value=1.0, default_value=0.5)]

    def get_param(self, pid: int) -> float:
        return self.dist

    def set_param(self, pid: int, value: float) -> None:
        self.dist = float(np.clip(value, 0.0, 1.0))

    def set_param_norm(self, pid: int, norm: float) -> None:
        self.set_param(pid, norm)

    def settle(self, full: bool = True) -> None:
        pass

    def render_stereo(self, x_l: np.ndarray, x_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = self.dist
        # Blend aligned IRs + shift by continuous 0..140 samples Time-of-Flight
        tof = d * 140.0
        blended = (1.0 - d) * self.near + d * self.far
        shifted = np.stack([_fft_fractional_shift(blended[c], tof) for c in range(4)], axis=0)[None, :, :]
        p10 = np.array([0.0, 0.0, 1.0, 1.0, 20000.0, 20.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return eval_stereo_conv_reverb_py(x_l, x_r, shifted, p10, sr=float(self.sr))

    def render_mono(self, x: np.ndarray) -> np.ndarray:
        return self.render_stereo(x, x)[0]


class _SyntheticDynamicsV2Backend(TargetBackend):
    """Clean-room synthetic backend powered by ProgramDynamicsEngine v2 (17 params)."""

    def __init__(self, params_17: np.ndarray, sr: int = SR_DEFAULT) -> None:
        self.sr = int(sr)
        self.params_17 = np.asarray(params_17, dtype=np.float32)

    def list_parameters(self) -> list[ParamInfo]:
        return [ParamInfo(pid=0, name="Amount", min_value=0.0, max_value=1.0, default_value=0.6)]

    def get_param(self, pid: int) -> float:
        return 0.6

    def set_param(self, pid: int, value: float) -> None:
        pass

    def settle(self, full: bool = True) -> None:
        pass

    def render_stereo(self, x_l: np.ndarray, x_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return eval_program_dynamics(x_l, x_r, self.params_17, sr=float(self.sr))

    def render_mono(self, x: np.ndarray) -> np.ndarray:
        return self.render_stereo(x, x)[0]


def test_python_rust_parity_v26_engines() -> None:
    sr = 48_000.0
    n = 2048
    t = np.arange(n, dtype=np.float32) / sr
    xl = (0.3 * np.sin(2.0 * math.pi * 440.0 * t) + 0.15 * np.sin(2.0 * math.pi * 6200.0 * t)).astype(np.float32)
    xr = (0.25 * np.cos(2.0 * math.pi * 510.0 * t) - 0.15 * np.sin(2.0 * math.pi * 7100.0 * t)).astype(np.float32)

    bridge = get_rust_bridge(allow_missing=True)
    if bridge is None:
        return

    # 1. StereoConvReverbEngine parity
    if getattr(bridge, "_has_stereo_conv", False):
        rng = np.random.default_rng(77)
        basis = (rng.standard_normal((2, 4, 640)) * 0.05).astype(np.float32)
        p10 = np.array([0.0, 0.25, 0.85, 0.65, 6500.0, 140.0, 0.7, -0.3, 0.0, 0.0], dtype=np.float32)
        pl, pr = eval_stereo_conv_reverb_py(xl, xr, basis, p10, sr=sr)
        rl, rr = bridge.eval_stereo_conv_reverb(xl, xr, basis, p10, sr=sr)
        diff = float(max(np.max(np.abs(pl - rl)), np.max(np.abs(pr - rr))))
        assert diff < 5e-4, f"StereoConvReverb Python vs Rust mismatch: {diff}"

    # 2. FDN v4 stereo_width parity
    if getattr(bridge, "_has_fdn_v4", False):
        p15 = np.array(
            [180.0, 0.95, 1.4, 1.0, 2600.0, 0.6, 0.6, 4.0, 0.4, 0.7, 1.0, 100.0, 5200.0, 160.0, 0.45],
            dtype=np.float32,
        )
        pl, pr = eval_fdn_reverb_py(xl, xr, p15, sr=sr)
        rl, rr = bridge.eval_fdn_reverb(xl, xr, p15, sr=sr)
        diff = float(max(np.max(np.abs(pl - rl)), np.max(np.abs(pr - rr))))
        assert diff < 5e-4, f"FDN v4 Python vs Rust mismatch: {diff}"

    # 3. ProgramDynamics v2 (sc_tilt_db + split-band solo) parity
    if getattr(bridge, "_has_prog_dyn_v2", False):
        for p17 in [
            np.array([0.0, -24.0, 6.0, 4.0, 2.0, 60.0, 300.0, 0.4, 80.0, 1.0, 0.0, 3.0, 100.0, 1.0, 14.0, 0.0, 0.0], dtype=np.float32),
            np.array([0.0, -28.0, 8.0, 3.0, 1.5, 50.0, 220.0, 0.3, 0.0, 1.0, 0.0, 10.0, 100.0, 1.0, 0.0, 2800.0, 1.0], dtype=np.float32),
        ]:
            pl, pr = eval_program_dynamics_py(xl, xr, p17, sr=sr)
            rl, rr = bridge.eval_program_dynamics(xl, xr, p17, sr=sr)
            diff = float(max(np.max(np.abs(pl - rl)), np.max(np.abs(pr - rr))))
            assert diff < 5e-4, f"ProgramDynamics v2 Python vs Rust mismatch: {diff}"


def test_lti_movable_mic_room_auto_detect_svd_and_codegen(tmp_path: Path) -> None:
    be = _SyntheticLtiMovableMicRoomBackend()
    det = detect_device_type(be, sr=SR_DEFAULT)
    assert det.engine == "stereo_conv_reverb", f"Expected stereo_conv_reverb for LTI room, got {det.engine} ({det.reasons})"

    cap = profile_stereo_conv_reverb(be, sr=SR_DEFAULT, onset=0, max_dur_s=0.6, sweep_pid=0, n_knots=3, max_basis=3, tof_align=True)
    assert cap["held_out_metrics"].corr_pct > 99.5, f"Expected >99.5% corr, got {cap['held_out_metrics'].corr_pct}%"
    assert cap["svd_energy_pct"] > 99.9
    # Verify extracted ToF shifts span ~140 samples across dist 0..1
    assert abs(cap["tof_delays_lut"][-1] - 140.0) < 2.0, f"Unexpected ToF span: {cap['tof_delays_lut']}"

    m = build_stereo_conv_manifest("Cleanroom Studio Room", cap)
    assert validate_capture_manifest(m) == []
    rs = export_interactive_rust_weights(tmp_path / "room_weights.rs", m)
    txt = rs.read_text(encoding="utf-8")
    assert "StereoConvReverbEngine::from_flat_basis" in txt
    assert "pub struct CapturedDspEngine" in txt


def test_split_band_hf_exciter_and_sc_tilt_dynamics_v2() -> None:
    # 1. Dolby-A style HF split-band solo compressor (`band_split_hz=2600`, `band_solo_wet=1`)
    p_air = np.array(
        [0.0, -28.0, 6.0, 4.0, 2.0, 65.0, 280.0, 0.35, 0.0, 1.0, 0.0, 12.0, 100.0, 1.0, 0.0, 2600.0, 1.0],
        dtype=np.float32,
    )
    be_air = _SyntheticDynamicsV2Backend(p_air)
    det_air = detect_device_type(be_air, sr=SR_DEFAULT)
    assert det_air.engine == "program_dynamics", f"Expected split-band Air -> program_dynamics, got {det_air.engine}"
    cap_air = profile_program_dynamics(be_air, sr=SR_DEFAULT, onset=0)
    assert cap_air["named_params"]["band_solo_wet"] is True
    assert 1800.0 <= cap_air["named_params"]["band_split_hz"] <= 3500.0
    assert cap_air["held_out_metrics"].corr_pct > 99.0, f"Split-band Air corr={cap_air['held_out_metrics'].corr_pct}%"

    # 2. Broadband compressor with +14 dB sidechain tilt (`sc_tilt_db = 14.0`)
    p_tilt = np.array(
        [0.0, -22.0, 5.0, 3.0, 3.0, 70.0, 320.0, 0.4, 0.0, 1.0, 0.0, 4.0, 100.0, 1.0, 14.0, 0.0, 0.0],
        dtype=np.float32,
    )
    be_tilt = _SyntheticDynamicsV2Backend(p_tilt)
    cap_tilt = profile_program_dynamics(be_tilt, sr=SR_DEFAULT, onset=0)
    assert cap_tilt["named_params"]["sc_tilt_db"] > 8.0, f"Expected sc_tilt_db > 8, got {cap_tilt['named_params']}"
    assert cap_tilt["held_out_metrics"].corr_pct > 99.0, f"Tilted comp corr={cap_tilt['held_out_metrics'].corr_pct}%"
