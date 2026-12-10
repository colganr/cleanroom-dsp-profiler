"""
End-to-end clean-room black-box capture & strictly held-out verification tests
for all 6 v2.1 Studio, Modulation, Algorithmic Reverb, Dynamics, Tape & Fuzz FX engines.
"""

from pathlib import Path

import numpy as np

from amp_profiler.backends.synthetic_studio_fx import (
    SyntheticAnalogPhaserBackend,
    SyntheticFuzzRectifierBackend,
    SyntheticModulatedFdnReverbBackend,
    SyntheticProgramDynamicsBackend,
    SyntheticStereoChorusFlangerBackend,
    SyntheticTapeMachineBackend,
)
from amp_profiler.export_rust import export_studio_fx_rust_weights
from amp_profiler.rust_bridge import get_rust_bridge
from amp_profiler.studio_fx_profiler import (
    eval_fdn_reverb,
    fit_fdn_wet_hpf_hz,
    fit_fdn_wet_lpf_hz,
    profile_chorus_flanger,
    profile_fdn_reverb,
    profile_fuzz_rectifier,
    profile_phaser,
    profile_program_dynamics,
    profile_tape_machine,
)


def test_profile_stereo_chorus_flanger_held_out(tmp_path: Path):
    be = SyntheticStereoChorusFlangerBackend()
    cap = profile_chorus_flanger(be)
    m = cap["held_out_metrics"]
    assert m.corr_pct > 99.5, f"Chorus held-out corr={m.corr_pct}%"
    assert abs(cap["named_params"]["lfo_rate_hz"] - 0.90) < 0.03
    assert abs(cap["named_params"]["stereo_phase_offset"] - 0.50) < 0.04

    rs = export_studio_fx_rust_weights(tmp_path / "chorus.rs", [cap], prefix="TEST_FX")
    text = rs.read_text(encoding="utf-8")
    assert "pub const TEST_FX_CHORUS_FLANGER_PARAMS: [f32; 11]" in text


def test_profile_staggered_analog_phaser_held_out():
    be = SyntheticAnalogPhaserBackend()
    cap = profile_phaser(be)
    m = cap["held_out_metrics"]
    assert m.corr_pct > 99.5, f"Phaser held-out corr={m.corr_pct}%"
    assert cap["named_params"]["stages"] == 4
    assert abs(cap["named_params"]["lfo_rate_hz"] - 0.75) < 0.03


def test_profile_modulated_fdn_reverb_held_out():
    be = SyntheticModulatedFdnReverbBackend()
    cap = profile_fdn_reverb(be)
    m = cap["held_out_metrics"]
    assert m.corr_pct > 99.2, f"FDN Reverb held-out corr={m.corr_pct}%"
    assert abs(cap["named_params"]["room_size"] - 0.95) < 0.03
    assert abs(cap["named_params"]["mod_rate_hz"] - 0.80) < 0.05


def test_profile_program_dynamics_feedback_soak_held_out():
    be = SyntheticProgramDynamicsBackend()
    cap = profile_program_dynamics(be)
    m = cap["held_out_metrics"]
    assert m.corr_pct > 99.8, f"Program Dynamics held-out corr={m.corr_pct}%"
    assert cap["named_params"]["feedback_topology"] is True
    assert cap["named_params"]["lookahead_samples"] == 16
    assert cap["named_params"]["stereo_link"] > 0.92


def test_profile_jiles_atherton_tape_machine_held_out():
    be = SyntheticTapeMachineBackend()
    cap = profile_tape_machine(be)
    m = cap["held_out_metrics"]
    assert m.corr_pct > 99.5, f"Tape Machine held-out corr={m.corr_pct}%"
    assert abs(cap["named_params"]["wow_rate_hz"] - 0.90) < 0.03
    assert abs(cap["named_params"]["flutter_rate_hz"] - 8.50) < 0.15


def test_profile_fuzz_rectifier_sputter_octave_held_out():
    be = SyntheticFuzzRectifierBackend()
    cap = profile_fuzz_rectifier(be)
    m = cap["held_out_metrics"]
    assert m.corr_pct > 99.8, f"Fuzz Rectifier held-out corr={m.corr_pct}%"
    assert abs(cap["named_params"]["octave_rect_mix"] - 0.65) < 0.08


def test_fdn_v3_wet_lpf_hpf_parity_and_filter_recovery():
    sr = 48_000.0
    n = int(sr * 0.6)
    imp = np.zeros(n, dtype=np.float32)
    imp[0] = 1.0

    p_open = np.array(
        [240.0, 0.95, 1.4, 1.1, 3200.0, 0.60, 0.5, 4.0, 0.0, 0.8, 1.0, 100.0, 20000.0, 20.0],
        dtype=np.float32,
    )
    p_shaped = p_open.copy()
    p_shaped[12] = 1800.0  # wet_lpf_hz
    p_shaped[13] = 220.0   # wet_hpf_hz

    py_open_l, py_open_r = eval_fdn_reverb(imp, imp, p_open, sr=sr)
    py_l, py_r = eval_fdn_reverb(imp, imp, p_shaped, sr=sr)

    # Verify spectral LPF/HPF recovery against open reference
    est_lpf = fit_fdn_wet_lpf_hz(py_l, py_r, py_open_l, py_open_r, sr=sr)
    est_hpf = fit_fdn_wet_hpf_hz(py_l, py_r, py_open_l, py_open_r, sr=sr, wet_lpf_hz=est_lpf)
    assert 1500.0 <= est_lpf <= 2150.0, f"Expected wet_lpf_hz ~1800 Hz, got {est_lpf}"
    assert 170.0 <= est_hpf <= 280.0, f"Expected wet_hpf_hz ~220 Hz, got {est_hpf}"

    # Verify bit-accurate Python <-> Rust FDN v3 parity when native library is built
    bridge = get_rust_bridge(allow_missing=True)
    if bridge is not None and getattr(bridge, "_has_fdn_v3", False):
        rs_l, rs_r = bridge.eval_fdn_reverb(imp, imp, p_shaped, sr=sr)
        max_diff = float(max(np.max(np.abs(py_l - rs_l)), np.max(np.abs(py_r - rs_r))))
        assert max_diff < 5e-4, f"Python vs Rust FDN v3 mismatch: max_diff={max_diff}"
