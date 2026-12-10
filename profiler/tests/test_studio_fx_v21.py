"""
End-to-end clean-room black-box capture & strictly held-out verification tests
for all 6 v2.1 Studio, Modulation, Algorithmic Reverb, Dynamics, Tape & Fuzz FX engines.
"""

from pathlib import Path

from amp_profiler.backends.synthetic_studio_fx import (
    SyntheticAnalogPhaserBackend,
    SyntheticFuzzRectifierBackend,
    SyntheticModulatedFdnReverbBackend,
    SyntheticProgramDynamicsBackend,
    SyntheticStereoChorusFlangerBackend,
    SyntheticTapeMachineBackend,
)
from amp_profiler.export_rust import export_studio_fx_rust_weights
from amp_profiler.studio_fx_profiler import (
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
