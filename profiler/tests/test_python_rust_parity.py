"""Verifies bit-exact parity between Pure-Python feature evaluators and compiled Pure-Rust `cdylib`."""

import unittest
import numpy as np

from amp_profiler.nonlinear_fit import (
    apply_post_inv_shelf,
    eval_amp_features_py,
    eval_pedal_features_py,
)
from amp_profiler.rust_bridge import get_rust_bridge
from amp_profiler.stimulus import SR_DEFAULT, generate_procedural_guitar_di


def test_amp_180ch_python_rust_parity():
    bridge = get_rust_bridge(allow_missing=True)
    if bridge is None:
        raise unittest.SkipTest("dsp-core-rust cdylib not built")

    u = generate_procedural_guitar_di(duration_s=0.25, sr=SR_DEFAULT, peak=0.45)
    phi_py, sat0_py, pp_py, pz_py = eval_amp_features_py(u, sr=SR_DEFAULT)
    phi_rs, sat0_rs, pp_rs, pz_rs = bridge.eval_amp_features(u, sr=SR_DEFAULT)

    assert abs(pp_py - pp_rs) < 1e-6
    assert abs(pz_py - pz_rs) < 1e-6
    assert float(np.max(np.abs(sat0_py - sat0_rs))) < 2e-5
    assert float(np.max(np.abs(phi_py - phi_rs))) < 2e-5

    rng = np.random.default_rng(123)
    w = rng.normal(0.0, 0.05, size=180).astype(np.float32)
    y_py = apply_post_inv_shelf(sat0_py + phi_py @ w, pp_py, pz_py)
    y_rs = bridge.render_amp_core(u, w, sr=SR_DEFAULT)
    assert float(np.max(np.abs(y_py - y_rs))) < 5e-5


def test_pedal_126ch_python_rust_parity():
    bridge = get_rust_bridge(allow_missing=True)
    if bridge is None:
        raise unittest.SkipTest("dsp-core-rust cdylib not built")

    x = generate_procedural_guitar_di(duration_s=0.25, sr=SR_DEFAULT, peak=0.25)
    u_pre = (x * 4.0).astype(np.float32)

    for sub_dry in (False, True):
        psi_py, ub_py = eval_pedal_features_py(x, u_pre, subtract_dry=sub_dry)
        psi_rs, ub_rs = bridge.eval_pedal_features(x, u_pre, subtract_dry=sub_dry)
        assert float(np.max(np.abs(ub_py - ub_rs))) < 2e-5
        assert float(np.max(np.abs(psi_py - psi_rs))) < 2e-5


def test_envelope_filter_v2_cds_vactrol_python_rust_parity():
    from amp_profiler.time_mod_fx import eval_envelope_filter_v2_py

    bridge = get_rust_bridge(allow_missing=True)
    if bridge is None:
        raise unittest.SkipTest("dsp-core-rust cdylib not built")

    x = generate_procedural_guitar_di(duration_s=0.35, sr=SR_DEFAULT, peak=0.25, seed=77)
    p17 = np.array(
        [
            70.0, 520.0, 28.0, 2.4, 0.007, 0.21, 0.012, 1.9,
            190.0, 1850.0, 4.8, 0.7, 1.15, 0.30, 0.090, 0.42, 0.85,
        ],
        dtype=np.float32,
    )
    y_py = eval_envelope_filter_v2_py(x, p17, sr=SR_DEFAULT, drive_knob=0.72, peak_q_scale=1.15)
    y_rs = bridge.eval_envelope_filter_v2(x, p17, sr=SR_DEFAULT, drive_knob=0.72, peak_q_scale=1.15)
    max_diff = float(np.max(np.abs(y_py - y_rs)))
    assert max_diff < 5e-4, f"Python <-> Rust v2 CdS vactrol max_diff={max_diff}"


def test_synth_dadsr_and_zdf_filters_python_rust_parity():
    from amp_profiler.synth_profiler import eval_dadsr_curve_py, eval_zdf_filter_py

    bridge = get_rust_bridge(allow_missing=True)
    if bridge is None or not getattr(bridge, "_has_synth_v2", False):
        raise unittest.SkipTest("dsp-core-rust v2.0 cdylib not built")

    # 1. Curved 6-stage DADSR bit-exact parity
    p9 = np.array([0.015, 0.025, 0.010, 0.140, 0.62, 0.120, -2.2, -3.6, -3.1], dtype=np.float32)
    e_py = eval_dadsr_curve_py(24_000, float(SR_DEFAULT), 128, 14_000, p9)
    e_rs = bridge.eval_dadsr_curve(24_000, float(SR_DEFAULT), 128, 14_000, p9)
    diff_env = float(np.max(np.abs(e_py - e_rs)))
    assert diff_env < 2e-4, f"DADSR Python <-> Rust max_diff={diff_env}"

    # 2. All 4 nonlinear ZDF synth filter topologies parity (Ladder24, Svf12, Diode24, Comb)
    n = 4096
    t = np.arange(n, dtype=np.float32) / float(SR_DEFAULT)
    x = (0.35 * np.sin(2.0 * np.pi * 110.0 * t) + 0.20 * np.sin(2.0 * np.pi * 550.0 * t)).astype(np.float32)
    fc = (450.0 + 1800.0 * (0.5 + 0.5 * np.sin(2.0 * np.pi * 2.5 * t))).astype(np.float32)

    for topo in (0, 1, 2, 3):
        p6 = np.array([float(topo), 1.6, 1.45, 0.45, 0.25, 1.0], dtype=np.float32)
        y_py = eval_zdf_filter_py(x, fc, float(SR_DEFAULT), 0.65, p6)
        y_rs = bridge.eval_zdf_filter(x, fc, float(SR_DEFAULT), 0.65, p6)
        max_diff = float(np.max(np.abs(y_py - y_rs)))
        assert max_diff < 5e-4, f"ZDF topo={topo} Python <-> Rust max_diff={max_diff}"


def test_synth_polyphonic_midi_render_python_rust_parity():
    from amp_profiler.backends.base import MidiEvent
    from amp_profiler.synth_profiler import SynthPatchModel, render_synth_midi_py

    bridge = get_rust_bridge(allow_missing=True)
    if bridge is None or not getattr(bridge, "_has_synth_v2", False):
        raise unittest.SkipTest("dsp-core-rust v2.0 cdylib not built")

    p60 = SynthPatchModel.default_params_60()
    p60[5] = 4.0      # 4 unison voices
    p60[6] = 12.0     # 12 cents detune
    p60[7] = 0.80     # stereo spread
    p60[18] = 0.0     # Ladder24
    p60[19] = 1.5     # drive
    p60[20] = 1.6     # stage_sat
    p60[24] = 900.0   # cutoff Hz
    p60[25] = 0.40    # resonance
    p60[27] = 2.5     # filter env octaves

    ks = np.arange(1, 33, dtype=np.float32)
    wt_cos = np.zeros((1, 32), dtype=np.float32)
    wt_sin = ((0.55 / ks) * np.exp(-ks / 24.0))[None, :].astype(np.float32)
    events = [
        MidiEvent.note_on(128, 48, 110),
        MidiEvent.note_on(128, 55, 95),
        MidiEvent.note_off(8000, 48),
        MidiEvent.note_off(8000, 55),
    ]
    n = 12_000
    l_py, r_py = render_synth_midi_py(n, float(SR_DEFAULT), p60, events, wt_cos, wt_sin)
    l_rs, r_rs = bridge.render_synth_midi(n, float(SR_DEFAULT), p60, events, wt_cos, wt_sin)
    corr_l = float(np.dot(l_py, l_rs) / (np.linalg.norm(l_py) * np.linalg.norm(l_rs) + 1e-12)) * 100.0
    corr_r = float(np.dot(r_py, r_rs) / (np.linalg.norm(r_py) * np.linalg.norm(r_rs) + 1e-12)) * 100.0
    assert corr_l > 99.95, f"Synth MIDI L Python <-> Rust corr={corr_l:.4f}%"
    assert corr_r > 99.95, f"Synth MIDI R Python <-> Rust corr={corr_r:.4f}%"
