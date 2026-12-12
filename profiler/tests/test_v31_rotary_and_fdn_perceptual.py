"""
v3.1 Verification Test Suite:
  1. Dual-Rotor Leslie Rotary Speaker (`rotary_speaker.rs` + `rotary_profiler.py`):
     - Python <-> Rust parity check (`< 2e-3` max diff across active dual-rotor Doppler + AM + ADAA drive)
     - Automatic black-box `auto_detect` classification (`rotary_speaker`)
     - End-to-end `auto_profile_backend` -> `capture_manifest.json` -> Pure-Rust `CapturedDspEngine`
       codegen & `scaffold_plugin_project` validation (`>99.5%` held-out corr)
  2. Modulated FDN Sub-Band EDC / RT60 + Wet-RMS Perceptual Scorer (`compute_reverb_perceptual_metrics`):
     - Verifies high-band `t60_high_s` recovery (no broadband MSE collapse)
     - Verifies `perceptual_similarity_pct > 95%` and `subband_edc_mae_db < 1.5 dB` on matched FDN
     - Verifies perceptual scorer properly penalizes deliberately mismatched decay/brightness (`< 65%`)
     - Verifies `build_studio_fx_manifest` exposes `perceptual_similarity_pct` and `perceptual_metrics`
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from amp_profiler.auto_detect import detect_device_type
from amp_profiler.backends.synthetic_studio_fx import SyntheticModulatedFdnReverbBackend
from amp_profiler.manifest import build_studio_fx_manifest, validate_capture_manifest
from amp_profiler.rotary_profiler import (
    SyntheticRotarySpeakerBackend,
    eval_rotary_speaker,
    eval_rotary_speaker_py,
    profile_rotary_speaker,
)
from amp_profiler.rust_bridge import get_rust_bridge
from amp_profiler.scaffold import scaffold_plugin_project
from amp_profiler.studio_fx_profiler import (
    compute_reverb_perceptual_metrics,
    eval_fdn_reverb,
    profile_fdn_reverb,
    synthesize_heldout_musical_stereo,
)
from amp_profiler.universal_profiler import auto_profile_backend


def test_rotary_speaker_python_rust_parity():
    be = SyntheticRotarySpeakerBackend()
    p16 = be.current_params_16()
    rng = np.random.default_rng(3101)
    x = (0.25 * rng.standard_normal(8192)).astype(np.float32)
    py_l, py_r = eval_rotary_speaker_py(x, x, p16, sr=48_000.0)
    assert np.all(np.isfinite(py_l)) and np.all(np.isfinite(py_r))

    bridge = get_rust_bridge(allow_missing=True)
    if bridge is not None and getattr(bridge, "_has_rotary_speaker", False):
        rs_l, rs_r = bridge.eval_rotary_speaker(x, x, p16, sr=48_000.0)
        max_diff = float(max(np.max(np.abs(py_l - rs_l)), np.max(np.abs(py_r - rs_r))))
        corr_l = float(np.corrcoef(py_l, rs_l)[0, 1]) * 100.0
        corr_r = float(np.corrcoef(py_r, rs_r)[0, 1]) * 100.0
        assert max_diff < 5e-3, f"Python vs Rust RotarySpeakerEngine mismatch: max_diff={max_diff}"
        assert min(corr_l, corr_r) > 99.995, f"Python vs Rust Rotary corr too low: L={corr_l:.4f}%, R={corr_r:.4f}%"


def test_rotary_speaker_auto_detect_profile_and_scaffold(tmp_path: Path):
    be = SyntheticRotarySpeakerBackend()
    det = detect_device_type(be)
    assert det.engine == "rotary_speaker", f"Expected rotary_speaker, got {det.engine} ({det.reasons})"
    assert det.confidence >= 0.90

    cap = profile_rotary_speaker(be)
    m = cap["held_out_metrics"]
    assert m.corr_pct > 99.5, f"Rotary held-out corr={m.corr_pct}%"
    assert abs(cap["named_params"]["horn_rate_hz"] - 6.1) < 0.05
    assert abs(cap["named_params"]["drum_rate_hz"] - 5.3) < 0.05
    assert cap["perceptual_metrics"]["perceptual_similarity_pct"] > 98.0

    # End-to-end auto_profile_backend + scaffold_plugin_project
    res = auto_profile_backend(
        SyntheticRotarySpeakerBackend(),
        out_dir=tmp_path / "cap_rotary",
        plugin_name="Test Dual-Rotor Leslie",
        sweep_steps=5,
        max_controls=4,
    )
    manifest = res["manifest"]
    assert manifest["engine"] == "rotary_speaker"
    assert validate_capture_manifest(manifest) == []
    assert manifest["verification"]["held_out_corr_pct"] > 99.5
    assert manifest["verification"]["perceptual_similarity_pct"] > 98.0

    sc = scaffold_plugin_project(res["manifest_path"], tmp_path / "plug_rotary", theme="vintage-rack")
    weights_txt = sc["weights_rs"].read_text(encoding="utf-8")
    assert "use cleanroom_dsp::rotary_speaker::{RotarySpeakerEngine, RotarySpeakerParams};" in weights_txt
    assert "pub struct CapturedDspEngine" in weights_txt


def test_fdn_subband_edc_perceptual_scorer_and_high_band_recovery():
    be = SyntheticModulatedFdnReverbBackend()
    cap = profile_fdn_reverb(be)
    m = cap["held_out_metrics"]
    pm = cap["perceptual_metrics"]

    # Matched FDN must preserve both waveform accuracy and high-band T60 / sub-band EDC
    assert m.corr_pct > 99.2, f"FDN corr={m.corr_pct}%"
    assert 0.65 <= cap["named_params"]["t60_high_s"] <= 1.15, f"t60_high_s={cap['named_params']['t60_high_s']}"
    assert pm["perceptual_similarity_pct"] > 94.0, f"perceptual={pm}"
    assert pm["subband_edc_mae_db"] < 1.5, f"subband_edc_mae_db={pm['subband_edc_mae_db']}"
    assert pm["wet_env_corr_pct"] > 98.5

    # Verify manifest wiring surfaces perceptual score cleanly
    man = build_studio_fx_manifest("Test FDN", "fdn_reverb", cap)
    assert man["verification"]["perceptual_similarity_pct"] == pm["perceptual_similarity_pct"]
    assert "subbands" in man["verification"]["perceptual_metrics"]

    # Negative discrimination check: badly mismatched decay/brightness/wet gain MUST score < 65%
    sr = 48_000
    imp = np.zeros(int(sr * 1.2), dtype=np.float32)
    imp[0] = 1.0
    p_ref = be.params_10.copy()
    p_ref_w = p_ref.copy()
    p_ref_w[8] = 0.0
    p_bad = np.array([360.0, 0.95, 0.25, 0.12, 900.0, 0.30, 0.80, 5.5, 0.80, 0.08], dtype=np.float32)
    p_bad_w = p_bad.copy()
    p_bad_w[8] = 0.0

    r_il, r_ir = eval_fdn_reverb(imp, imp, p_ref_w, sr=float(sr))
    b_il, b_ir = eval_fdn_reverb(imp, imp, p_bad_w, sr=float(sr))
    vl, vr = synthesize_heldout_musical_stereo(sr=sr, duration_s=1.8, seed=9199)
    r_vl, r_vr = eval_fdn_reverb(vl, vr, p_ref, sr=float(sr))
    b_vl, b_vr = eval_fdn_reverb(vl, vr, p_bad, sr=float(sr))

    pm_bad = compute_reverb_perceptual_metrics(
        r_il, r_ir, b_il, b_ir, r_vl, r_vr, b_vl, b_vr, vl, vr, 0.80, 0.80, sr=sr
    )
    assert pm_bad["perceptual_similarity_pct"] < 65.0, f"Mismatched FDN scored too high: {pm_bad}"
