"""Tests for v2.4 interactive knob sweeps, `capture_manifest.json`, and clean-room VST3/CLAP scaffolding."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from amp_profiler.export_rust import (
    export_interactive_studio_fx_rust_weights,
    export_reverb_svd_rust_weights,
)
from amp_profiler.knob_sweep import (
    SweepControlSpec,
    SyntheticSendReturnReverbBackend,
    eval_lut_py,
    parse_sweep_arg,
    sweep_controls,
)
from amp_profiler.manifest import (
    build_studio_fx_manifest,
    validate_capture_manifest,
    write_capture_bundle,
)
from amp_profiler.scaffold import AVAILABLE_THEMES, scaffold_plugin_project
from amp_profiler.studio_fx_profiler import profile_fdn_reverb


def test_parse_sweep_arg_and_lut_eval() -> None:
    s1 = parse_sweep_arg("send=Send:send_gain")
    assert s1.control_id == "send"
    assert s1.source_param == "Send"
    assert s1.role == "send_gain"
    assert s1.label == "Send"

    s2 = parse_sweep_arg("return=Wet Level:return_gain:Return:%:0..100")
    assert s2.control_id == "return"
    assert s2.source_param == "Wet Level"
    assert s2.role == "return_gain"
    assert s2.label == "Return"
    assert s2.unit == "%"
    assert s2.display_max == 100.0

    s3 = parse_sweep_arg("drive=Tape Drive:param_fit@drive:Drive:%:0..100")
    assert s3.role == "param_fit"
    assert s3.target_field == "drive"

    lut = [0.0, 0.2, 1.0]
    assert abs(eval_lut_py(lut, 0.0) - 0.0) < 1e-6
    assert abs(eval_lut_py(lut, 0.25) - 0.1) < 1e-6
    assert abs(eval_lut_py(lut, 0.5) - 0.2) < 1e-6
    assert abs(eval_lut_py(lut, 0.75) - 0.6) < 1e-6
    assert abs(eval_lut_py(lut, 1.0) - 1.0) < 1e-6


def test_interactive_send_return_reverb_sweep_manifest_and_scaffold(tmp_path: Path) -> None:
    sr = 48_000
    be = SyntheticSendReturnReverbBackend(sr=sr)
    cap = profile_fdn_reverb(be, sr=sr, onset=0)
    assert cap["held_out_metrics"].corr_pct >= 98.0

    specs = [
        SweepControlSpec("send", "Send", "send_gain", "Send", "%", 0.0, 100.0),
        SweepControlSpec("return", "Return", "return_gain", "Return", "%", 0.0, 100.0),
        SweepControlSpec("dry", "Dry", "dry_gain", "Dry Level", "%", 0.0, 100.0),
        SweepControlSpec("decay", "Decay", "decay", "Decay", "s", 0.2, 6.0),
        SweepControlSpec("dampen", "Dampen", "dampen", "Dampen", "Hz", 600.0, 6500.0),
        SweepControlSpec("pre_delay", "Pre-Delay", "pre_delay", "Pre-Delay", "ms", 0.0, 60.0),
    ]
    sw = sweep_controls(be, fx_type="fdn_reverb", base_capture=cap, specs=specs, sr=sr, onset=0, n_steps=7)
    checks = {c["control_id"]: c for c in sw["sweep_checks"]}

    assert checks["send"]["abs_err"] < 0.02
    # Must automatically detect the ADAA tank send saturation rail (~0.60 normalized)
    assert 0.30 < checks["send"]["detected_send_sat_rail"] < 1.20
    assert checks["return"]["abs_err"] < 0.02
    assert checks["dry"]["abs_err"] < 0.01
    assert checks["decay"]["rel_err_pct"] < 5.0
    assert checks["dampen"]["rel_err_pct"] < 5.0
    assert checks["pre_delay"]["abs_err_samples"] < 5.0

    manifest = build_studio_fx_manifest(
        plugin_name="Test Send Return Plate",
        fx_type="fdn_reverb",
        base_capture=cap,
        controls=sw["controls"],
        base_params_override=sw["base_params_updated"],
        latency_samples=0,
        sweep_checks=sw["sweep_checks"],
    )
    assert validate_capture_manifest(manifest) == []

    cap_dir = tmp_path / "capture"
    m_path, w_path = write_capture_bundle(cap_dir, manifest)
    assert m_path.exists()
    assert w_path.exists()
    w_src = w_path.read_text(encoding="utf-8")
    assert "CAPTURED_PLUGIN_KNOB_SEND_SEND_GAIN_LUT" in w_src
    assert "CAPTURED_PLUGIN_KNOB_RETURN_WET_GAIN_LUT" in w_src
    assert "pub fn apply_controls(" in w_src

    # Verify scaffolding across all 4 themes emits clean, keyword-safe Rust + manifest copy
    for theme in AVAILABLE_THEMES:
        plug_dir = tmp_path / f"plug_{theme}"
        res = scaffold_plugin_project(m_path, plug_dir, theme=theme, dsp_crate_path="../dsp-core-rust")
        assert res["cargo_toml"].exists()
        assert res["lib_rs"].exists()
        assert res["ui_theme_rs"].exists()
        assert res["weights_rs"].exists()
        lib_txt = res["lib_rs"].read_text(encoding="utf-8")
        # `return` is a Rust keyword -- verify safe field naming (`ctrl_1`) with exact host ID `"return"`
        assert '#[id = "return"]' in lib_txt
        assert "pub ctrl_1: FloatParam" in lib_txt
        assert "PortNames" in lib_txt
        assert "DenormalGuard::new()" in lib_txt
        assert "set_latency_samples" in lib_txt


def test_export_reverb_svd_and_default_manifest_controls(tmp_path: Path) -> None:
    svd_rs = export_reverb_svd_rust_weights(
        tmp_path / "svd_reverb_weights.rs",
        basis=np.zeros((4, 128), dtype=np.float32),
        decay_weights=np.ones((5, 4), dtype=np.float32),
        tone_firs=np.zeros((5, 64), dtype=np.float32),
        dry_gain=np.ones(5, dtype=np.float32),
        wet_gain=np.linspace(0.0, 1.0, 5, dtype=np.float32),
    )
    txt = svd_rs.read_text(encoding="utf-8")
    assert "CAPTURED_REVERB_BASIS: [[f32; 128]; 4]" in txt
    assert "CAPTURED_REVERB_DECAY_WEIGHTS: [[f32; 4]; 5]" in txt

    # Snapshot-only tape machine manifest gets sensible fallback controls (`calibrated: false`)
    fake_tape = {
        "fx_type": "tape_machine",
        "sr": 48_000,
        "params_13": np.array([2.5, 0.9, 0.05, 0.7, 9500.0, 85.0, 2.5, 0.8, 3.0, 7.0, 0.6, 1.0, 20.0], dtype=np.float32),
        "named_params": {"drive": 2.5},
    }
    m = build_studio_fx_manifest("Warm Tape Demo", "tape_machine", fake_tape)
    assert validate_capture_manifest(m) == []
    assert len(m["controls"]) >= 2
    assert all(c["calibrated"] is False for c in m["controls"])
    rs = export_interactive_studio_fx_rust_weights(tmp_path / "tape_weights.rs", m)
    assert "TapeMachineParams::from_slice_13" in rs.read_text(encoding="utf-8")


def test_apply_controls_emits_set_before_mul_and_fdn_v3(tmp_path: Path) -> None:
    # Legacy 12-float FDN manifest with a `mul` control placed BEFORE a `set` control
    # sharing `wet_gain` must auto-pad to 14 floats and emit `set` strictly before `mul`.
    fake_fdn = {
        "fx_type": "fdn_reverb",
        "sr": 48_000,
        "params_12": np.array(
            [480.0, 0.95, 1.2, 0.9, 3500.0, 0.6, 0.4, 4.0, 0.8, 0.5, 1.0, 100.0],
            dtype=np.float32,
        ),
        "named_params": {"t60_low_s": 1.2},
    }
    controls = [
        {
            "id": "decay",
            "label": "Decay",
            "kind": "knob",
            "role": "decay",
            "unit": "s",
            "display_min": 0.1,
            "display_max": 10.0,
            "default_norm": 0.2,
            "calibrated": True,
            "targets": [
                {"field": "t60_low_s", "mode": "set", "values": [0.2, 1.2, 5.0]},
                {"field": "wet_gain", "mode": "mul", "values": [1.5, 1.0, 0.6]},
            ],
        },
        {
            "id": "wet_level",
            "label": "Wet Level",
            "kind": "knob",
            "role": "return_gain",
            "unit": "%",
            "display_min": 0.0,
            "display_max": 100.0,
            "default_norm": 0.5,
            "calibrated": True,
            "targets": [
                {"field": "wet_gain", "mode": "set", "values": [0.0, 0.5, 1.0]},
            ],
        },
    ]
    m = build_studio_fx_manifest("Order Test Plate", "fdn_reverb", fake_fdn, controls=controls)
    assert validate_capture_manifest(m) == []
    rs = export_interactive_studio_fx_rust_weights(tmp_path / "fdn_order.rs", m)
    src = rs.read_text(encoding="utf-8")
    assert "FdnReverbParams::from_slice_15" in src
    assert "CAPTURED_PLUGIN_BASE_PARAMS: [f32; 15]" in src
    set_pos = src.index("p.wet_gain = eval_lut(&CAPTURED_PLUGIN_KNOB_WET_LEVEL_WET_GAIN_LUT")
    mul_pos = src.index("p.wet_gain *= eval_lut(&CAPTURED_PLUGIN_KNOB_DECAY_WET_GAIN_LUT")
    assert set_pos < mul_pos, "Expected `set wet_gain` to execute strictly before `mul wet_gain`"
