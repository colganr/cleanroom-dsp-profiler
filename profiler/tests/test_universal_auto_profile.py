"""
Comprehensive v2.5 Test Suite:
  - Automatic Black-Box Device Classification (`auto_detect.py`)
  - Acoustic Control Discovery (knobs vs binary toggle switches vs dead params)
  - Universal Multi-Knob Sweep Orchestrator (`universal_profiler.py`)
  - Universal `capture_manifest.json` + Pure-Rust `CapturedDspEngine` Codegen
  - Cross-Platform VST3 + CLAP Plugin Scaffolding (Audio FX, Toggle Switches & MIDI Synth)
  - ZDF Ladder24 High-Cutoff Linear Numerical Stability Regression Guard
"""

from __future__ import annotations

import json
import numpy as np

from amp_profiler.auto_detect import detect_device_type, discover_active_controls
from amp_profiler.backends.base import MidiEvent, ParamInfo
from amp_profiler.backends.synthetic import SyntheticAmpBackend, SyntheticOverdriveBackend
from amp_profiler.backends.synthetic_fx import SyntheticBbdDelayBackend
from amp_profiler.backends.synthetic_synth import SyntheticWavetableVaSynthBackend
from amp_profiler.knob_sweep import SyntheticSendReturnReverbBackend
from amp_profiler.manifest import validate_capture_manifest
from amp_profiler.rust_bridge import get_rust_bridge
from amp_profiler.scaffold import scaffold_plugin_project
from amp_profiler.synth_profiler import eval_zdf_filter_py
from amp_profiler.universal_profiler import auto_profile_backend, resolve_quality_settings


class _AmpWithDeadParam(SyntheticAmpBackend):
    PID_DEAD = 99

    def __init__(self) -> None:
        super().__init__(sr=48_000, onset_latency=32)
        self._params[self.PID_DEAD] = 0.5

    def list_parameters(self) -> list[ParamInfo]:
        return [ParamInfo(self.PID_DEAD, "Dead Gain Knob", 0.0, 1.0, 0.5)] + super().list_parameters()


def test_auto_detect_classifies_all_five_device_families():
    cases = [
        (SyntheticAmpBackend(), "amp", 32),
        (SyntheticOverdriveBackend(), "pedal", 16),
        (SyntheticBbdDelayBackend(), "delay_bbd", 12),
        (SyntheticSendReturnReverbBackend(), "fdn_reverb", 0),
        (SyntheticWavetableVaSynthBackend(), "synth", 0),
    ]
    for be, expected_engine, expected_onset in cases:
        det = detect_device_type(be)
        assert det.engine == expected_engine, f"Expected {expected_engine}, got {det.engine} ({det.reasons})"
        assert det.confidence >= 0.85
        assert det.onset_samples == expected_onset


def test_acoustic_control_discovery_separates_knobs_toggles_and_dead_params():
    be = _AmpWithDeadParam()
    ctrls = discover_active_controls(be, engine="amp", onset=32, max_controls=10)
    by_id = {c.control_id: c for c in ctrls}

    # Acoustically silent parameter MUST be skipped automatically
    assert "dead_gain_knob" not in by_id
    # Switches are acoustically distinguished from continuous rotary knobs
    assert by_id["bright_switch"].control_kind == "toggle"
    assert by_id["bright_switch"].role == "pre_switch"
    assert by_id["mid_boost"].control_kind == "toggle"
    assert by_id["mid_boost"].role == "pre_switch"
    # Continuous rotary knobs map to exact physical amp roles
    assert by_id["gain"].control_kind == "knob" and by_id["gain"].role == "gain"
    assert by_id["bass"].control_kind == "knob" and by_id["bass"].role == "pre_eq"
    assert by_id["presence"].control_kind == "knob" and by_id["presence"].role == "post_eq"
    assert by_id["master"].control_kind == "knob" and by_id["master"].role == "output_gain"


def test_auto_profile_amp_multi_knob_and_toggle_accuracy(tmp_path):
    res = auto_profile_backend(
        SyntheticAmpBackend(),
        out_dir=tmp_path / "cap_amp",
        plugin_name="Test Tube Head",
        sweep_steps=5,
        max_controls=8,
    )
    manifest = res["manifest"]
    assert manifest["engine"] == "amp"
    assert validate_capture_manifest(manifest) == []
    assert manifest["verification"]["held_out_corr_pct"] > 99.0
    checks = manifest["verification"]["sweep_checks"]
    assert len(checks) >= 1
    assert checks[0]["corr_pct"] > 99.0

    # Scaffold VST3/CLAP crate and verify toggle + knob wiring
    sc = scaffold_plugin_project(res["manifest_path"], tmp_path / "plug_amp", theme="tweed-combo")
    lib_txt = sc["lib_rs"].read_text(encoding="utf-8")
    weights_txt = sc["weights_rs"].read_text(encoding="utf-8")
    ui_txt = sc["ui_theme_rs"].read_text(encoding="utf-8")
    assert "pub struct CapturedDspEngine" in weights_txt
    assert "SWITCH_COMBOS_DB" in weights_txt
    assert "BoolParam::new" in lib_txt
    assert "FloatParam::new" in lib_txt
    assert "UiControl::Toggle" in lib_txt
    assert "fn draw_toggle_switch" in ui_txt


def test_auto_profile_pedal_delay_reverb_and_synth_scaffolding(tmp_path):
    # 1. Overdrive Pedal
    r_od = auto_profile_backend(SyntheticOverdriveBackend(), tmp_path / "cap_od", sweep_steps=5)
    assert r_od["manifest"]["engine"] == "pedal"
    assert validate_capture_manifest(r_od["manifest"]) == []
    assert r_od["manifest"]["verification"]["held_out_corr_pct"] > 99.0
    assert r_od["manifest"]["verification"]["sweep_checks"][0]["corr_pct"] > 99.0
    sc_od = scaffold_plugin_project(r_od["manifest_path"], tmp_path / "plug_od", theme="neon-pedal")
    assert "OverdriveEngine" in sc_od["weights_rs"].read_text(encoding="utf-8")

    # 2. Analog BBD Delay
    r_dly = auto_profile_backend(SyntheticBbdDelayBackend(), tmp_path / "cap_dly", sweep_steps=5)
    assert r_dly["manifest"]["engine"] == "delay_bbd"
    assert validate_capture_manifest(r_dly["manifest"]) == []
    assert r_dly["manifest"]["base_params"]["loop_extra_delay"] == 24
    sc_dly = scaffold_plugin_project(r_dly["manifest_path"], tmp_path / "plug_dly", theme="vintage-rack")
    assert "DelayBbdEngine" in sc_dly["weights_rs"].read_text(encoding="utf-8")

    # 3. Send/Return Reverb
    r_rev = auto_profile_backend(SyntheticSendReturnReverbBackend(), tmp_path / "cap_rev", sweep_steps=5)
    assert r_rev["manifest"]["engine"] == "fdn_reverb"
    assert validate_capture_manifest(r_rev["manifest"]) == []
    assert r_rev["manifest"]["verification"]["held_out_corr_pct"] > 99.0
    sc_rev = scaffold_plugin_project(r_rev["manifest_path"], tmp_path / "plug_rev", theme="dark-studio")
    assert "ModulatedFdnReverbEngine" in sc_rev["weights_rs"].read_text(encoding="utf-8")

    # 4. Polyphonic MIDI Synthesizer
    r_syn = auto_profile_backend(SyntheticWavetableVaSynthBackend(), tmp_path / "cap_syn", sweep_steps=5)
    assert r_syn["manifest"]["engine"] == "synth"
    assert r_syn["manifest"]["io_channels"]["midi_in"] is True
    assert validate_capture_manifest(r_syn["manifest"]) == []
    assert r_syn["manifest"]["verification"]["held_out_mean_corr_pct"] > 98.5
    sc_syn = scaffold_plugin_project(r_syn["manifest_path"], tmp_path / "plug_syn", theme="neon-pedal")
    lib_syn = sc_syn["lib_rs"].read_text(encoding="utf-8")
    assert "MidiConfig::Basic" in lib_syn
    assert "NoteEvent::NoteOn" in lib_syn
    assert "ClapFeature::Instrument" in lib_syn
    assert "Vst3SubCategory::Instrument" in lib_syn
    assert json.loads(sc_syn["manifest"].read_text(encoding="utf-8"))["engine"] == "synth"


def test_ladder24_linear_high_cutoff_stability_zero_nan():
    """Regression guard: linear ZDF Ladder24 (`stage_sat >= 20`) MUST remain finite up to 20.6 kHz."""
    sr = 48_000.0
    n = 4096
    rng = np.random.default_rng(7)
    x = (0.25 * rng.standard_normal(n)).astype(np.float32)
    fc = np.full(n, 20_500.0, dtype=np.float32)
    # topo=0 (Ladder24), drive=1.0, stage_sat=25.0 (linear!), bass_comp=0.5, morph=0.0, trim=1.0
    y_py = eval_zdf_filter_py(x, fc, sr, 0.99, np.array([0.0, 1.0, 25.0, 0.5, 0.0, 1.0], dtype=np.float32))
    assert np.all(np.isfinite(y_py))
    assert float(np.max(np.abs(y_py))) < 50.0

    bridge = get_rust_bridge(allow_missing=True)
    if bridge is not None and getattr(bridge, "_has_synth_v2", False):
        p60 = np.zeros(60, dtype=np.float32)
        p60[0] = 1.0
        p60[5] = 1.0
        p60[11] = 1.0
        p60[19] = 1.0
        p60[20] = 25.0  # linear mode
        p60[21] = 0.5
        p60[23] = 1.0
        p60[24] = 18_500.0
        p60[25] = 0.98
        p60[27] = 2.0
        p60[30] = 0.002
        p60[32] = 0.1
        p60[33] = 0.8
        p60[34] = 0.1
        p60[56] = 0.5
        p60[57] = 100.0
        ev = [MidiEvent.note_on(64, 60, 110), MidiEvent.note_off(2000, 60)]
        yl, yr = bridge.render_synth_midi(4096, 48_000, p60, ev)
        assert np.all(np.isfinite(yl)) and np.all(np.isfinite(yr))
        assert float(np.max(np.abs(yl))) < 50.0


def test_quality_presets_gain_brackets_and_coupled_3d_tonestack(tmp_path):
    """Verifies `--quality fast|standard|ultra`, custom gain brackets & coupled 3D TMB cube."""
    q_fast = resolve_quality_settings("fast")
    q_std = resolve_quality_settings("standard")
    q_ultra = resolve_quality_settings("ultra")
    assert q_fast["sweep_steps"] == 5 and q_fast["gain_brackets"] == 3 and not q_fast["coupled_tonestack"]
    assert q_std["sweep_steps"] == 9 and q_std["gain_brackets"] == 5 and not q_std["coupled_tonestack"]
    assert q_ultra["sweep_steps"] == 21 and q_ultra["gain_brackets"] == 9 and q_ultra["coupled_tonestack"] and q_ultra["tonestack_grid"] == 5

    # Explicit overrides take precedence over preset defaults
    q_ovr = resolve_quality_settings("fast", sweep_steps=11, gain_brackets=7, coupled_tonestack=True, tonestack_grid=3)
    assert q_ovr == {
        "quality": "fast",
        "sweep_steps": 11,
        "gain_brackets": 7,
        "coupled_tonestack": True,
        "tonestack_grid": 3,
    }

    # End-to-end coupled 3x3x3 3D tone-stack amp capture + Rust codegen + scaffold
    res = auto_profile_backend(
        SyntheticAmpBackend(),
        out_dir=tmp_path / "cap_amp_3d",
        plugin_name="Coupled 3D Tube Head",
        quality="fast",
        gain_brackets=3,
        coupled_tonestack=True,
        tonestack_grid=3,
    )
    m = res["manifest"]
    assert validate_capture_manifest(m) == []
    assert m["capture_resolution"]["coupled_tonestack"] is True
    assert len(m["base_params"]["gain_brackets"]) == 3
    assert m["base_params"]["tonestack_3d_grid"] == 3
    assert len(m["base_params"]["tonestack_3d_db"]) == 3 * 3 * 3 * 64
    assert m["verification"]["sweep_checks"][0]["coupled_tonestack_3d"] is True
    assert m["verification"]["sweep_checks"][0]["corr_pct"] > 99.5

    sc = scaffold_plugin_project(res["manifest_path"], tmp_path / "plug_amp_3d", theme="tweed-combo")
    w_txt = sc["weights_rs"].read_text(encoding="utf-8")
    assert "CAPTURED_PLUGIN_TONESTACK_3D_GRID: usize = 3;" in w_txt
    assert "CAPTURED_PLUGIN_TONESTACK_3D_DB" in w_txt
    assert "interp_3d_cube" in w_txt


def test_real_world_auto_detect_edge_cases_and_synth_quality_scaling(tmp_path):
    """Regression suite for real-world CLAP QA findings:
    1. Multi-FX plugins listing both `delay` & `reverb` still detect discrete sparse delays.
    2. Amps with subtle built-in room/spring reverb tail still classify as `amp`.
    3. Synth `Envelope Mode` never collides `"mod" in "mode"` onto `filter_env_depth`.
    4. Synth `--quality ultra` scales LUT knots & wavetable frames without clamping to 7/5.
    """
    from amp_profiler.auto_detect import _assign_role
    from amp_profiler.backends.base import ParamInfo

    # 1. Multi-FX plugin with both delay + reverb feature tags & sparse BBD delay acoustics -> delay_bbd
    d_mfx = detect_device_type(
        SyntheticBbdDelayBackend(),
        metadata={
            "name": "Multi-FX Rack",
            "features": ["audio-effect", "delay", "reverb", "multi-effects"],
        },
    )
    assert d_mfx.engine == "delay_bbd"

    # 2. Tube amp with subtle built-in spring/room reverb tail (<25% energy) -> amp (not fdn_reverb)
    class _AmpWithSubtleRoom(SyntheticAmpBackend):
        def render_mono(self, x_in: np.ndarray) -> np.ndarray:
            y = super().render_mono(x_in).astype(np.float64)
            # Add a subtle 220 ms room tail (~1.5% tail energy, mono)
            delay_s = int(0.045 * self.sr)
            if len(y) > delay_s * 4:
                tail = np.zeros_like(y)
                for k, g in enumerate((0.08, 0.05, 0.03, 0.018), start=1):
                    d = delay_s * k
                    tail[d:] += g * y[:-d]
                y = y + tail
            return y.astype(np.float32)

    d_amp_rev = detect_device_type(
        _AmpWithSubtleRoom(),
        metadata={"name": "Boutique Combo", "features": ["audio-effect", "distortion", "Guitar Amp"]},
    )
    assert d_amp_rev.engine == "amp"

    # 3. Synth `Envelope Mode` must NOT collide with `filter_env_depth`
    role_mode, _ = _assign_role(
        "synth",
        ParamInfo(pid=1, name="A Filter EG Envelope Mode", min_value=0.0, max_value=1.0, default_value=0.0),
        is_toggle=False,
        impact={},
    )
    assert role_mode != "filter_env_depth"

    # 4. Synth `--quality` scales LUT knots (`5` -> `13`) and wavetable frames (`5` -> `13`) cleanly
    r_synth = auto_profile_backend(
        SyntheticWavetableVaSynthBackend(),
        out_dir=tmp_path / "synth_q13",
        plugin_name="HighRes Synth",
        quality="standard",
        sweep_steps=13,
    )
    ms = r_synth["manifest"]
    assert validate_capture_manifest(ms) == []
    assert len(ms["base_params"]["wt_cos"]) == 13
    lut_lens = {
        len(t["values"])
        for c in ms["controls"]
        for t in c.get("targets", [])
        if "values" in t and c["role"] != "unison_voices"
    }
    assert 13 in lut_lens
    assert ms["verification"]["held_out_mean_corr_pct"] > 99.0
