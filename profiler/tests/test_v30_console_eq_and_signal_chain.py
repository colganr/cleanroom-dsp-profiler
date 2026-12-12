"""
Clean-Room v3.0.0 Tests:
  1. Dedicated 6-Band Console/Parametric Biquad EQ (`ConsoleEqEngine` Rust/Python parity,
     `console_eq` auto-detection, IR-based multi-band RBJ biquad fitting, manifest + codegen).
  2. Multi-Stage Reorderable `SignalChain` (`schema_version: "2.0"`, `engine: "signal_chain"`,
     per-stage active toggles, live routing permutations, nested `mod stage_k` Rust codegen,
     and full `scaffold_plugin_project` integration).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from amp_profiler.auto_detect import detect_device_type, discover_active_controls
from amp_profiler.backends.base import ParamInfo, TargetBackend
from amp_profiler.console_eq_profiler import (
    eval_console_eq,
    eval_console_eq_py,
    profile_console_eq,
)
from amp_profiler.linear_bode import capture_bipolar_ir
from amp_profiler.manifest import (
    build_amp_manifest,
    build_console_eq_manifest,
    build_signal_chain_manifest,
    build_stereo_conv_manifest,
    build_studio_fx_manifest,
    validate_capture_manifest,
    write_capture_bundle,
)
from amp_profiler.nonlinear_fit import (
    apply_post_inv_shelf,
    eval_amp_features,
    eval_tube_spine_full,
    eval_tube_spine_power_py,
    eval_tube_spine_preamp_py,
    fit_amp_180_residual_over_spine,
    fit_tube_spine_18,
)
from amp_profiler.rust_bridge import RustDspBridge
from amp_profiler.scaffold import scaffold_plugin_project
from amp_profiler.stimulus import build_15s_composite_stimulus
from amp_profiler.verify import compute_null_metrics


class _SyntheticConsoleEqBackend(TargetBackend):
    def __init__(self, params_26: np.ndarray, sr: int = 48_000):
        self.params_26 = np.asarray(params_26, dtype=np.float32)
        self.sr = int(sr)

    def list_parameters(self):
        return []

    def set_param(self, pid: int, value: float) -> None:
        pass

    def get_param(self, pid: int) -> float:
        return 0.0

    def settle(self, full: bool = True) -> None:
        pass

    def render_mono(self, x: np.ndarray) -> np.ndarray:
        yl, _ = eval_console_eq(x, x, self.params_26, sr=self.sr)
        return yl

    def render_stereo(self, x_l: np.ndarray, x_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return eval_console_eq(x_l, x_r, self.params_26, sr=self.sr)


def _make_demo_console_eq_params() -> np.ndarray:
    p = np.zeros(26, dtype=np.float32)
    # Band 0: Low Shelf +4.5 dB @ 110 Hz
    p[0:4] = [1.0, 110.0, 0.707, 4.5]
    # Band 1: Mid Bell -5.0 dB @ 850 Hz, Q = 2.0
    p[4:8] = [2.0, 850.0, 2.0, -5.0]
    # Band 2: High Shelf +3.5 dB @ 6200 Hz
    p[8:12] = [3.0, 6200.0, 0.707, 3.5]
    # Output trim +1.2 dB, clean linear (sat_rail = 100.0)
    p[24] = 1.2
    p[25] = 100.0
    return p


def test_console_eq_rust_python_parity_autodetect_and_profile(tmp_path: Path):
    sr = 48_000
    gt = _make_demo_console_eq_params()

    # 1. Verify exact Rust C ABI <-> Python biquad parity
    rng = np.random.default_rng(77)
    x_l = (0.3 * rng.standard_normal(4096)).astype(np.float32)
    x_r = (0.3 * rng.standard_normal(4096)).astype(np.float32)
    py_l, py_r = eval_console_eq_py(x_l, x_r, gt, sr=sr)
    bridge = RustDspBridge()
    assert bridge._has_console_eq, "Compiled Rust library must export cleanroom_eval_console_eq"
    rs_l, rs_r = bridge.eval_console_eq(x_l, x_r, gt, sr=sr)
    assert float(np.max(np.abs(py_l - rs_l))) < 5e-4
    assert float(np.max(np.abs(py_r - rs_r))) < 5e-4

    # 2. Verify auto-detector identifies a clean shaped EQ as `console_eq`
    backend = _SyntheticConsoleEqBackend(gt, sr=sr)
    det = detect_device_type(backend, sr=sr)
    assert det.engine == "console_eq", f"Expected console_eq, got {det.engine}: {det.reasons}"

    # 3. Verify profile_console_eq recovers held-out guitar waveform at >= 99.8% corr
    res = profile_console_eq(backend, sr=sr, max_bands=4)
    m = res["held_out_metrics"]
    assert m.corr_pct >= 99.8, f"Expected >= 99.8% held-out corr, got {m.corr_pct:.3f}%"
    assert res["mag_fit_rms_db"] < 0.35, f"Expected <0.35 dB mag RMS fit, got {res['mag_fit_rms_db']:.3f}"

    # 4. Verify manifest + Rust weights bundle + scaffold
    doc = build_console_eq_manifest("Demo Console EQ", res, device_detection=det.to_dict())
    assert validate_capture_manifest(doc) == []
    m_path, rs_path = write_capture_bundle(tmp_path / "eq_bundle", doc)
    rs_src = rs_path.read_text(encoding="utf-8")
    assert "ConsoleEqEngine" in rs_src
    assert "ConsoleEqParams::from_slice_26" in rs_src
    assert "pub struct CapturedDspEngine" in rs_src

    proj = scaffold_plugin_project(m_path, tmp_path / "eq_crate", theme="dark-studio")
    lib_src = proj["lib_rs"].read_text(encoding="utf-8")
    assert "ConsoleEqEngine" in lib_src
    assert "ClapFeature::Equalizer" in lib_src


def test_signal_chain_manifest_codegen_and_scaffold(tmp_path: Path):
    sr = 48_000
    # Stage 0: Console EQ
    eq_p26 = _make_demo_console_eq_params()
    eq_doc = build_console_eq_manifest(
        "Stage EQ",
        {"sr": sr, "params_26": eq_p26, "named_params": {"output_gain_db": 1.2}},
    )
    # Stage 1: Program Dynamics (17-param v2)
    dyn_p17 = np.array(
        [-18.0, 4.0, 6.0, 0.005, 0.080, 0.15, 0.0, 0.0, 1.0, 0.0, 100.0, 0.0, 1.0, 1.0, 6.0, 0.0, 0.0],
        dtype=np.float32,
    )
    dyn_doc = build_studio_fx_manifest(
        "Stage Dyn",
        "program_dynamics",
        {"sr": sr, "params_17": dyn_p17, "named_params": {}},
    )
    # Stage 2: StereoConvReverb (1x4x512 compact basis)
    ir = np.zeros((1, 4, 512), dtype=np.float32)
    ir[0, 0, 0] = 0.8
    ir[0, 3, 0] = 0.8
    ir[0, 0, 32] = 0.25
    ir[0, 3, 32] = 0.25
    rvb_p10 = np.array([0.0, 0.5, 0.5, 1.0, 20000.0, 20.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    rvb_doc = build_stereo_conv_manifest(
        "Stage Room",
        {"sr": sr, "params_10": rvb_p10, "basis_4d": ir, "named_params": {}},
    )

    # Reorderable 3-stage SignalChain (6 permutations + 3 bypass toggles + sub-controls)
    chain_doc = build_signal_chain_manifest(
        "Studio Channel Rack",
        stages=[("eq", eq_doc), ("dyn", dyn_doc), ("room", rvb_doc)],
        reorderable=True,
        include_stage_bypass=True,
        sr=sr,
    )
    assert chain_doc["schema_version"] == "2.0"
    assert chain_doc["engine"] == "signal_chain"
    assert len(chain_doc["base_params"]["order_permutations"]) == 6
    assert validate_capture_manifest(chain_doc) == []

    m_path, rs_path = write_capture_bundle(tmp_path / "chain_bundle", chain_doc)
    rs_src = rs_path.read_text(encoding="utf-8")
    assert "mod stage_0 {" in rs_src
    assert "mod stage_1 {" in rs_src
    assert "mod stage_2 {" in rs_src
    assert "CAPTURED_PLUGIN_ORDER_TABLE: [[usize; 3]; 6]" in rs_src
    assert "self.stage_0.process_sample" in rs_src
    assert "self.stage_1.process_sample" in rs_src
    assert "self.stage_2.process_sample" in rs_src
    assert "pub struct CapturedDspEngine" in rs_src

    proj = scaffold_plugin_project(m_path, tmp_path / "chain_crate", theme="vintage-rack")
    lib_src = proj["lib_rs"].read_text(encoding="utf-8")
    assert "MultiStageSignalChain" in lib_src
    assert "ClapFeature::MultiEffects" in lib_src
    assert "BoolParam::new" in lib_src
    assert "FloatParam::new" in lib_src

    # Non-reorderable 2-stage chain omits chain_order control
    fixed_doc = build_signal_chain_manifest(
        "Fixed Channel",
        stages=[("eq", eq_doc), ("dyn", dyn_doc)],
        reorderable=False,
        include_stage_bypass=False,
        sr=sr,
    )
    assert validate_capture_manifest(fixed_doc) == []
    assert not any(c["id"] == "chain_order" for c in fixed_doc["controls"])


def test_tube_spine_rust_python_parity_fit_and_scaffold(tmp_path: Path):
    sr = 48_000
    gt_spine = np.array(
        [
            140.0, 0.08, 1.8, 2.6, 0.45, 0.25, 12.0,
            85.0, 0.06, 0.85, 1.25, 0.30, 0.40,
            0.75, 0.35, 110.0, 0.14, 0.18,
        ],
        dtype=np.float32,
    )

    # 1. Bit-exact Rust C ABI <-> Pure-Python TubeSpine parity
    rng = np.random.default_rng(123)
    u_test = (3.5 * rng.standard_normal(4096)).astype(np.float32)
    bridge = RustDspBridge()
    assert bridge._has_tube_spine, "Compiled Rust library must export TubeSpine C ABI symbols"
    v2_py = eval_tube_spine_preamp_py(u_test, gt_spine, sr=sr)
    v2_rs = bridge.eval_tube_spine_preamp(u_test, gt_spine, sr=sr)
    assert float(np.max(np.abs(v2_py - v2_rs))) < 1e-4

    y_py = eval_tube_spine_power_py(v2_py, gt_spine, sr=sr)
    y_rs = bridge.eval_tube_spine_power(v2_rs, gt_spine, sr=sr)
    assert float(np.max(np.abs(y_py - y_rs))) < 1e-4

    # 2. Recover synthetic cascaded high-gain TubeSpine amp on strictly held-out audio
    stim, slices = build_15s_composite_stimulus(sr=sr)
    s_cal = slice(*slices["calibration"])
    s_ho = slice(*slices["heldout_test"])
    h_pre = np.zeros(1024, dtype=np.float32)
    h_pre[0] = 35.0
    h_pre[1] = -8.0
    h_post = np.zeros(64, dtype=np.float32)
    h_post[0] = 0.72
    h_post[1] = 0.22
    h_post[2] = 0.06

    u_cal = np.convolve(stim[s_cal].astype(np.float64), h_pre.astype(np.float64))[: len(stim[s_cal])].astype(np.float32)
    u_ho = np.convolve(stim[s_ho].astype(np.float64), h_pre.astype(np.float64))[: len(stim[s_ho])].astype(np.float32)
    y_cal, _ = eval_tube_spine_full(u_cal, h_post, gt_spine, sr=sr, prefer_rust=True)
    y_ho, _ = eval_tube_spine_full(u_ho, h_post, gt_spine, sr=sr, prefer_rust=True)

    fitted_spine = fit_tube_spine_18(u_cal, y_cal, h_post, sr=sr)
    y_sp_cal, v2_cal = eval_tube_spine_full(u_cal, h_post, fitted_spine, sr=sr, prefer_rust=True)
    w_res = fit_amp_180_residual_over_spine(v2_cal, y_sp_cal, y_cal, h_post=h_post, sr=sr, prefer_rust=True)

    y_sp_ho, v2_ho = eval_tube_spine_full(u_ho, h_post, fitted_spine, sr=sr, prefer_rust=True)
    phi_ho, _, pp_ho, pz_ho = eval_amp_features(v2_ho, sr=sr, prefer_rust=True)
    res_inv_ho = apply_post_inv_shelf((phi_ho @ w_res).astype(np.float32), pp_ho, pz_ho)
    y_res_ho = np.convolve(res_inv_ho.astype(np.float64), h_post.astype(np.float64))[: len(y_ho)]
    y_pred_ho = (y_sp_ho.astype(np.float64) + y_res_ho).astype(np.float32)

    m = compute_null_metrics(y_ho[4096:], y_pred_ho[4096:], sr=sr)
    assert m.corr_pct >= 99.0, f"Expected >= 99.0% held-out corr for hybrid TubeSpine, got {m.corr_pct:.3f}%"
    assert m.esr_raw_db < -18.0, f"Expected < -18 dB ESR, got {m.esr_raw_db:.2f} dB"

    # 3. Manifest + Rust codegen + Scaffold must wire TubeSpine cleanly
    doc = build_amp_manifest(
        "High-Gain Cascade Amp",
        base_pre_ir=h_pre,
        base_post_ir=h_post,
        gain_brackets=[0.5],
        weights_by_bracket=w_res[None, :],
        controls=[
            {
                "id": "output_level",
                "label": "Output",
                "kind": "knob",
                "role": "output_gain",
                "unit": "%",
                "display_min": 0.0,
                "display_max": 100.0,
                "default_norm": 0.5,
                "calibrated": True,
                "targets": [{"field": "output_gain", "mode": "set", "values": [0.0, 0.5, 1.0, 1.5, 2.0]}],
            }
        ],
        tube_spine_18=fitted_spine,
        sr=sr,
        held_out_metrics=m,
    )
    assert validate_capture_manifest(doc) == []
    m_path, rs_path = write_capture_bundle(tmp_path / "amp_spine_bundle", doc)
    rs_src = rs_path.read_text(encoding="utf-8")
    assert "CAPTURED_PLUGIN_TUBE_SPINE: [f32; TUBE_SPINE_PARAMS_LEN]" in rs_src
    assert "inner.tube_spine_enabled = true;" in rs_src
    assert "TubeSpineParams::from_slice_18(&CAPTURED_PLUGIN_TUBE_SPINE)" in rs_src

    proj = scaffold_plugin_project(m_path, tmp_path / "amp_spine_crate", theme="tweed-combo")
    assert proj["lib_rs"].exists()


class _SyntheticHighGainTwoKnobAmp(TargetBackend):
    """+65 dB clipping amp with nonlinear pre-clipping `Volume` and linear post-clipping `Output`."""

    def __init__(self, sr: int = 48_000):
        self.sr = int(sr)
        self.params = {0: 0.5, 1: 0.5}

    def list_parameters(self):
        return [
            ParamInfo(pid=0, name="Volume", min_value=0.0, max_value=1.0, default_value=0.5),
            ParamInfo(pid=1, name="Output", min_value=0.0, max_value=1.0, default_value=0.5),
        ]

    def set_param(self, pid: int, value: float) -> None:
        self.params[pid] = float(np.clip(value, 0.0, 1.0))

    def get_param(self, pid: int) -> float:
        return float(self.params[pid])

    def settle(self, full: bool = True) -> None:
        pass

    def render_mono(self, x: np.ndarray) -> np.ndarray:
        x64 = np.asarray(x, dtype=np.float64)
        # Pre-clipping gain up to ~1800x (+65 dB) at Volume=1.0
        pre_g = 20.0 + 1780.0 * (self.params[0] ** 2)
        out_g = 0.05 + 1.95 * self.params[1]
        y = np.tanh(x64 * pre_g) * out_g
        return y.astype(np.float32)


def test_amp_high_gain_autoscale_ir_and_physics_thd_roles():
    backend = _SyntheticHighGainTwoKnobAmp(sr=48_000)

    # 1. Auto-scaled bipolar IR must NOT saturate even at +65 dB gain (Volume = 1.0)
    backend.set_param(0, 1.0)
    backend.set_param(1, 0.5)
    expected_small_sig_gain = 1800.0 * (0.05 + 1.95 * 0.5)
    ir_auto = capture_bipolar_ir(backend, ir_len=128, imp_amp=1e-4, auto_scale=True)
    ir_fixed = capture_bipolar_ir(backend, ir_len=128, imp_amp=1e-4, auto_scale=False)
    assert abs(float(ir_auto[0]) - expected_small_sig_gain) / expected_small_sig_gain < 0.05
    # Without auto_scale, imp_amp=1e-4 * 1800 = 0.18 saturates tanh noticeably
    assert abs(float(ir_auto[0]) - expected_small_sig_gain) < abs(float(ir_fixed[0]) - expected_small_sig_gain)

    # 2. Physics-first THD disambiguation: `Volume` (nonlinear) != `output_gain`, `Output` (linear) == `output_gain`
    backend.set_param(0, 0.5)
    backend.set_param(1, 0.5)
    discovered = discover_active_controls(backend, engine="amp", sr=48_000)
    by_name = {c.source_name: c for c in discovered}
    assert "Volume" in by_name and "Output" in by_name
    assert by_name["Volume"].role == "gain", f"Expected Volume -> gain, got {by_name['Volume'].role}"
    assert by_name["Output"].role == "output_gain", f"Expected Output -> output_gain, got {by_name['Output'].role}"
