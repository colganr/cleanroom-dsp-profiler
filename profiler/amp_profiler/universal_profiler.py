"""
Universal Zero-Config Black-Box Device Profiler & Multi-Knob Sweep Orchestrator (`v2.5`).

Takes ANY black-box plugin (`ClapHostBackend`, `MacOSAudioUnitBackend`, or clean-room
synthetic backend) and automatically:
  1. Classifies WHAT device family it is (Tube Amp, Overdrive Pedal, Reverb, Delay,
     Chorus/Flanger, Phaser, Compressor, Tape Machine, Fuzz, or Polyphonic Synthesizer)
     via pure black-box acoustic/MIDI probes (`auto_detect.py`).
  2. Discovers WHICH knobs and toggle switches are acoustically active and what physical
     role each control performs (skipping dead/bypassed parameters automatically).
  3. Sweeps multiple steps across EVERY discovered knob and switch to measure its real
     taper LUT, Bode response, FIR table, or bracketed nonlinear weight tensor.
  4. Runs strictly held-out verification (including unseen multi-knob combinations).
  5. Exports a unified `capture_manifest.json` + Pure-Rust `captured_<engine>_weights.rs`
     (with uniform `CapturedDspEngine`) ready for one-command VST3/CLAP plugin scaffolding.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
import numpy as np

from .auto_detect import (
    DeviceDetectionResult,
    DiscoveredControl,
    detect_device_type,
    discover_active_controls,
)
from .backends.base import MidiEvent, TargetBackend
from .knob_sweep import SweepControlSpec, eval_lut_py, sweep_controls
from .linear_bode import (
    capture_bipolar_ir,
    capture_switch_combo_tensor,
    deconvolve_pre_from_total,
    ir_to_bode64,
    measure_post_ir_hard_sat,
    synthesize_min_phase_ir,
)
from .manifest import (
    build_amp_manifest,
    build_delay_manifest,
    build_pedal_manifest,
    build_studio_fx_manifest,
    build_synth_manifest,
    write_capture_bundle,
)
from .nonlinear_fit import (
    apply_post_inv_shelf,
    eval_amp_features,
    eval_pedal_features,
    fit_amp_180_weights,
    fit_pedal_126_weights,
)
from .rust_bridge import get_rust_bridge
from .stimulus import SR_DEFAULT, build_15s_composite_stimulus
from .studio_fx_profiler import (
    profile_chorus_flanger,
    profile_fdn_reverb,
    profile_fuzz_rectifier,
    profile_phaser,
    profile_program_dynamics,
    profile_tape_machine,
)
from .synth_profiler import profile_synth_patch, verify_synth_capture
from .time_mod_fx import profile_delay_bbd
from .verify import compute_null_metrics


QUALITY_PRESETS: dict[str, dict[str, Any]] = {
    "fast": {
        "sweep_steps": 5,
        "gain_brackets": 3,
        "coupled_tonestack": False,
        "tonestack_grid": 3,
    },
    "standard": {
        "sweep_steps": 9,
        "gain_brackets": 5,
        "coupled_tonestack": False,
        "tonestack_grid": 3,
    },
    "ultra": {
        "sweep_steps": 21,
        "gain_brackets": 9,
        "coupled_tonestack": True,
        "tonestack_grid": 5,
    },
}


def resolve_quality_settings(
    quality: str = "standard",
    sweep_steps: int | None = None,
    gain_brackets: int | None = None,
    coupled_tonestack: bool | None = None,
    tonestack_grid: int | None = None,
) -> dict[str, Any]:
    """Resolves a `--quality` preset merged with any explicit user resolution overrides."""
    q = str(quality or "standard").strip().lower()
    if q not in QUALITY_PRESETS:
        raise ValueError(f"Unknown quality preset {quality!r}; choose from {tuple(QUALITY_PRESETS.keys())}")
    base = dict(QUALITY_PRESETS[q])
    eff_steps = max(3, int(base["sweep_steps"] if sweep_steps is None else sweep_steps))
    eff_brackets = int(np.clip(base["gain_brackets"] if gain_brackets is None else gain_brackets, 1, 21))
    eff_coupled = bool(base["coupled_tonestack"] if coupled_tonestack is None else coupled_tonestack)
    eff_grid = int(np.clip(base["tonestack_grid"] if tonestack_grid is None else tonestack_grid, 2, 7))
    return {
        "quality": q,
        "sweep_steps": eff_steps,
        "gain_brackets": eff_brackets,
        "coupled_tonestack": eff_coupled,
        "tonestack_grid": eff_grid,
    }


def _build_gain_brackets(n_brackets: int, is_pedal: bool = False) -> list[float]:
    n = int(np.clip(n_brackets, 1, 21))
    if n == 1:
        return [0.50]
    if n == 3:
        return [0.10, 0.50, 0.95] if is_pedal else [0.15, 0.52, 0.95]
    if n == 5:
        return [0.05, 0.25, 0.50, 0.75, 1.00] if is_pedal else [0.15, 0.35, 0.55, 0.78, 1.00]
    if n == 9:
        return (
            [0.00, 0.15, 0.30, 0.45, 0.55, 0.65, 0.75, 0.85, 1.00]
            if is_pedal
            else [0.05, 0.15, 0.28, 0.42, 0.55, 0.68, 0.80, 0.90, 1.00]
        )
    lo = 0.05 if is_pedal else 0.10
    return [round(float(x), 4) for x in np.linspace(lo, 1.0, n)]


def _interp_3d_cube_py(cube_4d: np.ndarray, bass: float, middle: float, treble: float) -> np.ndarray:
    """Pure-Python trilinear mirror of `cleanroom_dsp::cepstral_fir::interp_3d_cube`."""
    g = int(cube_4d.shape[0])
    if g < 2:
        return cube_4d[0, 0, 0].astype(np.float32)
    span = float(g - 1)
    max_i = g - 2
    pb = float(np.clip(bass, 0.0, 1.0)) * span
    ib = min(int(pb), max_i)
    wb = pb - float(ib)
    pm = float(np.clip(middle, 0.0, 1.0)) * span
    im = min(int(pm), max_i)
    wm = pm - float(im)
    pt = float(np.clip(treble, 0.0, 1.0)) * span
    it = min(int(pt), max_i)
    wt = pt - float(it)

    c00 = cube_4d[ib, im, it] * (1.0 - wb) + cube_4d[ib + 1, im, it] * wb
    c01 = cube_4d[ib, im, it + 1] * (1.0 - wb) + cube_4d[ib + 1, im, it + 1] * wb
    c10 = cube_4d[ib, im + 1, it] * (1.0 - wb) + cube_4d[ib + 1, im + 1, it] * wb
    c11 = cube_4d[ib, im + 1, it + 1] * (1.0 - wb) + cube_4d[ib + 1, im + 1, it + 1] * wb
    c0 = c00 * (1.0 - wm) + c10 * wm
    c1 = c01 * (1.0 - wm) + c11 * wm
    return (c0 * (1.0 - wt) + c1 * wt).astype(np.float32)


def _interp_rows(table_2d: np.ndarray, norm: float) -> np.ndarray:
    """Linearly interpolates a `[K, M]` 2D table at `norm in [0..1]`."""
    k = len(table_2d)
    if k == 0:
        return np.zeros(0, dtype=np.float32)
    if k == 1:
        return table_2d[0].astype(np.float32)
    pos = float(np.clip(norm, 0.0, 1.0)) * float(k - 1)
    idx = min(int(pos), k - 2)
    frac = pos - float(idx)
    return ((1.0 - frac) * table_2d[idx] + frac * table_2d[idx + 1]).astype(np.float32)


def _interp_bracketed(brackets: list[float], weights: np.ndarray, norm: float) -> np.ndarray:
    n = len(brackets)
    if n <= 1:
        return weights[0].astype(np.float32)
    v = float(norm)
    if v <= brackets[0]:
        return weights[0].astype(np.float32)
    if v >= brackets[-1]:
        return weights[-1].astype(np.float32)
    for i in range(n - 1):
        if v <= brackets[i + 1]:
            span = max(brackets[i + 1] - brackets[i], 1e-6)
            a = float(np.clip((v - brackets[i]) / span, 0.0, 1.0))
            return ((1.0 - a) * weights[i] + a * weights[i + 1]).astype(np.float32)
    return weights[-1].astype(np.float32)


def _anchor_lut(raw_vals: list[float], default_norm: float, anchor_val: float, lo: float, hi: float) -> list[float]:
    """Anchors a LUT smoothly so `eval_lut(lut, default_norm) == anchor_val` without collapsing dynamic range."""
    n = len(raw_vals)
    if n <= 1:
        return [round(float(np.clip(anchor_val, lo, hi)), 5)]
    anc = float(np.clip(anchor_val, lo, hi))
    dn = float(np.clip(default_norm, 0.0, 1.0))
    cur = eval_lut_py(raw_vals, dn)
    r_lo = min(raw_vals)
    r_hi = max(raw_vals)
    if abs(cur) > 1e-4 and anc > 1e-4 and cur > 0.0 and 0.05 < dn < 0.95:
        ratio = anc / cur
        cand = [float(np.clip(v * ratio, lo, hi)) for v in raw_vals]
        if max(cand) - min(cand) > 1e-3 * max(abs(hi - lo), 1.0):
            return [round(v, 5) for v in cand]
    # Piecewise linear anchor keeping full [lo..anc] and [anc..hi] sweep range intact
    us = np.linspace(0.0, 1.0, n)
    out: list[float] = []
    span_lo = max(r_lo, lo)
    span_hi = min(r_hi, hi)
    if span_hi - span_lo < 1e-4:
        span_lo, span_hi = lo, hi
    for u in us:
        if u <= dn and dn > 1e-4:
            t = float(u / dn)
            v = min(span_lo, anc) + t * (anc - min(span_lo, anc))
        elif u >= dn and (1.0 - dn) > 1e-4:
            t = float((u - dn) / (1.0 - dn))
            v = anc + t * (max(span_hi, anc) - anc)
        else:
            v = anc
        out.append(round(float(np.clip(v, lo, hi)), 5))
    return out


def _render_aligned_mono(backend: TargetBackend, sig: np.ndarray, onset: int) -> np.ndarray:
    backend.settle(full=False)
    if onset > 0:
        x_pad = np.concatenate([sig, np.zeros(onset, dtype=np.float32)])
        y_raw = backend.render_mono(x_pad)
        return y_raw[onset : onset + len(sig)].astype(np.float32)
    return backend.render_mono(sig)[: len(sig)].astype(np.float32)


def _eval_amp_model_py(
    x_sig: np.ndarray,
    h_pre: np.ndarray,
    h_post: np.ndarray,
    w_180: np.ndarray,
    output_gain: float,
    sr: int,
) -> np.ndarray:
    u = np.convolve(x_sig.astype(np.float64), h_pre.astype(np.float64))[: len(x_sig)].astype(np.float32)
    bridge = get_rust_bridge(allow_missing=True)
    if bridge is not None:
        y_nl = bridge.render_amp_core(u, w_180, sr=sr)
    else:
        phi, sat0, pp, pz = eval_amp_features(u, sr=sr, prefer_rust=False)
        y_nl = apply_post_inv_shelf(sat0 + phi @ w_180, pp, pz)
    y_post = np.convolve(y_nl.astype(np.float64), h_post.astype(np.float64))[: len(y_nl)]
    return (y_post * float(output_gain)).astype(np.float32)


def _profile_amp_interactive(
    backend: TargetBackend,
    plugin_name: str,
    det: DeviceDetectionResult,
    discovered: list[DiscoveredControl],
    sr: int,
    sweep_steps: int,
    gain_brackets_n: int = 5,
    coupled_tonestack: bool = False,
    tonestack_grid: int = 5,
    capture_resolution: dict[str, Any] | None = None,
) -> dict[str, Any]:
    onset = det.onset_samples
    saved = {c.pid: float(backend.get_param(c.pid)) for c in discovered}
    knots = np.linspace(0.0, 1.0, max(3, sweep_steps))

    # 1. Base operating point linear factorization (H_pre, H_post)
    backend.settle(full=True)
    base_h_tot = capture_bipolar_ir(backend, ir_len=1024, onset=onset, imp_amp=1e-4)
    base_bode = ir_to_bode64(base_h_tot, sr=sr)
    base_h_post = measure_post_ir_hard_sat(backend, post_len=64, drive_amp=0.35, n_tones=24, sr=sr)
    base_h_pre = deconvolve_pre_from_total(base_h_tot, base_h_post, pre_len=1024)
    base_rms_512 = math.sqrt(float(np.mean(base_h_tot[:512].astype(np.float64) ** 2)) + 1e-18)

    stim, slices = build_15s_composite_stimulus(sr=sr)
    s_cal = slice(*slices["calibration"])
    s_ho = slice(*slices["heldout_test"])

    gain_ctrl = next((c for c in discovered if c.role == "gain"), None)
    switch_ctrls = [c for c in discovered if c.role == "pre_switch"][:4]

    # Optional coupled 3D (Bass x Middle x Treble) passive tone-stack cube
    ts_ctrls: dict[str, DiscoveredControl] = {}
    tonestack_3d_db: np.ndarray | None = None
    tonestack_3d_grid = 0
    if coupled_tonestack:
        pre_eqs = [c for c in discovered if c.role == "pre_eq"]
        c_b = next((c for c in pre_eqs if "bass" in c.control_id or "bass" in c.label.lower()), None)
        c_m = next((c for c in pre_eqs if "mid" in c.control_id or "mid" in c.label.lower()), None)
        c_t = next((c for c in pre_eqs if "treb" in c.control_id or "treb" in c.label.lower()), None)
        if c_b is not None and c_m is not None and c_t is not None and len({c_b.pid, c_m.pid, c_t.pid}) == 3:
            ts_ctrls = {"bass": c_b, "middle": c_m, "treble": c_t}
            g_n = int(np.clip(tonestack_grid, 2, 7))
            grid_pts = [float(x) for x in np.linspace(0.0, 1.0, g_n)]
            cube_raw = np.zeros((g_n, g_n, g_n, 64), dtype=np.float32)
            for bi, bv in enumerate(grid_pts):
                backend.set_param_norm(c_b.pid, bv)
                for mi, mv in enumerate(grid_pts):
                    backend.set_param_norm(c_m.pid, mv)
                    for ti, tv in enumerate(grid_pts):
                        backend.set_param_norm(c_t.pid, tv)
                        ir_ts = capture_bipolar_ir(backend, ir_len=1024, onset=onset, imp_amp=1e-4)
                        cube_raw[bi, mi, ti] = ir_to_bode64(ir_ts, sr=sr)
            tonestack_3d_db = np.clip(cube_raw - base_bode[None, None, None, :], -36.0, 36.0).astype(np.float32)
            tonestack_3d_grid = g_n
            for tc in (c_b, c_m, c_t):
                backend.set_param(tc.pid, saved[tc.pid])

    ts_pid_to_axis = {c.pid: axis for axis, c in ts_ctrls.items()}

    # 2. Non-additive 2^K switch combination tensor
    switch_combos_db: np.ndarray | None = None
    if switch_ctrls:
        switch_combos_db = capture_switch_combo_tensor(
            backend,
            [c.pid for c in switch_ctrls],
            ref_bode_64=base_bode,
            onset=onset,
            imp_amp=1e-4,
        )
        for c in switch_ctrls:
            backend.set_param(c.pid, saved[c.pid])

    # 3. Sweep every discovered control
    manifest_controls: list[dict[str, Any]] = []
    gain_bode_2d: np.ndarray | None = None
    pre_bode_by_cid: dict[str, np.ndarray] = {}
    post_bode_by_cid: dict[str, np.ndarray] = {}
    out_gain_lut: list[float] | None = None
    sw_bit_map: dict[str, int] = {c.control_id: bit for bit, c in enumerate(switch_ctrls)}

    for c in discovered:
        entry: dict[str, Any] = {
            "id": c.control_id,
            "label": c.label,
            "kind": c.control_kind,
            "role": c.role,
            "source_param": c.source_name,
            "unit": c.unit,
            "display_min": c.display_min,
            "display_max": c.display_max,
            "default_norm": c.default_norm,
            "calibrated": True,
            "targets": [],
        }
        if c.role == "pre_switch" and c.control_id in sw_bit_map:
            entry["targets"].append({"field": "switch_bit", "bit": sw_bit_map[c.control_id]})
        elif c.pid in ts_pid_to_axis:
            entry["targets"].append(
                {
                    "field": "tonestack_3d_axis",
                    "axis": ts_pid_to_axis[c.pid],
                    "grid_n": tonestack_3d_grid,
                }
            )
        elif c.role == "gain":
            bode_rows = np.zeros((len(knots), 64), dtype=np.float32)
            for k_i, u in enumerate(knots):
                backend.set_param_norm(c.pid, max(0.02, float(u)))
                ir_k = capture_bipolar_ir(backend, ir_len=1024, onset=onset, imp_amp=1e-4)
                bode_rows[k_i] = np.clip(ir_to_bode64(ir_k, sr=sr) - base_bode, -40.0, 40.0)
            backend.set_param(c.pid, saved[c.pid])
            gain_bode_2d = bode_rows
            entry["targets"].append(
                {
                    "field": "pre_bode_db",
                    "mode": "add_bode64",
                    "values_2d": [[round(float(v), 4) for v in row] for row in bode_rows],
                }
            )
            entry["targets"].append({"field": "gain_bracket", "mode": "bracket", "values": [0.0, 1.0]})
        elif c.role == "pre_eq":
            bode_rows = np.zeros((len(knots), 64), dtype=np.float32)
            for k_i, u in enumerate(knots):
                backend.set_param_norm(c.pid, float(u))
                ir_k = capture_bipolar_ir(backend, ir_len=1024, onset=onset, imp_amp=1e-4)
                bode_rows[k_i] = np.clip(ir_to_bode64(ir_k, sr=sr) - base_bode, -30.0, 30.0)
            backend.set_param(c.pid, saved[c.pid])
            pre_bode_by_cid[c.control_id] = bode_rows
            entry["targets"].append(
                {
                    "field": "pre_bode_db",
                    "mode": "add_bode64",
                    "values_2d": [[round(float(v), 4) for v in row] for row in bode_rows],
                }
            )
        elif c.role == "post_eq":
            bode_rows = np.zeros((len(knots), 64), dtype=np.float32)
            for k_i, u in enumerate(knots):
                backend.set_param_norm(c.pid, float(u))
                ir_k = capture_bipolar_ir(backend, ir_len=1024, onset=onset, imp_amp=1e-4)
                bode_rows[k_i] = np.clip(ir_to_bode64(ir_k, sr=sr) - base_bode, -30.0, 30.0)
            backend.set_param(c.pid, saved[c.pid])
            post_bode_by_cid[c.control_id] = bode_rows
            entry["targets"].append(
                {
                    "field": "post_bode_db",
                    "mode": "add_bode64",
                    "values_2d": [[round(float(v), 4) for v in row] for row in bode_rows],
                }
            )
        elif c.role == "output_gain":
            lut_vals: list[float] = []
            for u in knots:
                backend.set_param_norm(c.pid, float(u))
                ir_k = capture_bipolar_ir(backend, ir_len=512, onset=onset, imp_amp=1e-4)
                rms_k = math.sqrt(float(np.mean(ir_k.astype(np.float64) ** 2)) + 1e-18)
                lut_vals.append(round(float(rms_k / max(base_rms_512, 1e-9)), 5))
            backend.set_param(c.pid, saved[c.pid])
            out_gain_lut = lut_vals
            entry["targets"].append({"field": "output_gain", "mode": "set", "values": lut_vals})

        if entry["targets"]:
            manifest_controls.append(entry)

    if not manifest_controls:
        manifest_controls.append(
            {
                "id": "output_level",
                "label": "Level",
                "kind": "knob",
                "role": "output_gain",
                "unit": "%",
                "display_min": 0.0,
                "display_max": 100.0,
                "default_norm": 0.5,
                "calibrated": False,
                "targets": [{"field": "output_gain", "mode": "set", "values": [0.0, 0.5, 1.0, 1.5, 2.0]}],
            }
        )

    # 4. Fit multi-bracket 180-ch Bloom + Sag + 96 kHz KONE nonlinear core across Gain
    if gain_ctrl is not None and gain_bode_2d is not None:
        gain_brackets = _build_gain_brackets(gain_brackets_n, is_pedal=False)
        weights_list: list[np.ndarray] = []
        for g in gain_brackets:
            backend.set_param_norm(gain_ctrl.pid, g)
            y_cal = _render_aligned_mono(backend, stim[s_cal], onset)
            d_g = _interp_rows(gain_bode_2d, g)
            h_pre_g = synthesize_min_phase_ir(base_h_pre, d_g, sr=sr, out_len=1024, fade_len=64)
            u_cal = np.convolve(stim[s_cal].astype(np.float64), h_pre_g.astype(np.float64))[: len(stim[s_cal])].astype(np.float32)
            w_g = fit_amp_180_weights(u_cal, y_cal, h_post=base_h_post, sr=sr)
            weights_list.append(w_g)
        backend.set_param(gain_ctrl.pid, saved[gain_ctrl.pid])
        weights_by_bracket = np.stack(weights_list, axis=0)
    else:
        gain_brackets = [0.50]
        y_cal = _render_aligned_mono(backend, stim[s_cal], onset)
        u_cal = np.convolve(stim[s_cal].astype(np.float64), base_h_pre.astype(np.float64))[: len(stim[s_cal])].astype(np.float32)
        weights_by_bracket = fit_amp_180_weights(u_cal, y_cal, h_post=base_h_post, sr=sr)[None, :]

    # 5. Strictly held-out verification: (a) Base operating point, (b) Unseen multi-knob combo
    for c in discovered:
        backend.set_param(c.pid, saved[c.pid])
    y_ho_base = _render_aligned_mono(backend, stim[s_ho], onset)
    base_gain_norm = gain_ctrl.default_norm if gain_ctrl is not None else 0.5
    w_base = _interp_bracketed(gain_brackets, weights_by_bracket, base_gain_norm)
    y_pred_base = _eval_amp_model_py(stim[s_ho], base_h_pre, base_h_post, w_base, 1.0, sr)
    m_base = compute_null_metrics(y_ho_base, y_pred_base, sr=sr, label=f"{plugin_name} (Base)")

    sweep_checks: list[dict[str, Any]] = []
    if len(discovered) >= 2:
        combo_norms: dict[str, float] = {}
        pre_delta = np.zeros(64, dtype=np.float32)
        post_delta = np.zeros(64, dtype=np.float32)
        sw_mask = 0
        out_g = 1.0
        ts_vals: dict[str, float] = {"bass": 0.5, "middle": 0.5, "treble": 0.5}
        for idx, c in enumerate(discovered):
            if c.role == "pre_switch" and c.control_id in sw_bit_map:
                v = 1.0 if sw_bit_map[c.control_id] == 0 else 0.0
                if v >= 0.5:
                    sw_mask |= 1 << sw_bit_map[c.control_id]
            elif c.pid in ts_pid_to_axis:
                axis = ts_pid_to_axis[c.pid]
                v = {"bass": 0.72, "middle": 0.35, "treble": 0.78}[axis]
                ts_vals[axis] = v
            elif c.role == "gain":
                v = 0.68
                if gain_bode_2d is not None:
                    pre_delta += _interp_rows(gain_bode_2d, v)
            elif c.role == "pre_eq":
                v = 0.72 if (idx % 2 == 0) else 0.32
                pre_delta += _interp_rows(pre_bode_by_cid[c.control_id], v)
            elif c.role == "post_eq":
                v = 0.78
                post_delta += _interp_rows(post_bode_by_cid[c.control_id], v)
            elif c.role == "output_gain" and out_gain_lut is not None:
                v = 0.70
                out_g = eval_lut_py(out_gain_lut, v)
            else:
                v = c.default_norm
            combo_norms[c.control_id] = v
            backend.set_param_norm(c.pid, v)

        if tonestack_3d_db is not None and tonestack_3d_grid >= 2:
            pre_delta += _interp_3d_cube_py(tonestack_3d_db, ts_vals["bass"], ts_vals["middle"], ts_vals["treble"])
        if switch_combos_db is not None and sw_mask < len(switch_combos_db):
            pre_delta += switch_combos_db[sw_mask]

        y_ho_combo = _render_aligned_mono(backend, stim[s_ho], onset)
        h_pre_c = synthesize_min_phase_ir(base_h_pre, pre_delta, sr=sr, out_len=1024, fade_len=64)
        h_post_c = synthesize_min_phase_ir(base_h_post, post_delta, sr=sr, out_len=64, fade_len=12)
        g_c = combo_norms.get(gain_ctrl.control_id, 0.5) if gain_ctrl is not None else 0.5
        w_c = _interp_bracketed(gain_brackets, weights_by_bracket, g_c)
        y_pred_combo = _eval_amp_model_py(stim[s_ho], h_pre_c, h_post_c, w_c, out_g, sr)
        m_combo = compute_null_metrics(y_ho_combo, y_pred_combo, sr=sr, label=f"{plugin_name} (Unseen Multi-Knob)")
        sweep_checks.append(
            {
                "check": "unseen_multi_knob_combo",
                "coupled_tonestack_3d": bool(tonestack_3d_db is not None),
                "gain_brackets_used": len(gain_brackets),
                "norms": combo_norms,
                "corr_pct": round(float(m_combo.corr_pct), 4),
                "esr_raw_db": round(float(m_combo.esr_raw_db), 3),
                "mr_stft_db": round(float(m_combo.mr_stft_db), 3),
            }
        )
        for c in discovered:
            backend.set_param(c.pid, saved[c.pid])

    return build_amp_manifest(
        plugin_name=plugin_name,
        base_pre_ir=base_h_pre,
        base_post_ir=base_h_post,
        gain_brackets=gain_brackets,
        weights_by_bracket=weights_by_bracket,
        controls=manifest_controls,
        switch_combos_db=switch_combos_db,
        tonestack_3d_db=tonestack_3d_db,
        tonestack_3d_grid=tonestack_3d_grid,
        sr=sr,
        latency_samples=onset,
        held_out_metrics=m_base,
        sweep_checks=sweep_checks,
        device_detection=det.to_dict(),
        capture_resolution=capture_resolution,
    )


def _eval_pedal_model_py(
    x_sig: np.ndarray,
    h_pre: np.ndarray,
    h_post: np.ndarray,
    w_126: np.ndarray,
    level_gain: float,
    subtract_dry: bool,
) -> np.ndarray:
    bridge = get_rust_bridge(allow_missing=True)
    if bridge is not None:
        y = bridge.render_pedal_engine(x_sig, h_pre, h_post, w_126, subtract_dry=subtract_dry)
        return (y.astype(np.float64) * float(level_gain)).astype(np.float32)
    u = np.convolve(x_sig.astype(np.float64), h_pre.astype(np.float64))[: len(x_sig)].astype(np.float32)
    psi, ub = eval_pedal_features(x_sig, u, subtract_dry=subtract_dry, prefer_rust=False)
    y = np.convolve((ub + psi @ w_126).astype(np.float64), h_post.astype(np.float64))[: len(ub)]
    return (y * float(level_gain)).astype(np.float32)


def _profile_pedal_interactive(
    backend: TargetBackend,
    plugin_name: str,
    det: DeviceDetectionResult,
    discovered: list[DiscoveredControl],
    sr: int,
    sweep_steps: int,
    gain_brackets_n: int = 5,
) -> dict[str, Any]:
    onset = det.onset_samples
    saved = {c.pid: float(backend.get_param(c.pid)) for c in discovered}
    knots = np.linspace(0.0, 1.0, max(5, sweep_steps))

    backend.settle(full=True)
    base_h_tot = capture_bipolar_ir(backend, ir_len=256, onset=onset, imp_amp=1e-4)
    base_bode = ir_to_bode64(base_h_tot, sr=sr)
    base_h_post = measure_post_ir_hard_sat(backend, post_len=256, drive_amp=0.35, n_tones=24, sr=sr)
    base_h_pre = deconvolve_pre_from_total(base_h_tot, base_h_post, pre_len=256)
    base_rms = math.sqrt(float(np.mean(base_h_tot.astype(np.float64) ** 2)) + 1e-18)

    stim, slices = build_15s_composite_stimulus(sr=sr)
    s_cal = slice(*slices["calibration"])
    s_ho = slice(*slices["heldout_test"])

    # Auto-detect TS/Klon clean-bleed (`subtract_dry=True`) vs series clipper (`False`)
    y_cal_base = _render_aligned_mono(backend, stim[s_cal], onset)
    w_t = fit_pedal_126_weights(stim[s_cal], y_cal_base, base_h_pre, base_h_post, level_gain=1.0, subtract_dry=True)
    w_f = fit_pedal_126_weights(stim[s_cal], y_cal_base, base_h_pre, base_h_post, level_gain=1.0, subtract_dry=False)
    p_t = _eval_pedal_model_py(stim[s_cal], base_h_pre, base_h_post, w_t, 1.0, True)
    p_f = _eval_pedal_model_py(stim[s_cal], base_h_pre, base_h_post, w_f, 1.0, False)
    c_t = compute_null_metrics(y_cal_base, p_t, sr=sr).corr_pct
    c_f = compute_null_metrics(y_cal_base, p_f, sr=sr).corr_pct
    subtract_dry = bool(c_t >= c_f)

    drive_ctrl = next((c for c in discovered if c.role == "drive"), None)
    tone_ctrl = next((c for c in discovered if c.role == "tone"), None)
    level_ctrl = next((c for c in discovered if c.role == "level"), None)
    mix_ctrl = next((c for c in discovered if c.role == "mix"), None)

    # Sweep Pre-FIRs across Drive
    if drive_ctrl is not None:
        pre_irs = np.zeros((len(knots), 256), dtype=np.float32)
        for k_i, u in enumerate(knots):
            backend.set_param_norm(drive_ctrl.pid, float(u))
            ir_k = capture_bipolar_ir(backend, ir_len=256, onset=onset, imp_amp=1e-4)
            pre_irs[k_i] = deconvolve_pre_from_total(ir_k, base_h_post, pre_len=256)
        backend.set_param(drive_ctrl.pid, saved[drive_ctrl.pid])
    else:
        pre_irs = np.stack([base_h_pre, base_h_pre], axis=0)

    # Sweep Post-FIRs across Tone
    if tone_ctrl is not None:
        post_irs = np.zeros((len(knots), 256), dtype=np.float32)
        for k_i, u in enumerate(knots):
            backend.set_param_norm(tone_ctrl.pid, float(u))
            ir_k = capture_bipolar_ir(backend, ir_len=256, onset=onset, imp_amp=1e-4)
            delta_db = np.clip(ir_to_bode64(ir_k, sr=sr) - base_bode, -30.0, 30.0)
            post_irs[k_i] = synthesize_min_phase_ir(base_h_post, delta_db, sr=sr, out_len=256, fade_len=16)
        backend.set_param(tone_ctrl.pid, saved[tone_ctrl.pid])
    else:
        post_irs = np.stack([base_h_post, base_h_post], axis=0)

    # Sweep Level taper LUT
    if level_ctrl is not None:
        lvl_vals: list[float] = []
        for u in knots:
            backend.set_param_norm(level_ctrl.pid, float(u))
            ir_k = capture_bipolar_ir(backend, ir_len=256, onset=onset, imp_amp=1e-4)
            rms_k = math.sqrt(float(np.mean(ir_k.astype(np.float64) ** 2)) + 1e-18)
            lvl_vals.append(round(float(rms_k / max(base_rms, 1e-9)), 5))
        backend.set_param(level_ctrl.pid, saved[level_ctrl.pid])
        level_lut = np.asarray(lvl_vals, dtype=np.float32)
    else:
        level_lut = np.array([1.0, 1.0], dtype=np.float32)

    # Fit multi-bracket Drive weights (126-ch 3-pole + KONE)
    if drive_ctrl is not None:
        drive_brackets = _build_gain_brackets(gain_brackets_n, is_pedal=True)
        w_list: list[np.ndarray] = []
        for d in drive_brackets:
            backend.set_param_norm(drive_ctrl.pid, d)
            y_cal_d = _render_aligned_mono(backend, stim[s_cal], onset)
            h_pre_d = _interp_rows(pre_irs, d)
            w_d = fit_pedal_126_weights(
                stim[s_cal], y_cal_d, h_pre_d, base_h_post, level_gain=1.0, subtract_dry=subtract_dry
            )
            w_list.append(w_d)
        backend.set_param(drive_ctrl.pid, saved[drive_ctrl.pid])
        weights_by_bracket = np.stack(w_list, axis=0)
    else:
        drive_brackets = [0.50]
        weights_by_bracket = (w_t if subtract_dry else w_f)[None, :]

    # Build manifest control entries
    manifest_controls: list[dict[str, Any]] = []
    for c in discovered:
        entry = {
            "id": c.control_id,
            "label": c.label,
            "kind": c.control_kind,
            "role": c.role,
            "source_param": c.source_name,
            "unit": c.unit,
            "display_min": c.display_min,
            "display_max": c.display_max,
            "default_norm": c.default_norm,
            "calibrated": True,
            "targets": [],
        }
        if c.role == "drive":
            entry["targets"].append({"field": "pre_irs", "mode": "table_2d", "values": [round(float(x), 4) for x in knots]})
        elif c.role == "tone":
            entry["targets"].append({"field": "post_irs", "mode": "table_2d", "values": [round(float(x), 4) for x in knots]})
        elif c.role == "level":
            entry["targets"].append({"field": "level_gain", "mode": "set", "values": [round(float(x), 5) for x in level_lut]})
        elif c.role == "mix":
            entry["targets"].append({"field": "mix", "mode": "set", "values": [round(float(x), 4) for x in knots]})
        if entry["targets"]:
            manifest_controls.append(entry)

    if not manifest_controls:
        manifest_controls.append(
            {
                "id": "level",
                "label": "Level",
                "kind": "knob",
                "role": "level",
                "unit": "%",
                "display_min": 0.0,
                "display_max": 100.0,
                "default_norm": 0.5,
                "calibrated": False,
                "targets": [{"field": "level_gain", "mode": "set", "values": [0.0, 0.5, 1.0, 1.5, 2.0]}],
            }
        )

    # Held-out verification at base + unseen Drive/Tone/Level combo
    for c in discovered:
        backend.set_param(c.pid, saved[c.pid])
    y_ho_base = _render_aligned_mono(backend, stim[s_ho], onset)
    d0 = drive_ctrl.default_norm if drive_ctrl else 0.5
    t0 = tone_ctrl.default_norm if tone_ctrl else 0.5
    l0 = level_ctrl.default_norm if level_ctrl else 0.5
    y_pred_base = _eval_pedal_model_py(
        stim[s_ho],
        _interp_rows(pre_irs, d0),
        _interp_rows(post_irs, t0),
        _interp_bracketed(drive_brackets, weights_by_bracket, d0),
        eval_lut_py(level_lut, l0),
        subtract_dry,
    )
    m_base = compute_null_metrics(y_ho_base, y_pred_base, sr=sr, label=f"{plugin_name} (Base)")

    sweep_checks: list[dict[str, Any]] = []
    if drive_ctrl or tone_ctrl or level_ctrl:
        dc, tc, lc = 0.72, 0.35, 0.68
        combo_norms: dict[str, float] = {}
        if drive_ctrl:
            backend.set_param_norm(drive_ctrl.pid, dc)
            combo_norms[drive_ctrl.control_id] = dc
        if tone_ctrl:
            backend.set_param_norm(tone_ctrl.pid, tc)
            combo_norms[tone_ctrl.control_id] = tc
        if level_ctrl:
            backend.set_param_norm(level_ctrl.pid, lc)
            combo_norms[level_ctrl.control_id] = lc
        y_ho_c = _render_aligned_mono(backend, stim[s_ho], onset)
        y_pred_c = _eval_pedal_model_py(
            stim[s_ho],
            _interp_rows(pre_irs, dc if drive_ctrl else d0),
            _interp_rows(post_irs, tc if tone_ctrl else t0),
            _interp_bracketed(drive_brackets, weights_by_bracket, dc if drive_ctrl else d0),
            eval_lut_py(level_lut, lc if level_ctrl else l0),
            subtract_dry,
        )
        m_c = compute_null_metrics(y_ho_c, y_pred_c, sr=sr, label=f"{plugin_name} (Unseen Multi-Knob)")
        sweep_checks.append(
            {
                "check": "unseen_multi_knob_combo",
                "norms": combo_norms,
                "corr_pct": round(float(m_c.corr_pct), 4),
                "esr_raw_db": round(float(m_c.esr_raw_db), 3),
                "mr_stft_db": round(float(m_c.mr_stft_db), 3),
            }
        )
        for c in discovered:
            backend.set_param(c.pid, saved[c.pid])

    return build_pedal_manifest(
        plugin_name=plugin_name,
        pre_irs=pre_irs,
        post_irs=post_irs,
        level_lut=level_lut,
        drive_brackets=drive_brackets,
        weights_by_bracket=weights_by_bracket,
        controls=manifest_controls,
        subtract_dry=subtract_dry,
        sr=sr,
        latency_samples=onset,
        held_out_metrics=m_base,
        sweep_checks=sweep_checks,
        device_detection=det.to_dict(),
    )


def _profile_delay_interactive(
    backend: TargetBackend,
    plugin_name: str,
    det: DeviceDetectionResult,
    discovered: list[DiscoveredControl],
    sr: int,
    sweep_steps: int,
) -> dict[str, Any]:
    onset = det.onset_samples
    saved = {c.pid: float(backend.get_param(c.pid)) for c in discovered}
    knots = np.linspace(0.0, 1.0, max(5, sweep_steps))

    c_time = next((c for c in discovered if c.role == "delay_time"), None)
    c_fb = next((c for c in discovered if c.role == "feedback"), None)
    c_mix = next((c for c in discovered if c.role in ("mix", "return_gain")), None)
    c_tone = next((c for c in discovered if c.role == "tone"), None)

    if c_time is None or c_fb is None or c_mix is None:
        # Fallback cleanly to studio_fx FDN/delay capture if delay lacks standard trio
        return _profile_studio_fx_interactive(backend, plugin_name, det, discovered, sr, sweep_steps, "fdn_reverb")

    r_dly = profile_delay_bbd(
        backend,
        c_time.pid,
        c_fb.pid,
        c_mix.pid,
        c_tone.pid if c_tone is not None else None,
        onset=onset,
        n_steps=len(knots),
        sr=sr,
    )

    # Measure Mix dry/wet taper LUT cleanly
    dry_lut: list[float] = []
    wet_lut: list[float] = []
    pre_pad = 256
    imp = np.zeros(pre_pad + onset + int(0.45 * sr), dtype=np.float32)
    imp[pre_pad] = 0.08
    dry_pk = pre_pad + onset

    backend.set_param_norm(c_time.pid, 0.20)
    backend.set_param_norm(c_fb.pid, 0.0)
    if c_tone is not None:
        backend.set_param_norm(c_tone.pid, 1.0)
    backend.set_param_norm(c_mix.pid, 1.0)
    backend.settle(full=True)
    y_w100 = backend.render_mono(imp).astype(np.float64) / 0.08
    r1_pk_ref = max(float(np.max(np.abs(y_w100[dry_pk + 64 :]))), 1e-6)

    for u in knots:
        backend.set_param_norm(c_mix.pid, float(u))
        backend.settle(full=True)
        ym = backend.render_mono(imp).astype(np.float64) / 0.08
        dry_lut.append(round(max(0.0, float(ym[dry_pk])), 5))
        wet_pk = float(np.max(np.abs(ym[dry_pk + 64 :])))
        wet_lut.append(round(max(0.0, wet_pk / r1_pk_ref), 5))

    for c in discovered:
        backend.set_param(c.pid, saved[c.pid])
    backend.settle(full=True)

    r_dly["base_dry_gain"] = eval_lut_py(dry_lut, c_mix.default_norm)
    r_dly["base_wet_gain"] = eval_lut_py(wet_lut, c_mix.default_norm)

    manifest_controls: list[dict[str, Any]] = []
    for c in discovered:
        entry = {
            "id": c.control_id,
            "label": c.label,
            "kind": c.control_kind,
            "role": c.role,
            "source_param": c.source_name,
            "unit": c.unit,
            "display_min": c.display_min,
            "display_max": c.display_max,
            "default_norm": c.default_norm,
            "calibrated": True,
            "targets": [],
        }
        if c.pid == c_time.pid:
            entry["targets"].append(
                {"field": "delay_samples", "mode": "set", "values": [round(float(v), 2) for v in r_dly["delay_samples"]]}
            )
        elif c.pid == c_fb.pid:
            entry["targets"].append(
                {"field": "feedback_gain", "mode": "set", "values": [round(float(np.clip(v, 0.0, 0.96)), 5) for v in r_dly["fb_gain"]]}
            )
        elif c.pid == c_mix.pid:
            entry["targets"].append({"field": "dry_gain", "mode": "set", "values": dry_lut})
            entry["targets"].append({"field": "wet_gain", "mode": "set", "values": wet_lut})
        elif c_tone is not None and c.pid == c_tone.pid:
            entry["targets"].append(
                {
                    "field": "loop_fir",
                    "mode": "table_2d",
                    "values_2d": [[round(float(v), 6) for v in row] for row in r_dly["loop_firs"]],
                }
            )
        if entry["targets"]:
            manifest_controls.append(entry)

    sweep_checks = [
        {
            "check": "delay_bbd_structure",
            "loop_extra_delay": int(r_dly["loop_extra_delay"]),
            "loop_min_corr_pct": float(r_dly["loop_min_corr_pct"]),
            "delay_samples_range": [
                round(float(np.min(r_dly["delay_samples"])), 1),
                round(float(np.max(r_dly["delay_samples"])), 1),
            ],
        }
    ]
    return build_delay_manifest(
        plugin_name=plugin_name,
        delay_capture=r_dly,
        controls=manifest_controls,
        sr=sr,
        latency_samples=onset,
        sweep_checks=sweep_checks,
        device_detection=det.to_dict(),
    )


def _profile_studio_fx_interactive(
    backend: TargetBackend,
    plugin_name: str,
    det: DeviceDetectionResult,
    discovered: list[DiscoveredControl],
    sr: int,
    sweep_steps: int,
    engine_name: str,
) -> dict[str, Any]:
    dispatch = {
        "chorus_flanger": profile_chorus_flanger,
        "phaser": profile_phaser,
        "fdn_reverb": profile_fdn_reverb,
        "program_dynamics": profile_program_dynamics,
        "tape_machine": profile_tape_machine,
        "fuzz_rectifier": profile_fuzz_rectifier,
    }
    fx_type = engine_name if engine_name in dispatch else "fdn_reverb"
    onset = det.onset_samples
    cap = dispatch[fx_type](backend, sr=sr, onset=onset)

    specs: list[SweepControlSpec] = []
    for c in discovered:
        specs.append(
            SweepControlSpec(
                control_id=c.control_id,
                label=c.label,
                role=c.role,
                source_param=c.pid,
                unit=c.unit,
                display_min=c.display_min,
                display_max=c.display_max,
                target_field=c.target_field,
            )
        )

    sweep_res = None
    if specs:
        sweep_res = sweep_controls(
            backend,
            fx_type=fx_type,
            base_capture=cap,
            specs=specs,
            sr=sr,
            onset=onset,
            n_steps=max(5, sweep_steps),
        )

    return build_studio_fx_manifest(
        plugin_name=plugin_name,
        fx_type=fx_type,
        base_capture=cap,
        controls=sweep_res["controls"] if sweep_res else None,
        base_params_override=sweep_res["base_params_updated"] if sweep_res else None,
        latency_samples=max(onset, int(getattr(backend, "latency_samples", 0) or 0)),
        sweep_checks=sweep_res["sweep_checks"] if sweep_res else None,
        device_detection=det.to_dict(),
    )


def _measure_synth_note_envelope_stats(
    backend: TargetBackend,
    sr: int,
    note_dur_s: float = 0.25,
    total_s: float = 0.65,
) -> dict[str, float]:
    """Quick single-note MIDI probe measuring attack time, sustain ratio, release time, RMS & width."""
    n_on = 128
    n_off = n_on + int(note_dur_s * sr)
    n_tot = int(total_s * sr)
    ev = [MidiEvent.note_on(n_on, 60, 110), MidiEvent.note_off(n_off, 60)]
    backend.settle(full=True)
    yl, yr = backend.render_midi_stereo(ev, n_tot)
    mono = 0.5 * (yl.astype(np.float64) + yr.astype(np.float64))
    side = 0.5 * (yl.astype(np.float64) - yr.astype(np.float64))
    win = max(int(0.008 * sr), 32)
    env = np.sqrt(np.convolve(mono * mono, np.ones(win) / float(win), mode="same") + 1e-16)
    hold_env = env[n_on:n_off]
    pk_val = float(np.max(hold_env)) if len(hold_env) else 0.0
    pk_idx = int(np.argmax(hold_env)) if len(hold_env) else 0
    atk_s = max(0.001, float(pk_idx) / float(sr))

    sus_seg = hold_env[int(len(hold_env) * 0.70) :] if len(hold_env) > 32 else hold_env
    sus_val = float(np.mean(sus_seg)) if len(sus_seg) else 0.0
    sus_ratio = float(np.clip(sus_val / max(pk_val, 1e-6), 0.0, 1.0))

    # Decay time: from peak down to midpoint between peak and sustain
    dec_s = 0.20
    if pk_val > sus_val * 1.15 and pk_idx + 16 < len(hold_env):
        mid_lvl = sus_val + (pk_val - sus_val) * 0.37
        after_pk = hold_env[pk_idx:]
        below = np.where(after_pk <= mid_lvl)[0]
        if len(below) > 0:
            dec_s = max(0.01, float(below[0]) / float(sr))

    # Release time: from note_off down to 10% (-20 dB) of note_off level
    rel_env = env[n_off:]
    rel_start = float(rel_env[0]) if len(rel_env) else 0.0
    rel_s = 0.15
    if rel_start > 1e-5:
        below_r = np.where(rel_env <= rel_start * 0.10)[0]
        if len(below_r) > 0:
            rel_s = max(0.005, float(below_r[0]) / float(sr))
        else:
            rel_s = max(0.05, float(len(rel_env)) / float(sr))

    rms_m = math.sqrt(float(np.mean(mono[n_on:n_off] ** 2)) + 1e-18)
    rms_s = math.sqrt(float(np.mean(side[n_on:n_off] ** 2)) + 1e-18)
    width = float(np.clip(rms_s / max(rms_m, 1e-6), 0.0, 1.0))
    return {
        "atk_s": atk_s,
        "dec_s": dec_s,
        "sus_ratio": sus_ratio,
        "rel_s": rel_s,
        "rms": rms_m,
        "width": width,
    }


def _profile_synth_interactive(
    backend: TargetBackend,
    plugin_name: str,
    det: DeviceDetectionResult,
    discovered: list[DiscoveredControl],
    sr: int,
    sweep_steps: int,
) -> dict[str, Any]:
    all_params = backend.list_parameters()
    saved = {c.pid: float(backend.get_param(c.pid)) for c in discovered}

    def pid_for(role_name: str) -> int | None:
        c = next((x for x in discovered if x.role == role_name), None)
        return c.pid if c is not None else None

    # Find optional Filter On switch for clean raw-oscillator wavetable extraction
    pid_filter_on = next(
        (p.pid for p in all_params if "filter on" in p.name.lower() or "filter 1 on" in p.name.lower()),
        None,
    )

    eff_synth_steps = max(5, int(sweep_steps))
    n_wt_frames = 5 if eff_synth_steps <= 6 else (9 if eff_synth_steps <= 12 else 13)

    model = profile_synth_patch(
        backend,
        name=plugin_name,
        pid_frame=pid_for("wt_frame"),
        pid_cutoff=pid_for("filter_cutoff"),
        pid_resonance=pid_for("filter_resonance"),
        pid_filter_drive=pid_for("filter_drive"),
        pid_filter_on=pid_filter_on,
        pid_filter_env_depth=pid_for("filter_env_depth"),
        pid_unison_voices=pid_for("unison_voices"),
        n_frames=n_wt_frames,
        n_harmonics=64,
        cutoff_steps=eff_synth_steps,
        sr=sr,
    )
    ver = verify_synth_capture(backend, model, label=plugin_name)
    p60 = model.params_60

    knots_5 = np.linspace(0.0, 1.0, eff_synth_steps)
    manifest_controls: list[dict[str, Any]] = []

    for c in discovered:
        entry: dict[str, Any] = {
            "id": c.control_id,
            "label": c.label,
            "kind": c.control_kind,
            "role": c.role,
            "source_param": c.source_name,
            "unit": c.unit,
            "display_min": c.display_min,
            "display_max": c.display_max,
            "default_norm": c.default_norm,
            "calibrated": True,
            "targets": [],
        }
        r = c.role
        if r == "filter_cutoff":
            base_fc = float(np.clip(float(p60[24]), 45.0, float(sr) * 0.43))
            use_measured = False
            if model.cutoff_hz_lut is not None and len(model.cutoff_hz_lut) >= 3:
                raw_fc = [float(v) for v in model.cutoff_hz_lut]
                # Require genuine monotonic sweep across at least 1.5 octaves; otherwise build
                # a clean exponential Hz taper anchored through the captured base cutoff.
                diffs = [raw_fc[i + 1] - raw_fc[i] for i in range(len(raw_fc) - 1)]
                if (
                    raw_fc[-1] > raw_fc[0] * 2.8
                    and sum(1 for d in diffs if d >= -15.0) >= len(diffs) - 1
                ):
                    use_measured = True
                    fc_lut = _anchor_lut(raw_fc, c.default_norm, base_fc, 25.0, float(sr) * 0.43)
            if not use_measured:
                raw_fc = [float(35.0 * ((18000.0 / 35.0) ** u)) for u in knots_5]
                fc_lut = _anchor_lut(raw_fc, c.default_norm, base_fc, 25.0, float(sr) * 0.43)
            entry["display_min"] = round(min(fc_lut), 1)
            entry["display_max"] = round(max(fc_lut), 1)
            entry["unit"] = "Hz"
            entry["targets"].append({"field": "filter_cutoff_hz", "mode": "set", "values": fc_lut})
        elif r == "wt_frame":
            vals = [round(float(u), 4) for u in knots_5]
            entry["targets"].append({"field": "osc1_frame", "mode": "set", "values": vals})
        elif r == "filter_resonance":
            raw_res = [round(float(u * 0.92), 4) for u in knots_5]
            res_lut = _anchor_lut(raw_res, c.default_norm, float(p60[25]), 0.0, 0.96)
            entry["targets"].append({"field": "filter_resonance", "mode": "set", "values": res_lut})
        elif r == "filter_drive":
            raw_drv = [0.6 + 5.4 * (float(u) ** 1.4) for u in knots_5]
            drv_lut = _anchor_lut(raw_drv, c.default_norm, max(0.5, float(p60[19])), 0.25, 10.0)
            entry["targets"].append({"field": "filter.drive", "mode": "set", "values": drv_lut})
        elif r == "filter_env_depth":
            base_ed = float(p60[27])
            raw_ed = [float(u * 6.0) for u in knots_5]
            ed_lut = _anchor_lut(raw_ed, c.default_norm, base_ed, -6.0, 8.0)
            entry["targets"].append({"field": "filter_env_depth_oct", "mode": "set", "values": ed_lut})
        elif r == "filter_keytrack":
            raw_kt = [float(u) for u in knots_5]
            kt_lut = _anchor_lut(raw_kt, c.default_norm, float(p60[26]), 0.0, 1.0)
            entry["targets"].append({"field": "filter_keytrack", "mode": "set", "values": kt_lut})
        elif r in ("amp_attack", "amp_decay", "amp_sustain", "amp_release"):
            meas: list[float] = []
            for u in knots_5:
                backend.set_param_norm(c.pid, float(u))
                st = _measure_synth_note_envelope_stats(backend, sr=sr)
                if r == "amp_attack":
                    meas.append(st["atk_s"])
                elif r == "amp_decay":
                    meas.append(st["dec_s"])
                elif r == "amp_sustain":
                    meas.append(st["sus_ratio"])
                else:
                    meas.append(st["rel_s"])
            backend.set_param(c.pid, saved[c.pid])
            p_idx = {"amp_attack": 30, "amp_decay": 32, "amp_sustain": 33, "amp_release": 34}[r]
            f_name = {
                "amp_attack": "amp_env.attack_s",
                "amp_decay": "amp_env.decay_s",
                "amp_sustain": "amp_env.sustain",
                "amp_release": "amp_env.release_s",
            }[r]
            lo_b, hi_b = (0.0, 1.0) if r == "amp_sustain" else (0.001, 4.0)
            lut = _anchor_lut(meas, c.default_norm, float(p60[p_idx]), lo_b, hi_b)
            entry["targets"].append({"field": f_name, "mode": "set", "values": lut})
        elif r == "unison_detune":
            raw_dt = [float(u * 45.0) for u in knots_5]
            dt_lut = _anchor_lut(raw_dt, c.default_norm, float(p60[6]), 0.0, 80.0)
            entry["targets"].append({"field": "unison_detune_cents", "mode": "set", "values": dt_lut})
        elif r == "unison_spread":
            meas_w: list[float] = []
            for u in knots_5:
                backend.set_param_norm(c.pid, float(u))
                meas_w.append(_measure_synth_note_envelope_stats(backend, sr=sr, note_dur_s=0.18, total_s=0.32)["width"])
            backend.set_param(c.pid, saved[c.pid])
            sp_lut = _anchor_lut(meas_w, c.default_norm, float(p60[7]), 0.0, 1.0)
            entry["targets"].append({"field": "unison_stereo_spread", "mode": "set", "values": sp_lut})
        elif r == "unison_voices":
            entry["targets"].append(
                {"field": "unison_voices", "mode": "set", "values": [1.0, 2.0, 4.0, 6.0, 8.0]}
            )
        elif r == "fm_index":
            raw_fm = [float(u * 4.5) for u in knots_5]
            fm_lut = _anchor_lut(raw_fm, c.default_norm, float(p60[12]), 0.0, 8.0)
            entry["targets"].append({"field": "fm_index", "mode": "set", "values": fm_lut})
        elif r == "master_gain":
            meas_g: list[float] = []
            for u in knots_5:
                backend.set_param_norm(c.pid, float(u))
                meas_g.append(_measure_synth_note_envelope_stats(backend, sr=sr, note_dur_s=0.15, total_s=0.25)["rms"])
            backend.set_param(c.pid, saved[c.pid])
            mg_lut = _anchor_lut(meas_g, c.default_norm, max(0.05, float(p60[56])), 0.0, 4.0)
            entry["targets"].append({"field": "master_gain", "mode": "set", "values": mg_lut})

        if entry["targets"]:
            manifest_controls.append(entry)

    # Guarantee at least Filter Cutoff + Master Volume if synth exposed zero active params
    if not manifest_controls:
        manifest_controls = [
            {
                "id": "filter_cutoff",
                "label": "Filter Cutoff",
                "kind": "knob",
                "role": "filter_cutoff",
                "unit": "Hz",
                "display_min": 40.0,
                "display_max": 16000.0,
                "default_norm": 0.5,
                "calibrated": False,
                "targets": [
                    {
                        "field": "filter_cutoff_hz",
                        "mode": "set",
                        "values": [40.0, 220.0, float(p60[24]), 4800.0, 16000.0],
                    }
                ],
            },
            {
                "id": "master_gain",
                "label": "Master",
                "kind": "knob",
                "role": "master_gain",
                "unit": "%",
                "display_min": 0.0,
                "display_max": 100.0,
                "default_norm": 0.5,
                "calibrated": False,
                "targets": [
                    {
                        "field": "master_gain",
                        "mode": "set",
                        "values": [0.0, float(p60[56]) * 0.5, float(p60[56]), float(p60[56]) * 1.5, float(p60[56]) * 2.0],
                    }
                ],
            },
        ]

    ver_block = {
        "held_out_mean_corr_pct": round(float(ver["mean_corr_pct"]), 4),
        "held_out_mean_mr_stft_db": round(float(ver["mean_mr_stft_db"]), 3),
        "stereo_width_delta_db": round(float(ver["stereo_width_delta_db"]), 3),
    }
    return build_synth_manifest(
        plugin_name=plugin_name,
        params_60=model.params_60,
        wt_cos=model.wt_cos,
        wt_sin=model.wt_sin,
        controls=manifest_controls,
        sr=sr,
        latency_samples=0,
        verification=ver_block,
        device_detection=det.to_dict(),
    )


def auto_profile_backend(
    backend: TargetBackend,
    out_dir: str | Path,
    plugin_name: str | None = None,
    engine_override: str | None = None,
    metadata: dict[str, Any] | None = None,
    sr: int = SR_DEFAULT,
    quality: str = "standard",
    sweep_steps: int | None = None,
    gain_brackets: int | None = None,
    coupled_tonestack: bool | None = None,
    tonestack_grid: int | None = None,
    max_controls: int = 8,
) -> dict[str, Any]:
    """
    Zero-config end-to-end black-box profiler:
      1. Resolves capture resolution (`--quality fast|standard|ultra` + any explicit step/bracket overrides)
      2. Detects device family & onset latency (`detect_device_type`)
      3. Discovers all acoustically active knobs & toggles (`discover_active_controls`)
      4. Sweeps multi-step curves, non-additive switch combos, optional 3D TMB cubes, and nonlinear brackets
      5. Writes `capture_manifest.json` + `captured_<engine>_weights.rs` into `out_dir`
    """
    res_cfg = resolve_quality_settings(
        quality=quality,
        sweep_steps=sweep_steps,
        gain_brackets=gain_brackets,
        coupled_tonestack=coupled_tonestack,
        tonestack_grid=tonestack_grid,
    )
    eff_steps = int(res_cfg["sweep_steps"])
    eff_brackets = int(res_cfg["gain_brackets"])
    eff_coupled = bool(res_cfg["coupled_tonestack"])
    eff_ts_grid = int(res_cfg["tonestack_grid"])

    meta = metadata or {}
    det = detect_device_type(backend, metadata=meta, sr=sr)
    if engine_override:
        det = DeviceDetectionResult(
            engine=str(engine_override),
            device_family=f"User-Specified ({engine_override})",
            confidence=1.0,
            onset_samples=det.onset_samples,
            acoustic_evidence=det.acoustic_evidence,
            reasons=[f"Explicit --engine {engine_override} override"] + det.reasons,
        )

    engine = det.engine
    # Map harmonic_trem / envelope_filter / spring_reverb cleanly into supported interactive engines
    if engine == "spring_reverb":
        engine = "fdn_reverb"
    elif engine in ("harmonic_trem", "envelope_filter"):
        engine = "phaser" if engine == "harmonic_trem" else "chorus_flanger"

    discovered = discover_active_controls(
        backend,
        engine=engine,
        sr=sr,
        onset=det.onset_samples,
        max_controls=max_controls,
    )

    name = plugin_name or str(meta.get("name") or f"Captured {engine.replace('_', ' ').title()}")

    if engine == "amp":
        manifest = _profile_amp_interactive(
            backend,
            name,
            det,
            discovered,
            sr=sr,
            sweep_steps=eff_steps,
            gain_brackets_n=eff_brackets,
            coupled_tonestack=eff_coupled,
            tonestack_grid=eff_ts_grid,
            capture_resolution=res_cfg,
        )
    elif engine == "pedal":
        manifest = _profile_pedal_interactive(
            backend,
            name,
            det,
            discovered,
            sr=sr,
            sweep_steps=eff_steps,
            gain_brackets_n=eff_brackets,
        )
    elif engine == "delay_bbd":
        manifest = _profile_delay_interactive(backend, name, det, discovered, sr=sr, sweep_steps=eff_steps)
    elif engine == "synth":
        manifest = _profile_synth_interactive(backend, name, det, discovered, sr=sr, sweep_steps=eff_steps)
    else:
        manifest = _profile_studio_fx_interactive(
            backend, name, det, discovered, sr=sr, sweep_steps=eff_steps, engine_name=engine
        )

    manifest["capture_resolution"] = res_cfg
    manifest_path, rs_path = write_capture_bundle(out_dir, manifest)
    return {
        "detection": det,
        "discovered_controls": discovered,
        "capture_resolution": res_cfg,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "weights_path": rs_path,
    }
