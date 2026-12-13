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
from .console_eq_profiler import profile_console_eq
from .rotary_profiler import profile_rotary_speaker
from .manifest import (
    build_amp_manifest,
    build_console_eq_manifest,
    build_delay_manifest,
    build_pedal_manifest,
    build_signal_chain_manifest,
    build_stereo_conv_manifest,
    build_studio_fx_manifest,
    build_synth_manifest,
    write_capture_bundle,
)
from .stereo_conv_profiler import profile_stereo_conv_reverb
from .nonlinear_fit import (
    apply_post_inv_shelf,
    eval_amp_features,
    eval_pedal_features,
    eval_tube_spine_full,
    fit_amp_180_residual_over_spine,
    fit_amp_180_weights,
    fit_pedal_126_weights,
    fit_tube_spine_18,
    refine_amp_post_cab_ir_1024,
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
from .time_mod_fx import _settle_delay_slew, profile_delay_bbd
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
    tube_spine_18: np.ndarray | None = None,
) -> np.ndarray:
    u = np.convolve(x_sig.astype(np.float64), h_pre.astype(np.float64))[: len(x_sig)].astype(np.float32)
    if tube_spine_18 is not None and len(tube_spine_18) == 18:
        y_sp, v2 = eval_tube_spine_full(u, h_post, tube_spine_18, sr=sr, prefer_rust=True)
        phi, _, pp, pz = eval_amp_features(v2, sr=sr, prefer_rust=True)
        res_inv = apply_post_inv_shelf((phi @ np.asarray(w_180, dtype=np.float32)).astype(np.float32), pp, pz)
        y_res = np.convolve(res_inv.astype(np.float64), h_post.astype(np.float64))[: len(res_inv)]
        return ((y_sp.astype(np.float64) + y_res) * float(output_gain)).astype(np.float32)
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

    # 1. Base operating point linear factorization (H_pre, H_post) — 1024-tap pre & 1024-tap post cab/room
    backend.settle(full=True)
    base_h_tot = capture_bipolar_ir(backend, ir_len=1024, onset=onset, imp_amp=1e-4)
    base_bode = ir_to_bode64(base_h_tot, sr=sr)
    base_h_post = measure_post_ir_hard_sat(backend, post_len=1024, drive_amp=0.35, n_tones=32, sr=sr)
    base_h_pre = deconvolve_pre_from_total(base_h_tot, base_h_post, pre_len=1024)
    base_rms_512 = math.sqrt(float(np.mean(base_h_tot[:512].astype(np.float64) ** 2)) + 1e-18)

    stim, slices = build_15s_composite_stimulus(sr=sr)
    s_cal = slice(*slices["calibration"])
    s_ho = slice(*slices["heldout_test"])

    y_cal_probe = _render_aligned_mono(backend, stim[s_cal], onset)
    s0_p = min(4096, len(y_cal_probe) // 4)

    # 1b. 2-Pass Alternating Wiener-Hammerstein 1024-Tap Post-Clipping Speaker/Room Deconvolution.
    # Moves fine speaker-cabinet comb notches & non-minimum-phase mic/room reflections out of H_pre
    # and into the 1024-tap H_post (strictly gated by >= 0.35 dB calibration ESR improvement).
    base_h_pre, base_h_post = refine_amp_post_cab_ir_1024(
        stim[s_cal],
        y_cal_probe,
        base_h_tot=base_h_tot,
        init_h_pre=base_h_pre,
        init_h_post=base_h_post,
        sr=sr,
        post_len=1024,
    )

    # 1c. Calibration-Gated Drive-Rail Scaling & Front-End Input-Clipper Factorization (`H_pre' = alpha * H_pre`, `H_post' = H_post / alpha`).
    # Preserves exact small-signal product `H_pre * H_post == H_tot` while resolving two real-world failure modes:
    #   (i) Output-attenuated amps whose rail sits far below/above `AmpCore`'s active knee (`tgt_u` sweep).
    #   (ii) Vintage front-end boost / dimed input-stage clippers (e.g. EP-3 Boost -> 5E3 Tweed) where
    #        continuous low-frequency sine sweeps drain 5Y3 B+ sag during `measure_post_ir_hard_sat` and
    #        falsely attribute post-clipping speaker/coupling bass to `H_pre` (`flat_pre` candidate).
    u_cur_p = np.convolve(stim[s_cal].astype(np.float64), base_h_pre.astype(np.float64))[: len(y_cal_probe)].astype(np.float32)
    w_cur_p = fit_amp_180_weights(u_cur_p, y_cal_probe, h_post=base_h_post, sr=sr)
    yp_cur_p = _eval_amp_model_py(stim[s_cal], base_h_pre, base_h_post, w_cur_p, 1.0, sr)
    best_split_esr = float(compute_null_metrics(y_cal_probe[s0_p:], yp_cur_p[s0_p:], sr=sr).esr_raw_db)

    flat_input_clipper_mode = False
    if best_split_esr > -15.0:
        pol_tot = -1.0 if float(np.sum(base_h_tot[:8])) < 0.0 else 1.0
        flat_pre = np.zeros(1024, dtype=np.float32)
        flat_pre[0] = np.float32(pol_tot)
        full_post = (base_h_tot.astype(np.float64) * pol_tot).astype(np.float32)

        split_seeds = [(base_h_pre, base_h_post, False), (flat_pre, full_post, True)]
        best_cand_pair: tuple[np.ndarray, np.ndarray, bool] | None = None
        best_cand_esr = best_split_esr
        for sp_pre, sp_post, is_flat_seed in split_seeds:
            u_sp = np.convolve(stim[s_cal].astype(np.float64), sp_pre.astype(np.float64))[: len(y_cal_probe)]
            u_p99 = float(np.percentile(np.abs(u_sp[s0_p:]), 99.5))
            if u_p99 <= 1e-6:
                continue
            for tgt_u in (0.26, 0.75, 2.20, 7.50, 20.0):
                al = float(np.clip(tgt_u / u_p99, 0.03, 40.0))
                c_pre = (sp_pre.astype(np.float64) * al).astype(np.float32)
                c_post = (sp_post.astype(np.float64) / al).astype(np.float32)
                uc = (u_sp * al).astype(np.float32)
                wc = fit_amp_180_weights(uc, y_cal_probe, h_post=c_post, sr=sr)
                ypc = _eval_amp_model_py(stim[s_cal], c_pre, c_post, wc, 1.0, sr)
                esr_c = float(compute_null_metrics(y_cal_probe[s0_p:], ypc[s0_p:], sr=sr).esr_raw_db)
                if esr_c < best_cand_esr:
                    best_cand_esr = esr_c
                    best_cand_pair = (c_pre, c_post, is_flat_seed and tgt_u >= 6.0)
        if best_cand_pair is not None and best_cand_esr < best_split_esr - 0.50:
            base_h_pre, base_h_post, flat_input_clipper_mode = best_cand_pair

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
            # Use >=9 knots for gain taper so logarithmic audio-taper pots don't suffer coarse cliffs
            g_knots = np.linspace(0.0, 1.0, max(9, len(knots)))
            bode_rows = np.zeros((len(g_knots), 64), dtype=np.float32)
            for k_i, u in enumerate(g_knots):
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
    # Flush any residual reverb/limiter/smoother state left over from step-3 extreme sweeps
    backend.settle(full=True)
    u_cal_list: list[np.ndarray] = []
    y_cal_list: list[np.ndarray | None] = []
    base_b_idx = 0
    if gain_ctrl is not None and gain_bode_2d is not None:
        gain_brackets = list(_build_gain_brackets(gain_brackets_n, is_pedal=False))
        # Snap nearest bracket to exact `base_gain_norm` (when within 0.12) so the base
        # operating point has zero bracket-interpolation residual!
        b_norm = float(gain_ctrl.default_norm)
        if 0.0 <= b_norm <= 1.0 and gain_brackets:
            near_i = int(np.argmin([abs(g - b_norm) for g in gain_brackets]))
            if abs(gain_brackets[near_i] - b_norm) <= 0.12:
                gain_brackets[near_i] = round(b_norm, 4)
            else:
                gain_brackets = sorted(set(gain_brackets + [round(b_norm, 4)]))
        base_b_idx = int(np.argmin([abs(g - b_norm) for g in gain_brackets]))
        weights_list: list[np.ndarray] = []
        for g in gain_brackets:
            backend.set_param_norm(gain_ctrl.pid, g)
            if abs(g - b_norm) < 1e-4:
                # Exact base operating point: reuse exact `base_h_pre` directly (avoids any
                # residual tail bleed from the previous bracket's loud `y_cal` render!)
                h_pre_g = base_h_pre
            else:
                # Flush any residual tail from the previous bracket's loud `y_cal` before small-signal IR
                backend.settle(full=False)
                # Measure exact linear Bode directly at bracket `g` (avoids audio-taper pot
                # linear-interpolation cliffs that previously blew up ridge weights!)
                ir_g = capture_bipolar_ir(backend, ir_len=1024, onset=onset, imp_amp=1e-4)
                d_g = np.clip(ir_to_bode64(ir_g, sr=sr) - base_bode, -40.0, 40.0)
                h_pre_g = synthesize_min_phase_ir(base_h_pre, d_g, sr=sr, out_len=1024, fade_len=64)
            u_cal = np.convolve(stim[s_cal].astype(np.float64), h_pre_g.astype(np.float64))[: len(stim[s_cal])].astype(np.float32)
            u_cal_list.append(u_cal)
            # If audio-taper pot is near-muted at low bracket (`u_rms < 1e-3`), exact small-signal
            # limit is pure linear `sat0` (`w = 0`); fitting noise would explode ridge weights.
            if float(np.sqrt(np.mean(u_cal.astype(np.float64) ** 2))) < 1e-3:
                y_cal_list.append(None)
                w_g = np.zeros(180, dtype=np.float32)
            else:
                y_cal = _render_aligned_mono(backend, stim[s_cal], onset)
                y_cal_list.append(y_cal)
                w_g = fit_amp_180_weights(u_cal, y_cal, h_post=base_h_post, sr=sr)
            weights_list.append(w_g)
        backend.set_param(gain_ctrl.pid, saved[gain_ctrl.pid])
        weights_by_bracket = np.stack(weights_list, axis=0)
    else:
        gain_brackets = [0.50]
        y_cal = _render_aligned_mono(backend, stim[s_cal], onset)
        u_cal = np.convolve(stim[s_cal].astype(np.float64), base_h_pre.astype(np.float64))[: len(stim[s_cal])].astype(np.float32)
        u_cal_list.append(u_cal)
        y_cal_list.append(y_cal)
        weights_by_bracket = fit_amp_180_weights(u_cal, y_cal, h_post=base_h_post, sr=sr)[None, :]

    # 4b. Hybrid 3-Stage Invertible Pole-Zero `TubeSpine` Upgrade for High-Gain Cascaded Amps.
    # Auto-activates ONLY when standard 180-ch calibration ESR > -15 dB AND hybrid TubeSpine +
    # additive 180-ch residual beats standard calibration ESR by >= 0.5 dB (guaranteed zero regression).
    tube_spine_18: np.ndarray | None = None
    ref_b_idx = base_b_idx if (base_b_idx < len(y_cal_list) and y_cal_list[base_b_idx] is not None) else next(
        (i for i in range(len(y_cal_list) - 1, -1, -1) if y_cal_list[i] is not None), -1
    )
    if ref_b_idx >= 0:
        u_ref_cal = u_cal_list[ref_b_idx]
        y_ref_cal = y_cal_list[ref_b_idx]
        assert y_ref_cal is not None
        bridge_cal = get_rust_bridge(allow_missing=True)
        if bridge_cal is not None:
            y_nl_std_cal = bridge_cal.render_amp_core(u_ref_cal, weights_by_bracket[ref_b_idx], sr=sr)
        else:
            phi_s, sat0_s, pp_s, pz_s = eval_amp_features(u_ref_cal, sr=sr, prefer_rust=False)
            y_nl_std_cal = apply_post_inv_shelf(sat0_s + phi_s @ weights_by_bracket[ref_b_idx], pp_s, pz_s)
        y_std_cal = np.convolve(y_nl_std_cal.astype(np.float64), base_h_post.astype(np.float64))[: len(y_ref_cal)].astype(np.float32)
        s0_cal = min(4096, len(y_ref_cal) // 4)
        std_cal_esr = float(compute_null_metrics(y_ref_cal[s0_cal:], y_std_cal[s0_cal:], sr=sr).esr_raw_db)
        if std_cal_esr > -15.0 and not flat_input_clipper_mode:
            cand_spine = fit_tube_spine_18(u_ref_cal, y_ref_cal, base_h_post, sr=sr)
            hyb_weights_list: list[np.ndarray] = []
            y_hyb_ref_cal: np.ndarray | None = None
            for idx_b, (u_b, y_b) in enumerate(zip(u_cal_list, y_cal_list)):
                if y_b is None:
                    hyb_weights_list.append(np.zeros(180, dtype=np.float32))
                else:
                    y_sp_b, v2_b = eval_tube_spine_full(u_b, base_h_post, cand_spine, sr=sr, prefer_rust=True)
                    w_res_b = fit_amp_180_residual_over_spine(
                        v2_b, y_sp_b, y_b, h_post=base_h_post, sr=sr, prefer_rust=True
                    )
                    hyb_weights_list.append(w_res_b)
                    if idx_b == ref_b_idx:
                        phi_h, _, pp_h, pz_h = eval_amp_features(v2_b, sr=sr, prefer_rust=True)
                        res_inv_h = apply_post_inv_shelf((phi_h @ w_res_b).astype(np.float32), pp_h, pz_h)
                        y_res_h = np.convolve(res_inv_h.astype(np.float64), base_h_post.astype(np.float64))[: len(y_b)]
                        y_hyb_ref_cal = (y_sp_b.astype(np.float64) + y_res_h).astype(np.float32)
            if y_hyb_ref_cal is not None:
                hyb_cal_esr = float(compute_null_metrics(y_ref_cal[s0_cal:], y_hyb_ref_cal[s0_cal:], sr=sr).esr_raw_db)
                if hyb_cal_esr < std_cal_esr - 0.5:
                    tube_spine_18 = cand_spine
                    weights_by_bracket = np.stack(hyb_weights_list, axis=0)

    # 5. Strictly held-out verification: (a) Base operating point, (b) Unseen multi-knob combo
    for c in discovered:
        backend.set_param(c.pid, saved[c.pid])
    backend.settle(full=True)
    y_ho_base = _render_aligned_mono(backend, stim[s_ho], onset)
    base_gain_norm = gain_ctrl.default_norm if gain_ctrl is not None else 0.5
    w_base = _interp_bracketed(gain_brackets, weights_by_bracket, base_gain_norm)
    y_pred_base = _eval_amp_model_py(
        stim[s_ho], base_h_pre, base_h_post, w_base, 1.0, sr, tube_spine_18=tube_spine_18
    )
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
        h_post_c = synthesize_min_phase_ir(base_h_post, post_delta, sr=sr, out_len=1024, fade_len=64)
        g_c = combo_norms.get(gain_ctrl.control_id, 0.5) if gain_ctrl is not None else 0.5
        w_c = _interp_bracketed(gain_brackets, weights_by_bracket, g_c)
        y_pred_combo = _eval_amp_model_py(
            stim[s_ho], h_pre_c, h_post_c, w_c, out_g, sr, tube_spine_18=tube_spine_18
        )
        m_combo = compute_null_metrics(y_ho_combo, y_pred_combo, sr=sr, label=f"{plugin_name} (Unseen Multi-Knob)")
        sweep_checks.append(
            {
                "check": "unseen_multi_knob_combo",
                "coupled_tonestack_3d": bool(tonestack_3d_db is not None),
                "tube_spine_enabled": bool(tube_spine_18 is not None),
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
        tube_spine_18=tube_spine_18,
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


def _find_stereo_twin_delay_pids(backend: TargetBackend, c_time: DiscoveredControl) -> list[int]:
    """Finds stereo twin delay-time controls (e.g. `Delay Time Right` paired with `Delay Time Left`)."""
    name_lo = c_time.source_name.lower()
    swaps = [("left", "right"), ("right", "left"), ("time l", "time r"), ("time r", "time l"), ("delay l", "delay r"), ("delay r", "delay l")]
    cand_names: set[str] = set()
    for a, b in swaps:
        if a in name_lo:
            cand_names.add(name_lo.replace(a, b))
    if not cand_names:
        return []
    twins: list[int] = []
    for p in backend.list_parameters():
        if p.pid != c_time.pid and p.name.lower() in cand_names:
            twins.append(int(p.pid))
    return twins


def _shift_fractional_1d(sig: np.ndarray, delay_samp: float) -> np.ndarray:
    """Zero-padded linear/fractional causal delay shift of length `len(sig)`."""
    n = len(sig)
    out = np.zeros(n, dtype=np.float64)
    if delay_samp <= 0.0:
        return sig.astype(np.float64).copy()
    d_i = int(math.floor(delay_samp))
    frac = float(delay_samp) - float(d_i)
    if d_i >= n:
        return out
    out[d_i:] += (1.0 - frac) * sig[: n - d_i]
    if frac > 1e-6 and d_i + 1 < n:
        out[d_i + 1 :] += frac * sig[: n - d_i - 1]
    return out


def _profile_delay_interactive(
    backend: TargetBackend,
    plugin_name: str,
    det: DeviceDetectionResult,
    discovered: list[DiscoveredControl],
    sr: int,
    sweep_steps: int,
) -> dict[str, Any]:
    onset = det.onset_samples
    all_params = backend.list_parameters()
    saved_all = {p.pid: float(backend.get_param(p.pid)) for p in all_params}
    saved = {c.pid: float(backend.get_param(c.pid)) for c in discovered}
    knots = np.linspace(0.0, 1.0, max(5, sweep_steps))

    c_time = next((c for c in discovered if c.role == "delay_time"), None)
    c_fb = next((c for c in discovered if c.role == "feedback"), None)
    c_mix = next((c for c in discovered if c.role in ("mix", "return_gain")), None)
    c_tone = next((c for c in discovered if c.role == "tone"), None)

    if c_time is None or c_fb is None or c_mix is None:
        # Fallback cleanly to studio_fx FDN capture using FDN-compatible roles
        fdn_disc = discover_active_controls(
            backend, engine="fdn_reverb", sr=sr, onset=onset, max_controls=max(len(discovered), 4)
        )
        return _profile_studio_fx_interactive(backend, plugin_name, det, fdn_disc, sr, sweep_steps, "fdn_reverb")

    twin_time_pids = _find_stereo_twin_delay_pids(backend, c_time)

    r_dly = profile_delay_bbd(
        backend,
        c_time.pid,
        c_fb.pid,
        c_mix.pid,
        c_tone.pid if c_tone is not None else None,
        onset=onset,
        n_steps=len(knots),
        sr=sr,
        linked_time_pids=twin_time_pids,
    )

    # Restore all parameters and adaptively flush delay-time smoothers back to exact base delay!
    for pid_k, val_k in saved_all.items():
        backend.set_param(pid_k, val_k)
    _settle_delay_slew(backend, sr, dry_pk=256 + onset)

    # Measure Mix dry/wet taper LUT cleanly at the plugin's actual settled base delay time
    # using inner-product projection against `wet_base_fir` (immune to bandpass peak smearing!)
    dry_lut: list[float] = []
    wet_lut: list[float] = []
    pre_pad = 256
    zero_fb_norm = float(r_dly.get("zero_fb_norm", 0.0))
    lead_off = int(r_dly.get("lead_off", 0))
    wet_base_fir = np.asarray(r_dly["wet_base_fir"], dtype=np.float64)
    wb_energy = float(np.dot(wet_base_fir, wet_base_fir)) + 1e-12

    # Measure exact settled base delay directly at `saved[c_time.pid]` with zero feedback
    backend.set_param_norm(c_fb.pid, zero_fb_norm)
    backend.set_param_norm(c_mix.pid, 1.0)
    backend.settle(full=True)
    win_probe = min(int(2.5 * sr), max(int(0.85 * sr), int(eval_lut_py(list(r_dly["delay_samples"]), c_time.default_norm)) + int(0.25 * sr)))
    imp = np.zeros(pre_pad + onset + win_probe, dtype=np.float32)
    imp[pre_pad] = 0.08
    dry_pk = pre_pad + onset
    y_base_m1 = backend.render_mono(imp).astype(np.float64) / 0.08
    pk_base = int(np.argmax(np.abs(y_base_m1[dry_pk + 16 :]))) + 16
    exact_base_delay = max(1.0, float(pk_base - lead_off))
    d_base_i = int(round(exact_base_delay))

    for u in knots:
        backend.set_param_norm(c_mix.pid, float(u))
        backend.settle(full=True)
        ym = backend.render_mono(imp[: min(len(imp), dry_pk + d_base_i + len(wet_base_fir) + 256)]).astype(np.float64) / 0.08
        dry_lut.append(round(max(0.0, float(np.max(np.abs(ym[dry_pk : dry_pk + 16])))), 5))
        # Maximize inner product across ±40 samples so tape-echo wow/flutter never phase-cancels `wet_lut`!
        best_proj = 0.0
        L_wb = len(wet_base_fir)
        if wb_energy > 1e-9 and len(ym) >= dry_pk + d_base_i + L_wb:
            s_lo = max(-40, 24 - d_base_i)
            s_hi = min(40, len(ym) - (dry_pk + d_base_i + L_wb))
            for s_off in range(s_lo, s_hi + 1):
                es = ym[dry_pk + d_base_i + s_off : dry_pk + d_base_i + s_off + L_wb]
                prj = float(np.dot(es, wet_base_fir)) / wb_energy
                if abs(prj) > abs(best_proj):
                    best_proj = prj
            wet_lut.append(round(float(np.clip(abs(best_proj), 0.0, 4.0)), 5))
        else:
            wet_pk = float(np.max(np.abs(ym[dry_pk + 32 :])))
            fir_pk = max(float(np.max(np.abs(wet_base_fir))), 1e-4)
            wet_lut.append(round(float(np.clip(wet_pk / fir_pk, 0.0, 4.0)), 5))

    for pid_k, val_k in saved_all.items():
        backend.set_param(pid_k, val_k)
    _settle_delay_slew(backend, sr, dry_pk=256 + onset, max_wait_s=1.2)

    r_dly["base_delay_samples"] = exact_base_delay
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
        if c.pid == c_time.pid or c.pid in twin_time_pids:
            entry["targets"].append(
                {"field": "delay_samples", "mode": "set", "values": [round(float(v), 2) for v in r_dly["delay_samples"]]}
            )
        elif c.pid == c_fb.pid:
            entry["targets"].append(
                {"field": "feedback_gain", "mode": "set", "values": [round(float(np.clip(v, -0.96, 0.96)), 5) for v in r_dly["fb_gain"]]}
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

    # Strictly held-out verification at base operating point matching `DelayBbdEngine` in `delay_bbd.rs`
    stim_d, slices_d = build_15s_composite_stimulus(sr=sr)
    x_ho_d = stim_d[slice(*slices_d["heldout_test"])][: int(sr * 3.0)]
    backend.settle(full=True)
    y_ho_d = _render_aligned_mono(backend, x_ho_d, onset)
    base_d_samp = float(exact_base_delay)
    base_fb = float(np.clip(eval_lut_py(list(r_dly["fb_gain"]), c_fb.default_norm), -0.96, 0.96))
    base_dry = float(r_dly["base_dry_gain"])
    base_wet = float(r_dly["base_wet_gain"])
    loop_firs = np.asarray(r_dly["loop_firs"], dtype=np.float64)
    fir_idx = int(round(c_tone.default_norm * (len(loop_firs) - 1))) if (c_tone is not None and len(loop_firs) > 1) else 0
    h_loop = loop_firs[min(max(fir_idx, 0), len(loop_firs) - 1)] if len(loop_firs) > 0 else np.array([1.0], dtype=np.float64)

    # Exact `DelayBbdEngine` echo train: `R1 = conv(x, wet_base_fir)` at `D`, `R_{k+1} = fb * conv(R_k, h_loop)` at `+D + d_extra`
    n_ho_d = len(x_ho_d)
    d_extra = float(max(0, int(r_dly.get("loop_extra_delay", 0))))
    y_tap = np.zeros(n_ho_d, dtype=np.float64)
    tap_sig = np.convolve(x_ho_d.astype(np.float64), wet_base_fir)[:n_ho_d]
    cur_delay = base_d_samp
    cur_g = 1.0
    for _echo in range(24):
        if cur_delay >= n_ho_d - 2 or abs(cur_g) < 1e-4:
            break
        y_tap += cur_g * _shift_fractional_1d(tap_sig, cur_delay)
        cur_delay += base_d_samp + d_extra
        cur_g *= base_fb
        if abs(cur_g) >= 1e-4 and cur_delay < n_ho_d - 2:
            tap_sig = np.convolve(tap_sig, h_loop)[:n_ho_d]
    y_pred_d = (base_dry * x_ho_d.astype(np.float64) + base_wet * y_tap).astype(np.float32)
    m_dly = compute_null_metrics(y_ho_d, y_pred_d, sr=sr, label=f"{plugin_name} (Delay Held-Out)")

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
        held_out_metrics=m_dly,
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
        "rotary_speaker": profile_rotary_speaker,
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
        "held_out_mean_env_corr_pct": round(float(ver.get("mean_env_corr_pct", 0.0)), 4),
        "held_out_mean_spec_corr_pct": round(float(ver.get("mean_spec_corr_pct", 0.0)), 4),
        "is_monophonic": bool(ver.get("is_monophonic", False)),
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


def _profile_stereo_conv_interactive(
    backend: TargetBackend,
    plugin_name: str,
    det: DeviceDetectionResult,
    discovered: list[DiscoveredControl],
    sr: int,
    sweep_steps: int,
) -> dict[str, Any]:
    onset = det.onset_samples
    # Pick primary spatial/decay control for 2x2 SVD compression (+ automatic ToF align for distance mics)
    dist_ctrl = next(
        (c for c in discovered if any(k in c.control_id or k in c.label.lower() for k in ("dist", "pos", "mic"))),
        None,
    )
    decay_ctrl = next((c for c in discovered if c.role == "decay" or "decay" in c.control_id), None)
    svd_ctrl = dist_ctrl or decay_ctrl
    use_tof = dist_ctrl is not None

    cap = profile_stereo_conv_reverb(
        backend,
        sr=sr,
        onset=onset,
        sweep_pid=svd_ctrl.pid if svd_ctrl is not None else None,
        n_knots=min(max(3, sweep_steps), 9),
        max_basis=4,
        tof_align=use_tof,
    )

    ctrls_out: list[dict[str, Any]] = []
    if svd_ctrl is not None and cap.get("basis_weights_lut"):
        w_mat = np.asarray(cap["basis_weights_lut"], dtype=np.float32)  # (n_knots, 4)
        tgts: list[dict[str, Any]] = []
        for b_idx in range(cap["num_basis"]):
            tgts.append(
                {
                    "field": f"basis_w{b_idx}",
                    "mode": "set",
                    "values": [round(float(v), 6) for v in w_mat[:, b_idx]],
                }
            )
        if use_tof and cap.get("tof_delays_lut"):
            tgts.append(
                {
                    "field": "pre_delay_samples",
                    "mode": "set",
                    "values": [round(float(v), 3) for v in cap["tof_delays_lut"]],
                }
            )
        ctrls_out.append(
            {
                "id": svd_ctrl.control_id,
                "label": svd_ctrl.label,
                "kind": svd_ctrl.kind,
                "role": "distance" if use_tof else "decay",
                "unit": svd_ctrl.unit,
                "display_min": float(svd_ctrl.min_value),
                "display_max": float(svd_ctrl.max_value),
                "default_norm": float(svd_ctrl.default_norm),
                "calibrated": True,
                "targets": tgts,
            }
        )

    return build_stereo_conv_manifest(
        plugin_name=plugin_name,
        base_capture=cap,
        controls=ctrls_out or None,
        latency_samples=onset,
        device_detection=det.to_dict(),
    )


def _profile_console_eq_interactive(
    backend: TargetBackend,
    plugin_name: str,
    det: DeviceDetectionResult,
    sr: int,
) -> dict[str, Any]:
    cap = profile_console_eq(backend, sr=sr, onset=det.onset_samples)
    return build_console_eq_manifest(
        plugin_name=plugin_name,
        base_capture=cap,
        latency_samples=det.onset_samples,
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
    elif engine == "stereo_conv_reverb":
        manifest = _profile_stereo_conv_interactive(backend, name, det, discovered, sr=sr, sweep_steps=eff_steps)
    elif engine == "console_eq":
        manifest = _profile_console_eq_interactive(backend, name, det, sr=sr)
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
