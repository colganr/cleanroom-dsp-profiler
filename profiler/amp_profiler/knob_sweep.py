"""
Interactive Multi-Knob Parameter-Law Sweeper (`v2.4`).

Measures how each user-facing control on a live plugin (CLAP / AudioUnit / Synthetic)
actually maps onto physical DSP parameters across its full `[0.0 .. 1.0]` sweep,
producing exact piecewise-linear lookup tables (LUTs) for `capture_manifest.json`
and Pure-Rust `dsp-core-rust` plugins.

Supported control roles:
  - `send_gain`   : Pre-tank input Send level + automatic ADAA nonlinear tank-drive detection
  - `return_gain` : Post-tank wet Return level taper (isolated cleanly from tap-0 dry)
  - `dry_gain`    : Direct dry pass-through level taper (tap-0 impulse separation)
  - `mix`         : Simultaneous Dry + Wet crossfade law (linear, equal-power, or dry-unity)
  - `decay`       : 2-band Schroeder `t60_low_s` + `t60_high_s` decay-time sweep
  - `dampen`      : High-frequency damping (`t60_high_s` + `crossover_hz`) sweep
  - `pre_delay`   : Wet-arrival onset shift (`pre_delay_samples`) sweep
  - `room_size`   : Early-reflection geometry (`room_size`) sweep
  - `param_fit`   : General warm-started coordinate fit on any named `studio_fx` engine field
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import numpy as np

from .backends.base import ParamInfo, TargetBackend
from .rust_bridge import get_rust_bridge
from .studio_fx_profiler import (
    SR_DEFAULT,
    _coordinate_polish,
    _one_pole_split,
    _schroeder_t60,
    eval_chorus_flanger,
    eval_fdn_reverb,
    eval_fuzz_rectifier,
    eval_phaser,
    eval_program_dynamics,
    eval_tape_machine,
    fit_fdn_wet_lpf_hz,
    synthesize_heldout_musical_stereo,
)


def eval_lut_py(lut: np.ndarray | list[float], norm: float) -> float:
    """Pure-Python mirror of `cleanroom_dsp::simd_ops::eval_lut`."""
    arr = np.asarray(lut, dtype=np.float32)
    n = len(arr)
    if n == 0:
        return 0.0
    if n == 1:
        return float(arr[0])
    pos = float(min(max(norm, 0.0), 1.0)) * float(n - 1)
    idx = min(int(pos), n - 2)
    frac = pos - float(idx)
    return float(arr[idx] + (arr[idx + 1] - arr[idx]) * frac)


@dataclass(frozen=True)
class SweepControlSpec:
    """User-declared mapping from a host plugin parameter to a profiled interactive control."""

    control_id: str
    label: str
    role: str
    source_param: str | int  # Parameter name/substring or numeric PID
    unit: str = "%"
    display_min: float = 0.0
    display_max: float = 100.0
    target_field: str | None = None  # Used by `param_fit` or custom overrides
    field_min: float | None = None
    field_max: float | None = None


# Maps `(fx_type, field_name)` -> `(param_index, min_bound, max_bound, search_scale)`
_STUDIO_FX_FIELD_MAP: dict[str, dict[str, tuple[int, float, float, float]]] = {
    "fdn_reverb": {
        "pre_delay_samples": (0, 0.0, 7800.0, 120.0),
        "room_size": (1, 0.25, 1.30, 0.08),
        "t60_low_s": (2, 0.12, 20.0, 0.6),
        "t60_high_s": (3, 0.08, 15.0, 0.4),
        "crossover_hz": (4, 350.0, 8000.0, 500.0),
        "diffusion": (5, 0.0, 0.80, 0.10),
        "mod_rate_hz": (6, 0.0, 5.0, 0.25),
        "mod_depth_samples": (7, 0.0, 32.0, 2.0),
        "dry_gain": (8, 0.0, 2.0, 0.15),
        "wet_gain": (9, 0.0, 2.0, 0.15),
        "send_gain": (10, 0.0, 4.0, 0.20),
        "send_sat_rail": (11, 0.08, 100.0, 0.50),
        "wet_lpf_hz": (12, 250.0, 20000.0, 800.0),
        "wet_hpf_hz": (13, 20.0, 1500.0, 60.0),
    },
    "chorus_flanger": {
        "base_delay_samples": (0, 4.0, 2400.0, 40.0),
        "depth_samples": (1, 0.0, 600.0, 20.0),
        "lfo_rate_hz": (2, 0.02, 15.0, 0.30),
        "feedback": (5, -0.92, 0.92, 0.15),
        "wet_lpf_hz": (6, 400.0, 22000.0, 1500.0),
        "dry_gain": (8, 0.0, 2.5, 0.15),
        "wet_gain": (9, -5.0, 5.0, 0.25),
        "wet_hpf_hz": (11, 0.0, 1200.0, 60.0),
        "lfo_tri_mix": (12, 0.0, 1.0, 0.20),
        "ensemble_width": (13, -2.0, 2.0, 0.20),
    },
    "phaser": {
        "f_min_hz": (1, 40.0, 2500.0, 100.0),
        "f_max_hz": (2, 300.0, 12000.0, 400.0),
        "lfo_rate_hz": (3, 0.02, 15.0, 0.25),
        "feedback": (5, -0.92, 0.92, 0.15),
        "dry_gain": (9, 0.0, 1.5, 0.15),
        "wet_gain": (10, -1.5, 1.5, 0.15),
    },
    "program_dynamics": {
        "threshold_db": (1, -60.0, 0.0, 4.0),
        "ratio": (2, 1.0, 50.0, 2.0),
        "knee_db": (3, 0.0, 36.0, 3.0),
        "attack_ms": (4, 0.02, 250.0, 8.0),
        "rel_fast_ms": (5, 5.0, 1200.0, 40.0),
        "makeup_db": (11, -24.0, 36.0, 2.5),
        "mix": (13, 0.0, 1.0, 0.15),
    },
    "tape_machine": {
        "drive": (0, 0.1, 16.0, 0.50),
        "hysteresis_c": (1, 0.05, 1.0, 0.12),
        "hysteresis_k": (2, 0.10, 2.5, 0.25),
        "alpha_fb": (3, 0.0, 0.35, 0.04),
        "hf_erasure_db": (4, 0.0, 14.0, 1.5),
        "head_bump_hz": (5, 35.0, 140.0, 10.0),
        "head_bump_db": (6, 0.0, 8.0, 1.0),
        "wow_depth_samples": (8, 0.0, 60.0, 2.0),
        "flutter_depth_samples": (10, 0.0, 12.0, 0.5),
        "output_gain": (11, 0.05, 4.0, 0.15),
    },
    "fuzz_rectifier": {
        "drive": (0, 0.5, 60.0, 3.0),
        "gate_threshold": (1, 0.0, 0.45, 0.04),
        "bias_shift": (2, -1.5, 1.5, 0.15),
        "bias_tau_ms": (3, 2.0, 250.0, 15.0),
        "octave_rect_mix": (4, 0.0, 1.0, 0.15),
        "tone_lpf_hz": (8, 500.0, 18000.0, 800.0),
        "output_gain": (9, 0.05, 4.0, 0.15),
    },
    "rotary_speaker": {
        "preamp_drive": (0, 0.2, 8.0, 0.40),
        "preamp_sat_rail": (1, 0.15, 100.0, 0.30),
        "crossover_hz": (2, 250.0, 2400.0, 150.0),
        "horn_rate_hz": (3, 0.10, 12.0, 0.50),
        "drum_rate_hz": (4, 0.10, 10.0, 0.45),
        "horn_doppler_samples": (5, 0.0, 58.0, 4.0),
        "drum_doppler_samples": (6, 0.0, 58.0, 3.0),
        "horn_am_depth": (7, 0.0, 0.92, 0.10),
        "drum_am_depth": (8, 0.0, 0.92, 0.10),
        "horn_lpf_mod_hz": (9, 500.0, 18000.0, 600.0),
        "stereo_spread": (10, 0.0, 1.0, 0.08),
        "horn_level": (13, -3.0, 3.0, 0.15),
        "drum_level": (14, -3.0, 3.0, 0.15),
        "output_gain": (15, 0.10, 4.0, 0.15),
    },
}


def resolve_param_info(params: list[ParamInfo], selector: str | int) -> ParamInfo:
    """Resolves a PID or case-insensitive name/substring to its exact `ParamInfo`."""
    if isinstance(selector, int) or (isinstance(selector, str) and selector.strip().isdigit()):
        pid = int(selector)
        for p in params:
            if p.pid == pid:
                return p
        raise ValueError(f"Parameter PID {pid} not found on backend.")
    s = str(selector).strip().lower()
    for p in params:
        if p.name.lower() == s:
            return p
    for p in params:
        if s in p.name.lower():
            return p
    avail = ", ".join(f"{p.pid}:{p.name}" for p in params[:20])
    raise ValueError(f"Parameter {selector!r} not found. Available: {avail}")


def parse_sweep_arg(raw: str) -> SweepControlSpec:
    """
    Parses a CLI `--sweep` specification:
      `control_id=Source Param Name:role[:Label[:unit[:disp_min..disp_max]]]`

    Examples:
      `send=Send:send_gain`
      `return=Wet Level:return_gain:Return:%:0..100`
      `dry=Dry Level:dry_gain:Dry:%:0..100`
      `decay=Decay:decay:Decay:s:0.1..10.0`
      `dampen=Dampen:dampen:Dampen:Hz:1000..16000`
      `predelay=Predelay:pre_delay:Pre-Delay:ms:0..100`
      `drive=Tape Drive:param_fit@drive:Drive:%:0..100`
    """
    if "=" not in raw:
        raise ValueError(
            f"Invalid --sweep {raw!r}; expected 'id=SourceParam:role[:Label[:unit[:min..max]]]'."
        )
    cid_raw, rhs = raw.split("=", 1)
    cid = cid_raw.strip().lower().replace(" ", "_").replace("-", "_")
    parts = [p.strip() for p in rhs.split(":")]
    if len(parts) < 2:
        raise ValueError(
            f"Invalid --sweep {raw!r}; missing ':role' after source parameter name."
        )
    src = parts[0]
    role_raw = parts[1]
    target_field = None
    if "@" in role_raw:
        role, target_field = [x.strip() for x in role_raw.split("@", 1)]
    else:
        role = role_raw.strip().lower()

    label = parts[2] if len(parts) >= 3 and parts[2] else cid.replace("_", " ").title()
    default_units = {
        "send_gain": ("%", 0.0, 100.0),
        "return_gain": ("%", 0.0, 100.0),
        "dry_gain": ("%", 0.0, 100.0),
        "mix": ("%", 0.0, 100.0),
        "decay": ("s", 0.1, 10.0),
        "dampen": ("Hz", 500.0, 16000.0),
        "pre_delay": ("ms", 0.0, 100.0),
        "room_size": ("%", 0.0, 100.0),
        "param_fit": ("%", 0.0, 100.0),
    }
    def_u, def_lo, def_hi = default_units.get(role, ("%", 0.0, 100.0))
    unit = parts[3] if len(parts) >= 4 and parts[3] else def_u
    d_min, d_max = def_lo, def_hi
    if len(parts) >= 5 and ".." in parts[4]:
        lo_s, hi_s = parts[4].split("..", 1)
        d_min, d_max = float(lo_s), float(hi_s)

    return SweepControlSpec(
        control_id=cid,
        label=label,
        role=role,
        source_param=src,
        unit=unit,
        display_min=d_min,
        display_max=d_max,
        target_field=target_field,
    )


def _norm_from_plain(info: ParamInfo, plain: float) -> float:
    span = info.max_value - info.min_value
    if span <= 1e-12:
        return 0.5
    return float(np.clip((plain - info.min_value) / span, 0.0, 1.0))


def _render_stereo_impulse(
    backend: TargetBackend,
    sr: int,
    onset: int,
    duration_s: float = 1.6,
    amp: float = 0.25,
    full_settle: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    pre = 256
    n_tot = pre + onset + int(sr * duration_s)
    imp = np.zeros(n_tot, dtype=np.float32)
    imp[pre] = float(amp)
    backend.settle(full=full_settle)
    yl, yr = backend.render_stereo(imp, imp)
    s0 = pre + onset
    pre_floor = max(
        float(np.max(np.abs(yl[:pre]))),
        float(np.max(np.abs(yr[:pre]))),
    ) / float(amp)
    return (
        yl[s0:].astype(np.float64) / float(amp),
        yr[s0:].astype(np.float64) / float(amp),
        pre_floor,
    )


def _measure_reverb_impulse_features(
    ir_l: np.ndarray,
    ir_r: np.ndarray,
    sr: int,
    pre_floor: float = 0.0,
) -> dict[str, float]:
    dry = max(float(0.5 * (ir_l[0] + ir_r[0])), 0.0)
    wl = ir_l.copy()
    wr = ir_r.copy()
    wl[0] -= dry
    wr[0] -= dry

    peak_w = max(float(np.max(np.abs(wl[1:]))), float(np.max(np.abs(wr[1:]))), 1e-12)
    thr = max(peak_w * 0.05, pre_floor * 4.0, 1e-4)
    idx_l = np.where(np.abs(wl[1:]) > thr)[0]
    first_wet = float(idx_l[0] + 1) if len(idx_l) > 0 else 0.0

    tail_start = int(min(max(first_wet, 32.0), len(wl) // 4))
    lp_l, _ = _one_pole_split(wl[tail_start:], 650.0, float(sr))
    _, hp_l = _one_pole_split(wl[tail_start:], 3200.0, float(sr))
    t60_lo, _ = _schroeder_t60(lp_l, float(sr))
    t60_hi, _ = _schroeder_t60(hp_l, float(sr))

    # Spectral high/low energy ratio in tail -> crossover_hz estimate
    e_lo = float(np.sum(lp_l * lp_l)) + 1e-18
    e_hi = float(np.sum(hp_l * hp_l)) + 1e-18
    hi_ratio = math.sqrt(e_hi / e_lo)
    xover_est = float(np.clip(800.0 + 3800.0 * hi_ratio, 400.0, 7500.0))

    return {
        "dry_gain": dry,
        "first_wet_sample": first_wet,
        "wet_rms": math.sqrt(float(np.mean(wl[32:] ** 2 + wr[32:] ** 2)) + 1e-18),
        "t60_low_s": float(t60_lo),
        "t60_high_s": float(t60_hi),
        "crossover_hz": xover_est,
    }


def _eval_studio_fx_dispatch(
    fx_type: str,
    in_l: np.ndarray,
    in_r: np.ndarray,
    params: np.ndarray,
    sr: float,
    base_capture: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if fx_type == "fdn_reverb":
        return eval_fdn_reverb(in_l, in_r, params, sr=sr)
    if fx_type == "chorus_flanger":
        return eval_chorus_flanger(in_l, in_r, params, sr=sr)
    if fx_type == "phaser":
        return eval_phaser(in_l, in_r, params, sr=sr)
    if fx_type == "rotary_speaker":
        from .rotary_profiler import eval_rotary_speaker

        cfl = base_capture.get("cab_fir_l") if base_capture else None
        cfr = base_capture.get("cab_fir_r") if base_capture else None
        return eval_rotary_speaker(in_l, in_r, params, sr=sr, cab_fir_l=cfl, cab_fir_r=cfr)
    if fx_type == "program_dynamics":
        return eval_program_dynamics(in_l, in_r, params, sr=sr)
    if fx_type == "tape_machine":
        hfl = base_capture.get("head_fir_l") if base_capture else None
        hfr = base_capture.get("head_fir_r") if base_capture else None
        return eval_tape_machine(in_l, in_r, params, sr=sr, head_fir_l=hfl, head_fir_r=hfr)
    if fx_type == "fuzz_rectifier":
        y = eval_fuzz_rectifier(in_l, params, sr=sr)
        return y, y
    raise ValueError(f"Unsupported fx_type for knob sweep: {fx_type!r}")


def sweep_controls(
    backend: TargetBackend,
    fx_type: str,
    base_capture: dict[str, Any],
    specs: list[SweepControlSpec],
    sr: int = SR_DEFAULT,
    onset: int = 0,
    n_steps: int = 9,
) -> dict[str, Any]:
    """
    Sweeps each control in `specs` across `n_steps` knots in `[0.0 .. 1.0]` on the live
    `backend`, restores every parameter to its base operating point after each sweep,
    and returns:
      - `controls`: manifest-ready control definitions with measured LUTs
      - `base_params_updated`: updated base parameter vector (e.g. 12-float FDN with `send_sat_rail`)
      - `sweep_checks`: held-out midpoint verification metrics
    """
    n_steps = max(int(n_steps), 3)
    knots = np.linspace(0.0, 1.0, n_steps, dtype=np.float64)
    all_params = backend.list_parameters()

    # Snapshot exact operating point of every parameter we will touch
    saved_plain: dict[int, float] = {}
    resolved: list[tuple[SweepControlSpec, ParamInfo]] = []
    for sp in specs:
        info = resolve_param_info(all_params, sp.source_param)
        saved_plain[info.pid] = float(backend.get_param(info.pid))
        resolved.append((sp, info))

    # Extract base parameter vector (upgrade FDN to 15-float v4 & ProgramDynamics to 17-float v2)
    base_vec: np.ndarray
    if fx_type == "fdn_reverb":
        if "params_16" in base_capture and float(base_capture["params_16"][15]) > 0.0:
            base_vec = np.asarray(base_capture["params_16"], dtype=np.float32).copy()
        elif "params_15" in base_capture:
            base_vec = np.asarray(base_capture["params_15"], dtype=np.float32).copy()
        elif "params_14" in base_capture:
            p14 = np.asarray(base_capture["params_14"], dtype=np.float32)
            base_vec = np.concatenate([p14, np.array([1.0], dtype=np.float32)])
        else:
            p10 = np.asarray(base_capture["params_10"], dtype=np.float32)
            base_vec = np.concatenate([p10, np.array([1.0, 100.0, 20000.0, 20.0, 1.0], dtype=np.float32)])
    elif fx_type == "program_dynamics":
        if "params_17" in base_capture:
            base_vec = np.asarray(base_capture["params_17"], dtype=np.float32).copy()
        else:
            p14 = np.asarray(base_capture["params_14"], dtype=np.float32)
            base_vec = np.concatenate([p14, np.array([0.0, 0.0, 0.0], dtype=np.float32)])
    elif fx_type == "tape_machine" and "params_13" in base_capture:
        base_vec = np.asarray(base_capture["params_13"], dtype=np.float32).copy()
    else:
        arr_key = next(k for k in base_capture if k.startswith("params_"))
        base_vec = np.asarray(base_capture[arr_key], dtype=np.float32).copy()

    # Baseline stereo impulse reference (used by reverb/level sweeps)
    base_ir_l, base_ir_r, base_floor = _render_stereo_impulse(backend, sr=sr, onset=onset, duration_s=1.4, amp=0.25)
    base_feat = _measure_reverb_impulse_features(base_ir_l, base_ir_r, sr=sr, pre_floor=base_floor)

    controls_out: list[dict[str, Any]] = []
    sweep_checks: list[dict[str, Any]] = []

    def restore_all() -> None:
        for pid, val in saved_plain.items():
            backend.set_param(pid, val)
        backend.settle(full=False)

    for sp, info in resolved:
        restore_all()
        base_norm = _norm_from_plain(info, saved_plain[info.pid])
        role = sp.role.lower()
        targets: list[dict[str, Any]] = []

        if role == "dry_gain":
            lut = np.zeros(n_steps, dtype=np.float32)
            for k, t in enumerate(knots):
                backend.set_param_norm(info.pid, float(t))
                il, ir, _ = _render_stereo_impulse(backend, sr=sr, onset=onset, duration_s=0.12, amp=0.25, full_settle=False)
                lut[k] = max(float(0.5 * (il[0] + ir[0])), 0.0)
            targets.append({"field": "dry_gain", "mode": "set", "values": [round(float(v), 6) for v in lut]})
            # Check midpoint `0.37` (off-knot for n_steps=9)
            backend.set_param_norm(info.pid, 0.37)
            il_chk, ir_chk, _ = _render_stereo_impulse(backend, sr=sr, onset=onset, duration_s=0.12, amp=0.25, full_settle=False)
            meas_chk = max(float(0.5 * (il_chk[0] + ir_chk[0])), 0.0)
            pred_chk = eval_lut_py(lut, 0.37)
            sweep_checks.append(
                {
                    "control_id": sp.control_id,
                    "role": role,
                    "test_norm": 0.37,
                    "measured": round(meas_chk, 5),
                    "predicted": round(pred_chk, 5),
                    "abs_err": round(abs(meas_chk - pred_chk), 5),
                }
            )

        elif role in ("return_gain", "send_gain", "mix"):
            # Probe at norm=1.0 to get clean wet tail reference vector
            backend.set_param_norm(info.pid, 1.0)
            il_max, ir_max, _ = _render_stereo_impulse(backend, sr=sr, onset=onset, duration_s=0.75, amp=0.15)
            dry_max = max(float(0.5 * (il_max[0] + ir_max[0])), 0.0)
            tail_l_ref = il_max[32:]
            tail_r_ref = ir_max[32:]
            tail_e_ref = float(np.sum(tail_l_ref ** 2) + np.sum(tail_r_ref ** 2)) + 1e-18

            rel_wet = np.zeros(n_steps, dtype=np.float32)
            dry_lut = np.zeros(n_steps, dtype=np.float32)
            for k, t in enumerate(knots):
                backend.set_param_norm(info.pid, float(t))
                il, ir, _ = _render_stereo_impulse(backend, sr=sr, onset=onset, duration_s=0.75, amp=0.15)
                dry_lut[k] = max(float(0.5 * (il[0] + ir[0])), 0.0)
                proj = float(np.dot(il[32:], tail_l_ref) + np.dot(ir[32:], tail_r_ref)) / tail_e_ref
                rel_wet[k] = max(proj, 0.0)

            # Anchor scale to the base capture's calibrated `wet_gain` at `base_norm`
            rel_at_base = max(eval_lut_py(rel_wet, base_norm), 1e-4)
            if role == "send_gain":
                # Normalize `send_gain` so `send_gain(base_norm) == 1.0` (preserves base `wet_gain` calibration)
                send_lut = (rel_wet / rel_at_base).astype(np.float32)

                # Detect nonlinear tank-send drive saturation at norm=1.0 via 50 ms 440 Hz burst
                backend.set_param_norm(info.pid, 1.0)
                n_b = int(sr * 0.55)
                tb = np.arange(int(sr * 0.05), dtype=np.float64) / float(sr)
                burst = np.zeros(n_b + onset, dtype=np.float32)
                burst[256 : 256 + len(tb)] = (np.sin(2.0 * math.pi * 440.0 * tb) * np.hanning(len(tb))).astype(np.float32)
                backend.settle(full=False)
                bl_lo, br_lo = backend.render_stereo(burst * 0.03, burst * 0.03)
                backend.settle(full=False)
                bl_hi, br_hi = backend.render_stereo(burst * 0.45, burst * 0.45)
                tail_sl = slice(256 + onset + len(tb) + 128, n_b + onset)
                rms_lo = math.sqrt(float(np.mean((bl_lo[tail_sl] / 0.03) ** 2 + (br_lo[tail_sl] / 0.03) ** 2)) + 1e-18)
                rms_hi = math.sqrt(float(np.mean((bl_hi[tail_sl] / 0.45) ** 2 + (br_hi[tail_sl] / 0.45) ** 2)) + 1e-18)
                comp_ratio = rms_hi / max(rms_lo, 1e-9)
                if 0.20 < comp_ratio < 0.96 and fx_type == "fdn_reverb":
                    # Invert RMS gain compression of `r * tanh(u / r)` for Hann-windowed 0.45 peak sine
                    u_drive = max(0.45 * float(send_lut[-1]), 0.10)
                    s_probe = u_drive * np.sin(2.0 * math.pi * 440.0 * tb) * np.hanning(len(tb))
                    s_rms = math.sqrt(float(np.mean(s_probe ** 2)) + 1e-18)
                    best_rail = 100.0
                    best_err = 1e9
                    for cand_r in np.geomspace(0.08, 4.0, 96):
                        sat_rms = math.sqrt(float(np.mean((cand_r * np.tanh(s_probe / cand_r)) ** 2)) + 1e-18)
                        ratio_c = sat_rms / s_rms
                        err = abs(ratio_c - comp_ratio)
                        if err < best_err:
                            best_err = err
                            best_rail = float(cand_r)
                    base_vec[11] = np.float32(best_rail)

                targets.append({"field": "send_gain", "mode": "set", "values": [round(float(v), 6) for v in send_lut]})
                # Midpoint check at 0.37
                backend.set_param_norm(info.pid, 0.37)
                il_c, ir_c, _ = _render_stereo_impulse(backend, sr=sr, onset=onset, duration_s=0.75, amp=0.15)
                meas_rel = max(float(np.dot(il_c[32:], tail_l_ref) + np.dot(ir_c[32:], tail_r_ref)) / tail_e_ref, 0.0)
                meas_send = meas_rel / rel_at_base
                pred_send = eval_lut_py(send_lut, 0.37)
                sweep_checks.append(
                    {
                        "control_id": sp.control_id,
                        "role": role,
                        "test_norm": 0.37,
                        "measured": round(meas_send, 5),
                        "predicted": round(pred_send, 5),
                        "abs_err": round(abs(meas_send - pred_send), 5),
                        "detected_send_sat_rail": round(float(base_vec[11]), 4) if fx_type == "fdn_reverb" else 100.0,
                    }
                )
            elif role == "return_gain":
                base_wet = float(base_vec[9]) if fx_type == "fdn_reverb" else 0.5
                wet_lut = (rel_wet * (base_wet / rel_at_base)).astype(np.float32)
                targets.append({"field": "wet_gain", "mode": "set", "values": [round(float(v), 6) for v in wet_lut]})
                backend.set_param_norm(info.pid, 0.37)
                il_c, ir_c, _ = _render_stereo_impulse(backend, sr=sr, onset=onset, duration_s=0.75, amp=0.15)
                meas_rel = max(float(np.dot(il_c[32:], tail_l_ref) + np.dot(ir_c[32:], tail_r_ref)) / tail_e_ref, 0.0)
                meas_wet = meas_rel * (base_wet / rel_at_base)
                pred_wet = eval_lut_py(wet_lut, 0.37)
                sweep_checks.append(
                    {
                        "control_id": sp.control_id,
                        "role": role,
                        "test_norm": 0.37,
                        "measured": round(meas_wet, 5),
                        "predicted": round(pred_wet, 5),
                        "abs_err": round(abs(meas_wet - pred_wet), 5),
                    }
                )
            else:  # mix
                base_wet = float(base_vec[9]) if fx_type == "fdn_reverb" else 0.5
                wet_lut = (rel_wet * (base_wet / rel_at_base)).astype(np.float32)
                targets.append({"field": "dry_gain", "mode": "set", "values": [round(float(v), 6) for v in dry_lut]})
                targets.append({"field": "wet_gain", "mode": "set", "values": [round(float(v), 6) for v in wet_lut]})
                backend.set_param_norm(info.pid, 0.37)
                il_c, ir_c, _ = _render_stereo_impulse(backend, sr=sr, onset=onset, duration_s=0.75, amp=0.15)
                meas_dry = max(float(0.5 * (il_c[0] + ir_c[0])), 0.0)
                pred_dry = eval_lut_py(dry_lut, 0.37)
                sweep_checks.append(
                    {
                        "control_id": sp.control_id,
                        "role": role,
                        "test_norm": 0.37,
                        "measured_dry": round(meas_dry, 5),
                        "predicted_dry": round(pred_dry, 5),
                        "abs_err": round(abs(meas_dry - pred_dry), 5),
                    }
                )

        elif role == "decay":
            t60_lo_lut = np.zeros(n_steps, dtype=np.float32)
            t60_hi_lut = np.zeros(n_steps, dtype=np.float32)
            targ_wet_rms = np.zeros(n_steps, dtype=np.float64)
            # Measure exact target wet RMS at the restored base operating point with matching 2.4s window
            il_b0, ir_b0, _ = _render_stereo_impulse(backend, sr=sr, onset=onset, duration_s=2.4, amp=0.25)
            targ_base_rms = math.sqrt(float(np.mean(il_b0[32:] ** 2 + ir_b0[32:] ** 2)) + 1e-16)
            for k, t in enumerate(knots):
                backend.set_param_norm(info.pid, float(t))
                il, ir, fl = _render_stereo_impulse(backend, sr=sr, onset=onset, duration_s=2.4, amp=0.25)
                feat = _measure_reverb_impulse_features(il, ir, sr=sr, pre_floor=fl)
                t60_lo_lut[k] = feat["t60_low_s"]
                t60_hi_lut[k] = feat["t60_high_s"]
                targ_wet_rms[k] = math.sqrt(float(np.mean(il[32:] ** 2 + ir[32:] ** 2)) + 1e-16)
            # Anchor ratio to base_capture's calibrated T60 at `base_norm`
            s_lo = float(base_vec[2]) / max(eval_lut_py(t60_lo_lut, base_norm), 0.05)
            s_hi = float(base_vec[3]) / max(eval_lut_py(t60_hi_lut, base_norm), 0.05)
            t60_lo_lut = np.clip(t60_lo_lut * s_lo, 0.12, 25.0).astype(np.float32)
            t60_hi_lut = np.clip(t60_hi_lut * s_hi, 0.08, 20.0).astype(np.float32)
            targets.append({"field": "t60_low_s", "mode": "set", "values": [round(float(v), 5) for v in t60_lo_lut]})
            targets.append({"field": "t60_high_s", "mode": "set", "values": [round(float(v), 5) for v in t60_hi_lut]})

            # Calibrate decay-coupled wet loudness compensation (`wet_gain` multiplier LUT) on a
            # fine 65-point grid so steep 1/sqrt(T60) curvature near short decays has <0.02 dB
            # linear-interpolation error at any `base_norm` (even between coarse sweep knots).
            if fx_type == "fdn_reverb" and float(np.max(targ_wet_rms)) > 1e-7:
                imp_len = int(sr * 2.4)
                imp_u = np.zeros(imp_len, dtype=np.float32)
                imp_u[0] = 1.0
                # Build exact sorted knot set including `base_norm` for log-RMS interpolation
                if targ_base_rms > 1e-9 and not np.any(np.abs(knots - base_norm) < 1e-4):
                    rms_x = np.append(knots, base_norm)
                    rms_y = np.append(targ_wet_rms, targ_base_rms)
                    order = np.argsort(rms_x)
                    rms_x = rms_x[order]
                    rms_y = rms_y[order]
                else:
                    rms_x = knots
                    rms_y = targ_wet_rms
                log_rms_y = np.log(np.maximum(rms_y, 1e-12))

                n_fine = max(65, n_steps)
                knots_fine = np.linspace(0.0, 1.0, n_fine, dtype=np.float64)
                targ_rms_fine = np.exp(np.interp(knots_fine, rms_x, log_rms_y))
                raw_mul_fine = np.ones(n_fine, dtype=np.float64)
                for k, tk in enumerate(knots_fine):
                    pk = base_vec.copy()
                    pk[8] = 0.0
                    pk[2] = np.float32(eval_lut_py(t60_lo_lut, float(tk)))
                    pk[3] = np.float32(eval_lut_py(t60_hi_lut, float(tk)))
                    ml_k, mr_k = _eval_studio_fx_dispatch("fdn_reverb", imp_u, imp_u, pk, float(sr))
                    fdn_rms_k = math.sqrt(float(np.mean(ml_k[32:].astype(np.float64) ** 2 + mr_k[32:].astype(np.float64) ** 2)) + 1e-16)
                    if fdn_rms_k > 1e-9 and targ_rms_fine[k] > 1e-9:
                        raw_mul_fine[k] = targ_rms_fine[k] / fdn_rms_k
                base_mul = max(eval_lut_py(raw_mul_fine.astype(np.float32), base_norm), 1e-6)
                wet_mul_lut = np.clip(raw_mul_fine / base_mul, 0.15, 6.0).astype(np.float32)
                # Only emit if target's loudness-vs-decay law diverges meaningfully (>6%) from raw FDN
                if float(np.max(np.abs(wet_mul_lut - 1.0))) > 0.06:
                    targets.append({"field": "wet_gain", "mode": "mul", "values": [round(float(v), 5) for v in wet_mul_lut]})

            backend.set_param_norm(info.pid, 0.62)
            il_c, ir_c, fl_c = _render_stereo_impulse(backend, sr=sr, onset=onset, duration_s=2.4, amp=0.25)
            feat_c = _measure_reverb_impulse_features(il_c, ir_c, sr=sr, pre_floor=fl_c)
            meas_lo = float(np.clip(feat_c["t60_low_s"] * s_lo, 0.12, 25.0))
            pred_lo = eval_lut_py(t60_lo_lut, 0.62)
            sweep_checks.append(
                {
                    "control_id": sp.control_id,
                    "role": role,
                    "test_norm": 0.62,
                    "measured_t60_low_s": round(meas_lo, 4),
                    "predicted_t60_low_s": round(pred_lo, 4),
                    "rel_err_pct": round(abs(meas_lo - pred_lo) / max(meas_lo, 0.05) * 100.0, 2),
                }
            )

        elif role == "dampen":
            t60_hi_lut = np.zeros(n_steps, dtype=np.float32)
            xover_lut = np.zeros(n_steps, dtype=np.float32)
            wet_lpf_lut = np.full(n_steps, 20_000.0, dtype=np.float32)

            # Render one open-LPF FDN reference impulse so wet-path High Cut LPF can be fit
            # directly from each knot's wet-tail FFT spectrum (even at short default decay!).
            fdn_open_l = fdn_open_r = None
            if fx_type == "fdn_reverb":
                imp_d = np.zeros(int(sr * 1.8), dtype=np.float32)
                imp_d[0] = 1.0
                p_open = base_vec.copy()
                p_open[8] = 0.0
                if len(p_open) >= 14:
                    p_open[12] = 20_000.0
                fdn_open_l, fdn_open_r = _eval_studio_fx_dispatch("fdn_reverb", imp_d, imp_d, p_open, float(sr))

            for k, t in enumerate(knots):
                backend.set_param_norm(info.pid, float(t))
                il, ir, fl = _render_stereo_impulse(backend, sr=sr, onset=onset, duration_s=1.8, amp=0.25)
                feat = _measure_reverb_impulse_features(il, ir, sr=sr, pre_floor=fl)
                t60_hi_lut[k] = feat["t60_high_s"]
                xover_lut[k] = feat["crossover_hz"]
                if fdn_open_l is not None and fdn_open_r is not None:
                    wet_lpf_lut[k] = fit_fdn_wet_lpf_hz(il, ir, fdn_open_l, fdn_open_r, sr=float(sr))

            base_hi_meas = max(eval_lut_py(t60_hi_lut, base_norm), 0.05)
            t60_hi_mult = np.clip(t60_hi_lut / base_hi_meas, 0.10, 4.0).astype(np.float32)
            s_hi = float(base_vec[3]) / base_hi_meas
            s_xo = float(base_vec[4]) / max(eval_lut_py(xover_lut, base_norm), 250.0)
            xover_lut = np.clip(xover_lut * s_xo, 350.0, 8000.0).astype(np.float32)
            targets.append({"field": "t60_high_s", "mode": "mul", "values": [round(float(v), 5) for v in t60_hi_mult]})
            targets.append({"field": "crossover_hz", "mode": "set", "values": [round(float(v), 2) for v in xover_lut]})
            if fx_type == "fdn_reverb" and (
                float(np.max(wet_lpf_lut)) / max(float(np.min(wet_lpf_lut)), 100.0) > 1.25
                or float(np.min(wet_lpf_lut)) < 16_000.0
            ):
                targets.append({"field": "wet_lpf_hz", "mode": "set", "values": [round(float(v), 1) for v in wet_lpf_lut]})

            backend.set_param_norm(info.pid, 0.37)
            il_c, ir_c, fl_c = _render_stereo_impulse(backend, sr=sr, onset=onset, duration_s=1.8, amp=0.25)
            feat_c = _measure_reverb_impulse_features(il_c, ir_c, sr=sr, pre_floor=fl_c)
            meas_hi = float(np.clip(feat_c["t60_high_s"] * s_hi, 0.08, 20.0))
            pred_hi = float(base_vec[3]) * eval_lut_py(t60_hi_mult, 0.37)
            chk_entry: dict[str, Any] = {
                "control_id": sp.control_id,
                "role": role,
                "test_norm": 0.37,
                "measured_t60_high_s": round(meas_hi, 4),
                "predicted_t60_high_s": round(pred_hi, 4),
                "rel_err_pct": round(abs(meas_hi - pred_hi) / max(meas_hi, 0.05) * 100.0, 2),
            }
            if fdn_open_l is not None and fdn_open_r is not None:
                meas_lpf = fit_fdn_wet_lpf_hz(il_c, ir_c, fdn_open_l, fdn_open_r, sr=float(sr))
                pred_lpf = eval_lut_py(wet_lpf_lut, 0.37)
                chk_entry["measured_wet_lpf_hz"] = round(meas_lpf, 1)
                chk_entry["predicted_wet_lpf_hz"] = round(pred_lpf, 1)
            sweep_checks.append(chk_entry)

        elif role == "pre_delay":
            pd_lut = np.zeros(n_steps, dtype=np.float32)
            first_base = base_feat["first_wet_sample"]
            for k, t in enumerate(knots):
                backend.set_param_norm(info.pid, float(t))
                il, ir, fl = _render_stereo_impulse(backend, sr=sr, onset=onset, duration_s=0.45, amp=0.25)
                feat = _measure_reverb_impulse_features(il, ir, sr=sr, pre_floor=fl)
                delta = feat["first_wet_sample"] - first_base
                pd_lut[k] = float(np.clip(float(base_vec[0]) + delta, 0.0, 7800.0))
            targets.append({"field": "pre_delay_samples", "mode": "set", "values": [round(float(v), 2) for v in pd_lut]})
            backend.set_param_norm(info.pid, 0.62)
            il_c, ir_c, fl_c = _render_stereo_impulse(backend, sr=sr, onset=onset, duration_s=0.45, amp=0.25)
            feat_c = _measure_reverb_impulse_features(il_c, ir_c, sr=sr, pre_floor=fl_c)
            meas_pd = float(np.clip(float(base_vec[0]) + (feat_c["first_wet_sample"] - first_base), 0.0, 7800.0))
            pred_pd = eval_lut_py(pd_lut, 0.62)
            sweep_checks.append(
                {
                    "control_id": sp.control_id,
                    "role": role,
                    "test_norm": 0.62,
                    "measured_samples": round(meas_pd, 2),
                    "predicted_samples": round(pred_pd, 2),
                    "abs_err_samples": round(abs(meas_pd - pred_pd), 2),
                }
            )

        elif role == "stereo_width":
            w_lut = np.ones(n_steps, dtype=np.float32)
            for k, t in enumerate(knots):
                backend.set_param_norm(info.pid, float(t))
                il, ir, _ = _render_stereo_impulse(backend, sr=sr, onset=onset, duration_s=0.65, amp=0.25)
                mid = 0.5 * (il[32:].astype(np.float64) + ir[32:].astype(np.float64))
                side = 0.5 * (il[32:].astype(np.float64) - ir[32:].astype(np.float64))
                w_lut[k] = float(
                    np.clip(
                        math.sqrt(float(np.mean(side ** 2)) + 1e-16)
                        / max(math.sqrt(float(np.mean(mid ** 2)) + 1e-16), 1e-9),
                        0.0,
                        2.0,
                    )
                )
            base_w_meas = max(eval_lut_py(w_lut, base_norm), 1e-4)
            base_w_val = float(base_vec[14]) if (fx_type == "fdn_reverb" and len(base_vec) >= 15) else 1.0
            w_lut = np.clip(w_lut * (base_w_val / base_w_meas), 0.0, 2.0).astype(np.float32)
            targets.append({"field": "stereo_width", "mode": "set", "values": [round(float(v), 5) for v in w_lut]})

        elif role == "param_fit":
            fmap = _STUDIO_FX_FIELD_MAP.get(fx_type, {})
            field = sp.target_field or sp.control_id
            if field not in fmap:
                raise ValueError(
                    f"Unknown target field {field!r} for engine {fx_type!r}; choose from {sorted(fmap)}"
                )
            p_idx, lo_b, hi_b, scale_b = fmap[field]
            if sp.field_min is not None:
                lo_b = float(sp.field_min)
            if sp.field_max is not None:
                hi_b = float(sp.field_max)

            cal_l, cal_r = synthesize_heldout_musical_stereo(sr=sr, duration_s=1.0, seed=8201)
            lut = np.zeros(n_steps, dtype=np.float32)
            bounds = [(float(v), float(v)) for v in base_vec]
            bounds[p_idx] = (lo_b, hi_b)
            prev_val = float(base_vec[p_idx])

            for k, t in enumerate(knots):
                backend.set_param_norm(info.pid, float(t))
                backend.settle(full=False)
                rl, rr = backend.render_stereo(cal_l, cal_r)
                if onset > 0:
                    rl, rr = rl[onset:], rr[onset:]
                    xl_k, xr_k = cal_l[: len(rl)], cal_r[: len(rr)]
                else:
                    xl_k, xr_k = cal_l, cal_r
                s_tr = min(1024, len(xl_k) // 6)

                def _loss(cand: np.ndarray) -> float:
                    ml, mr = _eval_studio_fx_dispatch(fx_type, xl_k, xr_k, cand, float(sr), base_capture=base_capture)
                    dl = rl[s_tr:] - ml[s_tr:]
                    dr = rr[s_tr:] - mr[s_tr:]
                    return float(np.mean(dl * dl) + np.mean(dr * dr))

                cand0 = base_vec.copy()
                cand0[p_idx] = np.float32(prev_val)
                best_k, _ = _coordinate_polish(_loss, cand0, bounds, [p_idx], [scale_b], n_rounds=5)
                best_k, _ = _coordinate_polish(_loss, best_k, bounds, [p_idx], [scale_b * 0.15], n_rounds=4)
                prev_val = float(best_k[p_idx])
                lut[k] = np.float32(prev_val)

            targets.append({"field": field, "mode": "set", "values": [round(float(v), 6) for v in lut]})
        else:
            raise ValueError(
                f"Unsupported sweep role {role!r}; use send_gain, return_gain, dry_gain, mix, "
                "decay, dampen, pre_delay, or param_fit@<field>."
            )

        controls_out.append(
            {
                "id": sp.control_id,
                "label": sp.label,
                "role": role,
                "unit": sp.unit,
                "display_min": float(sp.display_min),
                "display_max": float(sp.display_max),
                "default_norm": round(float(base_norm), 5),
                "source_param": {
                    "pid": int(info.pid),
                    "name": info.name,
                    "min": float(info.min_value),
                    "max": float(info.max_value),
                    "default": float(info.default_value),
                    "captured_at": float(saved_plain[info.pid]),
                },
                "targets": targets,
            }
        )

    restore_all()
    return {
        "controls": controls_out,
        "base_params_updated": base_vec,
        "sweep_checks": sweep_checks,
        "n_steps": n_steps,
    }


class SyntheticSendReturnReverbBackend(TargetBackend):
    """
    Clean-room built-in synthetic stereo Plate/FDN Reverb with realistic, nonlinear
    **Send** (input drive + soft ADAA tank saturation), **Return** (curved wet taper),
    **Dry**, **Decay**, **Dampen**, and **Pre-Delay** knobs.

    Used by `demo-interactive-reverb` and CI tests to prove end-to-end interactive
    knob-law capture -> `capture_manifest.json` -> compiled custom plugin parity
    with zero external plugin dependencies.
    """

    PID_SEND = 0
    PID_RETURN = 1
    PID_DRY = 2
    PID_DECAY = 3
    PID_DAMPEN = 4
    PID_PREDELAY = 5

    def __init__(self, sr: int = SR_DEFAULT) -> None:
        self.sr = int(sr)
        self._params_info = [
            ParamInfo(self.PID_SEND, "Send", 0.0, 100.0, 65.0),
            ParamInfo(self.PID_RETURN, "Return", 0.0, 100.0, 60.0),
            ParamInfo(self.PID_DRY, "Dry Level", 0.0, 100.0, 80.0),
            ParamInfo(self.PID_DECAY, "Decay", 0.2, 6.0, 2.2),
            ParamInfo(self.PID_DAMPEN, "Dampen", 600.0, 6500.0, 2600.0),
            ParamInfo(self.PID_PREDELAY, "Pre-Delay", 0.0, 60.0, 12.0),
        ]
        self._vals: dict[int, float] = {p.pid: p.default_value for p in self._params_info}

    def list_parameters(self) -> list[ParamInfo]:
        return list(self._params_info)

    def set_param(self, pid: int, value: float) -> None:
        for p in self._params_info:
            if p.pid == pid:
                self._vals[pid] = float(np.clip(value, p.min_value, p.max_value))
                return
        raise ValueError(f"Unknown PID {pid}")

    def get_param(self, pid: int) -> float:
        return float(self._vals[pid])

    def current_fdn_params_12(self) -> np.ndarray:
        send_n = self._vals[self.PID_SEND] / 100.0
        ret_n = self._vals[self.PID_RETURN] / 100.0
        dry_n = self._vals[self.PID_DRY] / 100.0
        decay_s = self._vals[self.PID_DECAY]
        damp_hz = self._vals[self.PID_DAMPEN]
        pd_ms = self._vals[self.PID_PREDELAY]

        # Realistic audio-taper laws: curved Send (`0 .. 1.65`) with soft ADAA rail (`0.55`),
        # curved Return (`0 .. 1.15`), linear Dry (`0 .. 1.0`)
        send_gain = 1.65 * (send_n ** 1.35)
        wet_gain = 1.15 * (ret_n ** 1.20)
        dry_gain = dry_n
        damp_norm = (damp_hz - 600.0) / (6500.0 - 600.0)
        t60_hi = decay_s * (0.28 + 0.62 * damp_norm)
        return np.array(
            [
                pd_ms * 0.001 * self.sr,  # [0] pre_delay_samples
                0.96,                     # [1] room_size
                decay_s,                  # [2] t60_low_s
                t60_hi,                   # [3] t60_high_s
                damp_hz,                  # [4] crossover_hz
                0.66,                     # [5] diffusion
                0.72,                     # [6] mod_rate_hz
                5.5,                      # [7] mod_depth_samples
                dry_gain,                 # [8] dry_gain
                wet_gain,                 # [9] wet_gain (Return)
                send_gain,                # [10] send_gain (Send)
                0.55,                     # [11] send_sat_rail (ADAA warm tank send!)
            ],
            dtype=np.float32,
        )

    def render_stereo(
        self, x_l: np.ndarray, x_r: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        xl = np.asarray(x_l, dtype=np.float32)
        xr = xl if x_r is None else np.asarray(x_r, dtype=np.float32)
        p12 = self.current_fdn_params_12()
        bridge = get_rust_bridge(allow_missing=True)
        if bridge is not None and getattr(bridge, "_has_fdn_v2", False):
            return bridge.eval_fdn_reverb(xl, xr, p12, sr=float(self.sr))
        # Pure-Python fallback applying Send + ADAA tanh pre-tank before FDN
        send_g = float(p12[10])
        rail = float(p12[11])
        sl = (rail * np.tanh((xl * send_g) / rail)).astype(np.float32)
        sr_in = (rail * np.tanh((xr * send_g) / rail)).astype(np.float32)
        p10_wet = p12[:10].copy()
        p10_wet[8] = 0.0
        wl, wr = eval_fdn_reverb(sl, sr_in, p10_wet, sr=float(self.sr))
        dg = float(p12[8])
        return (dg * xl + wl).astype(np.float32), (dg * xr + wr).astype(np.float32)

    def render_mono(self, x_in: np.ndarray) -> np.ndarray:
        yl, _ = self.render_stereo(x_in, x_in)
        return yl
