"""
Clean-Room 6-Band Parametric & Stepped Console Biquad EQ Profiler (`ConsoleEqEngine`, `v3.0`).

Measures the exact impulse response and harmonic distortion of any console EQ, mastering EQ,
or parametric channel strip and analytically solves up to `6` zero-latency RBJ biquad bands
(`Low Shelf`, `Peaking Bell`, `High Shelf`, `2-pole HPF`, `2-pole LPF`) + `output_gain_db` +
optional 1st-order ADAA transformer saturation (`sat_rail`), targeting `>99.8%` waveform
correlation and `< 0.15 dB` MR-STFT with zero FIR latency.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .backends.base import TargetBackend
from .rust_bridge import get_rust_bridge
from .stimulus import SR_DEFAULT, generate_procedural_guitar_di
from .studio_fx_profiler import _adaa_soft_sat_scalar, _measure_tone_thd_pct
from .verify import VerificationMetrics, compute_null_metrics


CONSOLE_EQ_MAX_BANDS = 6
CONSOLE_EQ_PARAMS_LEN = 26

_KIND_NAMES = {
    0: "off",
    1: "low_shelf",
    2: "bell",
    3: "high_shelf",
    4: "hpf",
    5: "lpf",
}


def _rbj_coeffs(kind: int, freq_hz: float, q: float, gain_db: float, sr: float) -> tuple[float, float, float, float, float]:
    """Exact RBJ biquad normalized coefficients `(b0, b1, b2, a1, a2)` matching `console_eq.rs`."""
    if kind == 0 or (kind in (1, 2, 3) and abs(gain_db) < 1e-4):
        return (1.0, 0.0, 0.0, 0.0, 0.0)
    sr_s = max(float(sr), 8_000.0)
    fc = min(max(float(freq_hz), 18.0), sr_s * 0.46)
    qv = min(max(float(q), 0.18), 24.0)
    gd = min(max(float(gain_db), -24.0), 24.0)
    w0 = 2.0 * math.pi * fc / sr_s
    sin_w = math.sin(w0)
    cos_w = math.cos(w0)
    alpha = sin_w / (2.0 * qv)
    a_amp = 10.0 ** (gd / 40.0)

    if kind == 1:  # Low Shelf
        beta = 2.0 * math.sqrt(a_amp) * alpha
        ap1, am1 = a_amp + 1.0, a_amp - 1.0
        b0 = a_amp * (ap1 - am1 * cos_w + beta)
        b1 = 2.0 * a_amp * (am1 - ap1 * cos_w)
        b2 = a_amp * (ap1 - am1 * cos_w - beta)
        a0 = ap1 + am1 * cos_w + beta
        a1 = -2.0 * (am1 + ap1 * cos_w)
        a2 = ap1 + am1 * cos_w - beta
    elif kind == 2:  # Peaking Bell
        inv_a = 1.0 / max(a_amp, 1e-6)
        b0 = 1.0 + alpha * a_amp
        b1 = -2.0 * cos_w
        b2 = 1.0 - alpha * a_amp
        a0 = 1.0 + alpha * inv_a
        a1 = -2.0 * cos_w
        a2 = 1.0 - alpha * inv_a
    elif kind == 3:  # High Shelf
        beta = 2.0 * math.sqrt(a_amp) * alpha
        ap1, am1 = a_amp + 1.0, a_amp - 1.0
        b0 = a_amp * (ap1 + am1 * cos_w + beta)
        b1 = -2.0 * a_amp * (am1 + ap1 * cos_w)
        b2 = a_amp * (ap1 + am1 * cos_w - beta)
        a0 = ap1 - am1 * cos_w + beta
        a1 = 2.0 * (am1 - ap1 * cos_w)
        a2 = ap1 - am1 * cos_w - beta
    elif kind == 4:  # 2-pole HPF
        one_p = 1.0 + cos_w
        b0, b1, b2 = 0.5 * one_p, -one_p, 0.5 * one_p
        a0, a1, a2 = 1.0 + alpha, -2.0 * cos_w, 1.0 - alpha
    elif kind == 5:  # 2-pole LPF
        one_m = 1.0 - cos_w
        b0, b1, b2 = 0.5 * one_m, one_m, 0.5 * one_m
        a0, a1, a2 = 1.0 + alpha, -2.0 * cos_w, 1.0 - alpha
    else:
        return (1.0, 0.0, 0.0, 0.0, 0.0)

    inv = 1.0 / max(a0, 1e-9)
    return (b0 * inv, b1 * inv, b2 * inv, a1 * inv, a2 * inv)


def _biquad_mag_db(kind: int, freq_hz: float, q: float, gain_db: float, freqs: np.ndarray, sr: float) -> np.ndarray:
    b0, b1, b2, a1, a2 = _rbj_coeffs(kind, freq_hz, q, gain_db, sr)
    w = 2.0 * math.pi * freqs / float(sr)
    z1 = np.exp(-1j * w)
    z2 = z1 * z1
    num = b0 + b1 * z1 + b2 * z2
    den = 1.0 + a1 * z1 + a2 * z2
    mag = np.abs(num / np.where(np.abs(den) > 1e-12, den, 1e-12))
    return 20.0 * np.log10(np.maximum(mag, 1e-8))


def eval_console_eq_py(
    in_l: np.ndarray,
    in_r: np.ndarray,
    params_26: np.ndarray,
    sr: float = float(SR_DEFAULT),
    dry_fir_l: np.ndarray | None = None,
    dry_fir_r: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-Python/NumPy reference evaluator matching `ConsoleEqEngine` in `console_eq.rs` (`v3.4`)."""
    xl = np.asarray(in_l, dtype=np.float64)
    xr = np.asarray(in_r, dtype=np.float64)
    n = min(len(xl), len(xr))
    p = np.asarray(params_26, dtype=np.float64)

    coeffs = []
    for b in range(CONSOLE_EQ_MAX_BANDS):
        off = b * 4
        kind = int(round(float(p[off])))
        if kind != 0 and not (kind in (1, 2, 3) and abs(float(p[off + 3])) < 1e-4):
            coeffs.append(_rbj_coeffs(kind, float(p[off + 1]), float(p[off + 2]), float(p[off + 3]), sr))

    out_gain = 10.0 ** (min(max(float(p[24]), -24.0), 24.0) / 20.0)
    rail = float(p[25])
    use_sat = 1e-4 < rail < 20.0

    if dry_fir_l is not None and dry_fir_r is not None:
        yl = np.convolve(xl[:n], np.asarray(dry_fir_l[:64], dtype=np.float64), mode="full")[:n]
        yr = np.convolve(xr[:n], np.asarray(dry_fir_r[:64], dtype=np.float64), mode="full")[:n]
    else:
        yl = xl[:n].copy()
        yr = xr[:n].copy()
    for b0, b1, b2, a1, a2 in coeffs:
        z1_l = z2_l = z1_r = z2_r = 0.0
        for i in range(n):
            xi = yl[i]
            yi = b0 * xi + z1_l
            z1_l = b1 * xi - a1 * yi + z2_l
            z2_l = b2 * xi - a2 * yi
            yl[i] = yi

            xi = yr[i]
            yi = b0 * xi + z1_r
            z1_r = b1 * xi - a1 * yi + z2_r
            z2_r = b2 * xi - a2 * yi
            yr[i] = yi

    yl *= out_gain
    yr *= out_gain
    if use_sat:
        ad_l = ad_r = 0.0
        for i in range(n):
            yl[i], ad_l = _adaa_soft_sat_scalar(yl[i], ad_l, rail, rail)
            yr[i], ad_r = _adaa_soft_sat_scalar(yr[i], ad_r, rail, rail)

    return yl.astype(np.float32), yr.astype(np.float32)


def eval_console_eq(
    in_l: np.ndarray,
    in_r: np.ndarray,
    params_26: np.ndarray,
    sr: float = float(SR_DEFAULT),
    dry_fir_l: np.ndarray | None = None,
    dry_fir_r: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluates `ConsoleEqEngine` via Rust C ABI when compiled, else pure-Python fallback."""
    bridge = get_rust_bridge(allow_missing=True)
    if bridge is not None:
        if (dry_fir_l is not None or dry_fir_r is not None) and getattr(bridge, "_has_console_eq_v2", False):
            return bridge.eval_console_eq_v2(
                in_l, in_r, params_26, sr=sr, dry_fir_l=dry_fir_l, dry_fir_r=dry_fir_r
            )
        if dry_fir_l is None and dry_fir_r is None and getattr(bridge, "_has_console_eq", False):
            return bridge.eval_console_eq(in_l, in_r, params_26, sr=sr)
    return eval_console_eq_py(
        in_l, in_r, params_26, sr=sr, dry_fir_l=dry_fir_l, dry_fir_r=dry_fir_r
    )


def eval_tapered_knob_db(norm_u: np.ndarray | float, max_db: float, taper_exp: float) -> np.ndarray:
    """Bipolar nonlinear knob-taper law `sign(u) * |u|^taper_exp * max_db` matching `simd_ops.rs`."""
    u = np.clip(np.asarray(norm_u, dtype=np.float64), -1.0, 1.0)
    au = np.abs(u)
    shaped = np.where(au > 1e-7, np.power(np.maximum(au, 1e-12), float(taper_exp)), 0.0)
    return np.sign(u) * shaped * float(max_db)


def fit_knob_taper_exponent(
    knob_positions_bipolar: np.ndarray | list[float],
    measured_db: np.ndarray | list[float],
) -> dict[str, float]:
    """
    Fits nonlinear EQ / audio-pot taper law `g(u) = sign(u) * |u|^gexp * max_db`
    directly in pure NumPy (coarse grid + golden-section polish, zero SciPy dependency).
    Returns `{max_db, taper_exp, rms_err_db}`.
    """
    u = np.clip(np.asarray(knob_positions_bipolar, dtype=np.float64).ravel(), -1.0, 1.0)
    y = np.asarray(measured_db, dtype=np.float64).ravel()
    if len(u) == 0 or len(u) != len(y):
        return {"max_db": 0.0, "taper_exp": 1.0, "rms_err_db": 0.0}

    def _solve_max_db(gexp: float) -> tuple[float, float]:
        basis = np.sign(u) * np.power(np.maximum(np.abs(u), 1e-12), gexp)
        basis = np.where(np.abs(u) > 1e-7, basis, 0.0)
        denom = float(np.dot(basis, basis))
        if denom < 1e-12:
            return 0.0, float(np.sqrt(np.mean(y * y)))
        m_db = float(np.dot(basis, y) / denom)
        err = y - m_db * basis
        return m_db, float(np.sqrt(np.mean(err * err)))

    # 1. Coarse search over [0.35, 3.20]
    grid = np.linspace(0.35, 3.20, 115)
    best_exp = 1.0
    best_max, best_err = _solve_max_db(1.0)
    for g in grid:
        m_db, e = _solve_max_db(float(g))
        if e < best_err:
            best_err = e
            best_exp = float(g)
            best_max = m_db

    # 2. Golden-section local polish to <1e-4 precision
    lo = max(0.25, best_exp - 0.06)
    hi = min(4.0, best_exp + 0.06)
    phi = (math.sqrt(5.0) - 1.0) * 0.5
    for _ in range(32):
        c1 = hi - phi * (hi - lo)
        c2 = lo + phi * (hi - lo)
        _, e1 = _solve_max_db(c1)
        _, e2 = _solve_max_db(c2)
        if e1 < e2:
            hi = c2
        else:
            lo = c1
    best_exp = 0.5 * (lo + hi)
    best_max, best_err = _solve_max_db(best_exp)
    return {
        "max_db": round(float(best_max), 4),
        "taper_exp": round(float(best_exp), 4),
        "rms_err_db": round(float(best_err), 5),
    }


def fit_console_eq_from_ir(
    ir: np.ndarray,
    sr: float = float(SR_DEFAULT),
    max_bands: int = CONSOLE_EQ_MAX_BANDS,
) -> tuple[np.ndarray, float]:
    """
    Analytically decomposes any minimum-phase/LTI EQ impulse response into up to `max_bands`
    RBJ biquad bands (`Low Shelf`, `Peaking Bell`, `High Shelf`) + `output_gain_db` via
    greedy residual fitting + joint log-frequency coordinate polish.
    Returns `(params_26, rms_mag_err_db)`.
    """
    h = np.asarray(ir, dtype=np.float64)
    nfft = max(4096, 1 << int(math.ceil(math.log2(max(len(h) * 2, 4096)))))
    H = np.fft.rfft(h, nfft)
    all_f = np.fft.rfftfreq(nfft, d=1.0 / float(sr))

    # 128 log-spaced evaluation frequencies (28 Hz .. 18.5 kHz) for perceptually uniform EQ accuracy
    f_eval = np.geomspace(28.0, min(18_500.0, float(sr) * 0.44), 128)
    mag_all_db = 20.0 * np.log10(np.maximum(np.abs(H), 1e-8))
    targ_db = np.interp(f_eval, all_f, mag_all_db)

    # Initial broadband output gain estimate from median level
    out_db = float(np.clip(np.median(targ_db), -24.0, 24.0))
    bands: list[list[float]] = []  # each [kind, freq_hz, q, gain_db]

    def _model_db(b_list: list[list[float]], g_out: float) -> np.ndarray:
        tot = np.full_like(f_eval, g_out)
        for kind, fc, qv, gd in b_list:
            tot += _biquad_mag_db(int(kind), fc, qv, gd, f_eval, sr)
        return tot

    def _rms_err(b_list: list[list[float]], g_out: float) -> float:
        diff = targ_db - _model_db(b_list, g_out)
        return math.sqrt(float(np.mean(diff * diff)))

    # 1. Greedy multi-band discovery (shelves at band edges + bells at residual peaks)
    for _ in range(min(max_bands, CONSOLE_EQ_MAX_BANDS)):
        cur_mod = _model_db(bands, out_db)
        resid = targ_db - cur_mod
        cur_err = math.sqrt(float(np.mean(resid * resid)))
        if cur_err < 0.08:
            break

        # Candidate pool: Low Shelf, High Shelf, and Peaking Bell at worst residual extremum
        pk_idx = int(np.argmax(np.abs(resid)))
        pk_f = float(f_eval[pk_idx])
        pk_g = float(np.clip(resid[pk_idx], -22.0, 22.0))

        cands: list[list[float]] = []
        # Peak bell candidates around max residual
        for q_try in (0.6, 1.2, 2.5, 5.0):
            cands.append([2.0, pk_f, q_try, pk_g])
        # Low shelf candidates if low-end residual is substantial
        low_res = float(np.mean(resid[:18]))
        if abs(low_res) > 0.6:
            for fc_try in (55.0, 110.0, 220.0, 420.0):
                for q_try in (0.55, 0.707, 1.0):
                    cands.append([1.0, fc_try, q_try, float(np.clip(low_res, -22.0, 22.0))])
        # High shelf candidates if high-end residual is substantial
        hi_res = float(np.mean(resid[-18:]))
        if abs(hi_res) > 0.6:
            for fc_try in (3200.0, 6500.0, 10000.0, 14000.0):
                for q_try in (0.55, 0.707, 1.0):
                    cands.append([3.0, fc_try, q_try, float(np.clip(hi_res, -22.0, 22.0))])

        best_cand = None
        best_err = cur_err - 0.03  # require meaningful error reduction
        for cand in cands:
            e_try = _rms_err(bands + [cand], out_db)
            if e_try < best_err:
                best_err = e_try
                best_cand = cand

        if best_cand is None:
            break
        bands.append(best_cand)

        # Quick local polish of newly added band + out_db
        for step_f, step_q, step_g in [(0.22, 0.35, 1.5), (0.07, 0.12, 0.4), (0.02, 0.04, 0.1)]:
            improved = True
            while improved:
                improved = False
                b_cur = bands[-1]
                # Polish frequency (log-multiplicative)
                for mul in (1.0 + step_f, 1.0 / (1.0 + step_f)):
                    nf = float(np.clip(b_cur[1] * mul, 22.0, sr * 0.44))
                    old = b_cur[1]
                    b_cur[1] = nf
                    e = _rms_err(bands, out_db)
                    if e < best_err - 1e-5:
                        best_err = e
                        improved = True
                        break
                    b_cur[1] = old
                # Polish Q (log-multiplicative)
                for mul in (1.0 + step_q, 1.0 / (1.0 + step_q)):
                    nq = float(np.clip(b_cur[2] * mul, 0.25, 16.0))
                    old = b_cur[2]
                    b_cur[2] = nq
                    e = _rms_err(bands, out_db)
                    if e < best_err - 1e-5:
                        best_err = e
                        improved = True
                        break
                    b_cur[2] = old
                # Polish gain_db
                for dg in (step_g, -step_g):
                    ng = float(np.clip(b_cur[3] + dg, -24.0, 24.0))
                    old = b_cur[3]
                    b_cur[3] = ng
                    e = _rms_err(bands, out_db)
                    if e < best_err - 1e-5:
                        best_err = e
                        improved = True
                        break
                    b_cur[3] = old
                # Polish broadband output_gain_db
                for dg in (step_g * 0.5, -step_g * 0.5):
                    ng = float(np.clip(out_db + dg, -24.0, 24.0))
                    e = _rms_err(bands, ng)
                    if e < best_err - 1e-5:
                        best_err = e
                        out_db = ng
                        improved = True
                        break

    # 2. Joint multi-band coordinate polish across ALL discovered bands simultaneously
    best_err = _rms_err(bands, out_db)
    for step_f, step_q, step_g in [(0.12, 0.20, 0.8), (0.04, 0.08, 0.25), (0.012, 0.025, 0.06)]:
        for _round in range(4):
            changed = False
            for b_cur in bands:
                for mul in (1.0 + step_f, 1.0 / (1.0 + step_f)):
                    old = b_cur[1]
                    b_cur[1] = float(np.clip(old * mul, 22.0, sr * 0.44))
                    e = _rms_err(bands, out_db)
                    if e < best_err - 1e-5:
                        best_err = e
                        changed = True
                        break
                    b_cur[1] = old
                for mul in (1.0 + step_q, 1.0 / (1.0 + step_q)):
                    old = b_cur[2]
                    b_cur[2] = float(np.clip(old * mul, 0.25, 16.0))
                    e = _rms_err(bands, out_db)
                    if e < best_err - 1e-5:
                        best_err = e
                        changed = True
                        break
                    b_cur[2] = old
                for dg in (step_g, -step_g):
                    old = b_cur[3]
                    b_cur[3] = float(np.clip(old + dg, -24.0, 24.0))
                    e = _rms_err(bands, out_db)
                    if e < best_err - 1e-5:
                        best_err = e
                        changed = True
                        break
                    b_cur[3] = old
            for dg in (step_g * 0.5, -step_g * 0.5):
                ng = float(np.clip(out_db + dg, -24.0, 24.0))
                e = _rms_err(bands, ng)
                if e < best_err - 1e-5:
                    best_err = e
                    out_db = ng
                    changed = True
                    break
            if not changed:
                break

    params_26 = np.zeros(CONSOLE_EQ_PARAMS_LEN, dtype=np.float32)
    for idx, (kind, fc, qv, gd) in enumerate(bands[:CONSOLE_EQ_MAX_BANDS]):
        off = idx * 4
        params_26[off] = float(kind)
        params_26[off + 1] = float(fc)
        params_26[off + 2] = float(qv)
        params_26[off + 3] = float(gd)
    params_26[24] = float(out_db)
    params_26[25] = 100.0
    return params_26, float(best_err)


def profile_console_eq(
    backend: TargetBackend,
    sr: int = SR_DEFAULT,
    onset: int = 0,
    max_bands: int = CONSOLE_EQ_MAX_BANDS,
) -> dict[str, Any]:
    """
    Captures any console / parametric EQ into `ConsoleEqEngine` (`params_26`) with automatic
    transformer THD rail check and strictly held-out stereo guitar DI verification.
    """
    # 1. Measure clean bipolar impulse response (2048 samples)
    n_imp = 2048 + onset
    imp = np.zeros(n_imp, dtype=np.float32)
    amp = 0.15
    imp[0] = amp
    backend.settle(full=True)
    yp_l, _ = backend.render_stereo(imp, imp)
    backend.settle(full=True)
    yn_l, _ = backend.render_stereo(-imp, -imp)
    ir = 0.5 * (yp_l[onset : onset + 2048] - yn_l[onset : onset + 2048]) / amp

    params_26, mag_err_db = fit_console_eq_from_ir(ir, sr=float(sr), max_bands=max_bands)

    # 2. Check for subtle console transformer saturation on -3 dBFS 1 kHz sine
    n_s = int(sr * 0.4) + onset
    ts = np.arange(n_s, dtype=np.float64) / float(sr)
    sx = (0.50 * np.sin(2.0 * math.pi * 1000.0 * ts)).astype(np.float32)
    backend.settle(full=True)
    sy_l, _ = backend.render_stereo(sx, sx)
    sl_s = slice(onset + int(sr * 0.15), onset + int(sr * 0.35))
    targ_thd = _measure_tone_thd_pct(sy_l[sl_s], 1000.0, sr)
    if targ_thd > 0.18:
        best_r = 100.0
        best_te = targ_thd
        for cand_r in np.geomspace(0.20, 14.0, 32):
            pc = params_26.copy()
            pc[25] = np.float32(cand_r)
            cl, _ = eval_console_eq(sx[: int(sr * 0.38)], sx[: int(sr * 0.38)], pc, sr=float(sr))
            te = abs(_measure_tone_thd_pct(cl[int(sr * 0.15) : int(sr * 0.35)], 1000.0, sr) - targ_thd)
            if te < best_te:
                best_te = te
                best_r = float(cand_r)
        if best_r < 20.0:
            params_26[25] = np.float32(best_r)

    # 3. Strictly held-out stereo guitar DI verification
    di = generate_procedural_guitar_di(duration_s=2.0, sr=sr, peak=0.22)
    di_l = di
    di_r = np.roll(di, 13) * 0.94
    backend.settle(full=True)
    ref_l_raw, ref_r_raw = backend.render_stereo(
        np.concatenate([di_l, np.zeros(onset, dtype=np.float32)]),
        np.concatenate([di_r, np.zeros(onset, dtype=np.float32)]),
    )
    ref_l = ref_l_raw[onset : onset + len(di_l)]
    ref_r = ref_r_raw[onset : onset + len(di_r)]
    est_l, est_r = eval_console_eq(di_l, di_r, params_26, sr=float(sr))
    m_l = compute_null_metrics(ref_l, est_l, sr=sr, label="ConsoleEQ L")
    m_r = compute_null_metrics(ref_r, est_r, sr=sr, label="ConsoleEQ R")
    m_avg = VerificationMetrics(
        label="Console / Parametric Biquad EQ",
        lag_samples=int(round(0.5 * (m_l.lag_samples + m_r.lag_samples))),
        corr_pct=round(0.5 * (m_l.corr_pct + m_r.corr_pct), 3),
        esr_raw_db=round(0.5 * (m_l.esr_raw_db + m_r.esr_raw_db), 3),
        esr_scaled_db=round(0.5 * (m_l.esr_scaled_db + m_r.esr_scaled_db), 3),
        scale_factor=round(0.5 * (m_l.scale_factor + m_r.scale_factor), 5),
        rms_delta_db=round(0.5 * (m_l.rms_delta_db + m_r.rms_delta_db), 3),
        spec_err_db=round(0.5 * (m_l.spec_err_db + m_r.spec_err_db), 3),
        mr_stft_db=round(0.5 * (m_l.mr_stft_db + m_r.mr_stft_db), 3),
    )

    bands_summary = []
    for b in range(CONSOLE_EQ_MAX_BANDS):
        off = b * 4
        k = int(round(float(params_26[off])))
        if k != 0:
            bands_summary.append(
                {
                    "band": b,
                    "kind": _KIND_NAMES.get(k, "off"),
                    "freq_hz": round(float(params_26[off + 1]), 1),
                    "q": round(float(params_26[off + 2]), 3),
                    "gain_db": round(float(params_26[off + 3]), 2),
                }
            )

    return {
        "fx_type": "console_eq",
        "sr": int(sr),
        "params_26": params_26,
        "mag_fit_rms_db": round(mag_err_db, 4),
        "active_bands": bands_summary,
        "named_params": {
            "active_band_count": len(bands_summary),
            "output_gain_db": round(float(params_26[24]), 3),
            "sat_rail": round(float(params_26[25]), 3),
            "bands": bands_summary,
        },
        "held_out_metrics": m_avg,
    }
