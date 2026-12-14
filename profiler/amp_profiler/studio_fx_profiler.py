"""
Clean-Room Black-Box Profilers & Bit-Exact Reference Evaluators for v2.1 Studio,
Modulation, Algorithmic Reverb, Program Dynamics, Magnetic Tape & Fuzz/Octave FX:

  1. `profile_chorus_flanger`: True-stereo BBD/tape chorus, ensemble & bipolar flanger
     - Tap-0 dry impulse separation + dual-tone (`1000 Hz` / `1020 Hz`) quadrature phase-unwrap
       demodulation for unambiguous `base_delay_samples`, `depth_samples`, `lfo_rate_hz`,
       `lfo_harm2`, and `stereo_phase_offset`, followed by Rust-FFI coordinate polish.
  2. `profile_phaser`: Multi-stage (`2..12`) staggered TPT allpass analog phaser & Uni-Vibe
     - Broadband multi-sine STFT transfer-matrix SVD for LFO rate, stereo phase offset & notch
       count, followed by multi-stage topology selection and Rust-FFI coordinate refinement.
  3. `profile_fdn_reverb`: Modulated `8x8` Householder FDN algorithmic reverb
     - Stereo impulse arrival geometry (`pre_delay_samples`, `room_size`), 2-band Schroeder
       backward-integrated Energy Decay Curve regression (`t60_low_s`, `t60_high_s`), steady-carrier
       tail modulation extraction, and hybrid waveform + MR-STFT/EDC refinement.
  4. `profile_program_dynamics`: Feed-Forward / Feedback (1176/LA-2A) compressor & lookahead limiter
     - Sub-threshold impulse `lookahead_samples`, L-only bleed `stereo_link`, `55 Hz` vs `1 kHz`
       `sc_hpf_hz`, stepped-sine static curve, and short-burst (`45 ms`) vs sustained-soak (`1.1 s`)
       2-stage program-dependent release trajectory solver (`FF` vs `FB` model selection).
  5. `profile_tape_machine`: Dynamic Jiles-Atherton hysteresis, HF self-erasure, IPS head-bump & wow/flutter
     - `2 kHz` carrier quadrature phase-unwrap FFT for wow & flutter rates/depths, low-level bass
       multi-sine sweep for IPS head-bump resonance, and multi-level hysteresis/HF-erasure fit.
  6. `profile_fuzz_rectifier`: Dead-zone bias-starve Velcro sputter fuzz & analog octave-up rectifier
     - Decaying-envelope sputter gate threshold + `2*f0 / f0` octave rectifier probe, followed by
       multi-start Rust-FFI coordinate optimization on disjoint calibration guitar DI.
"""

from __future__ import annotations

import math
import numpy as np

from .backends.base import TargetBackend
from .rust_bridge import get_rust_bridge
from .verify import VerificationMetrics, compute_mr_stft_loss, compute_null_metrics

SR_DEFAULT = 48_000

CHORUS_BUF_LEN = 4096
FDN_LINES = 8
FDN_BUF_LEN = 4096
FDN_PRE_BUF_LEN = 8192
FDN_BASE_DELAYS = (1117.0, 1361.0, 1607.0, 1879.0, 2143.0, 2411.0, 2699.0, 2999.0)
DIFF_LEN_L = (149, 307)
DIFF_LEN_R = (211, 419)
MAX_LOOKAHEAD = 256
TAPE_BUF_LEN = 2048


# =============================================================================
# BIT-EXACT PURE-PYTHON / NUMPY REFERENCE PRIMITIVES (MATCHING `simd_ops.rs`)
# =============================================================================


def _fast_tanh_scalar(x: float) -> float:
    xc = min(max(float(x), -4.90), 4.90)
    x2 = xc * xc
    num = xc * (135_135.0 + x2 * (17_325.0 + x2 * (378.0 + x2)))
    den = 135_135.0 + x2 * (62_370.0 + x2 * (3_150.0 + 28.0 * x2))
    return min(max(num / den, -1.0), 1.0)


def _fast_tan_svf_scalar(w: float) -> float:
    wc = min(max(float(w), 0.0), 1.35)
    w2 = wc * wc
    num = wc * (945.0 - w2 * (105.0 - w2))
    den = max(945.0 - w2 * (420.0 - 15.0 * w2), 1e-6)
    return num / den


def _ln_cosh_f64(x: float) -> float:
    ax = abs(float(x))
    if ax <= 0.25:
        x2 = ax * ax
        return x2 * (
            0.5
            + x2
            * (
                -1.0 / 12.0
                + x2 * (1.0 / 45.0 + x2 * (-17.0 / 2520.0 + x2 * (31.0 / 14175.0)))
            )
        )
    return (ax - math.log(2.0)) + math.log1p(math.exp(-2.0 * ax))


def _adaa_soft_sat_scalar(x: float, x_prev: float, cp: float, cn: float) -> tuple[float, float]:
    cp_s = max(float(cp), 1.0e-5)
    cn_s = max(float(cn), 1.0e-5)
    xf = float(x)
    xp = float(x_prev)
    dx = xf - xp
    if abs(dx) < 1.0e-5:
        fx = cp_s * _fast_tanh_scalar(xf / cp_s) if xf >= 0.0 else cn_s * _fast_tanh_scalar(xf / cn_s)
        fxp = cp_s * _fast_tanh_scalar(xp / cp_s) if xp >= 0.0 else cn_s * _fast_tanh_scalar(xp / cn_s)
        y = 0.5 * (fx + fxp)
    else:
        c_x = cp_s if xf >= 0.0 else cn_s
        c_p = cp_s if xp >= 0.0 else cn_s
        anti_x = (c_x * c_x) * _ln_cosh_f64(xf / c_x)
        anti_p = (c_p * c_p) * _ln_cosh_f64(xp / c_p)
        y = min(max((anti_x - anti_p) / dx, -cn_s), cp_s)
    return float(y), xf


def _read_hermite_4pt(buf: np.ndarray, wp: int, delay: float) -> float:
    mask = len(buf) - 1
    d_pos = min(max(float(delay), 0.0), float(len(buf) - 4))
    d_int = int(d_pos)
    t = d_pos - float(d_int)
    i0 = (wp - d_int) & mask
    im1 = i0 if d_int == 0 else ((i0 + 1) & mask)
    i1 = (i0 - 1) & mask
    i2 = (i0 - 2) & mask
    ym1 = float(buf[im1])
    y0 = float(buf[i0])
    y1 = float(buf[i1])
    y2 = float(buf[i2])
    c0 = y0
    c1 = 0.5 * (y1 - ym1)
    c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2
    c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1)
    return ((c3 * t + c2) * t + c1) * t + c0


# =============================================================================
# BIT-EXACT PYTHON REFERENCE EVALUATORS (PARITY WITH `studio_fx.rs`)
# =============================================================================


def _chorus_ensemble_pan_gains(nv: int, v: int, positive_lrc: bool) -> tuple[float, float]:
    sqrt_half = 0.7071067811865476
    cos_30 = 0.8660254037844386
    if nv == 2:
        return (1.0, 0.0) if v == 0 else (0.0, 1.0)
    if nv == 3:
        if positive_lrc:
            return (1.0, 0.0) if v == 0 else ((0.0, 1.0) if v == 1 else (sqrt_half, sqrt_half))
        return (1.0, 0.0) if v == 0 else ((sqrt_half, sqrt_half) if v == 1 else (0.0, 1.0))
    if positive_lrc:
        return ((1.0, 0.0), (0.0, 1.0), (cos_30, 0.5), (0.5, cos_30))[min(v, 3)]
    return ((1.0, 0.0), (cos_30, 0.5), (0.5, cos_30), (0.0, 1.0))[min(v, 3)]


def _eval_chorus_lfo_mod(phase: float, h2: float, tri_mix: float, two_pi: float) -> float:
    sin_w = math.sin(two_pi * phase) + h2 * math.sin(two_pi * 2.0 * phase)
    if tri_mix <= 1e-5:
        return sin_w
    pw = phase - math.floor(phase)
    tri = (4.0 * pw - 1.0) if pw < 0.5 else (3.0 - 4.0 * pw)
    return (1.0 - tri_mix) * sin_w + tri_mix * tri


def eval_chorus_flanger_py(
    in_l: np.ndarray,
    in_r: np.ndarray,
    params_11: np.ndarray,
    sr: float = 48_000.0,
    init_phase: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-Python/NumPy reference evaluator matching `ChorusFlangerEngine` (v1 11-param & v2 14-param) in `studio_fx.rs`."""
    xl = np.asarray(in_l, dtype=np.float32)
    xr = np.asarray(in_r, dtype=np.float32)
    n = min(len(xl), len(xr))
    p = np.asarray(params_11, dtype=np.float64)
    sr_s = max(float(sr), 8_000.0)

    base_d = min(max(float(p[0]), 1.0), float(CHORUS_BUF_LEN - 8))
    depth_d = min(max(float(p[1]), 0.0), float(CHORUS_BUF_LEN // 2))
    lfo_rate = max(float(p[2]), 0.0)
    h2 = min(max(float(p[3]), -0.5), 0.5)
    st_off = float(p[4])
    fb = min(max(float(p[5]), -0.96), 0.96)
    wet_lpf = float(p[6])
    sat_rail = float(p[7])
    dry_g = float(p[8])
    wet_g = float(p[9])
    nv = min(max(int(round(float(p[10]))), 1), 4)
    wet_hpf = float(p[11]) if len(p) >= 12 else 0.0
    tri_mix = min(max(float(p[12]), 0.0), 1.0) if len(p) >= 13 else 0.0
    ens_w = float(p[13]) if len(p) >= 14 else 0.0
    inv_nv = 1.0 / float(nv)

    use_ens = (nv >= 2) and (abs(ens_w) > 1e-4)
    pos_lrc = ens_w > 0.0
    width = min(max(abs(ens_w), 0.0), 2.0)

    use_sat = 1e-4 < sat_rail < 20.0
    use_hpf = wet_hpf > 15.0
    use_lpf = wet_lpf < sr_s * 0.44
    k_bw = math.sqrt(2.0)
    if use_hpf:
        g_hp = _fast_tan_svf_scalar(math.pi * min(max(wet_hpf, 15.0), 2500.0) / sr_s)
        a1_hp = 1.0 / (1.0 + g_hp * (g_hp + k_bw))
        a2_hp = g_hp * a1_hp
        a3_hp = g_hp * a2_hp
    else:
        a1_hp = a2_hp = a3_hp = 0.0

    if use_lpf and use_ens:
        g_lp = _fast_tan_svf_scalar(math.pi * min(max(wet_lpf, 150.0), sr_s * 0.44) / sr_s)
        a1_lp = 1.0 / (1.0 + g_lp * (g_lp + k_bw))
        a2_lp = g_lp * a1_lp
        a3_lp = g_lp * a2_lp
        a_lp = 0.0
    else:
        a1_lp = a2_lp = a3_lp = 0.0
        a_lp = math.exp(-2.0 * math.pi * max(wet_lpf, 120.0) / sr_s) if use_lpf else 0.0

    d_phase = lfo_rate / sr_s
    pans = [_chorus_ensemble_pan_gains(nv, v, pos_lrc) for v in range(nv)] if use_ens else []

    buf_l = np.zeros(CHORUS_BUF_LEN, dtype=np.float32)
    buf_r = np.zeros(CHORUS_BUF_LEN, dtype=np.float32)
    out_l = np.zeros(n, dtype=np.float32)
    out_r = np.zeros(n, dtype=np.float32)

    wp = 0
    lfo_phase = float(init_phase) - math.floor(float(init_phase))
    fb_l = fb_r = 0.0
    lp_l = lp_r = 0.0
    hp_ic1_l = hp_ic2_l = hp_ic1_r = hp_ic2_r = 0.0
    lp2_ic1_l = lp2_ic2_l = lp2_ic1_r = lp2_ic2_r = 0.0
    adaa_l = adaa_r = 0.0
    two_pi = 2.0 * math.pi

    for i in range(n):
        il = float(xl[i])
        ir = float(xr[i])
        if use_ens:
            m_in = 0.5 * (il + ir) + fb * (0.5 * (fb_l + fb_r))
            wl = m_in
            wr = m_in
        else:
            wl = il + fb * fb_l
            wr = ir + fb * fb_r
        if use_sat:
            wl, adaa_l = _adaa_soft_sat_scalar(wl, adaa_l, sat_rail, sat_rail)
            wr, adaa_r = _adaa_soft_sat_scalar(wr, adaa_r, sat_rail, sat_rail)

        wp = (wp + 1) & (CHORUS_BUF_LEN - 1)
        buf_l[wp] = wl
        buf_r[wp] = wr

        wet_l = 0.0
        wet_r = 0.0
        if use_ens:
            for v in range(nv):
                ph_v = lfo_phase + float(v) * inv_nv
                mod_v = _eval_chorus_lfo_mod(ph_v, h2, tri_mix, two_pi)
                dv = min(max(base_d + depth_d * mod_v, 1.0), float(CHORUS_BUF_LEN - 6))
                tap = _read_hermite_4pt(buf_l, wp, dv)
                gl, gr = pans[v]
                wet_l += gl * tap
                wet_r += gr * tap
        else:
            for v in range(nv):
                v_off = float(v) * (0.5 * inv_nv)
                ph_l = lfo_phase + v_off
                ph_r = ph_l + st_off
                mod_l = _eval_chorus_lfo_mod(ph_l, h2, tri_mix, two_pi)
                mod_r = _eval_chorus_lfo_mod(ph_r, h2, tri_mix, two_pi)
                dl = min(max(base_d + depth_d * mod_l, 1.0), float(CHORUS_BUF_LEN - 6))
                dr = min(max(base_d + depth_d * mod_r, 1.0), float(CHORUS_BUF_LEN - 6))
                wet_l += _read_hermite_4pt(buf_l, wp, dl)
                wet_r += _read_hermite_4pt(buf_r, wp, dr)

        wet_l *= inv_nv
        wet_r *= inv_nv

        if use_hpf:
            v3_l = wet_l - hp_ic2_l
            v1_l = a1_hp * hp_ic1_l + a2_hp * v3_l
            v2_l = hp_ic2_l + a2_hp * hp_ic1_l + a3_hp * v3_l
            hp_ic1_l = 2.0 * v1_l - hp_ic1_l
            hp_ic2_l = 2.0 * v2_l - hp_ic2_l
            wet_l = wet_l - k_bw * v1_l - v2_l

            v3_r = wet_r - hp_ic2_r
            v1_r = a1_hp * hp_ic1_r + a2_hp * v3_r
            v2_r = hp_ic2_r + a2_hp * hp_ic1_r + a3_hp * v3_r
            hp_ic1_r = 2.0 * v1_r - hp_ic1_r
            hp_ic2_r = 2.0 * v2_r - hp_ic2_r
            wet_r = wet_r - k_bw * v1_r - v2_r

        if use_lpf:
            if use_ens:
                v3_l = wet_l - lp2_ic2_l
                v1_l = a1_lp * lp2_ic1_l + a2_lp * v3_l
                v2_l = lp2_ic2_l + a2_lp * lp2_ic1_l + a3_lp * v3_l
                lp2_ic1_l = 2.0 * v1_l - lp2_ic1_l
                lp2_ic2_l = 2.0 * v2_l - lp2_ic2_l
                wet_l = v2_l

                v3_r = wet_r - lp2_ic2_r
                v1_r = a1_lp * lp2_ic1_r + a2_lp * v3_r
                v2_r = lp2_ic2_r + a2_lp * lp2_ic1_r + a3_lp * v3_r
                lp2_ic1_r = 2.0 * v1_r - lp2_ic1_r
                lp2_ic2_r = 2.0 * v2_r - lp2_ic2_r
                wet_r = v2_r
            else:
                lp_l = a_lp * lp_l + (1.0 - a_lp) * wet_l
                lp_r = a_lp * lp_r + (1.0 - a_lp) * wet_r
                wet_l = lp_l
                wet_r = lp_r

        if use_ens:
            mid = 0.5 * (wet_l + wet_r)
            side = 0.5 * (wet_l - wet_r) * width
            wet_l = mid + side
            wet_r = mid - side

        fb_l = wet_l
        fb_r = wet_r
        lfo_phase += d_phase
        if lfo_phase >= 1.0:
            lfo_phase -= math.floor(lfo_phase)

        out_l[i] = dry_g * il + wet_g * wet_l
        out_r[i] = dry_g * ir + wet_g * wet_r

    return out_l, out_r


def eval_phaser_py(
    in_l: np.ndarray,
    in_r: np.ndarray,
    params_11: np.ndarray,
    sr: float = 48_000.0,
    init_phase: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-Python/NumPy reference evaluator matching `PhaserEngine` in `studio_fx.rs`."""
    xl = np.asarray(in_l, dtype=np.float32)
    xr = np.asarray(in_r, dtype=np.float32)
    n = min(len(xl), len(xr))
    p = np.asarray(params_11, dtype=np.float64)
    sr_s = max(float(sr), 8_000.0)

    n_st = max((min(max(int(round(float(p[0]))), 2), 12) // 2) * 2, 2)
    f_lo = min(max(float(p[1]), 20.0), sr_s * 0.40)
    f_hi = min(max(float(p[2]), f_lo), sr_s * 0.43)
    span_ratio = max(f_hi / f_lo, 1.0)
    lfo_rate = max(float(p[3]), 0.0)
    skew = float(p[4])
    fb = min(max(float(p[5]), -0.94), 0.94)
    stagger = float(p[6])
    st_off = float(p[7])
    rail = float(p[8])
    dry_g = float(p[9])
    wet_g = float(p[10])

    use_skew = abs(skew) >= 1e-4
    exp_skew = math.exp(min(max(skew, -1.5), 1.5)) if use_skew else 1.0
    use_sat = 1e-4 < rail < 20.0
    mid = 0.5 * float(n_st - 1)
    ratios = [
        1.0 if abs(stagger - 1.0) < 1e-4 else (min(max(stagger, 0.5), 2.5) ** (float(k) - mid))
        for k in range(n_st)
    ]

    ap_l = [0.0] * n_st
    ap_r = [0.0] * n_st
    fb_l = 0.0
    fb_r = 0.0
    lfo_phase = float(init_phase) - math.floor(float(init_phase))
    d_phase = lfo_rate / sr_s
    two_pi = 2.0 * math.pi

    out_l = np.zeros(n, dtype=np.float32)
    out_r = np.zeros(n, dtype=np.float32)

    for i in range(n):
        il = float(xl[i])
        ir = float(xr[i])

        ul_01 = 0.5 + 0.5 * math.sin(two_pi * lfo_phase)
        ur_01 = 0.5 + 0.5 * math.sin(two_pi * (lfo_phase + st_off))
        ml = (min(max(ul_01, 1e-5), 1.0) ** exp_skew) if use_skew else ul_01
        mr = (min(max(ur_01, 1e-5), 1.0) ** exp_skew) if use_skew else ur_01

        fc_l = f_lo * (span_ratio ** ml)
        fc_r = f_lo * (span_ratio ** mr)

        vl = il + fb * _fast_tanh_scalar(fb_l)
        vr = ir + fb * _fast_tanh_scalar(fb_r)

        for k in range(n_st):
            fk_l = min(max(fc_l * ratios[k], 20.0), sr_s * 0.43)
            g_l = _fast_tan_svf_scalar(math.pi * fk_l / sr_s)
            g1_l = g_l / (1.0 + g_l)
            lp_l = (vl - ap_l[k]) * g1_l + ap_l[k]
            ap_l[k] = 2.0 * lp_l - ap_l[k]
            y_ap_l = 2.0 * lp_l - vl
            vl = rail * _fast_tanh_scalar(y_ap_l / rail) if use_sat else y_ap_l

            fk_r = min(max(fc_r * ratios[k], 20.0), sr_s * 0.43)
            g_r = _fast_tan_svf_scalar(math.pi * fk_r / sr_s)
            g1_r = g_r / (1.0 + g_r)
            lp_r = (vr - ap_r[k]) * g1_r + ap_r[k]
            ap_r[k] = 2.0 * lp_r - ap_r[k]
            y_ap_r = 2.0 * lp_r - vr
            vr = rail * _fast_tanh_scalar(y_ap_r / rail) if use_sat else y_ap_r

        fb_l = vl
        fb_r = vr
        lfo_phase += d_phase
        if lfo_phase >= 1.0:
            lfo_phase -= math.floor(lfo_phase)

        out_l[i] = dry_g * il + wet_g * vl
        out_r[i] = dry_g * ir + wet_g * vr

    return out_l, out_r


def eval_fdn_reverb_py(
    in_l: np.ndarray,
    in_r: np.ndarray,
    params_10: np.ndarray,
    sr: float = 48_000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-Python/NumPy reference evaluator matching `ModulatedFdnReverbEngine` in `studio_fx.rs`."""
    xl = np.asarray(in_l, dtype=np.float32)
    xr = np.asarray(in_r, dtype=np.float32)
    n = min(len(xl), len(xr))
    p = np.asarray(params_10, dtype=np.float64)
    sr_s = max(float(sr), 8_000.0)

    pd = min(max(float(p[0]), 0.0), float(FDN_PRE_BUF_LEN - 8))
    size = min(max(float(p[1]), 0.20), 1.32)
    t60_lo = max(float(p[2]), 0.08)
    t60_hi = max(float(p[3]), 0.05)
    xover = min(max(float(p[4]), 250.0), sr_s * 0.42)
    diff_g = min(max(float(p[5]), 0.0), 0.82)
    mod_rate = max(float(p[6]), 0.0)
    mod_d = min(max(float(p[7]), 0.0), 40.0)
    dry_g = float(p[8])
    wet_g = float(p[9])
    send_g = float(p[10]) if len(p) >= 12 else 1.0
    send_rail = float(p[11]) if len(p) >= 12 else 100.0
    wet_lpf_hz = float(p[12]) if len(p) >= 14 else 20_000.0
    wet_hpf_hz = float(p[13]) if len(p) >= 14 else 20.0
    stereo_width = min(max(float(p[14]), 0.0), 2.0) if len(p) >= 15 else 1.0
    dac_lpf_hz = float(p[15]) if len(p) >= 16 else 0.0

    a_xover = math.exp(-2.0 * math.pi * xover / sr_s)
    use_wet_lpf = wet_lpf_hz < 19_000.0
    a_wlp = math.exp(-2.0 * math.pi * min(max(wet_lpf_hz, 200.0), sr_s * 0.44) / sr_s) if use_wet_lpf else 0.0
    b_wlp = 1.0 - a_wlp
    use_wet_hpf = wet_hpf_hz > 25.0
    a_whp = math.exp(-2.0 * math.pi * min(max(wet_hpf_hz, 25.0), 2_000.0) / sr_s) if use_wet_hpf else 0.0
    use_dac_lpf = 250.0 < dac_lpf_hz < (sr_s * 0.46)
    if use_dac_lpf:
        g_dac = _fast_tan_svf_scalar(math.pi * min(max(dac_lpf_hz, 250.0), sr_s * 0.46) / sr_s)
        k1_dac = 1.8477591
        k2_dac = 0.76536685
        a1_d1 = 1.0 / (1.0 + g_dac * (g_dac + k1_dac))
        a2_d1 = g_dac * a1_d1
        a3_d1 = g_dac * a2_d1
        a1_d2 = 1.0 / (1.0 + g_dac * (g_dac + k2_dac))
        a2_d2 = g_dac * a1_d2
        a3_d2 = g_dac * a2_d2
    else:
        a1_d1 = a2_d1 = a3_d1 = a1_d2 = a2_d2 = a3_d2 = 0.0
    use_send_sat = 1.0e-4 < send_rail < 20.0
    ln_1e_m3 = -6.9077554
    base_lens = [b * size for b in FDN_BASE_DELAYS]
    g_los = [math.exp(ln_1e_m3 * bl / (t60_lo * sr_s)) for bl in base_lens]
    g_his = [math.exp(ln_1e_m3 * bl / (t60_hi * sr_s)) for bl in base_lens]

    pre_l = np.zeros(FDN_PRE_BUF_LEN, dtype=np.float32)
    pre_r = np.zeros(FDN_PRE_BUF_LEN, dtype=np.float32)
    pre_wp = 0
    diff_l0 = np.zeros(DIFF_LEN_L[0], dtype=np.float32)
    diff_l1 = np.zeros(DIFF_LEN_L[1], dtype=np.float32)
    diff_r0 = np.zeros(DIFF_LEN_R[0], dtype=np.float32)
    diff_r1 = np.zeros(DIFF_LEN_R[1], dtype=np.float32)
    di0 = di1 = di2 = di3 = 0

    fdn_bufs = [np.zeros(FDN_BUF_LEN, dtype=np.float32) for _ in range(FDN_LINES)]
    fdn_wp = 0
    damp_lp = [0.0] * FDN_LINES
    mod_phase = 0.0
    d_phase = mod_rate / sr_s
    two_pi = 2.0 * math.pi
    send_prev_l = 0.0
    send_prev_r = 0.0
    wlp1_l = wlp2_l = wlp1_r = wlp2_r = 0.0
    whp_xl = whp_yl = whp_xr = whp_yr = 0.0
    d1_ic1_l = d1_ic2_l = d2_ic1_l = d2_ic2_l = 0.0
    d1_ic1_r = d1_ic2_r = d2_ic1_r = d2_ic2_r = 0.0

    out_l = np.zeros(n, dtype=np.float32)
    out_r = np.zeros(n, dtype=np.float32)

    for s in range(n):
        il = float(xl[s])
        ir = float(xr[s])
        sl = il * send_g
        sr_in = ir * send_g
        if use_send_sat:
            inv_r = 1.0 / send_rail
            sl, send_prev_l = _adaa_tanh_scalar(sl * inv_r, send_prev_l)
            sl *= send_rail
            sr_in, send_prev_r = _adaa_tanh_scalar(sr_in * inv_r, send_prev_r)
            sr_in *= send_rail

        pre_wp = (pre_wp + 1) & (FDN_PRE_BUF_LEN - 1)
        pre_l[pre_wp] = sl
        pre_r[pre_wp] = sr_in
        pl = _read_hermite_4pt(pre_l, pre_wp, pd)
        pr = _read_hermite_4pt(pre_r, pre_wp, pd)

        # 4 Schroeder input diffusers
        d = float(diff_l0[di0])
        v = pl + diff_g * d
        diff_l0[di0] = v
        di0 = 0 if (di0 + 1) >= DIFF_LEN_L[0] else (di0 + 1)
        dl0 = d - diff_g * v

        d = float(diff_l1[di1])
        v = dl0 + diff_g * d
        diff_l1[di1] = v
        di1 = 0 if (di1 + 1) >= DIFF_LEN_L[1] else (di1 + 1)
        dl = d - diff_g * v

        d = float(diff_r0[di2])
        v = pr + diff_g * d
        diff_r0[di2] = v
        di2 = 0 if (di2 + 1) >= DIFF_LEN_R[0] else (di2 + 1)
        dr0 = d - diff_g * v

        d = float(diff_r1[di3])
        v = dr0 + diff_g * d
        diff_r1[di3] = v
        di3 = 0 if (di3 + 1) >= DIFF_LEN_R[1] else (di3 + 1)
        dr = d - diff_g * v

        taps = [0.0] * FDN_LINES
        sum_all = 0.0
        for line in range(FDN_LINES):
            lfo_i = math.sin(two_pi * (mod_phase + float(line) * 0.125))
            d_samp = min(max(base_lens[line] + mod_d * lfo_i, 4.0), float(FDN_BUF_LEN - 8))
            raw = _read_hermite_4pt(fdn_bufs[line], fdn_wp, d_samp)
            lp = a_xover * damp_lp[line] + (1.0 - a_xover) * raw
            damp_lp[line] = lp
            hp = raw - lp
            tv = g_los[line] * lp + g_his[line] * hp
            taps[line] = tv
            sum_all += tv

        hh = 0.25 * sum_all
        fdn_wp = (fdn_wp + 1) & (FDN_BUF_LEN - 1)
        inj_l = dl * 0.35355338
        inj_r = dr * 0.35355338
        for line in range(FDN_LINES):
            inj = inj_l if (line % 2 == 0) else inj_r
            sign_inj = 1.0 if ((line & 2) == 0) else -1.0
            fdn_bufs[line][fdn_wp] = (taps[line] - hh) + sign_inj * inj

        mod_phase += d_phase
        if mod_phase >= 1.0:
            mod_phase -= math.floor(mod_phase)

        wet_l = 0.5 * (taps[0] - taps[2] + taps[4] - taps[6])
        wet_r = 0.5 * (taps[1] - taps[3] + taps[5] - taps[7])
        if use_wet_lpf:
            wlp1_l = a_wlp * wlp1_l + b_wlp * wet_l
            wlp2_l = a_wlp * wlp2_l + b_wlp * wlp1_l
            wet_l = wlp2_l
            wlp1_r = a_wlp * wlp1_r + b_wlp * wet_r
            wlp2_r = a_wlp * wlp2_r + b_wlp * wlp1_r
            wet_r = wlp2_r
        if use_wet_hpf:
            y_hl = a_whp * (whp_yl + wet_l - whp_xl)
            whp_xl = wet_l
            whp_yl = y_hl
            wet_l = y_hl
            y_hr = a_whp * (whp_yr + wet_r - whp_xr)
            whp_xr = wet_r
            whp_yr = y_hr
            wet_r = y_hr
        if use_dac_lpf:
            v3_1l = wet_l - d1_ic2_l
            v1_1l = a1_d1 * d1_ic1_l + a2_d1 * v3_1l
            v2_1l = d1_ic2_l + a2_d1 * d1_ic1_l + a3_d1 * v3_1l
            d1_ic1_l = 2.0 * v1_1l - d1_ic1_l
            d1_ic2_l = 2.0 * v2_1l - d1_ic2_l
            v3_2l = v2_1l - d2_ic2_l
            v1_2l = a1_d2 * d2_ic1_l + a2_d2 * v3_2l
            v2_2l = d2_ic2_l + a2_d2 * d2_ic1_l + a3_d2 * v3_2l
            d2_ic1_l = 2.0 * v1_2l - d2_ic1_l
            d2_ic2_l = 2.0 * v2_2l - d2_ic2_l
            wet_l = v2_2l

            v3_1r = wet_r - d1_ic2_r
            v1_1r = a1_d1 * d1_ic1_r + a2_d1 * v3_1r
            v2_1r = d1_ic2_r + a2_d1 * d1_ic1_r + a3_d1 * v3_1r
            d1_ic1_r = 2.0 * v1_1r - d1_ic1_r
            d1_ic2_r = 2.0 * v2_1r - d1_ic2_r
            v3_2r = v2_1r - d2_ic2_r
            v1_2r = a1_d2 * d2_ic1_r + a2_d2 * v3_2r
            v2_2r = d2_ic2_r + a2_d2 * d2_ic1_r + a3_d2 * v3_2r
            d2_ic1_r = 2.0 * v1_2r - d2_ic1_r
            d2_ic2_r = 2.0 * v2_2r - d2_ic2_r
            wet_r = v2_2r
        if abs(stereo_width - 1.0) > 1e-5:
            mid = 0.5 * (wet_l + wet_r)
            side = 0.5 * (wet_l - wet_r) * stereo_width
            wet_l = mid + side
            wet_r = mid - side
        out_l[s] = dry_g * il + wet_g * wet_l
        out_r[s] = dry_g * ir + wet_g * wet_r

    return out_l, out_r


def _static_gr_db(level_db: float, thresh_db: float, ratio: float, knee_db: float) -> float:
    r = max(ratio, 1.0)
    k = max(knee_db, 0.0)
    over = level_db - thresh_db
    slope = 1.0 / r - 1.0
    if k <= 1e-4:
        return 0.0 if over <= 0.0 else slope * over
    if 2.0 * over <= -k:
        return 0.0
    if 2.0 * over >= k:
        return slope * over
    x = over + 0.5 * k
    return slope * (x * x) / (2.0 * k)


def eval_program_dynamics_py(
    in_l: np.ndarray,
    in_r: np.ndarray,
    params_14: np.ndarray,
    sr: float = 48_000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-Python/NumPy reference evaluator matching `ProgramDynamicsEngine` v1/v2 in `studio_fx.rs`."""
    xl = np.asarray(in_l, dtype=np.float32)
    xr = np.asarray(in_r, dtype=np.float32)
    n = min(len(xl), len(xr))
    p = np.asarray(params_14, dtype=np.float64)
    sr_s = max(float(sr), 8_000.0)

    is_fb = float(p[0]) >= 0.5
    thresh = float(p[1])
    ratio = max(float(p[2]), 1.0)
    knee = max(float(p[3]), 0.0)
    atk_ms = max(float(p[4]), 0.02)
    fast_ms = max(float(p[5]), 1.0)
    slow_ms = max(float(p[6]), fast_ms)
    mem_w = min(max(float(p[7]), 0.0), 1.0)
    sc_hpf = float(p[8])
    link = min(max(float(p[9]), 0.0), 1.0)
    la_samp = min(max(int(round(float(p[10]))), 0), MAX_LOOKAHEAD - 2)
    makeup_db = float(p[11])
    sat_rail = float(p[12])
    mix = min(max(float(p[13]), 0.0), 1.0)
    sc_tilt_db = min(max(float(p[14]), -24.0), 24.0) if len(p) >= 17 else 0.0
    band_split_hz = float(p[15]) if len(p) >= 17 else 0.0
    band_solo_wet = (float(p[16]) >= 0.5) if len(p) >= 17 else False

    a_atk = math.exp(-1.0 / ((atk_ms * 0.001) * sr_s))
    a_soak = math.exp(-1.0 / (0.350 * sr_s))
    use_hpf = sc_hpf > 1.0
    a_hp = math.exp(-2.0 * math.pi * min(sc_hpf, 1000.0) / sr_s) if use_hpf else 0.0
    use_tilt = abs(sc_tilt_db) > 0.05
    a_tilt = math.exp(-2.0 * math.pi * 1_000.0 / sr_s)
    ln10_20 = math.log(10.0) / 20.0
    g_tilt_hi = math.exp(0.5 * sc_tilt_db * ln10_20) if use_tilt else 1.0
    g_tilt_lo = math.exp(-0.5 * sc_tilt_db * ln10_20) if use_tilt else 1.0
    use_split = band_split_hz > 20.0
    a_bs = math.exp(-2.0 * math.pi * min(max(band_split_hz, 80.0), sr_s * 0.42) / sr_s) if use_split else 0.0
    use_sat = 1e-4 < sat_rail < 20.0

    la_l = np.zeros(MAX_LOOKAHEAD, dtype=np.float32)
    la_r = np.zeros(MAX_LOOKAHEAD, dtype=np.float32)
    la_wp = 0
    sc_x1_l = sc_y1_l = sc_x1_r = sc_y1_r = 0.0
    sc_tilt_lp_l = sc_tilt_lp_r = 0.0
    bs_hp1_x_l = bs_hp1_y_l = bs_hp2_x_l = bs_hp2_y_l = 0.0
    bs_hp1_x_r = bs_hp1_y_r = bs_hp2_x_r = bs_hp2_y_r = 0.0
    gr_l = gr_r = 0.0
    soak_l = soak_r = 0.0
    prev_wet_l = prev_wet_r = 0.0
    adaa_l = adaa_r = 0.0

    out_l = np.zeros(n, dtype=np.float32)
    out_r = np.zeros(n, dtype=np.float32)

    for i in range(n):
        il = float(xl[i])
        ir = float(xr[i])

        la_wp = (la_wp + 1) & (MAX_LOOKAHEAD - 1)
        la_l[la_wp] = il
        la_r[la_wp] = ir
        la_rp = (la_wp - la_samp) & (MAX_LOOKAHEAD - 1)
        sig_l = float(la_l[la_rp])
        sig_r = float(la_r[la_rp])

        if use_split:
            y1_l = a_bs * (bs_hp1_y_l + sig_l - bs_hp1_x_l)
            bs_hp1_x_l, bs_hp1_y_l = sig_l, y1_l
            hi_l = a_bs * (bs_hp2_y_l + y1_l - bs_hp2_x_l)
            bs_hp2_x_l, bs_hp2_y_l = y1_l, hi_l

            y1_r = a_bs * (bs_hp1_y_r + sig_r - bs_hp1_x_r)
            bs_hp1_x_r, bs_hp1_y_r = sig_r, y1_r
            hi_r = a_bs * (bs_hp2_y_r + y1_r - bs_hp2_x_r)
            bs_hp2_x_r, bs_hp2_y_r = y1_r, hi_r

            comp_in_l, comp_in_r = hi_l, hi_r
            pass_low_l, pass_low_r = sig_l - hi_l, sig_r - hi_r
            ff_tap_l, ff_tap_r = hi_l, hi_r
        else:
            comp_in_l, comp_in_r = sig_l, sig_r
            pass_low_l = pass_low_r = 0.0
            ff_tap_l, ff_tap_r = il, ir

        sc_l = comp_in_l if is_fb else ff_tap_l
        sc_r = comp_in_r if is_fb else ff_tap_r

        if use_hpf:
            yl = a_hp * (sc_y1_l + sc_l - sc_x1_l)
            sc_x1_l, sc_y1_l = sc_l, yl
            yr = a_hp * (sc_y1_r + sc_r - sc_x1_r)
            sc_x1_r, sc_y1_r = sc_r, yr
            sc_l, sc_r = yl, yr

        if use_tilt:
            sc_tilt_lp_l = a_tilt * sc_tilt_lp_l + (1.0 - a_tilt) * sc_l
            sc_tilt_lp_r = a_tilt * sc_tilt_lp_r + (1.0 - a_tilt) * sc_r
            sc_l = g_tilt_lo * sc_tilt_lp_l + g_tilt_hi * (sc_l - sc_tilt_lp_l)
            sc_r = g_tilt_lo * sc_tilt_lp_r + g_tilt_hi * (sc_r - sc_tilt_lp_r)

        det_l, det_r = abs(sc_l), abs(sc_r)
        linked = max(det_l, det_r)
        eff_l = (1.0 - link) * det_l + link * linked
        eff_r = (1.0 - link) * det_r + link * linked

        db_l = 20.0 * math.log10(max(eff_l, 1e-7))
        db_r = 20.0 * math.log10(max(eff_r, 1e-7))

        if is_fb:
            g_ol = max(ratio - 1.0, 0.0)
            for is_right in (False, True):
                db_v = db_r if is_right else db_l
                gr_p = gr_r if is_right else gr_l
                sk_p = soak_r if is_right else soak_l
                u = db_v + gr_p - thresh
                if knee <= 1e-4:
                    f0, g_loc = (0.0, 0.0) if u <= 0.0 else (-g_ol * u, g_ol)
                elif 2.0 * u <= -knee:
                    f0, g_loc = 0.0, 0.0
                elif 2.0 * u >= knee:
                    f0, g_loc = -g_ol * u, g_ol
                else:
                    xx = u + 0.5 * knee
                    f0 = -g_ol * (xx * xx) / (2.0 * knee)
                    g_loc = g_ol * xx / knee
                sk_n = a_soak * sk_p + (1.0 - a_soak) * min(max(-gr_p / 18.0, 0.0), 1.0)
                if f0 < gr_p:
                    al = a_atk
                else:
                    rel_ms = fast_ms + (slow_ms - fast_ms) * min(max(mem_w * sk_n, 0.0), 1.0)
                    al = math.exp(-1.0 / ((rel_ms * 0.001) * sr_s))
                be = 1.0 - al
                gr_n = min((al * gr_p + be * (f0 + g_loc * gr_p)) / (1.0 + be * g_loc), 0.0)
                if is_right:
                    soak_r, gr_r = sk_n, gr_n
                else:
                    soak_l, gr_l = sk_n, gr_n
        else:
            tgt_l = _static_gr_db(db_l, thresh, ratio, knee)
            tgt_r = _static_gr_db(db_r, thresh, ratio, knee)

            soak_l = a_soak * soak_l + (1.0 - a_soak) * min(max(-tgt_l / 18.0, 0.0), 1.0)
            if tgt_l < gr_l:
                c_l = a_atk
            else:
                rel_l = fast_ms + (slow_ms - fast_ms) * min(max(mem_w * soak_l, 0.0), 1.0)
                c_l = math.exp(-1.0 / ((rel_l * 0.001) * sr_s))
            gr_l = c_l * gr_l + (1.0 - c_l) * tgt_l

            soak_r = a_soak * soak_r + (1.0 - a_soak) * min(max(-tgt_r / 18.0, 0.0), 1.0)
            if tgt_r < gr_r:
                c_r = a_atk
            else:
                rel_r = fast_ms + (slow_ms - fast_ms) * min(max(mem_w * soak_r, 0.0), 1.0)
                c_r = math.exp(-1.0 / ((rel_r * 0.001) * sr_s))
            gr_r = c_r * gr_r + (1.0 - c_r) * tgt_r

        comp_out_l = comp_in_l * math.exp((gr_l + makeup_db) * ln10_20)
        comp_out_r = comp_in_r * math.exp((gr_r + makeup_db) * ln10_20)
        prev_wet_l = comp_in_l * math.exp(gr_l * ln10_20)
        prev_wet_r = comp_in_r * math.exp(gr_r * ln10_20)

        if use_split and not band_solo_wet:
            raw_wl = pass_low_l + comp_out_l
            raw_wr = pass_low_r + comp_out_r
        else:
            raw_wl = comp_out_l
            raw_wr = comp_out_r

        if use_sat:
            wl, adaa_l = _adaa_soft_sat_scalar(raw_wl, adaa_l, sat_rail, sat_rail)
            wr, adaa_r = _adaa_soft_sat_scalar(raw_wr, adaa_r, sat_rail, sat_rail)
        else:
            wl, wr = raw_wl, raw_wr

        out_l[i] = (1.0 - mix) * sig_l + mix * wl
        out_r[i] = (1.0 - mix) * sig_r + mix * wr

    return out_l, out_r


def _ja_rk2_step(h: float, h_prev: float, m_prev: float, c_cl: float, inv_k: float, al: float) -> tuple[float, float]:
    dh = h - h_prev
    if abs(dh) < 1e-8:
        return m_prev, h
    direction = 1.0 if dh >= 0.0 else -1.0

    # Stage 1
    he1 = h_prev + al * m_prev
    th1 = _fast_tanh_scalar(he1)
    sech1 = max(1.0 - th1 * th1, 0.0)
    irr1 = max((th1 - m_prev) * direction, 0.0) * inv_k
    s1 = (1.0 - c_cl) * irr1 + c_cl * sech1

    # Stage 2 (midpoint)
    m_mid = min(max(m_prev + 0.5 * dh * s1, -1.05), 1.05)
    he2 = (h - 0.5 * dh) + al * m_mid
    th2 = _fast_tanh_scalar(he2)
    sech2 = max(1.0 - th2 * th2, 0.0)
    irr2 = max((th2 - m_mid) * direction, 0.0) * inv_k
    s2 = (1.0 - c_cl) * irr2 + c_cl * sech2

    m_next = min(max(m_prev + dh * s2, -1.0), 1.0)
    return m_next, h


def eval_tape_machine_py(
    in_l: np.ndarray,
    in_r: np.ndarray,
    params_12: np.ndarray,
    sr: float = 48_000.0,
    head_fir_l: np.ndarray | None = None,
    head_fir_r: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-Python/NumPy reference evaluator matching `TapeMachineEngine` in `studio_fx.rs`."""
    xl = np.asarray(in_l, dtype=np.float32)
    xr = np.asarray(in_r, dtype=np.float32)
    n = min(len(xl), len(xr))
    p = np.asarray(params_12, dtype=np.float64)
    sr_s = max(float(sr), 8_000.0)

    drv = max(float(p[0]), 0.10)
    c_cl = min(max(float(p[1]), 0.02), 1.0)
    inv_k = 1.0 / max(float(p[2]), 0.08)
    al = min(max(float(p[3]), 0.0), 0.40)
    hf_db = min(max(float(p[4]), 0.0), 18.0)
    hb_hz = min(max(float(p[5]), 25.0), 300.0)
    hb_db = min(max(float(p[6]), 0.0), 12.0)
    wow_rate = max(float(p[7]), 0.0)
    w_d = min(max(float(p[8]), 0.0), 200.0)
    flut_rate = max(float(p[9]), 0.0)
    f_d = min(max(float(p[10]), 0.0), 40.0)
    out_g = float(p[11])
    dc_hpf_hz = float(p[12]) if len(p) >= 13 else 0.0

    ln10_20 = math.log(10.0) / 20.0
    a_hf = math.exp(-2.0 * math.pi * 2_400.0 / sr_s)
    hf_boost = math.exp(hf_db * ln10_20)
    inv_hf = 1.0 / max(hf_boost, 1.0)
    g_hb = _fast_tan_svf_scalar(math.pi * hb_hz / sr_s)
    hb_gain = math.exp(hb_db * ln10_20) - 1.0
    k_q = 1.0 / 1.6
    a1 = 1.0 / (1.0 + g_hb * (g_hb + k_q))
    a2 = g_hb * a1
    a3 = g_hb * a2
    use_hb = hb_gain > 1e-4

    use_hp = dc_hpf_hz > 0.5
    if use_hp:
        g_hp = _fast_tan_svf_scalar(math.pi * min(max(dc_hpf_hz, 5.0), 200.0) / sr_s)
        k1_hp = 1.8477591
        k2_hp = 0.76536685
        a1_hp1 = 1.0 / (1.0 + g_hp * (g_hp + k1_hp))
        a2_hp1 = g_hp * a1_hp1
        a3_hp1 = g_hp * a2_hp1
        a1_hp2 = 1.0 / (1.0 + g_hp * (g_hp + k2_hp))
        a2_hp2 = g_hp * a1_hp2
        a3_hp2 = g_hp * a2_hp2
    else:
        k1_hp = k2_hp = a1_hp1 = a2_hp1 = a3_hp1 = a1_hp2 = a2_hp2 = a3_hp2 = 0.0

    use_mod = (w_d > 1e-4) or (f_d > 1e-4)
    center = w_d + f_d + 2.0

    pre_l = de_l = hp_l = mp_l = ic1_l = ic2_l = 0.0
    pre_r = de_r = hp_r = mp_r = ic1_r = ic2_r = 0.0
    hp1_ic1_l = hp1_ic2_l = hp2_ic1_l = hp2_ic2_l = 0.0
    hp1_ic1_r = hp1_ic2_r = hp2_ic1_r = hp2_ic2_r = 0.0
    buf_l = np.zeros(TAPE_BUF_LEN, dtype=np.float32)
    buf_r = np.zeros(TAPE_BUF_LEN, dtype=np.float32)
    wp = 0
    wow_ph = 0.0
    flut_ph = 0.0
    d_wow = wow_rate / sr_s
    d_flut = flut_rate / sr_s
    two_pi = 2.0 * math.pi

    out_l = np.zeros(n, dtype=np.float32)
    out_r = np.zeros(n, dtype=np.float32)

    for i in range(n):
        # Left channel
        il = float(xl[i])
        pre_l = a_hf * pre_l + (1.0 - a_hf) * il
        x_pre_l = pre_l + hf_boost * (il - pre_l)
        mp_l, hp_l = _ja_rk2_step(x_pre_l * drv, hp_l, mp_l, c_cl, inv_k, al)
        ym_l = mp_l / drv
        de_l = a_hf * de_l + (1.0 - a_hf) * ym_l
        yde_l = de_l + (ym_l - de_l) * inv_hf
        if use_hb:
            v3 = yde_l - ic2_l
            v1 = a1 * ic1_l + a2 * v3
            v2 = ic2_l + a2 * ic1_l + a3 * v3
            ic1_l = 2.0 * v1 - ic1_l
            ic2_l = 2.0 * v2 - ic2_l
            tl = (yde_l + hb_gain * (k_q * v1)) * out_g
        else:
            tl = yde_l * out_g
        if use_hp:
            v3_1 = tl - hp1_ic2_l
            v1_1 = a1_hp1 * hp1_ic1_l + a2_hp1 * v3_1
            v2_1 = hp1_ic2_l + a2_hp1 * hp1_ic1_l + a3_hp1 * v3_1
            hp1_ic1_l = 2.0 * v1_1 - hp1_ic1_l
            hp1_ic2_l = 2.0 * v2_1 - hp1_ic2_l
            hp1_l = tl - k1_hp * v1_1 - v2_1
            v3_2 = hp1_l - hp2_ic2_l
            v1_2 = a1_hp2 * hp2_ic1_l + a2_hp2 * v3_2
            v2_2 = hp2_ic2_l + a2_hp2 * hp2_ic1_l + a3_hp2 * v3_2
            hp2_ic1_l = 2.0 * v1_2 - hp2_ic1_l
            hp2_ic2_l = 2.0 * v2_2 - hp2_ic2_l
            tl = hp1_l - k2_hp * v1_2 - v2_2

        # Right channel
        ir = float(xr[i])
        pre_r = a_hf * pre_r + (1.0 - a_hf) * ir
        x_pre_r = pre_r + hf_boost * (ir - pre_r)
        mp_r, hp_r = _ja_rk2_step(x_pre_r * drv, hp_r, mp_r, c_cl, inv_k, al)
        ym_r = mp_r / drv
        de_r = a_hf * de_r + (1.0 - a_hf) * ym_r
        yde_r = de_r + (ym_r - de_r) * inv_hf
        if use_hb:
            v3 = yde_r - ic2_r
            v1 = a1 * ic1_r + a2 * v3
            v2 = ic2_r + a2 * ic1_r + a3 * v3
            ic1_r = 2.0 * v1 - ic1_r
            ic2_r = 2.0 * v2 - ic2_r
            tr = (yde_r + hb_gain * (k_q * v1)) * out_g
        else:
            tr = yde_r * out_g
        if use_hp:
            v3_1 = tr - hp1_ic2_r
            v1_1 = a1_hp1 * hp1_ic1_r + a2_hp1 * v3_1
            v2_1 = hp1_ic2_r + a2_hp1 * hp1_ic1_r + a3_hp1 * v3_1
            hp1_ic1_r = 2.0 * v1_1 - hp1_ic1_r
            hp1_ic2_r = 2.0 * v2_1 - hp1_ic2_r
            hp1_r = tr - k1_hp * v1_1 - v2_1
            v3_2 = hp1_r - hp2_ic2_r
            v1_2 = a1_hp2 * hp2_ic1_r + a2_hp2 * v3_2
            v2_2 = hp2_ic2_r + a2_hp2 * hp2_ic1_r + a3_hp2 * v3_2
            hp2_ic1_r = 2.0 * v1_2 - hp2_ic1_r
            hp2_ic2_r = 2.0 * v2_2 - hp2_ic2_r
            tr = hp1_r - k2_hp * v1_2 - v2_2

        wp = (wp + 1) & (TAPE_BUF_LEN - 1)
        buf_l[wp] = tl
        buf_r[wp] = tr
        if not use_mod:
            out_l[i] = tl
            out_r[i] = tr
            continue

        mod_off = w_d * math.sin(two_pi * wow_ph) + f_d * math.sin(two_pi * flut_ph)
        d_samp = min(max(center + mod_off, 1.0), float(TAPE_BUF_LEN - 8))
        wow_ph += d_wow
        if wow_ph >= 1.0:
            wow_ph -= math.floor(wow_ph)
        flut_ph += d_flut
        if flut_ph >= 1.0:
            flut_ph -= math.floor(flut_ph)

        out_l[i] = _read_hermite_4pt(buf_l, wp, d_samp)
        out_r[i] = _read_hermite_4pt(buf_r, wp, d_samp)

    if head_fir_l is not None and head_fir_r is not None:
        fl = np.asarray(head_fir_l[:256], dtype=np.float32)
        fr = np.asarray(head_fir_r[:256], dtype=np.float32)
        out_l = np.convolve(out_l, fl, mode="full")[:n].astype(np.float32)
        out_r = np.convolve(out_r, fr, mode="full")[:n].astype(np.float32)

    return out_l, out_r


def eval_fuzz_rectifier_py(
    x_in: np.ndarray,
    params_10: np.ndarray,
    sr: float = 48_000.0,
) -> np.ndarray:
    """Pure-Python/NumPy reference evaluator matching `FuzzRectifierEngine` in `studio_fx.rs`."""
    x = np.asarray(x_in, dtype=np.float32)
    n = len(x)
    p = np.asarray(params_10, dtype=np.float64)
    sr_s = max(float(sr), 8_000.0)

    drv = max(float(p[0]), 0.2)
    gate = max(float(p[1]), 0.0)
    b_shift = float(p[2])
    b_tau_ms = max(float(p[3]), 1.0)
    oct_mix = min(max(float(p[4]), 0.0), 1.0)
    cp = max(float(p[5]), 0.05)
    cn = max(float(p[6]), 0.05)
    in_lpf = min(max(float(p[7]), 250.0), sr_s * 0.44)
    tone_lpf = min(max(float(p[8]), 250.0), sr_s * 0.44)
    out_g = float(p[9])

    a_in = math.exp(-2.0 * math.pi * in_lpf / sr_s)
    a_bias = math.exp(-1.0 / ((b_tau_ms * 0.001) * sr_s))
    a_dc = math.exp(-2.0 * math.pi * 25.0 / sr_s)
    a_post = math.exp(-2.0 * math.pi * tone_lpf / sr_s)
    use_gate = gate > 1e-4

    in_lp = 0.0
    bias_env = 0.0
    dc_x1 = 0.0
    dc_y1 = 0.0
    adaa_prev = 0.0
    post_lp = 0.0
    out = np.zeros(n, dtype=np.float32)

    for i in range(n):
        xi = float(x[i])
        in_lp = a_in * in_lp + (1.0 - a_in) * xi
        u = in_lp * drv
        u_gated = (u - gate * _fast_tanh_scalar(u / gate)) if use_gate else u
        bias_env = a_bias * bias_env + (1.0 - a_bias) * min(abs(u_gated), 4.0)
        u_biased = u_gated + b_shift * bias_env
        rect = math.sqrt(u_biased * u_biased + 1.0e-5) - 3.1622776e-3
        u_mixed = (1.0 - oct_mix) * u_biased + oct_mix * rect

        u_ac = a_dc * (dc_y1 + u_mixed - dc_x1)
        dc_x1 = u_mixed
        dc_y1 = u_ac

        y_clip, adaa_prev = _adaa_soft_sat_scalar(u_ac, adaa_prev, cp, cn)
        post_lp = a_post * post_lp + (1.0 - a_post) * y_clip
        out[i] = post_lp * out_g

    return out


# =============================================================================
# RUST-FFI AUTO-DISPATCH WRAPPERS (50-100X ACCELERATION WHEN COMPILED)
# =============================================================================


def eval_chorus_flanger(
    in_l: np.ndarray,
    in_r: np.ndarray,
    params_11: np.ndarray,
    sr: float = 48_000.0,
    init_phase: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    b = get_rust_bridge(allow_missing=True)
    if b is not None and getattr(b, "_has_studio_v21", False):
        return b.eval_chorus_flanger(in_l, in_r, params_11, sr=sr, init_phase=init_phase)
    return eval_chorus_flanger_py(in_l, in_r, params_11, sr=sr, init_phase=init_phase)


def eval_phaser(
    in_l: np.ndarray,
    in_r: np.ndarray,
    params_11: np.ndarray,
    sr: float = 48_000.0,
    init_phase: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    b = get_rust_bridge(allow_missing=True)
    if b is not None and getattr(b, "_has_studio_v21", False):
        return b.eval_phaser(in_l, in_r, params_11, sr=sr, init_phase=init_phase)
    return eval_phaser_py(in_l, in_r, params_11, sr=sr, init_phase=init_phase)


def eval_fdn_reverb(
    in_l: np.ndarray, in_r: np.ndarray, params_10: np.ndarray, sr: float = 48_000.0
) -> tuple[np.ndarray, np.ndarray]:
    b = get_rust_bridge(allow_missing=True)
    if b is not None and getattr(b, "_has_studio_v21", False):
        return b.eval_fdn_reverb(in_l, in_r, params_10, sr=sr)
    return eval_fdn_reverb_py(in_l, in_r, params_10, sr=sr)


def eval_program_dynamics(
    in_l: np.ndarray, in_r: np.ndarray, params_14: np.ndarray, sr: float = 48_000.0
) -> tuple[np.ndarray, np.ndarray]:
    b = get_rust_bridge(allow_missing=True)
    if b is not None and getattr(b, "_has_studio_v21", False):
        return b.eval_program_dynamics(in_l, in_r, params_14, sr=sr)
    return eval_program_dynamics_py(in_l, in_r, params_14, sr=sr)


def eval_tape_machine(
    in_l: np.ndarray,
    in_r: np.ndarray,
    params_12: np.ndarray,
    sr: float = 48_000.0,
    head_fir_l: np.ndarray | None = None,
    head_fir_r: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    b = get_rust_bridge(allow_missing=True)
    if b is not None and getattr(b, "_has_studio_v21", False):
        return b.eval_tape_machine(
            in_l, in_r, params_12, sr=sr, head_fir_l=head_fir_l, head_fir_r=head_fir_r
        )
    return eval_tape_machine_py(
        in_l, in_r, params_12, sr=sr, head_fir_l=head_fir_l, head_fir_r=head_fir_r
    )


def eval_fuzz_rectifier(
    x_in: np.ndarray, params_10: np.ndarray, sr: float = 48_000.0
) -> np.ndarray:
    b = get_rust_bridge(allow_missing=True)
    if b is not None and getattr(b, "_has_studio_v21", False):
        return b.eval_fuzz_rectifier(x_in, params_10, sr=sr)
    return eval_fuzz_rectifier_py(x_in, params_10, sr=sr)


# =============================================================================
# SHARED OPTIMIZATION & STIMULUS HELPERS
# =============================================================================


def _parabolic_fft_peak(mag: np.ndarray, freqs: np.ndarray, f_lo: float, f_hi: float) -> tuple[float, float, int]:
    """Sub-bin parabolic log-magnitude peak estimator inside `[f_lo, f_hi]`."""
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    idxs = np.where(mask)[0]
    if len(idxs) == 0:
        return 0.5 * (f_lo + f_hi), 0.0, 0
    k = int(idxs[int(np.argmax(mag[idxs]))])
    peak_amp = float(mag[k])
    if 1 <= k < len(mag) - 1 and mag[k - 1] > 1e-12 and mag[k] > 1e-12 and mag[k + 1] > 1e-12:
        a = math.log(float(mag[k - 1]))
        b = math.log(float(mag[k]))
        c = math.log(float(mag[k + 1]))
        denom = a - 2.0 * b + c
        delta = 0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0.0
        delta = min(max(delta, -0.5), 0.5)
        df = float(freqs[1] - freqs[0])
        return float(freqs[k]) + delta * df, peak_amp, k
    return float(freqs[k]), peak_amp, k


def _coordinate_polish(
    loss_fn,
    p_init: np.ndarray,
    bounds: list[tuple[float, float]],
    active_indices: list[int],
    step_scales: list[float],
    n_rounds: int = 4,
) -> tuple[np.ndarray, float]:
    """Deterministic multi-scale coordinate pattern search with bound clamping."""
    best_p = np.array(p_init, dtype=np.float64)
    for idx, (lo, hi) in enumerate(bounds):
        best_p[idx] = min(max(best_p[idx], lo), hi)
    best_loss = float(loss_fn(best_p.astype(np.float32)))

    steps = [float(s) for s in step_scales]
    for _ in range(n_rounds):
        improved_any = False
        for slot, idx in enumerate(active_indices):
            lo, hi = bounds[idx]
            h = steps[slot]
            if h <= 1e-9:
                continue
            improved_dir = False
            for sign in (1.0, -1.0):
                cand = best_p.copy()
                cand[idx] = min(max(best_p[idx] + sign * h, lo), hi)
                if abs(cand[idx] - best_p[idx]) < 1e-12:
                    continue
                val = float(loss_fn(cand.astype(np.float32)))
                if val < best_loss:
                    best_loss = val
                    best_p = cand
                    improved_any = True
                    improved_dir = True
                    # Try greedy 1.5x acceleration step in winning direction
                    cand2 = best_p.copy()
                    cand2[idx] = min(max(best_p[idx] + sign * 1.5 * h, lo), hi)
                    val2 = float(loss_fn(cand2.astype(np.float32)))
                    if val2 < best_loss:
                        best_loss = val2
                        best_p = cand2
                    break
            if not improved_dir:
                steps[slot] *= 0.45
        if not improved_any:
            steps = [s * 0.5 for s in steps]
    return best_p.astype(np.float32), best_loss


def synthesize_heldout_musical_stereo(sr: int = 48_000, duration_s: float = 2.6, seed: int = 9100) -> tuple[np.ndarray, np.ndarray]:
    """
    Strictly held-out musical stereo test signal (rich harmonic chord progression, transient plucks,
    and dynamic decay tails) disjoint from all calibration stimuli.
    """
    rng = np.random.default_rng(seed)
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float64) / float(sr)
    xl = np.zeros(n, dtype=np.float64)
    xr = np.zeros(n, dtype=np.float64)

    chords = [
        (0.05, 0.80, [110.0, 164.81, 220.0, 277.18, 329.63]),
        (0.85, 1.65, [146.83, 220.0, 293.66, 369.99, 440.0]),
        (1.70, 2.50, [98.0, 146.83, 196.0, 246.94, 392.0]),
    ]
    for t0, t1, notes in chords:
        i0 = int(t0 * sr)
        i1 = min(int(t1 * sr), n)
        if i1 <= i0:
            continue
        dt = t[i0:i1] - t0
        env = (1.0 - np.exp(-dt / 0.004)) * np.exp(-dt / 0.34)
        for idx, f0 in enumerate(notes):
            pan_l = 0.85 - 0.12 * idx
            pan_r = 0.35 + 0.14 * idx
            for h in range(1, 9):
                if h * f0 >= sr * 0.42:
                    break
                ph = float(rng.uniform(0.0, 2.0 * math.pi))
                harm = (1.0 / (h ** 1.15)) * np.sin(2.0 * math.pi * (h * f0) * dt + ph)
                xl[i0:i1] += pan_l * 0.16 * env * harm
                xr[i0:i1] += pan_r * 0.16 * env * harm

    peak = max(float(np.max(np.abs(xl))), float(np.max(np.abs(xr))), 1e-6)
    scale = 0.72 / peak
    return (xl * scale).astype(np.float32), (xr * scale).astype(np.float32)


def _stereo_null_metrics(
    ref_l: np.ndarray,
    ref_r: np.ndarray,
    est_l: np.ndarray,
    est_r: np.ndarray,
    sr: int,
    label: str,
    skip_samples: int = 2048,
) -> VerificationMetrics:
    """Computes combined true-stereo `[L || R]` null-test and MR-STFT verification metrics."""
    s = min(skip_samples, len(ref_l) // 6)
    cat_ref = np.concatenate([ref_l[s:], ref_r[s:]])
    cat_est = np.concatenate([est_l[s:], est_r[s:]])
    return compute_null_metrics(cat_ref, cat_est, sr=sr, label=label, max_lag=64, skip_samples=0)


def _detect_free_running_lfo(backend: TargetBackend, sr: int = SR_DEFAULT) -> bool:
    """
    Detects whether a plugin's modulation LFO runs free across `settle()` / `AudioUnitReset`
    (common in C++ VST3/AU/CLAP chorus, flanger, and phaser plugins).
    """
    t = np.arange(2048, dtype=np.float64) / float(sr)
    burst = (0.15 * np.sin(2.0 * math.pi * 660.0 * t)).astype(np.float32)
    backend.settle(full=True)
    y1_l, _ = backend.render_stereo(burst, burst)
    backend.settle(full=True)
    y2_l, _ = backend.render_stereo(burst, burst)
    return float(np.max(np.abs(y1_l - y2_l))) > 1.0e-4


def _sync_lfo_phase_1d(
    eval_fn,
    in_l: np.ndarray,
    in_r: np.ndarray,
    ref_l: np.ndarray,
    ref_r: np.ndarray,
    params_11: np.ndarray,
    sr: float,
    s_skip: int = 1024,
) -> float:
    """
    Synchronizes ONLY the 1D free-running LFO start angle `init_phase in [0.0, 1.0)`
    (rotational counterpart of static `lag_samples`), keeping all 11 DSP weights frozen.
    """
    best_ph = 0.0
    best_mse = float("inf")
    for ph in np.linspace(0.0, 1.0, 16, endpoint=False):
        ml, mr = eval_fn(in_l, in_r, params_11, sr=sr, init_phase=float(ph))
        dl = ref_l[s_skip:] - ml[s_skip:]
        dr = ref_r[s_skip:] - mr[s_skip:]
        mse = float(np.mean(dl * dl) + np.mean(dr * dr))
        if mse < best_mse:
            best_mse = mse
            best_ph = float(ph)
    step = 1.0 / 32.0
    for _ in range(7):
        for sign in (-1.0, 1.0):
            cand_ph = (best_ph + sign * step) % 1.0
            ml, mr = eval_fn(in_l, in_r, params_11, sr=sr, init_phase=cand_ph)
            dl = ref_l[s_skip:] - ml[s_skip:]
            dr = ref_r[s_skip:] - mr[s_skip:]
            mse = float(np.mean(dl * dl) + np.mean(dr * dr))
            if mse < best_mse:
                best_mse = mse
                best_ph = cand_ph
                break
        step *= 0.5
    return best_ph


# =============================================================================
# 1. TRUE-STEREO BBD / TAPE CHORUS, ENSEMBLE & FLANGER PROFILER
# =============================================================================


def profile_chorus_flanger(
    backend: TargetBackend,
    sr: int = SR_DEFAULT,
    onset: int = 0,
) -> dict:
    """
    Black-box profiler for true-stereo BBD/tape chorus, ensemble, and flanger FX.
    """
    # 1. Tap-0 dry impulse probe + first wet echo window + isolated wet EQ (HPF/LPF) estimation
    imp_len = 4096 + onset
    imp = np.zeros(imp_len, dtype=np.float32)
    imp_amp = 0.25
    imp[256] = imp_amp
    backend.settle(full=True)
    yi_l, yi_r = backend.render_stereo(imp, imp)
    s0 = 256 + onset
    dry_est = float(yi_l[s0]) / imp_amp

    wet_ir = yi_l[s0:].astype(np.float64) / imp_amp
    wet_ir[0] -= dry_est
    wet_ir_r = yi_r[s0:].astype(np.float64) / imp_amp
    wet_ir_r[0] -= dry_est
    imp_peak_idx = int(np.argmax(np.abs(wet_ir[2:2500]))) + 2

    # Estimate initial wet_hpf_hz and wet_lpf_hz from the first isolated wet tap cluster
    tot_ir_env = np.sqrt(wet_ir[:2500] ** 2 + wet_ir_r[:2500] ** 2)
    tot_ir_env[:8] = 0.0
    max_ir_env = float(np.max(tot_ir_env))
    wet_hpf_est = 0.0
    wet_lpf_est = 9_500.0
    if max_ir_env > 0.02:
        lead_idxs = np.where(tot_ir_env >= 0.35 * max_ir_env)[0]
        first_pk = int(lead_idxs[0]) if len(lead_idxs) > 0 else imp_peak_idx
        w0 = max(8, first_pk - 64)
        w1 = min(len(wet_ir), first_pk + 128)
        tap_l = wet_ir[w0:w1]
        tap_r = wet_ir_r[w0:w1]
        if len(tap_l) >= 32:
            sp_tap = np.sqrt(0.5 * (np.abs(np.fft.rfft(tap_l, 4096)) ** 2 + np.abs(np.fft.rfft(tap_r, 4096)) ** 2))
            f_tap = np.fft.rfftfreq(4096, d=1.0 / float(sr))
            mid_mask = (f_tap >= 350.0) & (f_tap <= 1_400.0)
            if np.any(mid_mask) and float(np.max(sp_tap[mid_mask])) > 1e-6:
                ref_db = 20.0 * math.log10(float(np.median(sp_tap[mid_mask])) + 1e-12)
                sp_db = 20.0 * np.log10(np.maximum(sp_tap, 1e-12)) - ref_db
                idx_80 = int(np.argmin(np.abs(f_tap - 80.0)))
                if sp_db[idx_80] < -2.2:
                    lo_m = (f_tap >= 25.0) & (f_tap <= 500.0)
                    lo_f = f_tap[lo_m]
                    lo_d = sp_db[lo_m]
                    wet_hpf_est = float(lo_f[int(np.argmin(np.abs(lo_d - (-3.0))))])
                idx_10k = int(np.argmin(np.abs(f_tap - 10_000.0)))
                if sp_db[idx_10k] < -2.5:
                    hi_m = (f_tap >= 900.0) & (f_tap <= 19_000.0)
                    hi_f = f_tap[hi_m]
                    hi_d = sp_db[hi_m]
                    wet_lpf_est = float(hi_f[int(np.argmin(np.abs(hi_d - (-3.0))))])
                else:
                    wet_lpf_est = 16_000.0

    # 2. Dual-tone (`1000 Hz` + `1020 Hz`, df = 20 Hz -> 2400-sample unambiguous delay) phase demod
    dur_probe = 3.8
    n_p = int(sr * dur_probe)
    tp = np.arange(n_p, dtype=np.float64) / float(sr)
    f1, f2 = 1000.0, 1020.0
    probe = (0.15 * np.cos(2.0 * math.pi * f1 * tp) + 0.15 * np.cos(2.0 * math.pi * f2 * tp)).astype(np.float32)
    backend.settle(full=True)
    yp_l, yp_r = backend.render_stereo(probe, probe)

    # Subtract measured dry feedthrough (aligned by `onset`)
    if onset > 0:
        yp_l = yp_l[onset:]
        yp_r = yp_r[onset:]
        probe_al = probe[: len(yp_l)]
        tp_al = tp[: len(yp_l)]
    else:
        probe_al = probe
        tp_al = tp

    wl = yp_l.astype(np.float64) - dry_est * probe_al.astype(np.float64)
    wr = yp_r.astype(np.float64) - dry_est * probe_al.astype(np.float64)

    # Boxcar moving average of exact period `sr / 20 Hz = 2400` samples notches out `df = 20 Hz`
    win_len = max(int(round(sr / (f2 - f1))), 64)
    kernel = np.ones(win_len, dtype=np.float64) / float(win_len)

    z1_l = np.convolve(wl * np.exp(-1j * 2.0 * math.pi * f1 * tp_al), kernel, mode="valid")
    z1_r = np.convolve(wr * np.exp(-1j * 2.0 * math.pi * f1 * tp_al), kernel, mode="valid")
    z2_l = np.convolve(wl * np.exp(-1j * 2.0 * math.pi * f2 * tp_al), kernel, mode="valid")

    trim = max(int(0.25 * sr), 512)
    if len(z1_l) > 2 * trim:
        z1_l = z1_l[trim:]
        z1_r = z1_r[trim:]
        z2_l = z2_l[trim:]

    phi1_l = -np.unwrap(np.angle(z1_l))
    phi1_r = -np.unwrap(np.angle(z1_r))
    tau_ac_l = ((phi1_l - np.mean(phi1_l)) / (2.0 * math.pi * f1)) * float(sr)
    tau_ac_r = ((phi1_r - np.mean(phi1_r)) / (2.0 * math.pi * f1)) * float(sr)

    # LFO rate, depth, harm2 & L-vs-R stereo phase offset via Hann-windowed FFT of `tau_ac`
    m = len(tau_ac_l)
    hann = np.hanning(m)
    spec_l = np.fft.rfft(tau_ac_l * hann)
    spec_r = np.fft.rfft(tau_ac_r * hann)
    freqs = np.fft.rfftfreq(m, d=1.0 / float(sr))
    lfo_hz, peak_mag, k_lfo = _parabolic_fft_peak(np.abs(spec_l), freqs, 0.08, 12.0)

    win_gain = float(np.sum(hann)) * 0.5
    depth_est = max(float(peak_mag) / max(win_gain, 1.0), 1.0)
    ph_diff = (math.atan2(spec_r[k_lfo].imag, spec_r[k_lfo].real) - math.atan2(spec_l[k_lfo].imag, spec_l[k_lfo].real)) / (2.0 * math.pi)
    st_phase_est = float(ph_diff % 1.0)

    k_2 = min(2 * k_lfo, len(spec_l) - 1)
    harm2_est = float(np.clip(np.abs(spec_l[k_2]) / max(np.abs(spec_l[k_lfo]), 1e-9), -0.35, 0.35))

    # Dual-frequency beat phase resolves base_delay_samples, cross-checked with impulse echo peak
    beat_angle = float(np.angle(np.mean(z1_l * np.conj(z2_l)))) % (2.0 * math.pi)
    base_d_beat = (beat_angle / (2.0 * math.pi * (f2 - f1))) * float(sr)
    base_d_est = float(imp_peak_idx) if abs(base_d_beat - imp_peak_idx) > 80.0 else base_d_beat

    wet_amp_1k = 2.0 * float(np.mean(np.abs(z1_l))) / 0.15
    wet_est = float(np.clip(wet_amp_1k, -1.4, 1.4)) if wet_ir[imp_peak_idx] >= 0 else -float(np.clip(wet_amp_1k, -1.4, 1.4))

    # 1b. Sparse Impulse-Train Time-Domain Delay & Multi-Voice Stereo Moment Tracker (immune to
    # dry-bleed, 2pi phase wrapping, AND multi-voice 3x harmonic peak-jumping!).
    # Injects 32 impulses spaced 120 ms apart over 3.84 s (capturing slow 0.25 Hz studio LFOs).
    imp_step = int(round(0.12 * sr))
    n_imps = 32
    n_tr = 256 + n_imps * imp_step + 2400 + onset
    train = np.zeros(n_tr, dtype=np.float32)
    for k in range(n_imps):
        train[256 + k * imp_step] = 0.25
    backend.settle(full=True)
    yt_l, yt_r = backend.render_stereo(train, train)
    if onset > 0:
        yt_l, yt_r = yt_l[onset:], yt_r[onset:]
    d_track_l = np.zeros(n_imps, dtype=np.float64)
    d_track_r = np.zeros(n_imps, dtype=np.float64)
    wet_pks_l = np.zeros(n_imps, dtype=np.float64)
    dry_pks_l = np.zeros(n_imps, dtype=np.float64)
    diff_moment = np.zeros(n_imps, dtype=np.float64)
    cent_tot = np.zeros(n_imps, dtype=np.float64)
    tap_counts_l = np.zeros(n_imps, dtype=np.int32)
    tap_counts_r = np.zeros(n_imps, dtype=np.int32)
    all_tap_positions: list[float] = []
    search_hi = min(2200, imp_step - 64)
    idx_vec = np.arange(32, search_hi, dtype=np.float64)
    avg_wet_psd = np.zeros(2049, dtype=np.float64)
    n_psd_snaps = 0
    for k in range(n_imps):
        i0 = 256 + k * imp_step
        seg_l = yt_l[i0 : i0 + search_hi].astype(np.float64) / 0.25
        seg_r = yt_r[i0 : i0 + search_hi].astype(np.float64) / 0.25
        dry_pks_l[k] = float(np.sum(seg_l[:24])) if abs(seg_l[0]) > 1e-4 else float(seg_l[0])
        sl_w = seg_l[32:]
        sr_w = seg_r[32:]
        pl = int(np.argmax(np.abs(sl_w))) + 32
        pr = int(np.argmax(np.abs(sr_w))) + 32
        d_track_l[k] = float(pl)
        d_track_r[k] = float(pr)
        wet_pks_l[k] = float(seg_l[pl])

        el_sq = sl_w * sl_w
        er_sq = sr_w * sr_w
        etot = el_sq + er_sq
        sum_e = float(np.sum(etot)) + 1e-12
        if sum_e > 1e-5:
            avg_wet_psd += 0.5 * (np.abs(np.fft.rfft(sl_w, 4096)) ** 2 + np.abs(np.fft.rfft(sr_w, 4096)) ** 2)
            n_psd_snaps += 1
        diff_moment[k] = float(np.sum(idx_vec * (el_sq - er_sq))) / sum_e
        cent_tot[k] = float(np.sum(idx_vec * etot)) / sum_e

        # Count distinct multi-voice tap peaks PER CHANNEL (so a 1-voice quadrature stereo chorus
        # with 1 tap on Left and 1 offset tap on Right is never mistaken for a multi-voice ensemble!).
        for ch_idx, ch_amp in enumerate((np.abs(sl_w), np.abs(sr_w))):
            pk_thr_c = max(0.35 * float(np.max(ch_amp)), 0.035)
            loc_c: list[int] = []
            for j in range(1, len(ch_amp) - 1):
                if ch_amp[j] >= pk_thr_c and ch_amp[j] >= ch_amp[j - 1] and ch_amp[j] >= ch_amp[j + 1]:
                    if not loc_c or (j - loc_c[-1]) >= 20:
                        loc_c.append(j)
                    elif ch_amp[j] > ch_amp[loc_c[-1]]:
                        loc_c[-1] = j
            if ch_idx == 0:
                tap_counts_l[k] = len(loc_c)
            else:
                tap_counts_r[k] = len(loc_c)
            for lp_i in loc_c:
                all_tap_positions.append(float(lp_i + 32))

    med_taps = max(float(np.median(tap_counts_l)), float(np.median(tap_counts_r)))
    is_multi_voice = med_taps >= 2.0 and len(all_tap_positions) >= n_imps

    # Phase-invariant wet HPF / LPF estimate from 32-impulse cycle-averaged power spectrum
    # (eliminates false comb-filter notches when two ensemble voices cross on impulse k=0!)
    if n_psd_snaps >= 8:
        sp_avg = np.sqrt(avg_wet_psd / float(n_psd_snaps))
        f_tap = np.fft.rfftfreq(4096, d=1.0 / float(sr))
        mid_mask = (f_tap >= 350.0) & (f_tap <= 1_400.0)
        if np.any(mid_mask) and float(np.max(sp_avg[mid_mask])) > 1e-6:
            ref_db = 20.0 * math.log10(float(np.median(sp_avg[mid_mask])) + 1e-12)
            sp_db = 20.0 * np.log10(np.maximum(sp_avg, 1e-12)) - ref_db
            idx_80 = int(np.argmin(np.abs(f_tap - 80.0)))
            if sp_db[idx_80] < -2.2:
                lo_m = (f_tap >= 25.0) & (f_tap <= 500.0)
                lo_f = f_tap[lo_m]
                lo_d = sp_db[lo_m]
                wet_hpf_est = float(lo_f[int(np.argmin(np.abs(lo_d - (-3.0))))])
            else:
                wet_hpf_est = 0.0
            idx_10k = int(np.argmin(np.abs(f_tap - 10_000.0)))
            if sp_db[idx_10k] < -2.5:
                hi_m = (f_tap >= 900.0) & (f_tap <= 19_000.0)
                hi_f = f_tap[hi_m]
                hi_d = sp_db[hi_m]
                wet_lpf_est = float(hi_f[int(np.argmin(np.abs(hi_d - (-3.0))))])
            else:
                wet_lpf_est = 16_000.0

    track_valid = (
        float(np.median(np.abs(wet_pks_l))) > 0.035
        and float(np.ptp(d_track_l)) >= 8.0
        and float(np.max(d_track_l)) < search_hi - 32
    )
    lfo_cands: list[float] = [float(lfo_hz)]
    if track_valid:
        tk = np.arange(n_imps, dtype=np.float64) * (float(imp_step) / float(sr))
        if float(np.std(diff_moment)) > 1.5:
            sig_c = diff_moment - np.mean(diff_moment)
            best_f_m = lfo_hz
            best_r2_m = -1.0
            for f_try in np.linspace(0.08, 4.2, 420):
                ang = 2.0 * math.pi * f_try * tk
                A = np.column_stack([np.cos(ang), np.sin(ang)])
                cm, _, _, _ = np.linalg.lstsq(A, sig_c, rcond=None)
                pred = A @ cm
                r2 = 1.0 - float(np.sum((sig_c - pred) ** 2)) / (float(np.sum(sig_c ** 2)) + 1e-9)
                if r2 > best_r2_m:
                    best_r2_m = r2
                    best_f_m = float(f_try)
            if best_r2_m > 0.55:
                lfo_cands.insert(0, best_f_m)
                if is_multi_voice:
                    lfo_hz = best_f_m

        if is_multi_voice:
            arr_taps = np.asarray(all_tap_positions, dtype=np.float64)
            p_lo = float(np.percentile(arr_taps, 2.0))
            p_hi = float(np.percentile(arr_taps, 98.0))
            base_d_est = 0.5 * (p_hi + p_lo)
            depth_est = max(0.5 * (p_hi - p_lo), 4.0)
            dry_est = max(dry_est, float(np.clip(abs(np.median(dry_pks_l)), 0.0, 2.0)))
        else:
            base_d_tr = 0.5 * (float(np.max(d_track_l)) + float(np.min(d_track_l)))
            depth_tr = 0.5 * (float(np.max(d_track_l)) - float(np.min(d_track_l)))
            dl_c = d_track_l - np.mean(d_track_l)
            dr_c = d_track_r - np.mean(d_track_r)
            best_f_tr = 0.6
            best_r2 = -1.0
            best_ph_diff = 0.5
            for f_try in np.linspace(0.08, 4.2, 420):
                ang = 2.0 * math.pi * f_try * tk
                A = np.column_stack([np.cos(ang), np.sin(ang)])
                cl, _, _, _ = np.linalg.lstsq(A, dl_c, rcond=None)
                pred = A @ cl
                r2 = 1.0 - float(np.sum((dl_c - pred) ** 2)) / (float(np.sum(dl_c ** 2)) + 1e-9)
                if r2 > best_r2:
                    best_r2 = r2
                    best_f_tr = float(f_try)
                    cr, _, _, _ = np.linalg.lstsq(A, dr_c, rcond=None)
                    ph_l = math.atan2(-float(cl[1]), float(cl[0]))
                    ph_r = math.atan2(-float(cr[1]), float(cr[0]))
                    best_ph_diff = float(((ph_r - ph_l) / (2.0 * math.pi)) % 1.0)
            if best_r2 > 0.65:
                base_d_est = base_d_tr
                depth_est = max(depth_tr, 2.0)
                lfo_hz = best_f_tr
                lfo_cands.insert(0, best_f_tr)
                st_phase_est = best_ph_diff
                dry_est = max(dry_est, float(np.clip(abs(np.median(dry_pks_l)), 0.0, 2.0)))

    # Deduplicate LFO rate candidates (>0.03 Hz apart)
    uniq_lfo_cands: list[float] = []
    for fc in lfo_cands:
        if all(abs(fc - u) > 0.03 for u in uniq_lfo_cands):
            uniq_lfo_cands.append(fc)

    # 3. Calibration multi-tone + transient stereo render & Rust-FFI coordinate polish
    _ = _detect_free_running_lfo(backend, sr=sr)
    cal_l, cal_r = synthesize_heldout_musical_stereo(sr=sr, duration_s=2.4, seed=7101)
    backend.settle(full=True)
    ref_cal_l, ref_cal_r = backend.render_stereo(cal_l, cal_r)
    if onset > 0:
        ref_cal_l = ref_cal_l[onset:]
        ref_cal_r = ref_cal_r[onset:]
        cal_l = cal_l[: len(ref_cal_l)]
        cal_r = cal_r[: len(ref_cal_r)]

    s_cal = min(2048, len(cal_l) // 6)
    n_fast = min(int(sr * 1.4), len(cal_l))
    bounds = [
        (4.0, 2400.0),     # [0] base_delay_samples
        (0.0, 600.0),      # [1] depth_samples
        (0.05, 14.0),      # [2] lfo_rate_hz
        (-0.40, 0.40),     # [3] lfo_harm2
        (0.0, 1.0),        # [4] stereo_phase_offset
        (-0.92, 0.92),     # [5] feedback
        (400.0, 20000.0),  # [6] wet_lpf_hz
        (20.0, 100.0),     # [7] sat_rail
        (0.0, 2.5),        # [8] dry_gain
        (-5.5, 5.5),       # [9] wet_gain
        (1.0, 4.0),        # [10] voices
        (0.0, 1200.0),     # [11] wet_hpf_hz (0 = bypass)
        (0.0, 1.0),        # [12] lfo_tri_mix (0 = sine, 1 = symmetric triangle)
        (-2.0, 2.0),       # [13] ensemble_width (0 = v1 dual-line; !=0 = full-cycle panned ensemble)
    ]

    cal_phase = [0.0]

    def fast_loss_fn(cand_14: np.ndarray) -> float:
        ml, mr = eval_chorus_flanger(cal_l[:n_fast], cal_r[:n_fast], cand_14, sr=float(sr), init_phase=cal_phase[0])
        dl = ref_cal_l[s_cal:n_fast] - ml[s_cal:n_fast]
        dr = ref_cal_r[s_cal:n_fast] - mr[s_cal:n_fast]
        return float(np.mean(dl * dl) + np.mean(dr * dr))

    def loss_fn(cand_14: np.ndarray) -> float:
        ml, mr = eval_chorus_flanger(cal_l, cal_r, cand_14, sr=float(sr), init_phase=cal_phase[0])
        dl = ref_cal_l[s_cal:] - ml[s_cal:]
        dr = ref_cal_r[s_cal:] - mr[s_cal:]
        return float(np.mean(dl * dl) + np.mean(dr * dr))

    rms_in = math.sqrt(float(np.mean(cal_l[s_cal:].astype(np.float64) ** 2)) + 1e-12)
    rms_out = math.sqrt(float(np.mean(ref_cal_l[s_cal:].astype(np.float64) ** 2)) + 1e-12)
    gain_ratio = rms_out / max(rms_in, 1e-6)
    dry_init_cands = [max(dry_est, 0.0)]
    if gain_ratio > 1.15 and dry_est < gain_ratio * 0.65:
        dry_init_cands.append(min(gain_ratio * 0.72, 2.0))

    best_by_sign: dict[float, tuple[float, np.ndarray]] = {}
    init_phases = np.linspace(0.0, 1.0, 24, endpoint=False)
    wet_signs: tuple[float, ...] = (1.0, -1.0)
    ens_mag_est = 0.35
    if track_valid and is_multi_voice:
        # Measure true stereo ensemble width directly from mono-input impulse train Side/Mid RMS!
        yt_mid = 0.5 * (yt_l.astype(np.float64) + yt_r.astype(np.float64))
        yt_side = 0.5 * (yt_l.astype(np.float64) - yt_r.astype(np.float64))
        rms_m = math.sqrt(float(np.mean(yt_mid * yt_mid)) + 1e-12)
        rms_s = math.sqrt(float(np.mean(yt_side * yt_side)) + 1e-12)
        ens_mag_est = float(np.clip(rms_s / max(0.58 * rms_m, 1e-6), 0.06, 1.4))

    lpf_init = float(np.clip(wet_lpf_est, 1400.0, 18000.0))
    hpf_init = float(np.clip(wet_hpf_est, 0.0, 600.0)) if wet_hpf_est > 22.0 else 0.0

    topo_cands: list[tuple[float, float, float]] = [
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (2.0, 0.0, 0.0),
        (4.0, 0.0, 0.0),
        (3.0, 1.0, 0.50),
        (3.0, 1.0, -0.50),
        (3.0, 0.0, 0.50),
        (4.0, 1.0, 0.50),
        (2.0, 1.0, 0.70),
    ]
    fb_cands = (0.0, 0.25, -0.25) if not is_multi_voice else (0.0, 0.22, -0.22)

    ens_base_d = base_d_est
    ens_depth = depth_est
    if len(all_tap_positions) >= 8:
        arr_all = np.asarray(all_tap_positions, dtype=np.float64)
        p_lo_e = float(np.percentile(arr_all, 2.0))
        p_hi_e = float(np.percentile(arr_all, 98.0))
        if p_hi_e - p_lo_e >= 6.0:
            ens_base_d = 0.5 * (p_hi_e + p_lo_e)
            ens_depth = max(0.5 * (p_hi_e - p_lo_e), 4.0)

    best_by_sign: dict[tuple[bool, bool, float], tuple[float, np.ndarray]] = {}
    for f_seed in uniq_lfo_cands[:3]:
        for ph_try in init_phases:
            cal_phase[0] = float(ph_try)
            for nv_cand, tri_cand, ens_cand in topo_cands:
                if not is_multi_voice and nv_cand > 2.0 and abs(ens_cand) < 1e-4:
                    continue
                is_ens_c = nv_cand >= 2.0 and abs(ens_cand) > 1e-4
                d_scale = 1.0 if (is_multi_voice or nv_cand == 1.0 or is_ens_c) else 1.25
                b_seed = ens_base_d if is_ens_c else base_d_est
                dep_seed = ens_depth if is_ens_c else (depth_est * d_scale)
                for fb_init in fb_cands:
                    for d_init in dry_init_cands:
                        if is_ens_c:
                            w_mag = max(gain_ratio * 1.65, abs(wet_est) * 1.4, 0.75)
                        else:
                            w_mag = max(abs(wet_est), d_init * 0.65 if track_valid else abs(wet_est))
                        for w_sgn in wet_signs:
                            p0 = np.array(
                                [
                                    b_seed,
                                    dep_seed,
                                    f_seed,
                                    0.0 if tri_cand >= 0.5 else harm2_est,
                                    st_phase_est,
                                    fb_init,
                                    lpf_init,
                                    100.0,
                                    d_init,
                                    w_sgn * min(w_mag, 3.6),
                                    nv_cand,
                                    hpf_init,
                                    tri_cand,
                                    ens_cand,
                                ],
                                dtype=np.float32,
                            )
                            val = fast_loss_fn(p0)
                            skey = (nv_cand == 1.0, is_ens_c, w_sgn)
                            prev = best_by_sign.get(skey)
                            if prev is None or val < prev[0]:
                                best_by_sign[skey] = (val, p0)

    # Fine-sync LFO phase on the winning +wet_gain and -wet_gain seeds before picking winner
    best_p = None
    best_loss = float("inf")
    for _, p_seed in best_by_sign.values():
        ph_sync = _sync_lfo_phase_1d(eval_chorus_flanger, cal_l, cal_r, ref_cal_l, ref_cal_r, p_seed, float(sr), s_cal)
        cal_phase[0] = ph_sync
        full_val = loss_fn(p_seed)
        if full_val < best_loss:
            best_loss = full_val
            best_p = p_seed

    assert best_p is not None
    is_ens_best = float(best_p[10]) >= 2.0 and abs(float(best_p[13])) > 1e-4
    if not is_ens_best:
        # Lock ensemble_width = 0.0 when classic dual-line topology won
        bounds[13] = (0.0, 0.0)
    elif float(best_p[13]) > 0.0:
        bounds[13] = (0.02, 2.0)
    else:
        bounds[13] = (-2.0, -0.02)

    cal_phase[0] = _sync_lfo_phase_1d(eval_chorus_flanger, cal_l, cal_r, ref_cal_l, ref_cal_r, best_p, float(sr), s_cal)

    if is_ens_best:
        active = [0, 1, 2, 3, 5, 6, 8, 9, 11, 12, 13]
        scales = [28.0, 20.0, 0.035, 0.05, 0.12, 1800.0, 0.05, 0.25, 45.0, 0.20, 0.18]
        fine_scales = [2.2, 1.8, 0.004, 0.012, 0.025, 320.0, 0.01, 0.03, 10.0, 0.04, 0.03]
    else:
        active = [0, 1, 2, 3, 4, 5, 6, 8, 9, 11, 12]
        scales = [24.0, 16.0, 0.04, 0.06, 0.05, 0.15, 2500.0, 0.05, 0.08, 35.0, 0.15]
        fine_scales = [2.0, 1.5, 0.005, 0.015, 0.008, 0.03, 500.0, 0.01, 0.015, 8.0, 0.03]

    best_p, _ = _coordinate_polish(loss_fn, best_p, bounds, active, scales, n_rounds=6)
    cal_phase[0] = _sync_lfo_phase_1d(eval_chorus_flanger, cal_l, cal_r, ref_cal_l, ref_cal_r, best_p, float(sr), s_cal)

    # Fine polish pass
    best_p, _ = _coordinate_polish(loss_fn, best_p, bounds, active, fine_scales, n_rounds=5)
    if float(best_p[11]) <= 15.5:
        best_p[11] = 0.0

    # 4. Strictly Held-Out Stereo Verification
    val_l, val_r = synthesize_heldout_musical_stereo(sr=sr, duration_s=2.6, seed=9101)
    backend.settle(full=True)
    ref_v_l, ref_v_r = backend.render_stereo(val_l, val_r)
    if onset > 0:
        ref_v_l = ref_v_l[onset:]
        ref_v_r = ref_v_r[onset:]
        val_l = val_l[: len(ref_v_l)]
        val_r = val_r[: len(ref_v_r)]
    val_ph = _sync_lfo_phase_1d(eval_chorus_flanger, val_l, val_r, ref_v_l, ref_v_r, best_p, float(sr), s_cal)
    est_v_l, est_v_r = eval_chorus_flanger(val_l, val_r, best_p, sr=float(sr), init_phase=val_ph)
    metrics = _stereo_null_metrics(ref_v_l, ref_v_r, est_v_l, est_v_r, sr=sr, label="True-Stereo BBD/Ensemble Chorus/Flanger")

    return {
        "fx_type": "chorus_flanger",
        "sr": int(sr),
        "params_14": best_p,
        "params_11": best_p[:11].copy(),
        "named_params": {
            "base_delay_samples": round(float(best_p[0]), 3),
            "depth_samples": round(float(best_p[1]), 3),
            "lfo_rate_hz": round(float(best_p[2]), 4),
            "lfo_harm2": round(float(best_p[3]), 4),
            "stereo_phase_offset": round(float(best_p[4]), 4),
            "feedback": round(float(best_p[5]), 4),
            "wet_lpf_hz": round(float(best_p[6]), 1),
            "sat_rail": round(float(best_p[7]), 2),
            "dry_gain": round(float(best_p[8]), 4),
            "wet_gain": round(float(best_p[9]), 4),
            "voices": int(round(float(best_p[10]))),
            "wet_hpf_hz": round(float(best_p[11]), 1),
            "lfo_tri_mix": round(float(best_p[12]), 4),
            "ensemble_width": round(float(best_p[13]), 4),
        },
        "held_out_metrics": metrics,
    }


# =============================================================================
# 2. MULTI-STAGE STAGGERED ANALOG PHASER & UNI-VIBE PROFILER
# =============================================================================


def profile_phaser(
    backend: TargetBackend,
    sr: int = SR_DEFAULT,
    onset: int = 0,
) -> dict:
    """
    Black-box profiler for true-stereo `2..12`-stage staggered TPT allpass analog phasers & Uni-Vibe.
    """
    # 1. Log-spaced 32-tone broadband probe -> time-varying transfer magnitude |H(t, f)|
    dur_p = 2.6
    n_p = int(sr * dur_p)
    tp = np.arange(n_p, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(7200)
    freqs_comb = np.geomspace(110.0, 6200.0, 32)
    probe = np.zeros(n_p, dtype=np.float64)
    for f0 in freqs_comb:
        probe += np.sin(2.0 * math.pi * f0 * tp + float(rng.uniform(0.0, 2.0 * math.pi)))
    probe = (0.18 * probe / max(float(np.max(np.abs(probe))), 1e-6)).astype(np.float32)

    backend.settle(full=True)
    yp_l, yp_r = backend.render_stereo(probe, probe)
    if onset > 0:
        yp_l, yp_r = yp_l[onset:], yp_r[onset:]
        probe = probe[: len(yp_l)]

    # Sliding STFT magnitude matrix to extract LFO rate & stereo phase offset
    nfft = 2048
    hop = 256
    n_frames = max(1, 1 + (len(probe) - nfft) // hop)
    win = np.hanning(nfft)
    idx = np.arange(nfft)[None, :] + (np.arange(n_frames) * hop)[:, None]
    X = np.abs(np.fft.rfft(probe[idx] * win[None, :], axis=1)) + 1e-7
    YL = np.abs(np.fft.rfft(yp_l[idx] * win[None, :], axis=1))
    YR = np.abs(np.fft.rfft(yp_r[idx] * win[None, :], axis=1))

    stft_freqs = np.fft.rfftfreq(nfft, d=1.0 / float(sr))
    bin_idxs = [int(np.argmin(np.abs(stft_freqs - f0))) for f0 in freqs_comb]
    HL = YL[:, bin_idxs] / X[:, bin_idxs]
    HR = YR[:, bin_idxs] / X[:, bin_idxs]

    # Temporal first principal component oscillates at `lfo_rate_hz`
    HL_c = HL[4:] - np.mean(HL[4:], axis=0, keepdims=True)
    HR_c = HR[4:] - np.mean(HR[4:], axis=0, keepdims=True)
    u_l, _, vt = np.linalg.svd(HL_c, full_matrices=False)
    pc_l = u_l[:, 0]
    pc_r = HR_c @ vt[0]

    fps = float(sr) / float(hop)
    m_pc = len(pc_l)
    hann_pc = np.hanning(m_pc)
    sp_l = np.fft.rfft(pc_l * hann_pc)
    sp_r = np.fft.rfft(pc_r * hann_pc)
    f_pc = np.fft.rfftfreq(m_pc, d=1.0 / fps)
    lfo_hz, _, k_lfo = _parabolic_fft_peak(np.abs(sp_l), f_pc, 0.08, 10.0)
    ph_diff = (math.atan2(sp_r[k_lfo].imag, sp_r[k_lfo].real) - math.atan2(sp_l[k_lfo].imag, sp_l[k_lfo].real)) / (2.0 * math.pi)
    st_off_est = float(ph_diff % 1.0)

    # 2. Calibration render & global multi-stage topology + coordinate search via Rust FFI
    free_running = _detect_free_running_lfo(backend, sr=sr)
    cal_l, cal_r = synthesize_heldout_musical_stereo(sr=sr, duration_s=2.2, seed=7201)
    backend.settle(full=True)
    ref_cal_l, ref_cal_r = backend.render_stereo(cal_l, cal_r)
    if onset > 0:
        ref_cal_l, ref_cal_r = ref_cal_l[onset:], ref_cal_r[onset:]
        cal_l, cal_r = cal_l[: len(ref_cal_l)], cal_r[: len(ref_cal_r)]
    s_cal = min(2048, len(cal_l) // 6)
    n_fast = min(int(sr * 1.15), len(cal_l))

    bounds = [
        (2.0, 12.0),       # [0] stages
        (30.0, 2800.0),    # [1] f_min_hz
        (40.0, 14000.0),   # [2] f_max_hz (supports stationary 0-depth phasers too)
        (0.05, 14.0),      # [3] lfo_rate_hz
        (-0.60, 0.60),     # [4] bulb_skew
        (-0.92, 0.92),     # [5] feedback
        (0.70, 2.10),      # [6] stage_stagger
        (0.0, 1.0),        # [7] stereo_phase_offset
        (20.0, 100.0),     # [8] stage_sat_rail
        (0.0, 1.5),        # [9] dry_gain
        (-1.5, 1.5),       # [10] wet_gain
    ]

    cal_phase = [0.0]

    def fast_loss_fn(cand_11: np.ndarray) -> float:
        if float(cand_11[1]) > float(cand_11[2]):
            return 1e9
        ml, mr = eval_phaser(cal_l[:n_fast], cal_r[:n_fast], cand_11, sr=float(sr), init_phase=cal_phase[0])
        dl = ref_cal_l[s_cal:n_fast] - ml[s_cal:n_fast]
        dr = ref_cal_r[s_cal:n_fast] - mr[s_cal:n_fast]
        return float(np.mean(dl * dl) + np.mean(dr * dr))

    def loss_fn(cand_11: np.ndarray) -> float:
        if float(cand_11[1]) > float(cand_11[2]):
            return 1e9
        ml, mr = eval_phaser(cal_l, cal_r, cand_11, sr=float(sr), init_phase=cal_phase[0])
        dl = ref_cal_l[s_cal:] - ml[s_cal:]
        dr = ref_cal_r[s_cal:] - mr[s_cal:]
        return float(np.mean(dl * dl) + np.mean(dr * dr))

    best_overall_p = None
    best_overall_loss = float("inf")
    best_overall_ph = 0.0
    active = [1, 2, 3, 4, 5, 6, 7, 9, 10]
    coarse_scales = [90.0, 450.0, 0.04, 0.12, 0.16, 0.18, 0.05, 0.08, 0.10]

    st_ph_cands = (st_off_est,) if abs(st_off_est - ((1.0 - st_off_est) % 1.0)) < 0.03 else (st_off_est, (1.0 - st_off_est) % 1.0)
    init_phases = (0.0, 0.25, 0.50, 0.75)
    stag_cands = (1.0,) if free_running else (1.0, 1.35)
    for st_cand in (2.0, 4.0, 6.0, 8.0, 12.0):
        best_st_p = None
        best_st_loss = float("inf")
        best_st_ph = 0.0
        for ph_try in init_phases:
            cal_phase[0] = float(ph_try)
            for f_lo_c in (140.0, 270.0, 540.0):
                for f_hi_c in (f_lo_c, 1100.0, 2200.0, 4400.0):
                    if f_hi_c < f_lo_c:
                        continue
                    for fb_c in (0.40, 0.0, -0.40):
                        for stag_c in stag_cands:
                            for st_ph in st_ph_cands:
                                p0 = np.array(
                                    [st_cand, f_lo_c, f_hi_c, lfo_hz, 0.0, fb_c, stag_c, st_ph, 100.0, 0.70, 0.70],
                                    dtype=np.float32,
                                )
                                val = fast_loss_fn(p0)
                                if val < best_st_loss:
                                    best_st_loss = val
                                    best_st_p = p0
                                    best_st_ph = float(ph_try)
                                p0_inv = p0.copy()
                                p0_inv[10] = -0.70
                                val_inv = fast_loss_fn(p0_inv)
                                if val_inv < best_st_loss:
                                    best_st_loss = val_inv
                                    best_st_p = p0_inv
                                    best_st_ph = float(ph_try)
        cal_phase[0] = _sync_lfo_phase_1d(eval_phaser, cal_l[:n_fast], cal_r[:n_fast], ref_cal_l[:n_fast], ref_cal_r[:n_fast], best_st_p, float(sr), s_cal)
        cand_p, _ = _coordinate_polish(fast_loss_fn, best_st_p, bounds, active, coarse_scales, n_rounds=3)
        cal_phase[0] = _sync_lfo_phase_1d(eval_phaser, cal_l, cal_r, ref_cal_l, ref_cal_r, cand_p, float(sr), s_cal)
        full_loss = loss_fn(cand_p)
        if full_loss < best_overall_loss:
            best_overall_loss = full_loss
            best_overall_p = cand_p
            best_overall_ph = cal_phase[0]

    cal_phase[0] = best_overall_ph
    fine_scales = [25.0, 120.0, 0.008, 0.03, 0.04, 0.04, 0.012, 0.02, 0.02]
    best_overall_p, _ = _coordinate_polish(loss_fn, best_overall_p, bounds, active, fine_scales, n_rounds=6)
    cal_phase[0] = _sync_lfo_phase_1d(eval_phaser, cal_l, cal_r, ref_cal_l, ref_cal_r, best_overall_p, float(sr), s_cal)
    ultra_scales = [4.0, 20.0, 0.0015, 0.006, 0.008, 0.008, 0.003, 0.004, 0.004]
    best_overall_p, _ = _coordinate_polish(loss_fn, best_overall_p, bounds, active, ultra_scales, n_rounds=5)

    # 3. Strictly Held-Out Stereo Verification
    val_l, val_r = synthesize_heldout_musical_stereo(sr=sr, duration_s=2.6, seed=9102)
    backend.settle(full=True)
    ref_v_l, ref_v_r = backend.render_stereo(val_l, val_r)
    if onset > 0:
        ref_v_l, ref_v_r = ref_v_l[onset:], ref_v_r[onset:]
        val_l, val_r = val_l[: len(ref_v_l)], val_r[: len(ref_v_r)]
    val_ph = _sync_lfo_phase_1d(eval_phaser, val_l, val_r, ref_v_l, ref_v_r, best_overall_p, float(sr), s_cal)
    est_v_l, est_v_r = eval_phaser(val_l, val_r, best_overall_p, sr=float(sr), init_phase=val_ph)
    metrics = _stereo_null_metrics(ref_v_l, ref_v_r, est_v_l, est_v_r, sr=sr, label="Multi-Stage Staggered Analog Phaser")

    return {
        "fx_type": "phaser",
        "sr": int(sr),
        "params_11": best_overall_p,
        "named_params": {
            "stages": int(round(float(best_overall_p[0]))),
            "f_min_hz": round(float(best_overall_p[1]), 2),
            "f_max_hz": round(float(best_overall_p[2]), 2),
            "lfo_rate_hz": round(float(best_overall_p[3]), 4),
            "bulb_skew": round(float(best_overall_p[4]), 4),
            "feedback": round(float(best_overall_p[5]), 4),
            "stage_stagger": round(float(best_overall_p[6]), 4),
            "stereo_phase_offset": round(float(best_overall_p[7]), 4),
            "stage_sat_rail": round(float(best_overall_p[8]), 2),
            "dry_gain": round(float(best_overall_p[9]), 4),
            "wet_gain": round(float(best_overall_p[10]), 4),
        },
        "held_out_metrics": metrics,
    }


# =============================================================================
# 3. ALGORITHMIC MODULATED 8x8 HOUSEHOLDER FDN REVERB PROFILER
# =============================================================================


def _one_pole_split(sig: np.ndarray, fc_hz: float, sr: float) -> tuple[np.ndarray, np.ndarray]:
    a = math.exp(-2.0 * math.pi * fc_hz / sr)
    b = 1.0 - a
    lp = np.zeros(len(sig), dtype=np.float64)
    st = 0.0
    for i, x in enumerate(sig):
        st = a * st + b * float(x)
        lp[i] = st
    return lp, sig.astype(np.float64) - lp


def _schroeder_t60(ir_band: np.ndarray, sr: float) -> tuple[float, np.ndarray]:
    e = np.cumsum(ir_band[::-1] ** 2)[::-1]
    e_db = 10.0 * np.log10(e / max(float(e[0]), 1e-18) + 1e-12)
    mask = (e_db <= -4.0) & (e_db >= -26.0)
    idxs = np.where(mask)[0]
    if len(idxs) < 64:
        return 1.2, e_db
    t = idxs.astype(np.float64) / float(sr)
    y = e_db[idxs]
    slope = float(np.polyfit(t, y, 1)[0])
    if slope >= -0.2:
        return 6.0, e_db
    return float(np.clip(-60.0 / slope, 0.12, 20.0)), e_db


def fit_fdn_wet_hpf_hz(
    ref_l: np.ndarray,
    ref_r: np.ndarray,
    fdn_open_l: np.ndarray,
    fdn_open_r: np.ndarray,
    sr: float = 48_000.0,
    start_s: float = 0.015,
    wet_lpf_hz: float = 20_000.0,
) -> float:
    """
    Analytically fits the exact discrete 1-pole `wet_hpf_hz` (`20..1_200 Hz`) matching the
    target reverb's low-frequency wet-tail rolloff (e.g. Dragonfly's 200 Hz Low Cut) relative
    to the unfiltered FDN spectrum (`45 Hz .. 1_600 Hz`, anchored in `650..1_600 Hz`).
    """
    s0 = int(start_s * sr)
    n = min(len(ref_l), len(fdn_open_l)) - s0
    if n < 2048:
        return 20.0
    n_fft = min(n, 32_768)
    win = np.hanning(n_fft)
    rl = ref_l[s0 : s0 + n_fft].astype(np.float64) * win
    rr = ref_r[s0 : s0 + n_fft].astype(np.float64) * win
    fl = fdn_open_l[s0 : s0 + n_fft].astype(np.float64) * win
    fr = fdn_open_r[s0 : s0 + n_fft].astype(np.float64) * win

    p_ref = np.abs(np.fft.rfft(rl)) ** 2 + np.abs(np.fft.rfft(rr)) ** 2
    p_fdn = np.abs(np.fft.rfft(fl)) ** 2 + np.abs(np.fft.rfft(fr)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))

    edges = np.geomspace(45.0, 1_600.0, 25)
    band_f = np.sqrt(edges[:-1] * edges[1:])
    ref_db = np.zeros(24, dtype=np.float64)
    fdn_db = np.zeros(24, dtype=np.float64)
    valid = np.zeros(24, dtype=bool)
    for b in range(24):
        mask = (freqs >= edges[b]) & (freqs < edges[b + 1])
        if np.any(mask):
            er = float(np.mean(p_ref[mask]))
            ef = float(np.mean(p_fdn[mask]))
            if er > 1e-13 and ef > 1e-13:
                ref_db[b] = 10.0 * math.log10(er)
                fdn_db[b] = 10.0 * math.log10(ef)
                valid[b] = True

    mid_m = valid & (band_f >= 650.0) & (band_f <= 1_600.0)
    if int(np.sum(valid)) < 8 or not np.any(mid_m):
        return 20.0
    peak_ref_hp = float(np.max(ref_db[valid]))
    valid = valid & (ref_db >= peak_ref_hp - 30.0)
    mid_m = valid & (band_f >= 650.0) & (band_f <= 1_600.0)
    if int(np.sum(valid)) < 6 or not np.any(mid_m):
        return 20.0

    # Compensate known cascaded 2-pole wet LPF before anchoring midband so low LPF cutoffs
    # do not bias the 1-pole wet HPF estimate downward.
    lpf_db = np.zeros_like(band_f)
    if wet_lpf_hz < 19_000.0:
        a_lp = math.exp(-2.0 * math.pi * max(float(wet_lpf_hz), 120.0) / float(sr))
        b_lp = 1.0 - a_lp
        cos_all = np.cos(2.0 * math.pi * band_f / float(sr))
        mag1_lp = (b_lp * b_lp) / np.maximum(1.0 + a_lp * a_lp - 2.0 * a_lp * cos_all, 1e-12)
        lpf_db = 20.0 * np.log10(np.maximum(mag1_lp, 1e-12))

    raw_diff = (ref_db - fdn_db) - lpf_db
    delta_targ = raw_diff - float(np.mean(raw_diff[mid_m]))
    v_f = band_f[valid]
    v_dt = delta_targ[valid]
    cos_w = np.cos(2.0 * math.pi * v_f / float(sr))

    candidates = [20.0] + list(np.geomspace(35.0, 1_000.0, 48))
    best_fc = 20.0
    best_err = 1e18
    for fc in candidates:
        if fc <= 25.0:
            h_db = np.zeros_like(v_f)
        else:
            a = math.exp(-2.0 * math.pi * float(fc) / float(sr))
            # Exact discrete 1-pole HPF y[n] = a*(y[n-1] + x[n] - x[n-1]) => |H(w)|^2 = 2*a^2*(1-cos w)/(1+a^2-2*a*cos w)
            mag_sq = (2.0 * a * a * np.maximum(1.0 - cos_w, 1e-12)) / np.maximum(1.0 + a * a - 2.0 * a * cos_w, 1e-12)
            h_db = 10.0 * np.log10(np.maximum(mag_sq, 1e-12))
            h_mid = h_db[(v_f >= 650.0) & (v_f <= 1_600.0)]
            if len(h_mid) > 0:
                h_db = h_db - float(np.mean(h_mid))
        err = float(np.mean((v_dt - h_db) ** 2))
        if err < best_err:
            best_err = err
            best_fc = float(fc)
    return round(best_fc, 1)


def fit_fdn_wet_lpf_hz(
    ref_l: np.ndarray,
    ref_r: np.ndarray,
    fdn_open_l: np.ndarray,
    fdn_open_r: np.ndarray,
    sr: float = 48_000.0,
    start_s: float = 0.015,
) -> float:
    """
    Analytically fits the exact discrete 2-pole `wet_lpf_hz` (`250..20_000 Hz`) whose cascaded
    1-pole transfer `|H_2(f; fc)|^2` best matches the target reverb's wet-tail log-magnitude
    spectrum relative to our unfiltered FDN output (`200 Hz .. 16 kHz`).
    """
    s0 = int(start_s * sr)
    n = min(len(ref_l), len(fdn_open_l)) - s0
    if n < 512:
        return 20_000.0
    n_fft = min(n, 32_768)
    win = np.hanning(n_fft)
    rl = ref_l[s0 : s0 + n_fft].astype(np.float64) * win
    rr = ref_r[s0 : s0 + n_fft].astype(np.float64) * win
    fl = fdn_open_l[s0 : s0 + n_fft].astype(np.float64) * win
    fr = fdn_open_r[s0 : s0 + n_fft].astype(np.float64) * win

    p_ref = np.abs(np.fft.rfft(rl)) ** 2 + np.abs(np.fft.rfft(rr)) ** 2
    p_fdn = np.abs(np.fft.rfft(fl)) ** 2 + np.abs(np.fft.rfft(fr)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))

    # Smooth into 32 log-spaced third-octave-like bands (200 Hz .. 16 kHz) for immunity to modal combs
    edges = np.geomspace(200.0, min(16_000.0, float(sr) * 0.42), 33)
    band_f = np.sqrt(edges[:-1] * edges[1:])
    ref_db = np.zeros(32, dtype=np.float64)
    fdn_db = np.zeros(32, dtype=np.float64)
    valid = np.zeros(32, dtype=bool)
    for b in range(32):
        mask = (freqs >= edges[b]) & (freqs < edges[b + 1])
        if np.any(mask):
            er = float(np.mean(p_ref[mask]))
            ef = float(np.mean(p_fdn[mask]))
            if er > 1e-13 and ef > 1e-13:
                ref_db[b] = 10.0 * math.log10(er)
                fdn_db[b] = 10.0 * math.log10(ef)
                valid[b] = True

    if int(np.sum(valid)) < 8:
        return 20_000.0

    # Restrict to audible active passband/transition bands within 28 dB of peak spectral band so
    # steep vintage-DAC Nyquist stopbands (-50 .. -100 dB) never pull the 2-pole LPF into the midrange!
    peak_ref_db = float(np.max(ref_db[valid]))
    act = valid & (ref_db >= (peak_ref_db - 28.0))
    if int(np.sum(act)) >= 6:
        valid = act

    # Relative spectral tilt (anchored to low-mid 200..650 Hz floor so gain offsets cancel out)
    low_m = valid & (band_f <= 650.0)
    if not np.any(low_m):
        return 20_000.0
    delta_targ = (ref_db - fdn_db) - float(np.mean(ref_db[low_m] - fdn_db[low_m]))
    v_f = band_f[valid]
    v_dt = delta_targ[valid]
    v_w = np.clip(10.0 ** ((ref_db[valid] - peak_ref_db) / 22.0), 0.12, 1.0)
    cos_w = np.cos(2.0 * math.pi * v_f / float(sr))

    # Evaluate exact discrete 2-pole LPF magnitude response across 250 Hz .. 20 kHz (+ bypass)
    candidates = list(np.geomspace(250.0, 18_500.0, 72)) + [20_000.0]
    best_fc = 20_000.0
    best_err = 1e18
    for fc in candidates:
        if fc >= 19_000.0:
            h_db = np.zeros_like(v_f)
        else:
            a = math.exp(-2.0 * math.pi * float(fc) / float(sr))
            b = 1.0 - a
            # Exact discrete |H_1(w)|^2 = b^2 / (1 + a^2 - 2*a*cos(w)); cascaded 2-pole => square it
            mag1_sq = (b * b) / np.maximum(1.0 + a * a - 2.0 * a * cos_w, 1e-12)
            h_db = 20.0 * np.log10(np.maximum(mag1_sq, 1e-12))
            # Normalize to match low-mid anchor
            h_low = h_db[v_f <= 650.0]
            if len(h_low) > 0:
                h_db = h_db - float(np.mean(h_low))
        err = float(np.sum(v_w * ((v_dt - h_db) ** 2)) / max(float(np.sum(v_w)), 1e-9))
        if err < best_err:
            best_err = err
            best_fc = float(fc)
    return round(best_fc, 1)


def detect_fdn_vintage_dac_lpf_hz(
    ref_l: np.ndarray,
    ref_r: np.ndarray,
    sr: float = 48_000.0,
    start_s: float = 0.015,
) -> float:
    """
    Detects steep (`>= 24 dB` drop within ~0.35 octave) vintage digital converter Nyquist
    reconstruction cutoffs (e.g. 1970s/1980s 16–25 kHz SR rack reverbs), returning the
    4th-order Butterworth `-3 dB` corner `dac_lpf_hz` or `0.0` when absent.
    """
    s0 = int(start_s * sr)
    n = min(len(ref_l), len(ref_r)) - s0
    if n < 1024:
        return 0.0
    n_fft = min(n, 32_768)
    win = np.hanning(n_fft)
    rl = ref_l[s0 : s0 + n_fft].astype(np.float64) * win
    rr = ref_r[s0 : s0 + n_fft].astype(np.float64) * win
    p_ref = np.abs(np.fft.rfft(rl)) ** 2 + np.abs(np.fft.rfft(rr)) ** 2 + 1e-22
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))

    f_max = min(19_500.0, float(sr) * 0.45)
    if f_max <= 3_000.0:
        return 0.0
    edges = np.geomspace(400.0, f_max, 49)
    band_f = np.sqrt(edges[:-1] * edges[1:])
    band_db = np.full(48, -140.0, dtype=np.float64)
    for b in range(48):
        m = (freqs >= edges[b]) & (freqs < edges[b + 1])
        if np.any(m):
            band_db[b] = 10.0 * math.log10(float(np.mean(p_ref[m])) + 1e-22)

    peak_db = float(np.max(band_db[:24]))
    for b in range(8, 44):
        if band_db[b] >= peak_db - 22.0:
            drop_cliff = float(band_db[b] - band_db[min(b + 4, 47)])
            if drop_cliff >= 24.0:
                # Locate steepest 2-bin cliff edge inside [b .. b+3]
                best_k = b
                best_sl = -1.0
                for k in range(b, min(b + 3, 45)):
                    if band_db[k] >= peak_db - 24.0:
                        sl = float(band_db[k] - band_db[k + 2])
                        if sl > best_sl:
                            best_sl = sl
                            best_k = k
                return round(float(band_f[best_k]), 1)
    return 0.0


def compute_reverb_perceptual_metrics(
    ref_ir_l: np.ndarray,
    ref_ir_r: np.ndarray,
    est_ir_l: np.ndarray,
    est_ir_r: np.ndarray,
    ref_val_l: np.ndarray,
    ref_val_r: np.ndarray,
    est_val_l: np.ndarray,
    est_val_r: np.ndarray,
    val_in_l: np.ndarray,
    val_in_r: np.ndarray,
    ref_dry_gain: float,
    est_dry_gain: float,
    sr: int = SR_DEFAULT,
) -> dict[str, Any]:
    """
    Phase-invariant perceptual evaluation for modulated algorithmic / FDN reverbs.

    Sample-by-sample waveform correlation is physically uninformative when internal
    LFO tank modulation randomizes instantaneous tail phase. This scorer evaluates
    the four acoustic dimensions listeners actually hear:
      1. 4-band Schroeder Energy Decay Curve (EDC) MAE & per-band RT60 error
         (`60–300 Hz`, `300–1200 Hz`, `1200–4800 Hz`, `4800–14000 Hz`).
      2. Held-out musical wet-tail 20 ms RMS envelope correlation (`wet_env_corr_pct`).
      3. Held-out musical wet-tail 28-band 1/3-octave spectral balance MAE (`wet_spec_mae_db`).
      4. Held-out wet-tail RMS loudness delta (`wet_rms_delta_db`) and stereo width parity.
    """
    n_ir = min(len(ref_ir_l), len(ref_ir_r), len(est_ir_l), len(est_ir_r))
    rl = np.asarray(ref_ir_l[:n_ir], dtype=np.float64)
    rr = np.asarray(ref_ir_r[:n_ir], dtype=np.float64)
    el = np.asarray(est_ir_l[:n_ir], dtype=np.float64)
    er = np.asarray(est_ir_r[:n_ir], dtype=np.float64)

    n_fft = 1
    while n_fft < n_ir:
        n_fft <<= 1
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    R_l, R_r = np.fft.rfft(rl, n_fft), np.fft.rfft(rr, n_fft)
    E_l, E_r = np.fft.rfft(el, n_fft), np.fft.rfft(er, n_fft)

    bands = [
        ("low_60_300", 60.0, 300.0),
        ("low_mid_300_1200", 300.0, 1200.0),
        ("high_mid_1200_4800", 1200.0, 4800.0),
        ("air_4800_14000", 4800.0, min(14000.0, float(sr) * 0.45)),
    ]
    tot_ref_e = float(np.sum(rl * rl + rr * rr)) + 1e-18
    subband_report: dict[str, dict[str, float]] = {}
    edc_maes: list[float] = []
    rt60_errs: list[float] = []

    for b_name, f_lo, f_hi in bands:
        mask = (freqs >= f_lo) & (freqs <= f_hi)
        if not np.any(mask):
            continue
        r_bl = np.fft.irfft(R_l * mask, n_fft)[:n_ir]
        r_br = np.fft.irfft(R_r * mask, n_fft)[:n_ir]
        e_bl = np.fft.irfft(E_l * mask, n_fft)[:n_ir]
        e_br = np.fft.irfft(E_r * mask, n_fft)[:n_ir]

        b_ref_e = float(np.sum(r_bl * r_bl + r_br * r_br))
        if b_ref_e < tot_ref_e * 3e-4:
            # Skip bands >35 dB below broadband energy (e.g. dark plates with steep 4 kHz LPF)
            continue

        e_ref = r_bl * r_bl + r_br * r_br
        e_est = e_bl * e_bl + e_br * e_br
        edc_r = 10.0 * np.log10(np.cumsum(e_ref[::-1])[::-1] / max(b_ref_e, 1e-18) + 1e-10)
        edc_e = 10.0 * np.log10(np.cumsum(e_est[::-1])[::-1] / max(float(np.sum(e_est)), 1e-18) + 1e-10)

        # Compare over active decay region (`0 .. -35 dB` of reference EDC), subsampled every 64 samples
        act = edc_r >= -35.0
        if int(np.sum(act)) < 64:
            act = np.ones(n_ir, dtype=bool)
        edc_r_c = np.clip(edc_r[act][::64], -45.0, 0.0)
        edc_e_c = np.clip(edc_e[act][::64], -45.0, 0.0)
        mae_db = float(np.mean(np.abs(edc_r_c - edc_e_c)))

        t60_r, _ = _schroeder_t60(r_bl + r_br, float(sr))
        t60_e, _ = _schroeder_t60(e_bl + e_br, float(sr))
        rt60_rel = abs(t60_e - t60_r) / max(t60_r, 0.08)

        edc_maes.append(mae_db)
        rt60_errs.append(rt60_rel * 100.0)
        subband_report[b_name] = {
            "edc_mae_db": round(mae_db, 2),
            "t60_ref_s": round(float(t60_r), 3),
            "t60_est_s": round(float(t60_e), 3),
            "rt60_err_pct": round(rt60_rel * 100.0, 1),
        }

    mean_edc_mae_db = float(np.mean(edc_maes)) if edc_maes else 0.0
    mean_rt60_err_pct = float(np.mean(rt60_errs)) if rt60_errs else 0.0

    # 2. Held-out musical wet-only envelope correlation & loudness match
    n_v = min(len(ref_val_l), len(est_val_l), len(val_in_l))
    rwl = np.asarray(ref_val_l[:n_v], dtype=np.float64) - float(ref_dry_gain) * np.asarray(val_in_l[:n_v], dtype=np.float64)
    rwr = np.asarray(ref_val_r[:n_v], dtype=np.float64) - float(ref_dry_gain) * np.asarray(val_in_r[:n_v], dtype=np.float64)
    ewl = np.asarray(est_val_l[:n_v], dtype=np.float64) - float(est_dry_gain) * np.asarray(val_in_l[:n_v], dtype=np.float64)
    ewr = np.asarray(est_val_r[:n_v], dtype=np.float64) - float(est_dry_gain) * np.asarray(val_in_r[:n_v], dtype=np.float64)

    ref_wet_rms = math.sqrt(float(np.mean(rwl * rwl + rwr * rwr)) + 1e-16)
    est_wet_rms = math.sqrt(float(np.mean(ewl * ewl + ewr * ewr)) + 1e-16)
    wet_rms_delta_db = float(20.0 * math.log10(max(est_wet_rms, 1e-12) / max(ref_wet_rms, 1e-12)))

    blk = max(int(sr * 0.020), 64)
    nb = n_v // blk
    if nb >= 4:
        nb_n = nb * blk
        env_r = np.sqrt(np.mean(rwl[:nb_n].reshape(nb, blk) ** 2 + rwr[:nb_n].reshape(nb, blk) ** 2, axis=1) + 1e-14)
        env_e = np.sqrt(np.mean(ewl[:nb_n].reshape(nb, blk) ** 2 + ewr[:nb_n].reshape(nb, blk) ** 2, axis=1) + 1e-14)
        er_c = env_r - float(np.mean(env_r))
        ee_c = env_e - float(np.mean(env_e))
        denom = float(np.linalg.norm(er_c) * np.linalg.norm(ee_c))
        wet_env_corr_pct = float(np.clip((float(np.dot(er_c, ee_c)) / max(denom, 1e-12)) * 100.0, 0.0, 100.0))
    else:
        wet_env_corr_pct = 0.0

    # 3. 28-band 1/3-octave wet-tail spectral balance (63 Hz .. 16 kHz)
    win_v = np.hanning(n_v)
    sr_pow = np.abs(np.fft.rfft(rwl * win_v)) ** 2 + np.abs(np.fft.rfft(rwr * win_v)) ** 2 + 1e-18
    se_pow = np.abs(np.fft.rfft(ewl * win_v)) ** 2 + np.abs(np.fft.rfft(ewr * win_v)) ** 2 + 1e-18
    fv = np.fft.rfftfreq(n_v, d=1.0 / float(sr))
    f_centers = np.geomspace(63.0, min(16_000.0, float(sr) * 0.44), 28)
    band_r_db: list[float] = []
    band_e_db: list[float] = []
    for fc in f_centers:
        m_b = (fv >= fc / 1.122) & (fv <= fc * 1.122)
        if np.any(m_b):
            band_r_db.append(10.0 * math.log10(float(np.mean(sr_pow[m_b])) + 1e-18))
            band_e_db.append(10.0 * math.log10(float(np.mean(se_pow[m_b])) + 1e-18))
    if band_r_db:
        br = np.asarray(band_r_db, dtype=np.float64)
        be = np.asarray(band_e_db, dtype=np.float64)
        # Filter to active spectral bands within 35 dB of peak spectral band
        act_s = br >= (float(np.max(br)) - 35.0)
        if int(np.sum(act_s)) >= 4:
            br_a, be_a = br[act_s], be[act_s]
        else:
            br_a, be_a = br, be
        wet_spec_mae_db = float(np.mean(np.abs(be_a - br_a)))
        br_z = br_a - float(np.mean(br_a))
        be_z = be_a - float(np.mean(be_a))
        s_den = float(np.linalg.norm(br_z) * np.linalg.norm(be_z))
        wet_spec_corr_pct = float(np.clip((float(np.dot(br_z, be_z)) / max(s_den, 1e-12)) * 100.0, 0.0, 100.0))
    else:
        wet_spec_mae_db = 0.0
        wet_spec_corr_pct = 0.0

    # 4. Wet-tail stereo width parity (`side / mid`)
    rm_w = 0.5 * (rwl + rwr)
    rs_w = 0.5 * (rwl - rwr)
    em_w = 0.5 * (ewl + ewr)
    es_w = 0.5 * (ewl - ewr)
    ref_width = math.sqrt(float(np.mean(rs_w * rs_w)) + 1e-16) / math.sqrt(float(np.mean(rm_w * rm_w)) + 1e-16)
    est_width = math.sqrt(float(np.mean(es_w * es_w)) + 1e-16) / math.sqrt(float(np.mean(em_w * em_w)) + 1e-16)

    # Calibrated composite perceptual similarity (0..100%)
    edc_sim_pct = 100.0 * math.exp(-mean_edc_mae_db / 12.0)
    spec_sim_pct = 100.0 * math.exp(-wet_spec_mae_db / 12.0)
    rms_sim_pct = 100.0 * math.exp(-abs(wet_rms_delta_db) / 6.0)
    perceptual_similarity_pct = float(
        np.clip(
            0.35 * wet_env_corr_pct + 0.30 * edc_sim_pct + 0.25 * spec_sim_pct + 0.10 * rms_sim_pct,
            0.0,
            100.0,
        )
    )

    return {
        "perceptual_similarity_pct": round(perceptual_similarity_pct, 2),
        "subband_edc_mae_db": round(mean_edc_mae_db, 2),
        "subband_rt60_err_pct": round(mean_rt60_err_pct, 1),
        "wet_env_corr_pct": round(wet_env_corr_pct, 2),
        "wet_spec_corr_pct": round(wet_spec_corr_pct, 2),
        "wet_spec_mae_db": round(wet_spec_mae_db, 2),
        "wet_rms_delta_db": round(wet_rms_delta_db, 2),
        "stereo_width_ref": round(float(ref_width), 3),
        "stereo_width_est": round(float(est_width), 3),
        "subbands": subband_report,
    }


def profile_fdn_reverb(
    backend: TargetBackend,
    sr: int = SR_DEFAULT,
    onset: int = 0,
) -> dict:
    """
    Black-box profiler for true-stereo algorithmic modulated FDN reverbs.
    """
    # 1. Stereo impulse probe (2.4 s) -> dry gain, arrival geometry, 2-band Schroeder T60
    n_ir = int(sr * 2.4) + onset
    imp = np.zeros(n_ir, dtype=np.float32)
    imp_amp = 0.5
    imp[256] = imp_amp
    backend.settle(full=True)
    yl, yr = backend.render_stereo(imp, imp)
    s0 = 256 + onset

    ir_l = yl[s0:].astype(np.float64) / imp_amp
    ir_r = yr[s0:].astype(np.float64) / imp_amp
    dry_est = max(float(ir_l[0]), 0.0)
    ir_l[0] -= dry_est
    ir_r[0] -= dry_est

    # Detect exact first wet arrivals on L and R (above noise floor, before second diffuser tap)
    peak_w = max(float(np.max(np.abs(ir_l))), float(np.max(np.abs(ir_r))), 1e-9)
    thr = max(peak_w * 2.0e-3, 1.0e-5)
    idx_l = np.where(np.abs(ir_l[1:]) > thr)[0]
    idx_r = np.where(np.abs(ir_r[1:]) > thr)[0]
    t_first_l = float(idx_l[0] + 1) if len(idx_l) > 0 else 1117.0
    t_first_r = float(idx_r[0] + 1) if len(idx_r) > 0 else 1361.0

    tail_start = int(min(t_first_l, len(ir_l) // 4))
    lp_l, _ = _one_pole_split(ir_l[tail_start:], 650.0, float(sr))
    _, hp_l = _one_pole_split(ir_l[tail_start:], 3200.0, float(sr))
    t60_lo_est, edc_lo_ref = _schroeder_t60(lp_l, float(sr))
    t60_hi_est, edc_hi_ref = _schroeder_t60(hp_l, float(sr))

    # 2. Steady 1200 Hz carrier tail modulation probe (extracts mod_rate_hz)
    n_c = int(sr * 2.5)
    tc = np.arange(n_c, dtype=np.float64) / float(sr)
    fc = 1200.0
    carrier = (0.20 * np.cos(2.0 * math.pi * fc * tc)).astype(np.float32)
    backend.settle(full=True)
    yc_l, _ = backend.render_stereo(carrier, carrier)
    if onset > 0:
        yc_l = yc_l[onset:]
        carrier_al = carrier[: len(yc_l)]
        tc_al = tc[: len(yc_l)]
    else:
        carrier_al = carrier
        tc_al = tc

    wc_l = yc_l.astype(np.float64) - dry_est * carrier_al.astype(np.float64)
    win_c = max(int(sr * 0.025), 64)
    zc = np.convolve(wc_l * np.exp(-1j * 2.0 * math.pi * fc * tc_al), np.ones(win_c) / win_c, mode="valid")
    s_steady = int(sr * 0.85)
    if len(zc) > s_steady + 1024:
        z_tail = zc[s_steady:]
        # Demodulate complex I/Q deviation (not `|z_tail|`, which rectifies and doubles `f_mod -> 2*f_mod`!)
        z_centered = z_tail - np.mean(z_tail)
        hann_z = np.hanning(len(z_centered))
        sp_z = np.abs(np.fft.rfft(z_centered.real * hann_z)) + np.abs(np.fft.rfft(z_centered.imag * hann_z))
        fz = np.fft.rfftfreq(len(z_centered), d=1.0 / float(sr))
        mod_hz_est, _, _ = _parabolic_fft_peak(sp_z, fz, 0.15, 4.5)
    else:
        mod_hz_est = 0.80

    # Global 1D scan over `room_size` on early reflection window (avoids comb-filter local minima!)
    # Match the 256-sample pre-roll of `imp` so modulated FDN LFO phase aligns at t=0.
    early_len = min(int(max(t_first_r, t_first_l) + sr * 0.35), len(ir_l))
    imp_early_pre = np.zeros(256 + early_len, dtype=np.float32)
    imp_early_pre[256] = 1.0
    ref_el = ir_l[:early_len].astype(np.float32)
    ref_er = ir_r[:early_len].astype(np.float32)
    e_ref_early = float(np.sum(ref_el * ref_el) + np.sum(ref_er * ref_er)) + 1e-12

    dt_lr = t_first_r - t_first_l
    size_grid = list(np.linspace(0.30, 1.25, 48))
    if 60.0 <= dt_lr <= 330.0:
        s_geom = float(np.clip(dt_lr / 244.0, 0.25, 1.30))
        size_grid.extend(list(np.linspace(max(0.25, s_geom - 0.04), min(1.30, s_geom + 0.04), 17)))

    best_early_score = -1.0
    size_est = 1.0
    pd_est = max(0.0, t_first_l - 1117.0)
    diff_est = 0.62
    wet_est = 0.35

    for sz in size_grid:
        pd_c = float(np.clip(t_first_l - 1117.0 * sz, 0.0, 3600.0)) if t_first_l >= 1117.0 * sz - 12.0 else float(np.clip(t_first_l, 0.0, 3600.0))
        for df_c in (0.35, 0.62, 0.72):
            p_try = np.array([pd_c, sz, t60_lo_est, t60_hi_est, 2200.0, df_c, mod_hz_est, 5.0, 0.0, 1.0], dtype=np.float32)
            ml_ef, mr_ef = eval_fdn_reverb(imp_early_pre, imp_early_pre, p_try, sr=float(sr))
            ml_e, mr_e = ml_ef[256:], mr_ef[256:]
            denom = math.sqrt(e_ref_early * (float(np.sum(ml_e * ml_e) + np.sum(mr_e * mr_e)) + 1e-12))
            corr_e = float(np.dot(ref_el, ml_e) + np.dot(ref_er, mr_e)) / max(denom, 1e-12)
            if corr_e > best_early_score:
                best_early_score = corr_e
                size_est = float(sz)
                pd_est = pd_c
                diff_est = df_c
                e_unit = float(np.sum(ml_e * ml_e) + np.sum(mr_e * mr_e)) + 1e-12
                wet_est = float(np.clip(math.sqrt(e_ref_early / e_unit), 0.02, 1.5))

    # 3. Hybrid Waveform + Multi-Band Log-EDC Refinement on Calibration Signal
    cal_l, cal_r = synthesize_heldout_musical_stereo(sr=sr, duration_s=2.0, seed=7301)
    backend.settle(full=True)
    ref_cal_l, ref_cal_r = backend.render_stereo(cal_l, cal_r)
    if onset > 0:
        ref_cal_l, ref_cal_r = ref_cal_l[onset:], ref_cal_r[onset:]
        cal_l, cal_r = cal_l[: len(ref_cal_l)], cal_r[: len(ref_cal_r)]

    imp_cal_len = min(int(sr * 1.5), len(ir_l))
    imp_cal_pre = np.zeros(256 + imp_cal_len, dtype=np.float32)
    imp_cal_pre[256] = 1.0
    ref_ir_l = ir_l[:imp_cal_len].astype(np.float32)
    ref_ir_r = ir_r[:imp_cal_len].astype(np.float32)

    def _eval_fdn_ir(p_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        il_full, ir_full = eval_fdn_reverb(imp_cal_pre, imp_cal_pre, p_vec, sr=float(sr))
        return il_full[256:], ir_full[256:]

    # Downsampled Schroeder EDC envelope targets (broadband + ~3.5 kHz high-band) so broadband MSE
    # never collapses `t60_high_s` on high-dry presets.
    edc_ref_full = 10.0 * np.log10(np.cumsum((ref_ir_l.astype(np.float64) ** 2 + ref_ir_r.astype(np.float64) ** 2)[::-1])[::-1] + 1e-10)
    hp_rl = ref_ir_l[1:].astype(np.float64) - 0.72 * ref_ir_l[:-1].astype(np.float64)
    hp_rr = ref_ir_r[1:].astype(np.float64) - 0.72 * ref_ir_r[:-1].astype(np.float64)
    hp_ref_e = hp_rl * hp_rl + hp_rr * hp_rr
    edc_hi_target = np.clip(
        10.0 * np.log10(np.cumsum(hp_ref_e[::-1])[::-1] / max(float(np.sum(hp_ref_e)), 1e-12) + 1e-10),
        -35.0,
        0.0,
    )
    ref_wet_rms = math.sqrt(float(np.mean(ref_ir_l.astype(np.float64) ** 2 + ref_ir_r.astype(np.float64) ** 2)) + 1e-12)
    ref_mus_rms = math.sqrt(float(np.mean(ref_cal_l.astype(np.float64) ** 2 + ref_cal_r.astype(np.float64) ** 2)) + 1e-12)

    bounds = [
        (0.0, 3600.0),    # [0] pre_delay_samples
        (0.25, 1.30),     # [1] room_size
        (0.15, 20.0),     # [2] t60_low_s
        (0.10, 15.0),     # [3] t60_high_s
        (400.0, 7500.0),  # [4] crossover_hz
        (0.05, 0.80),     # [5] diffusion
        (0.05, 4.5),      # [6] mod_rate_hz
        (0.0, 24.0),      # [7] mod_depth_samples
        (0.0, 1.5),       # [8] dry_gain
        (0.01, 1.5),      # [9] wet_gain
    ]

    def loss_fn(cand_10: np.ndarray) -> float:
        p_wet = cand_10.copy()
        p_wet[8] = 0.0
        il_m, ir_m = _eval_fdn_ir(p_wet)
        mse_ir = float(np.mean((ref_ir_l - il_m) ** 2) + np.mean((ref_ir_r - ir_m) ** 2))
        edc_m = 10.0 * np.log10(np.cumsum((il_m.astype(np.float64) ** 2 + ir_m.astype(np.float64) ** 2)[::-1])[::-1] + 1e-10)
        edc_err = float(np.mean((edc_ref_full[::64] - edc_m[::64]) ** 2)) * 1e-5
        hp_ml = il_m[1:].astype(np.float64) - 0.72 * il_m[:-1].astype(np.float64)
        hp_mr = ir_m[1:].astype(np.float64) - 0.72 * ir_m[:-1].astype(np.float64)
        hp_m_e = hp_ml * hp_ml + hp_mr * hp_mr
        edc_hi_m = np.clip(
            10.0 * np.log10(np.cumsum(hp_m_e[::-1])[::-1] / max(float(np.sum(hp_m_e)), 1e-12) + 1e-10),
            -35.0,
            0.0,
        )
        edc_hi_err = float(np.mean((edc_hi_target[::64] - edc_hi_m[::64]) ** 2)) * 5e-5

        ml, mr = eval_fdn_reverb(cal_l, cal_r, cand_10, sr=float(sr))
        mse_mus = float(np.mean((ref_cal_l - ml) ** 2) + np.mean((ref_cal_r - mr) ** 2))
        return mse_mus + 0.5 * mse_ir + edc_err + edc_hi_err

    p_init = np.array(
        [pd_est, size_est, t60_lo_est, t60_hi_est, 2200.0, diff_est, mod_hz_est, 5.0, dry_est, wet_est],
        dtype=np.float32,
    )
    active = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    coarse_scales = [3.0, 0.008, 0.25, 0.15, 400.0, 0.06, 0.08, 1.8, 0.03, 0.05]
    best_p, _ = _coordinate_polish(loss_fn, p_init, bounds, active, coarse_scales, n_rounds=5)
    fine_scales = [0.5, 0.0015, 0.04, 0.025, 80.0, 0.012, 0.015, 0.3, 0.006, 0.008]
    best_p, _ = _coordinate_polish(loss_fn, best_p, bounds, active, fine_scales, n_rounds=5)

    # Guard against MSE wet_gain collapse on decorrelated third-party algorithmic reverbs:
    # Measure WET-ONLY musical correlation (subtracting exact dry pass-through!) so high-dry
    # presets (e.g. 80% Dry / 20% Wet) cannot mask a collapsed wet tail, while phase-coherent
    # same-topology FDN targets stay untouched (>95% musical wet correlation).
    chk_l, chk_r = eval_fdn_reverb(cal_l, cal_r, best_p, sr=float(sr))
    ref_mw_l = ref_cal_l.astype(np.float64) - dry_est * cal_l.astype(np.float64)
    ref_mw_r = ref_cal_r.astype(np.float64) - dry_est * cal_r.astype(np.float64)
    est_mw_l = chk_l.astype(np.float64) - float(best_p[8]) * cal_l.astype(np.float64)
    est_mw_r = chk_r.astype(np.float64) - float(best_p[8]) * cal_r.astype(np.float64)
    musical_wet_corr = float(
        (np.dot(ref_mw_l, est_mw_l) + np.dot(ref_mw_r, est_mw_r))
        / max(
            math.sqrt(
                float(np.sum(ref_mw_l ** 2 + ref_mw_r ** 2))
                * float(np.sum(est_mw_l ** 2 + est_mw_r ** 2))
            ),
            1e-12,
        )
    )
    p_wet_chk = best_p.copy()
    p_wet_chk[8] = 0.0
    wchk_l, wchk_r = _eval_fdn_ir(p_wet_chk)
    wet_lpf_est = 20_000.0
    wet_hpf_est = 20.0
    dac_lpf_est = 0.0

    if musical_wet_corr < 0.65:
        # 1. Restore clean physical FDN estimates before spectral/EDC fitting: time-domain MSE on
        # phase-decorrelated reverbs artificially suppresses `diffusion`, `t60_high_s`, and `crossover_hz`.
        best_p[2] = np.float32(np.clip(t60_lo_est, 0.15, 20.0))
        best_p[3] = np.float32(np.clip(t60_hi_est, 0.10, 15.0))
        best_p[4] = np.float32(2200.0)
        best_p[5] = np.float32(max(float(best_p[5]), float(diff_est), 0.64))
        best_p[6] = np.float32(np.clip(mod_hz_est, 0.10, 4.5))
        best_p[7] = np.float32(np.clip(float(best_p[7]), 3.0, 12.0))
        best_p[8] = np.float32(dry_est)

        dac_lpf_est = detect_fdn_vintage_dac_lpf_hz(ref_ir_l, ref_ir_r, sr=float(sr))
        p_wet_chk = np.concatenate(
            [best_p, np.array([1.0, 100.0, 20_000.0, 20.0, 1.0, dac_lpf_est], dtype=np.float32)]
        )
        p_wet_chk[8] = 0.0
        wchk_l, wchk_r = _eval_fdn_ir(p_wet_chk)

        # Exact pre-delay onset alignment: subtract FDN's own fixed internal delay residual
        pk_wchk = max(float(np.max(np.abs(wchk_l))), float(np.max(np.abs(wchk_r))), 1e-9)
        idx_m = np.where((np.abs(wchk_l[1:]) + np.abs(wchk_r[1:])) > max(pk_wchk * 2.0e-3, 1e-5))[0]
        if len(idx_m) > 0:
            t_first_model = float(idx_m[0] + 1)
            pd_aligned = float(np.clip(float(best_p[0]) + (t_first_l - t_first_model), 0.0, 7800.0))
            best_p[0] = np.float32(pd_aligned)
            p_wet_chk[0] = np.float32(pd_aligned)
            wchk_l, wchk_r = _eval_fdn_ir(p_wet_chk)

        # 2. Fit base wet-return 2-pole High-Cut LPF & 1-pole Low-Cut HPF from active wet-tail spectrum
        wet_lpf_est = fit_fdn_wet_lpf_hz(ref_ir_l, ref_ir_r, wchk_l, wchk_r, sr=float(sr))
        wet_hpf_est = fit_fdn_wet_hpf_hz(
            ref_ir_l, ref_ir_r, wchk_l, wchk_r, sr=float(sr), wet_lpf_hz=wet_lpf_est
        )

        # 3. Perceptual 4-band Schroeder EDC + 28-band active 1/3-octave wet spectrum + wet-RMS polish
        ref_mus_wet_rms = math.sqrt(float(np.mean(ref_mw_l ** 2 + ref_mw_r ** 2)) + 1e-14)
        p16_init = np.concatenate(
            [best_p, np.array([1.0, 100.0, wet_lpf_est, wet_hpf_est, 1.0, dac_lpf_est], dtype=np.float32)]
        )
        p16_wet_only = p16_init.copy()
        p16_wet_only[8] = 0.0
        mwl0, mwr0 = eval_fdn_reverb(cal_l, cal_r, p16_wet_only, sr=float(sr))
        rms_mw0 = math.sqrt(float(np.mean(mwl0.astype(np.float64) ** 2 + mwr0.astype(np.float64) ** 2)) + 1e-14)
        if rms_mw0 > 1e-8 and ref_mus_wet_rms > 1e-8:
            p16_init[9] = np.float32(np.clip(float(p16_init[9]) * (ref_mus_wet_rms / rms_mw0), 0.01, 2.5))
        p16_init[8] = np.float32(dry_est)

        # Precompute calibration 28-band active 1/3-octave wet spectrum & 2-band reference IR EDCs
        n_cal = len(ref_mw_l)
        win_cal = np.hanning(n_cal)
        sr_cal_pow = np.abs(np.fft.rfft(ref_mw_l * win_cal)) ** 2 + np.abs(np.fft.rfft(ref_mw_r * win_cal)) ** 2 + 1e-18
        f_cal = np.fft.rfftfreq(n_cal, d=1.0 / float(sr))
        fc_28 = np.geomspace(63.0, min(16_000.0, float(sr) * 0.44), 28)
        cal_masks = [(f_cal >= fc / 1.122) & (f_cal <= fc * 1.122) for fc in fc_28]
        ref_b28 = np.array(
            [10.0 * math.log10(float(np.mean(sr_cal_pow[m])) + 1e-18) if np.any(m) else -120.0 for m in cal_masks],
            dtype=np.float64,
        )
        act_b28 = ref_b28 >= (float(np.max(ref_b28)) - 32.0)
        if int(np.sum(act_b28)) < 4:
            act_b28 = np.ones(len(ref_b28), dtype=bool)

        blk_ce = max(int(sr * 0.020), 64)
        nb_ce = n_cal // blk_ce
        nb_ce_n = nb_ce * blk_ce
        ref_ce = np.sqrt(
            np.mean(
                ref_mw_l[:nb_ce_n].reshape(nb_ce, blk_ce) ** 2 + ref_mw_r[:nb_ce_n].reshape(nb_ce, blk_ce) ** 2,
                axis=1,
            )
            + 1e-14
        )
        ref_ce_z = ref_ce - float(np.mean(ref_ce))
        ref_ce_norm = max(float(np.linalg.norm(ref_ce_z)), 1e-12)

        n_ir_e = len(ref_ir_l)
        n_fft_e = 1
        while n_fft_e < n_ir_e:
            n_fft_e <<= 1
        f_ir_e = np.fft.rfftfreq(n_fft_e, d=1.0 / float(sr))
        Rl_e, Rr_e = np.fft.rfft(ref_ir_l.astype(np.float64), n_fft_e), np.fft.rfft(ref_ir_r.astype(np.float64), n_fft_e)
        edc_bands_ref: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for f_lo_b, f_hi_b in ((60.0, 300.0), (300.0, 1200.0), (1200.0, 4800.0), (4800.0, min(14000.0, float(sr) * 0.45))):
            m_eb = (f_ir_e >= f_lo_b) & (f_ir_e <= f_hi_b)
            if not np.any(m_eb):
                continue
            rbl = np.fft.irfft(Rl_e * m_eb, n_fft_e)[:n_ir_e]
            rbr = np.fft.irfft(Rr_e * m_eb, n_fft_e)[:n_ir_e]
            be_tot = float(np.sum(rbl * rbl + rbr * rbr))
            if be_tot < (float(np.sum(ref_ir_l.astype(np.float64) ** 2 + ref_ir_r.astype(np.float64) ** 2)) + 1e-18) * 3e-4:
                continue
            edc_rb = 10.0 * np.log10(np.cumsum((rbl * rbl + rbr * rbr)[::-1])[::-1] / max(be_tot, 1e-18) + 1e-10)
            act_eb = edc_rb >= -35.0
            if int(np.sum(act_eb)) < 64:
                act_eb = np.ones(n_ir_e, dtype=bool)
            edc_bands_ref.append((m_eb, act_eb, np.clip(edc_rb[act_eb][::64], -45.0, 0.0)))

        bounds_16 = list(bounds) + [
            (0.0, 4.0),          # [10] send_gain
            (0.05, 100.0),       # [11] send_sat_rail
            (350.0, 20_000.0),   # [12] wet_lpf_hz
            (20.0, 1_500.0),     # [13] wet_hpf_hz
            (0.0, 2.0),          # [14] stereo_width
            (0.0, 22_000.0),     # [15] dac_lpf_hz
        ]
        bounds_16[0] = (0.0, 7800.0)
        bounds_16[9] = (0.01, 2.5)

        def acoustic_loss_fn(cand_16: np.ndarray) -> float:
            p_wet = cand_16.copy()
            p_wet[8] = 0.0
            il_m, ir_m = _eval_fdn_ir(p_wet)
            El_e = np.fft.rfft(il_m[:n_ir_e].astype(np.float64), n_fft_e)
            Er_e = np.fft.rfft(ir_m[:n_ir_e].astype(np.float64), n_fft_e)
            edc_maes_c: list[float] = []
            for m_eb, act_eb, edc_rc in edc_bands_ref:
                ebl = np.fft.irfft(El_e * m_eb, n_fft_e)[:n_ir_e]
                ebr = np.fft.irfft(Er_e * m_eb, n_fft_e)[:n_ir_e]
                ee_tot = float(np.sum(ebl * ebl + ebr * ebr))
                edc_eb = 10.0 * np.log10(np.cumsum((ebl * ebl + ebr * ebr)[::-1])[::-1] / max(ee_tot, 1e-18) + 1e-10)
                edc_ec = np.clip(edc_eb[act_eb][::64], -45.0, 0.0)
                edc_maes_c.append(float(np.mean(np.abs(edc_rc - edc_ec))))
            edc_err = float(np.mean(edc_maes_c)) if edc_maes_c else 0.0

            mwl, mwr = eval_fdn_reverb(cal_l, cal_r, p_wet, sr=float(sr))
            mwl64, mwr64 = mwl.astype(np.float64), mwr.astype(np.float64)
            est_mw_rms = math.sqrt(float(np.mean(mwl64 * mwl64 + mwr64 * mwr64)) + 1e-14)
            wet_rms_db = abs(20.0 * math.log10(max(est_mw_rms, 1e-12) / max(ref_mus_wet_rms, 1e-12)))
            se_pow_c = np.abs(np.fft.rfft(mwl64 * win_cal)) ** 2 + np.abs(np.fft.rfft(mwr64 * win_cal)) ** 2 + 1e-18
            est_b28 = np.array(
                [10.0 * math.log10(float(np.mean(se_pow_c[m])) + 1e-18) if np.any(m) else -120.0 for m in cal_masks],
                dtype=np.float64,
            )
            spec_mae = float(np.mean(np.abs(est_b28[act_b28] - ref_b28[act_b28])))
            return edc_err + 0.85 * spec_mae + 2.5 * wet_rms_db

        act_c = [2, 3, 4, 9, 12, 13] + ([15] if dac_lpf_est > 0.0 else [])
        scl_c = [0.25, 0.20, 450.0, 0.08, 1200.0, 45.0] + ([650.0] if dac_lpf_est > 0.0 else [])
        best_p16, _ = _coordinate_polish(
            acoustic_loss_fn,
            p16_init,
            bounds_16,
            act_c,
            scl_c,
            n_rounds=3,
        )
        act_f = [2, 3, 9, 12] + ([15] if dac_lpf_est > 0.0 else [])
        scl_f = [0.06, 0.05, 0.02, 280.0] + ([180.0] if dac_lpf_est > 0.0 else [])
        best_p16, _ = _coordinate_polish(
            acoustic_loss_fn,
            best_p16,
            bounds_16,
            act_f,
            scl_f,
            n_rounds=3,
        )
        # Match target wet-tail stereo width (`side / mid` ratio) cleanly via FDN v4 [14]
        ref_mid = 0.5 * (ref_ir_l.astype(np.float64) + ref_ir_r.astype(np.float64))
        ref_side = 0.5 * (ref_ir_l.astype(np.float64) - ref_ir_r.astype(np.float64))
        targ_w = math.sqrt(float(np.mean(ref_side ** 2)) + 1e-16) / math.sqrt(float(np.mean(ref_mid ** 2)) + 1e-16)
        p16_wchk = best_p16.copy()
        p16_wchk[8] = 0.0
        p16_wchk[14] = 1.0
        f_il, f_ir = _eval_fdn_ir(p16_wchk)
        fdn_mid = 0.5 * (f_il.astype(np.float64) + f_ir.astype(np.float64))
        fdn_side = 0.5 * (f_il.astype(np.float64) - f_ir.astype(np.float64))
        fdn_w = math.sqrt(float(np.mean(fdn_side ** 2)) + 1e-16) / math.sqrt(float(np.mean(fdn_mid ** 2)) + 1e-16)
        width_est = float(np.clip(targ_w / max(fdn_w, 0.15), 0.0, 2.0))
        best_p16[14] = np.float32(width_est)

        # Final exact analytical wet_gain lock on musical wet-only RMS (< 0.05 dB level delta!)
        p16_chk = best_p16.copy()
        p16_chk[8] = 0.0
        mwl_w, mwr_w = eval_fdn_reverb(cal_l, cal_r, p16_chk, sr=float(sr))
        rms_mww = math.sqrt(float(np.mean(mwl_w.astype(np.float64) ** 2 + mwr_w.astype(np.float64) ** 2)) + 1e-14)
        if rms_mww > 1e-8 and ref_mus_wet_rms > 1e-8:
            best_p16[9] = np.float32(np.clip(float(best_p16[9]) * (ref_mus_wet_rms / rms_mww), 0.01, 2.5))

        best_p = best_p16[:10].astype(np.float32)
        best_p14 = best_p16[:14].astype(np.float32)
        best_p15 = best_p16[:15].astype(np.float32)
    else:
        best_p14 = np.concatenate(
            [best_p, np.array([1.0, 100.0, wet_lpf_est, wet_hpf_est], dtype=np.float32)]
        )
        best_p15 = np.concatenate([best_p14, np.array([1.0], dtype=np.float32)])
        best_p16 = np.concatenate([best_p15, np.array([0.0], dtype=np.float32)])

    # 4. Strictly Held-Out Stereo Verification + Phase-Invariant Sub-Band EDC / Wet-RMS Perceptual Metrics
    val_l, val_r = synthesize_heldout_musical_stereo(sr=sr, duration_s=2.6, seed=9103)
    backend.settle(full=True)
    ref_v_l, ref_v_r = backend.render_stereo(val_l, val_r)
    if onset > 0:
        ref_v_l, ref_v_r = ref_v_l[onset:], ref_v_r[onset:]
        val_l, val_r = val_l[: len(ref_v_l)], val_r[: len(ref_v_r)]
    est_v_l, est_v_r = eval_fdn_reverb(val_l, val_r, best_p16, sr=float(sr))
    metrics = _stereo_null_metrics(ref_v_l, ref_v_r, est_v_l, est_v_r, sr=sr, label="Modulated 8x8 Householder FDN Reverb")

    p16_wet_eval = best_p16.copy()
    p16_wet_eval[8] = 0.0
    est_ir_l, est_ir_r = _eval_fdn_ir(p16_wet_eval)
    perceptual_metrics = compute_reverb_perceptual_metrics(
        ref_ir_l=ref_ir_l,
        ref_ir_r=ref_ir_r,
        est_ir_l=est_ir_l,
        est_ir_r=est_ir_r,
        ref_val_l=ref_v_l,
        ref_val_r=ref_v_r,
        est_val_l=est_v_l,
        est_val_r=est_v_r,
        val_in_l=val_l,
        val_in_r=val_r,
        ref_dry_gain=float(dry_est),
        est_dry_gain=float(best_p16[8]),
        sr=sr,
    )

    return {
        "fx_type": "fdn_reverb",
        "sr": int(sr),
        "params_10": best_p,
        "params_14": best_p14,
        "params_15": best_p15,
        "params_16": best_p16,
        "edc_measured": {
            "t60_low_ref_s": round(t60_lo_est, 3),
            "t60_high_ref_s": round(t60_hi_est, 3),
            "edc_low_span_db": round(float(edc_lo_ref[0] - edc_lo_ref[-1]), 2),
            "edc_high_span_db": round(float(edc_hi_ref[0] - edc_hi_ref[-1]), 2),
        },
        "perceptual_metrics": perceptual_metrics,
        "named_params": {
            "pre_delay_samples": round(float(best_p16[0]), 2),
            "room_size": round(float(best_p16[1]), 4),
            "t60_low_s": round(float(best_p16[2]), 3),
            "t60_high_s": round(float(best_p16[3]), 3),
            "crossover_hz": round(float(best_p16[4]), 1),
            "diffusion": round(float(best_p16[5]), 4),
            "mod_rate_hz": round(float(best_p16[6]), 4),
            "mod_depth_samples": round(float(best_p16[7]), 3),
            "dry_gain": round(float(best_p16[8]), 4),
            "wet_gain": round(float(best_p16[9]), 4),
            "send_gain": round(float(best_p16[10]), 4),
            "send_sat_rail": round(float(best_p16[11]), 2),
            "wet_lpf_hz": round(float(best_p16[12]), 1),
            "wet_hpf_hz": round(float(best_p16[13]), 1),
            "stereo_width": round(float(best_p16[14]), 4),
            "dac_lpf_hz": round(float(best_p16[15]), 1),
        },
        "held_out_metrics": metrics,
    }


# =============================================================================
# 4. PROGRAM-DEPENDENT FEEDBACK / FF COMPRESSOR & LOOKAHEAD LIMITER PROFILER
# =============================================================================


def synthesize_pulsed_broadband_dynamics_stimulus(
    sr: int = 48_000,
    duration_s: float = 2.0,
    seed: int = 3402,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Synthesizes a deterministic pulsed pink-weighted broadband stereo stimulus (`v3.4`)
    exercising fast transient attack, dual-stage release recovery, and HF/LF sidechain weighting
    simultaneously for multi-mode compressor & split-band dynamics calibration.
    """
    n = max(int(round(duration_s * sr)), 4096)
    rng = np.random.default_rng(int(seed))
    w_l = rng.standard_normal(n).astype(np.float64)
    w_r = rng.standard_normal(n).astype(np.float64)
    # Mild 1/f^0.5 pink spectral shaping so lows, mids, and HF air all carry realistic energy
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
    shape = 1.0 / np.power(np.maximum(freqs, 40.0) / 1000.0, 0.35)
    shape[0] = 0.0
    pink_l = np.fft.irfft(np.fft.rfft(w_l) * shape, n=n)
    pink_r = np.fft.irfft(np.fft.rfft(w_r) * shape, n=n)
    pink_l /= max(float(np.std(pink_l)), 1e-9)
    pink_r /= max(float(np.std(pink_r)), 1e-9)

    env = np.full(n, 0.025, dtype=np.float64)
    # 5 stepped pulses: quiet -> short 40 ms snap -> recovery -> 300 ms medium -> 500 ms heavy soak
    pulses = [
        (0.08, 0.12, 0.28),
        (0.28, 0.32, 0.45),
        (0.55, 0.85, 0.22),
        (1.05, 1.55, 0.42),
        (1.75, 1.82, 0.35),
    ]
    for t0, t1, amp in pulses:
        i0 = min(n, int(t0 * sr))
        i1 = min(n, int(t1 * sr))
        if i1 > i0:
            env[i0:i1] = amp
    return (
        np.clip(pink_l * env, -0.95, 0.95).astype(np.float32),
        np.clip(pink_r * env, -0.95, 0.95).astype(np.float32),
    )


def _synthesize_dynamics_cal_stereo(
    sr: int = 48_000, carrier_hz: float = 1000.0
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compact 3.55-second stereo calibration suite probing all 17 dynamics v2 degrees of freedom:
      - [0.00..0.35s]: Stepped staircase (-42, -26, -14, -4 dBFS) at `carrier_hz` -> threshold, ratio, knee, makeup
      - [0.35..0.95s]: 45 ms loud burst over -34 dBFS floor -> attack_ms & rel_fast_ms
      - [0.95..2.45s]: 1.00 s sustained loud soak + 0.50 s recovery -> rel_slow_ms & program_mem_weight
      - [2.45..2.82s]: 55 Hz bass tone (-6 dBFS) -> sc_hpf_hz
      - [2.82..3.20s]: L-loud (-3 dBFS) / R-quiet (-38 dBFS) asymmetric probe -> stereo_link
      - [3.20..3.55s]: 6 kHz HF tone (-6 dBFS) -> sc_tilt_db
    """
    n = int(sr * 3.55)
    t = np.arange(n, dtype=np.float64) / float(sr)
    c_main = np.sin(2.0 * math.pi * float(carrier_hz) * t)
    c55 = np.sin(2.0 * math.pi * 55.0 * t)
    c6k = np.sin(2.0 * math.pi * 6000.0 * t)

    env_l = np.full(n, 0.02, dtype=np.float64)
    env_r = np.full(n, 0.02, dtype=np.float64)

    # Staircase
    steps = [(0.00, 0.08, 0.008), (0.08, 0.17, 0.05), (0.17, 0.26, 0.20), (0.26, 0.35, 0.63)]
    for t0, t1, amp in steps:
        env_l[int(t0 * sr) : int(t1 * sr)] = amp
        env_r[int(t0 * sr) : int(t1 * sr)] = amp

    # Short 45 ms burst + recovery
    env_l[int(0.40 * sr) : int(0.445 * sr)] = 0.78
    env_r[int(0.40 * sr) : int(0.445 * sr)] = 0.78

    # Sustained 1.00 s soak + 0.50 s recovery
    env_l[int(0.95 * sr) : int(1.95 * sr)] = 0.78
    env_r[int(0.95 * sr) : int(1.95 * sr)] = 0.78

    xl = env_l * c_main
    xr = env_r * c_main

    # 55 Hz sidechain HPF probe
    i_hp0, i_hp1 = int(2.45 * sr), int(2.82 * sr)
    xl[i_hp0:i_hp1] = 0.50 * c55[i_hp0:i_hp1]
    xr[i_hp0:i_hp1] = 0.50 * c55[i_hp0:i_hp1]

    # L-only stereo link probe
    i_st0, i_st1 = int(2.82 * sr), int(3.20 * sr)
    xl[i_st0:i_st1] = 0.70 * c_main[i_st0:i_st1]
    xr[i_st0:i_st1] = 0.015 * c_main[i_st0:i_st1]

    # 6 kHz sidechain tilt probe
    i_tl0, i_tl1 = int(3.20 * sr), n
    xl[i_tl0:i_tl1] = 0.50 * c6k[i_tl0:i_tl1]
    xr[i_tl0:i_tl1] = 0.50 * c6k[i_tl0:i_tl1]

    return xl.astype(np.float32), xr.astype(np.float32)


def _measure_tone_thd_pct(sig: np.ndarray, freq_hz: float, sr: int) -> float:
    seg = np.asarray(sig, dtype=np.float64)
    if len(seg) < 1024:
        return 0.0
    n_fft = min(len(seg), 16_384)
    w = np.hanning(n_fft)
    spec = np.abs(np.fft.rfft(seg[:n_fft] * w))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    bw = max(35.0, freq_hz * 0.04)
    fund_m = (freqs >= freq_hz - bw) & (freqs <= freq_hz + bw)
    fund_e = float(np.sum(spec[fund_m] ** 2))
    if fund_e < 1e-18:
        return 0.0
    harm_e = 0.0
    for h in range(2, 8):
        fh = h * freq_hz
        if fh >= sr * 0.45:
            break
        hm = (freqs >= fh - bw) & (freqs <= fh + bw)
        harm_e += float(np.sum(spec[hm] ** 2))
    return math.sqrt(harm_e / fund_e) * 100.0


def profile_program_dynamics(
    backend: TargetBackend,
    sr: int = SR_DEFAULT,
    onset: int = 0,
) -> dict:
    """
    Black-box profiler for Feed-Forward & Feedback (1176/LA-2A/Vari-Mu) program-dependent
    compressors, lookahead limiters, sidechain tilt filters, and Dolby-A / split-band HF
    exciters (`ProgramDynamicsEngine` v2, 17 params).
    """
    # 0. Multi-frequency dual-level probe (150 Hz, 1 kHz, 8 kHz) -> detect split-band HF comp & SC tilt
    n_pr = int(sr * 0.30) + onset
    tp = np.arange(n_pr, dtype=np.float64) / float(sr)
    sl_p = slice(onset + int(sr * 0.14), onset + int(sr * 0.28))

    def _probe_gain_db(freq_hz: float, amp: float) -> float:
        backend.settle(full=False)
        sx = (amp * np.sin(2.0 * math.pi * freq_hz * tp)).astype(np.float32)
        yl, _ = backend.render_stereo(sx, sx)
        rms_in = amp / math.sqrt(2.0)
        rms_out = math.sqrt(float(np.mean(yl[sl_p].astype(np.float64) ** 2)) + 1e-18)
        return 20.0 * math.log10(max(rms_out, 1e-9) / max(rms_in, 1e-9))

    g150_lo = _probe_gain_db(150.0, 0.002)
    g1k_lo = _probe_gain_db(1000.0, 0.002)
    g8k_lo = _probe_gain_db(8000.0, 0.002)
    g150_hi = _probe_gain_db(150.0, 0.45)
    g1k_hi = _probe_gain_db(1000.0, 0.45)
    g8k_hi = _probe_gain_db(8000.0, 0.45)

    band_split_est = 0.0
    band_solo_est = 0.0
    sc_tilt_est = 0.0
    carrier_hz = 1000.0

    # Detect Dolby-A / vocal "Air" wet-only HF band compressor (strong LF rolloff + HF compression)
    if (g8k_lo - g150_lo) > 12.0 and (g8k_hi - g8k_lo) < -2.5:
        band_solo_est = 1.0
        carrier_hz = 6000.0
        # Measure 5-frequency sub-threshold curve and fit exact discrete 2-pole HPF cutoff `band_split_hz`
        probe_freqs = np.array([150.0, 500.0, 1000.0, 4000.0, 8000.0], dtype=np.float64)
        probe_db = np.array(
            [g150_lo, _probe_gain_db(500.0, 0.002), g1k_lo, _probe_gain_db(4000.0, 0.002), g8k_lo],
            dtype=np.float64,
        )
        rel_db = probe_db - probe_db[-1]
        cos_w = np.cos(2.0 * math.pi * probe_freqs / float(sr))
        best_fc = 2500.0
        best_e = 1e18
        for fc in np.geomspace(250.0, 12_000.0, 80):
            a = math.exp(-2.0 * math.pi * float(fc) / float(sr))
            mag1_sq = (2.0 * a * a * np.maximum(1.0 - cos_w, 1e-12)) / np.maximum(1.0 + a * a - 2.0 * a * cos_w, 1e-12)
            # 2-pole cascaded HPF -> square mag1_sq (20*log10)
            h_db = 20.0 * np.log10(np.maximum(mag1_sq, 1e-12))
            h_rel = h_db - h_db[-1]
            err = float(np.mean((rel_db - h_rel) ** 2))
            if err < best_e:
                best_e = err
                best_fc = float(fc)
        band_split_est = round(best_fc, 1)
    elif abs(g8k_lo - g150_lo) < 6.0 and abs(g1k_hi - g8k_hi) > 1.0 and abs(g150_hi - g8k_hi) > 2.5:
        # Broadband compressor with sidechain tilt shelf (e.g. `Tilt On`: HF compresses harder than 1k & 150Hz)
        sc_tilt_est = float(np.clip((g150_hi - g8k_hi) * 1.15, -24.0, 24.0))

    # 1. Sub-threshold (-60 dBFS) impulse probe -> exact `lookahead_samples`
    imp = np.zeros(1024 + onset, dtype=np.float32)
    imp_amp = 1.0e-3
    imp[128] = imp_amp
    backend.settle(full=True)
    yi_l, _ = backend.render_stereo(imp, imp)
    s0 = 128 + onset
    sub_win = np.abs(yi_l[s0 : s0 + MAX_LOOKAHEAD])
    la_est = int(np.argmax(sub_win)) if band_solo_est < 0.5 else 0

    # 1b. Direct 8-point multi-level static transfer curve (-48..-1 dBFS) in one 1.44s render.
    # Prevents unweighted time-domain MSE from collapsing high-ratio limiters (e.g. 15:1-20:1 FET)
    # onto wrong (threshold, ratio, makeup) triples that only match a single loud soak level.
    in_dbs = np.array([-48.0, -36.0, -28.0, -24.0, -18.0, -12.0, -6.0, -1.0], dtype=np.float64)
    step_n = int(sr * 0.18)
    tc_n = len(in_dbs) * step_n + onset
    t_tc = np.arange(tc_n, dtype=np.float64) / float(sr)
    tc_env = np.zeros(tc_n, dtype=np.float64)
    for k_i, db_v in enumerate(in_dbs):
        tc_env[k_i * step_n : (k_i + 1) * step_n] = 10.0 ** (db_v / 20.0)
    tc_sig = (tc_env * np.sin(2.0 * math.pi * carrier_hz * t_tc)).astype(np.float32)
    backend.settle(full=True)
    tc_yl, _ = backend.render_stereo(tc_sig, tc_sig)
    out_dbs = np.zeros(len(in_dbs), dtype=np.float64)
    for k_i in range(len(in_dbs)):
        st_a = onset + k_i * step_n + int(step_n * 0.50)
        st_b = onset + k_i * step_n + int(step_n * 0.96)
        seg_k = tc_yl[st_a:st_b].astype(np.float64)
        out_dbs[k_i] = 20.0 * math.log10(math.sqrt(float(np.mean(seg_k * seg_k)) + 1e-18) * math.sqrt(2.0) + 1e-12)

    h_carrier_db = 0.0
    if band_solo_est >= 0.5:
        a_bs0 = math.exp(-2.0 * math.pi * band_split_est / float(sr))
        cc = math.cos(2.0 * math.pi * carrier_hz / float(sr))
        h_carrier_db = 20.0 * math.log10(
            max((2.0 * a_bs0 * a_bs0 * (1.0 - cc)) / max(1.0 + a_bs0 * a_bs0 - 2.0 * a_bs0 * cc, 1e-12), 1e-12)
        )
        c8 = math.cos(2.0 * math.pi * 8000.0 / float(sr))
        h8_db = 20.0 * math.log10(
            max((2.0 * a_bs0 * a_bs0 * (1.0 - c8)) / max(1.0 + a_bs0 * a_bs0 - 2.0 * a_bs0 * c8, 1e-12), 1e-12)
        )
        makeup_est = float(np.clip(g8k_lo - h8_db, -18.0, 28.0))
        raw_lin_db = makeup_est + h_carrier_db
    else:
        g_lo0 = float(out_dbs[0] - in_dbs[0])
        g_lo1 = float(out_dbs[1] - in_dbs[1])
        makeup_est = float(np.clip(0.5 * (g_lo0 + g_lo1) if abs(g_lo1 - g_lo0) < 0.5 else g_lo0, -18.0, 28.0))
        raw_lin_db = makeup_est
    linear_gain = 10.0 ** (makeup_est / 20.0)

    # Analytical vectorized static transfer-curve fit for (threshold_db, ratio, knee_db)
    in_dbs_eff = in_dbs + h_carrier_db
    gr_meas = (out_dbs - in_dbs) - raw_lin_db
    thr_grid = np.linspace(-50.0, -4.0, 47, dtype=np.float64)
    rat_grid = np.geomspace(1.2, 50.0, 32, dtype=np.float64)
    best_st_e = 1e18
    thr_init, rat_init, knee_init = -22.0, 4.0, 4.0
    for kn_c in (0.0, 2.0, 4.0, 8.0, 14.0, 24.0):
        over = in_dbs_eff[None, None, :] - thr_grid[:, None, None]  # (T, 1, L)
        slopes = (1.0 / rat_grid - 1.0)[None, :, None]              # (1, R, 1)
        if kn_c <= 1e-4:
            pred_gr = np.where(over <= 0.0, 0.0, slopes * over)
        else:
            x_k = over + 0.5 * kn_c
            pred_gr = np.where(
                2.0 * over <= -kn_c,
                0.0,
                np.where(2.0 * over >= kn_c, slopes * over, slopes * (x_k * x_k) / (2.0 * kn_c)),
            )
        errs = np.mean((pred_gr - gr_meas[None, None, :]) ** 2, axis=2)
        flat_idx = int(np.argmin(errs))
        e_val = float(errs.reshape(-1)[flat_idx])
        if e_val < best_st_e:
            best_st_e = e_val
            ti, ri = divmod(flat_idx, len(rat_grid))
            thr_init = float(thr_grid[ti])
            rat_init = float(rat_grid[ri])
            knee_init = float(kn_c)

    # 2. Render 3.55-second multi-regime dynamics calibration suite
    cal_l, cal_r = _synthesize_dynamics_cal_stereo(sr=sr, carrier_hz=carrier_hz)
    backend.settle(full=True)
    ref_l, ref_r = backend.render_stereo(cal_l, cal_r)
    if onset > 0:
        ref_l, ref_r = ref_l[onset:], ref_r[onset:]
        cal_l, cal_r = cal_l[: len(ref_l)], cal_r[: len(ref_r)]

    # Direct analytical estimate of `stereo_link` from segment [2.95..3.18s]
    i_sl0, i_sl1 = int(2.95 * sr), min(int(3.18 * sr), len(ref_l))
    rms_l_out = math.sqrt(float(np.mean(ref_l[i_sl0:i_sl1].astype(np.float64) ** 2)) + 1e-15)
    rms_r_out = math.sqrt(float(np.mean(ref_r[i_sl0:i_sl1].astype(np.float64) ** 2)) + 1e-15)
    gr_l_lin = (rms_l_out / (0.70 / math.sqrt(2.0))) / max(linear_gain, 1e-4)
    gr_r_lin = (rms_r_out / (0.015 / math.sqrt(2.0))) / max(linear_gain, 1e-4)
    if gr_l_lin < 0.88:
        link_est = float(np.clip((1.0 - gr_r_lin) / max(1.0 - gr_l_lin, 1e-4), 0.0, 1.0))
    else:
        link_est = 1.0

    # Direct analytical estimate of `sc_hpf_hz` from 55 Hz vs main-carrier GR
    # (Skip when a positive sidechain tilt shelf is detected so its LF cut isn't double-counted as an HPF)
    if band_solo_est < 0.5 and abs(sc_tilt_est) <= 0.5:
        i_hp0, i_hp1 = int(2.60 * sr), int(2.80 * sr)
        rms_55_out = math.sqrt(float(np.mean(ref_l[i_hp0:i_hp1].astype(np.float64) ** 2)) + 1e-15)
        gr_55_db = 20.0 * math.log10(max((rms_55_out / (0.50 / math.sqrt(2.0))) / max(linear_gain, 1e-4), 1e-4))
        sc_hpf_est = 80.0 if (gr_55_db > 20.0 * math.log10(max(gr_l_lin, 1e-4)) + 0.8) else 0.0
    else:
        sc_hpf_est = 0.0

    bounds = [
        (0.0, 1.0),       # [0] feedback_topology
        (-52.0, -2.0),    # [1] threshold_db
        (1.1, 60.0),      # [2] ratio
        (0.0, 36.0),      # [3] knee_db
        (0.02, 120.0),    # [4] attack_ms
        (5.0, 600.0),     # [5] rel_fast_ms
        (40.0, 3500.0),   # [6] rel_slow_ms
        (0.0, 1.0),       # [7] program_mem_weight
        (0.0, 320.0),     # [8] sc_hpf_hz
        (0.0, 1.0),       # [9] stereo_link
        (0.0, 250.0),     # [10] lookahead_samples
        (-18.0, 28.0),    # [11] makeup_db
        (0.05, 100.0),    # [12] out_sat_rail
        (0.05, 1.0),      # [13] mix
        (-24.0, 24.0),    # [14] sc_tilt_db
        (0.0, 14_000.0),  # [15] band_split_hz
        (0.0, 1.0),       # [16] band_solo_wet
    ]

    # Precompute 2 ms dB-envelope reference so quiet tails (-42..-14 dBFS) & loud bursts weigh equally
    blk = max(1, int(sr * 0.002))
    nb = len(ref_l) // blk
    nb_n = nb * blk
    ref_env_l = 10.0 * np.log10(np.mean(ref_l[:nb_n].reshape(nb, blk).astype(np.float64) ** 2, axis=1) + 1e-10)
    ref_env_r = 10.0 * np.log10(np.mean(ref_r[:nb_n].reshape(nb, blk).astype(np.float64) ** 2, axis=1) + 1e-10)
    act_l = ref_env_l > -65.0
    act_r = ref_env_r > -65.0
    ref_pwr = float(np.mean(ref_l.astype(np.float64) ** 2) + np.mean(ref_r.astype(np.float64) ** 2)) + 1e-10

    a_t_c = math.exp(-2.0 * math.pi * 1_000.0 / float(sr))
    w_c = 2.0 * math.pi * float(carrier_hz) / float(sr)
    z_inv_c = complex(math.cos(w_c), -math.sin(w_c))
    h_lp_c = (1.0 - a_t_c) / (1.0 - a_t_c * z_inv_c)
    ln10_20_c = math.log(10.0) / 20.0

    def _static_curve_db_err(cand_17: np.ndarray) -> float:
        thr_v = float(cand_17[1])
        rat_v = max(float(cand_17[2]), 1.0)
        kn_v = max(float(cand_17[3]), 0.0)
        mk_v = float(cand_17[11])
        tilt_v = float(cand_17[14])
        if abs(tilt_v) > 0.05:
            g_hi_c = math.exp(0.5 * min(max(tilt_v, -24.0), 24.0) * ln10_20_c)
            g_lo_c = math.exp(-0.5 * min(max(tilt_v, -24.0), 24.0) * ln10_20_c)
            tilt_c_db = 20.0 * math.log10(max(abs(g_lo_c * h_lp_c + g_hi_c * (1.0 - h_lp_c)), 1e-9))
        else:
            tilt_c_db = 0.0
        ov = (in_dbs_eff + tilt_c_db) - thr_v
        sl = 1.0 / rat_v - 1.0
        if kn_v <= 1e-4:
            gr_p = np.where(ov <= 0.0, 0.0, sl * ov)
        else:
            xk = ov + 0.5 * kn_v
            gr_p = np.where(2.0 * ov <= -kn_v, 0.0, np.where(2.0 * ov >= kn_v, sl * ov, sl * (xk * xk) / (2.0 * kn_v)))
        pred_out = in_dbs_eff + gr_p + mk_v
        return float(np.mean((pred_out - out_dbs) ** 2))

    def loss_fn(cand_17: np.ndarray) -> float:
        ml, mr = eval_program_dynamics(cal_l, cal_r, cand_17, sr=float(sr))
        m_env_l = 10.0 * np.log10(np.mean(ml[:nb_n].reshape(nb, blk).astype(np.float64) ** 2, axis=1) + 1e-10)
        m_env_r = 10.0 * np.log10(np.mean(mr[:nb_n].reshape(nb, blk).astype(np.float64) ** 2, axis=1) + 1e-10)
        env_err = float(
            np.mean((ref_env_l[act_l] - m_env_l[act_l]) ** 2) + np.mean((ref_env_r[act_r] - m_env_r[act_r]) ** 2)
        )
        st_err = _static_curve_db_err(cand_17)
        dl = ref_l - ml
        dr = ref_r - mr
        wf_rel = float((np.mean(dl * dl) + np.mean(dr * dr)) / ref_pwr)
        return env_err + 1.5 * st_err + 6.0 * wf_rel

    rat_step = max(2.0, rat_init * 0.20)
    if band_solo_est >= 0.5:
        # Lock `band_split_hz` to the exact 5-frequency sub-threshold HPF fit so the 6 kHz
        # dynamics polish cannot drift the crossover frequency away from the measured rolloff!
        active = [1, 2, 3, 4, 5, 6, 7, 9, 11]
        coarse_scales = [3.0, rat_step, 2.5, 1.5, 25.0, 140.0, 0.25, 0.15, 1.0]
        fine_scales = [0.6, rat_step * 0.2, 0.6, 0.35, 5.0, 30.0, 0.06, 0.03, 0.20]
        ultra_scales = [0.12, rat_step * 0.04, 0.15, 0.06, 1.0, 6.0, 0.015, 0.008, 0.03]
    elif abs(sc_tilt_est) > 0.5:
        active = [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 14]
        coarse_scales = [3.0, rat_step, 2.5, 1.5, 25.0, 140.0, 0.25, 30.0, 0.15, 0.8, 3.0]
        fine_scales = [0.6, rat_step * 0.2, 0.6, 0.35, 5.0, 30.0, 0.06, 8.0, 0.03, 0.15, 0.6]
        ultra_scales = [0.12, rat_step * 0.04, 0.15, 0.06, 1.0, 6.0, 0.015, 1.5, 0.008, 0.03, 0.15]
    else:
        active = [1, 2, 3, 4, 5, 6, 7, 8, 9, 11]
        coarse_scales = [3.0, rat_step, 2.5, 1.5, 25.0, 140.0, 0.25, 30.0, 0.15, 0.8]
        fine_scales = [0.6, rat_step * 0.2, 0.6, 0.35, 5.0, 30.0, 0.06, 8.0, 0.03, 0.15]
        ultra_scales = [0.12, rat_step * 0.04, 0.15, 0.06, 1.0, 6.0, 0.015, 1.5, 0.008, 0.03]

    best_p = None
    best_loss = float("inf")
    for fb_flag in (0.0, 1.0):
        seed_best = None
        seed_loss = float("inf")
        # Multi-speed attack/release seed grid anchored at analytical (thr_init, rat_init, knee_init)
        ballistic_seeds = (
            (0.25, 45.0, 220.0),
            (0.8, 85.0, 320.0),
            (3.5, 65.0, 400.0),
            (10.0, 120.0, 500.0),
            (30.0, 200.0, 900.0),
        )
        for atk_c, rf_c, rs_c in ballistic_seeds:
            p0 = np.array(
                [
                    fb_flag,
                    thr_init,
                    rat_init,
                    knee_init,
                    atk_c,
                    rf_c,
                    rs_c,
                    0.50,
                    sc_hpf_est,
                    link_est,
                    float(la_est),
                    makeup_est,
                    100.0,
                    1.0,
                    sc_tilt_est,
                    band_split_est,
                    band_solo_est,
                ],
                dtype=np.float32,
            )
            val = loss_fn(p0)
            if val < seed_loss:
                seed_loss = val
                seed_best = p0
        cand_p, cand_loss = _coordinate_polish(loss_fn, seed_best, bounds, active, coarse_scales, n_rounds=5)
        if cand_loss < best_loss:
            best_loss = cand_loss
            best_p = cand_p

    best_p, _ = _coordinate_polish(loss_fn, best_p, bounds, active, fine_scales, n_rounds=6)
    best_p, _ = _coordinate_polish(loss_fn, best_p, bounds, active, ultra_scales, n_rounds=5)

    # 2b. Explicit steady-state sine THD harmonic-fit pass for `out_sat_rail` (captures FET/transformer grit!)
    sl_thd = slice(int(1.25 * sr), int(1.85 * sr))
    targ_thd_pct = _measure_tone_thd_pct(ref_l[sl_thd], carrier_hz, sr)
    lin_l, _ = eval_program_dynamics(cal_l, cal_r, best_p, sr=float(sr))
    lin_thd_pct = _measure_tone_thd_pct(lin_l[sl_thd], carrier_hz, sr)
    if targ_thd_pct > max(lin_thd_pct + 0.40, 0.75) and band_solo_est < 0.5:
        base_mse = loss_fn(best_p)
        best_rail = 100.0
        best_thd_err = abs(lin_thd_pct - targ_thd_pct)
        for cand_r in np.geomspace(0.10, 12.0, 36):
            pc = best_p.copy()
            pc[12] = np.float32(cand_r)
            cl, _ = eval_program_dynamics(cal_l[: int(1.90 * sr)], cal_r[: int(1.90 * sr)], pc, sr=float(sr))
            est_thd = _measure_tone_thd_pct(cl[sl_thd], carrier_hz, sr)
            err_thd = abs(est_thd - targ_thd_pct)
            if err_thd < best_thd_err:
                # Ensure output saturation doesn't degrade broadband calibration loss by >3%
                mse_c = loss_fn(pc)
                if mse_c <= base_mse * 1.03:
                    best_thd_err = err_thd
                    best_rail = float(cand_r)
        if best_rail < 20.0:
            best_p[12] = np.float32(best_rail)
            # Re-polish makeup_db slightly to compensate soft-sat gain compression
            best_p, _ = _coordinate_polish(loss_fn, best_p, bounds, [11], [0.25], n_rounds=3)

    # 3. Strictly Held-Out Stereo Verification
    val_l, val_r = synthesize_heldout_musical_stereo(sr=sr, duration_s=2.6, seed=9104)
    backend.settle(full=True)
    ref_v_l, ref_v_r = backend.render_stereo(val_l, val_r)
    if onset > 0:
        ref_v_l, ref_v_r = ref_v_l[onset:], ref_v_r[onset:]
        val_l, val_r = val_l[: len(ref_v_l)], val_r[: len(ref_v_r)]
    est_v_l, est_v_r = eval_program_dynamics(val_l, val_r, best_p, sr=float(sr))
    metrics = _stereo_null_metrics(ref_v_l, ref_v_r, est_v_l, est_v_r, sr=sr, label="Program-Dependent Feedback/FF Dynamics")

    return {
        "fx_type": "program_dynamics",
        "sr": int(sr),
        "params_14": best_p[:14].copy(),
        "params_17": best_p,
        "named_params": {
            "feedback_topology": bool(float(best_p[0]) >= 0.5),
            "threshold_db": round(float(best_p[1]), 3),
            "ratio": round(float(best_p[2]), 3),
            "knee_db": round(float(best_p[3]), 3),
            "attack_ms": round(float(best_p[4]), 3),
            "rel_fast_ms": round(float(best_p[5]), 2),
            "rel_slow_ms": round(float(best_p[6]), 2),
            "program_mem_weight": round(float(best_p[7]), 4),
            "sc_hpf_hz": round(float(best_p[8]), 2),
            "stereo_link": round(float(best_p[9]), 4),
            "lookahead_samples": int(round(float(best_p[10]))),
            "makeup_db": round(float(best_p[11]), 3),
            "out_sat_rail": round(float(best_p[12]), 3),
            "mix": round(float(best_p[13]), 4),
            "sc_tilt_db": round(float(best_p[14]), 2),
            "band_split_hz": round(float(best_p[15]), 1),
            "band_solo_wet": bool(float(best_p[16]) >= 0.5),
        },
        "held_out_metrics": metrics,
    }


# =============================================================================
# 5. ANALOG MAGNETIC TAPE MACHINE (JILES-ATHERTON + WOW/FLUTTER) PROFILER
# =============================================================================


def profile_tape_machine(
    backend: TargetBackend,
    sr: int = SR_DEFAULT,
    onset: int = 0,
) -> dict:
    """
    Black-box profiler for Analog Magnetic Tape Machines (Jiles-Atherton hysteresis,
    HF self-erasure, IPS head-bump resonator, and wow/flutter transport FM).
    """
    # 1. Quiet (-28 dBFS) 2 kHz carrier quadrature phase-unwrap FFT -> exact wow & flutter rates/depths
    n_w = int(sr * 4.0)
    tw = np.arange(n_w, dtype=np.float64) / float(sr)
    f_car = 2000.0
    car = (0.04 * np.cos(2.0 * math.pi * f_car * tw)).astype(np.float32)
    backend.settle(full=True)
    yw_l, _ = backend.render_stereo(car, car)
    if onset > 0:
        yw_l = yw_l[onset:]
        tw_al = tw[: len(yw_l)]
    else:
        tw_al = tw

    win_len = max(int(sr / 100.0), 64)  # 10 ms LPF passes wow (0.1..4 Hz) and flutter (4..24 Hz)
    z_car = np.convolve(
        yw_l.astype(np.float64) * np.exp(-1j * 2.0 * math.pi * f_car * tw_al),
        np.ones(win_len) / float(win_len),
        mode="valid",
    )
    trim = int(0.15 * sr)
    z_car = z_car[trim:]
    out_gain_est = max(2.0 * float(np.mean(np.abs(z_car))) / 0.04, 0.1)

    phi = -np.unwrap(np.angle(z_car))
    idx_t = np.arange(len(phi), dtype=np.float64)
    lin_fit = np.polyval(np.polyfit(idx_t, phi, 1), idx_t)
    d_mod = ((phi - lin_fit) / (2.0 * math.pi * f_car)) * float(sr)

    hann = np.hanning(len(d_mod))
    sp = np.abs(np.fft.rfft(d_mod * hann))
    freqs = np.fft.rfftfreq(len(d_mod), d=1.0 / float(sr))
    win_g = float(np.sum(hann)) * 0.5

    wow_hz, wow_mag, _ = _parabolic_fft_peak(sp, freqs, 0.15, 3.8)
    flut_hz, flut_mag, _ = _parabolic_fft_peak(sp, freqs, 4.0, 23.0)
    # Account for 10 ms moving-average sinc attenuation at flutter frequency
    sinc_flut = abs(math.sin(math.pi * flut_hz * (win_len / sr)) / max(math.pi * flut_hz * (win_len / sr), 1e-6))
    wow_depth_est = float(wow_mag) / max(win_g, 1.0)
    flut_depth_est = (float(flut_mag) / max(win_g, 1.0)) / max(sinc_flut, 0.5)

    # 2. Quiet (-28 dBFS) FM-invariant bass sweep -> IPS head_bump_hz, head_bump_db & subsonic dc_hpf_hz
    # Tones are spaced >= 18 Hz apart and integrated over +-8 Hz Bessel sideband windows
    # so wow & flutter FM introduces zero amplitude measurement bias.
    n_b = int(sr * 1.8)
    tb = np.arange(n_b, dtype=np.float64) / float(sr)
    f_bass = np.array([20.0, 38.0, 56.0, 74.0, 94.0, 118.0, 146.0, 180.0])
    f_all = np.concatenate([f_bass, np.array([520.0, 820.0])])
    rng = np.random.default_rng(7500)
    bass_probe = np.zeros(n_b, dtype=np.float64)
    for f0 in f_all:
        bass_probe += np.sin(2.0 * math.pi * f0 * tb + float(rng.uniform(0.0, 2.0 * math.pi)))
    bass_probe = (0.03 * bass_probe / max(float(np.max(np.abs(bass_probe))), 1e-6)).astype(np.float32)

    backend.settle(full=True)
    yb_l, _ = backend.render_stereo(bass_probe, bass_probe)
    if onset > 0:
        yb_l = yb_l[onset:]
        bass_probe = bass_probe[: len(yb_l)]

    sb = int(0.20 * sr)
    win_b = np.hanning(len(bass_probe[sb:]))
    spec_in = np.abs(np.fft.rfft(bass_probe[sb:] * win_b)) + 1e-9
    spec_out = np.abs(np.fft.rfft(yb_l[sb:] * win_b)) + 1e-9
    fb_bins = np.fft.rfftfreq(len(bass_probe[sb:]), d=1.0 / float(sr))

    def _band_gain(fc: float) -> float:
        m = np.abs(fb_bins - fc) <= 7.5
        return float(np.sqrt(np.sum(spec_out[m] ** 2) / max(np.sum(spec_in[m] ** 2), 1e-12)))

    # Note: in Jiles-Atherton hysteresis, small-signal gain equals `hysteresis_c * output_gain`!
    small_sig_mid_g = 0.5 * (_band_gain(520.0) + _band_gain(820.0))
    bass_gains_db = np.array([20.0 * math.log10(max(_band_gain(f0) / max(small_sig_mid_g, 1e-6), 1e-4)) for f0 in f_bass])
    # Head-bump peak lies in [38..180 Hz]; 20 Hz drop detects reproduce-head AC-coupling HPF!
    k_hb = 1 + int(np.argmax(bass_gains_db[1:]))
    hb_hz_est = float(f_bass[k_hb])
    hb_db_est = float(np.clip(bass_gains_db[k_hb], 0.0, 10.0))
    sub_drop_20_db = float(-bass_gains_db[0])
    # 4th-order Butterworth HPF drop at 20 Hz: -10*log10(1 + (fc/20)^8) -> fc = 20 * (10^(drop/10) - 1)^(1/8)
    has_dc_hpf = sub_drop_20_db > 3.5
    dc_hpf_est = float(np.clip(20.0 * ((10.0 ** (sub_drop_20_db / 10.0) - 1.0) ** 0.125), 12.0, 90.0)) if has_dc_hpf else 0.0

    # 3. Multi-level hysteresis + HF self-erasure calibration signal & Rust-FFI coordinate fit
    n_c = int(sr * 2.2)
    tc = np.arange(n_c, dtype=np.float64) / float(sr)
    env = np.concatenate([
        np.full(int(0.55 * sr), 0.10),
        np.full(int(0.80 * sr), 0.50),
        np.full(n_c - int(1.35 * sr), 0.92),
    ])
    cal_sig = (
        env
        * (
            0.22 * np.sin(2.0 * math.pi * 62.0 * tc)
            + 0.48 * np.sin(2.0 * math.pi * 175.0 * tc)
            + 0.30 * np.sin(2.0 * math.pi * 4100.0 * tc)
        )
    ).astype(np.float32)
    backend.settle(full=True)
    ref_cal_l, ref_cal_r = backend.render_stereo(cal_sig, cal_sig)
    if onset > 0:
        ref_cal_l, ref_cal_r = ref_cal_l[onset:], ref_cal_r[onset:]
        cal_sig = cal_sig[: len(ref_cal_l)]
    s_cal = int(0.15 * sr)
    ref_cal_l_unshifted = ref_cal_l.copy()
    ref_cal_r_unshifted = ref_cal_r.copy()
    cal_sig_unshifted = cal_sig.copy()
    # Compensate tiny unreported integer oversampling filter group delay (1..6 samples) ONLY when
    # transport wow/flutter modulation is inactive (`use_mod == False`); when wow/flutter is active,
    # `eval_tape_machine` already applies its `center = w_d + f_d + 2.0` delay buffer.
    if wow_depth_est < 0.05 and flut_depth_est < 0.05:
        best_lag_t = 0
        best_c_t = -1.0
        x_lag = cal_sig[s_cal : s_cal + 16384].astype(np.float64)
        nx_lag = float(np.linalg.norm(x_lag)) + 1e-12
        for lag_try in range(0, 7):
            y_lag = ref_cal_l[s_cal + lag_try : s_cal + lag_try + len(x_lag)].astype(np.float64)
            if len(y_lag) == len(x_lag):
                c_try = abs(float(np.dot(x_lag, y_lag)) / (nx_lag * (float(np.linalg.norm(y_lag)) + 1e-12)))
                if c_try > best_c_t + 1e-3:
                    best_c_t = c_try
                    best_lag_t = lag_try
        if best_lag_t > 0:
            ref_cal_l = ref_cal_l[best_lag_t:]
            ref_cal_r = ref_cal_r[best_lag_t:]
            cal_sig = cal_sig[: len(ref_cal_l)]

    bounds = [
        (0.20, 6.0),     # [0] drive
        (0.05, 1.0),     # [1] hysteresis_c
        (0.10, 2.2),     # [2] hysteresis_k
        (0.0, 0.35),     # [3] alpha_fb
        (0.0, 14.0),     # [4] hf_erasure_db
        (30.0, 160.0),   # [5] head_bump_hz
        (0.0, 9.0),      # [6] head_bump_db
        (0.10, 4.0),     # [7] wow_rate_hz
        (0.0, 60.0),     # [8] wow_depth_samples
        (4.0, 24.0),     # [9] flutter_rate_hz
        (0.0, 16.0),     # [10] flutter_depth_samples
        (0.10, 3.5),     # [11] output_gain
        (0.0, 120.0),    # [12] dc_hpf_hz (0 = off, else 4th-order Butterworth reproduce-head HPF)
    ]

    def loss_fn(cand_13: np.ndarray) -> float:
        ml, _ = eval_tape_machine(cal_sig, cal_sig, cand_13, sr=float(sr))
        d = ref_cal_l[s_cal:] - ml[s_cal:]
        return float(np.mean(d * d))

    best_p = None
    best_loss = float("inf")
    # Small-signal linear product identity: `small_sig_mid_g ≈ hysteresis_c * output_gain`
    for c_init in (0.30, 0.45, 0.70, 0.95):
        out_g_init = float(np.clip(small_sig_mid_g / c_init, 0.20, 3.0))
        for drv_c in (0.9, 1.5, 2.4):
            for hfe_c in (2.5, 5.0, 8.0):
                p0 = np.array(
                    [
                        drv_c,
                        c_init,
                        0.55,
                        0.08,
                        hfe_c,
                        hb_hz_est,
                        hb_db_est,
                        wow_hz,
                        wow_depth_est,
                        flut_hz,
                        flut_depth_est,
                        out_g_init,
                        dc_hpf_est,
                    ],
                    dtype=np.float32,
                )
                val = loss_fn(p0)
                if val < best_loss:
                    best_loss = val
                    best_p = p0

    active = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] + ([12] if has_dc_hpf else [])
    coarse_scales = [0.35, 0.15, 0.18, 0.04, 1.4, 5.0, 0.4, 0.03, 0.5, 0.15, 0.2, 0.05] + ([4.0] if has_dc_hpf else [])
    best_p, _ = _coordinate_polish(loss_fn, best_p, bounds, active, coarse_scales, n_rounds=5)
    fine_scales = [0.06, 0.03, 0.04, 0.01, 0.25, 1.0, 0.08, 0.005, 0.08, 0.03, 0.04, 0.008] + ([0.8] if has_dc_hpf else [])
    best_p, base_parametric_loss = _coordinate_polish(loss_fn, best_p, bounds, active, fine_scales, n_rounds=6)

    # 3b. Optional 256-tap Wiener-Hammerstein Reproduce-Head / Oversampling Dispersion FIR (`head_fir_l/r`)
    # Captures exact NAB/CCIR reproduce-head allpass dispersion, gap-loss sinc, and sub-sample oversampling
    # filters on stationary tape paths (`wow/flutter == 0`), strictly gated by >=15% unshifted MSE improvement!
    head_fir_l: np.ndarray | None = None
    head_fir_r: np.ndarray | None = None
    if wow_depth_est < 0.05 and flut_depth_est < 0.05:
        n_imp = 256 + 64 + onset
        imp_p = np.zeros(n_imp, dtype=np.float32)
        imp_n = np.zeros(n_imp, dtype=np.float32)
        imp_p[32] = 0.01
        imp_n[32] = -0.01
        backend.settle(full=True)
        yp_l, yp_r = backend.render_stereo(imp_p, imp_p)
        backend.settle(full=True)
        yn_l, yn_r = backend.render_stereo(imp_n, imp_n)
        s_i = 32 + onset
        raw_hl = (yp_l[s_i : s_i + 256].astype(np.float64) - yn_l[s_i : s_i + 256].astype(np.float64)) / 0.02
        raw_hr = (yp_r[s_i : s_i + 256].astype(np.float64) - yn_r[s_i : s_i + 256].astype(np.float64)) / 0.02
        if len(raw_hl) == 256 and len(raw_hr) == 256:
            taper = np.ones(256, dtype=np.float64)
            taper[192:] = np.hanning(128)[64:]
            hl_w = raw_hl * taper
            hr_w = raw_hr * taper
            H_mid = np.fft.rfft(hl_w, 1024)
            f_mid = np.fft.rfftfreq(1024, d=1.0 / float(sr))
            g_1k = float(np.mean(np.abs(H_mid[(f_mid >= 400.0) & (f_mid <= 1200.0)])))
            if g_1k > 1e-3:
                cand_fl = (hl_w / g_1k).astype(np.float32)
                cand_fr = (hr_w / g_1k).astype(np.float32)
                # Compare unshifted parametric MSE vs Wiener-Hammerstein Jiles-Atherton + 256-tap head_fir
                ml_u0, mr_u0 = eval_tape_machine(cal_sig_unshifted, cal_sig_unshifted, best_p, sr=float(sr))
                unshifted_base_loss = float(
                    0.5
                    * (
                        np.mean((ref_cal_l_unshifted[s_cal:] - ml_u0[s_cal:]) ** 2)
                        + np.mean((ref_cal_r_unshifted[s_cal:] - mr_u0[s_cal:]) ** 2)
                    )
                )
                bounds_wh = [
                    (0.15, 6.0), (0.08, 1.0), (0.10, 2.2), (0.0, 0.35), (0.0, 14.0),
                    (30.0, 160.0), (0.0, 0.0), (0.10, 4.0), (0.0, 0.0),
                    (4.0, 24.0), (0.0, 0.0), (0.10, 3.5), (0.0, 0.0),
                ]

                def wh_loss_fn(cand_wh: np.ndarray) -> float:
                    ml_w, mr_w = eval_tape_machine(
                        cal_sig_unshifted,
                        cal_sig_unshifted,
                        cand_wh,
                        sr=float(sr),
                        head_fir_l=cand_fl,
                        head_fir_r=cand_fr,
                    )
                    dl_w = ref_cal_l_unshifted[s_cal:] - ml_w[s_cal:]
                    dr_w = ref_cal_r_unshifted[s_cal:] - mr_w[s_cal:]
                    return float(0.5 * (np.mean(dl_w * dl_w) + np.mean(dr_w * dr_w)))

                best_wh_p = None
                best_wh_loss = float("inf")
                for c_w in (0.45, 0.75, 0.95):
                    og_w = float(np.clip(g_1k / c_w, 0.20, 3.0))
                    for drv_w in (0.85, 1.45):
                        for hfe_w in (2.0, 5.5):
                            pw0 = np.array(
                                [drv_w, c_w, 0.55, 0.08, hfe_w, 60.0, 0.0, wow_hz, 0.0, flut_hz, 0.0, og_w, 0.0],
                                dtype=np.float32,
                            )
                            vw = wh_loss_fn(pw0)
                            if vw < best_wh_loss:
                                best_wh_loss = vw
                                best_wh_p = pw0
                assert best_wh_p is not None
                best_wh_p, _ = _coordinate_polish(
                    wh_loss_fn, best_wh_p, bounds_wh, [0, 1, 2, 3, 4, 11], [0.35, 0.12, 0.18, 0.05, 1.5, 0.06], n_rounds=5
                )
                best_wh_p, wh_final_loss = _coordinate_polish(
                    wh_loss_fn, best_wh_p, bounds_wh, [0, 1, 2, 3, 4, 11], [0.06, 0.025, 0.04, 0.01, 0.25, 0.008], n_rounds=5
                )
                if wh_final_loss < unshifted_base_loss * 0.85:
                    best_p = best_wh_p
                    head_fir_l = cand_fl
                    head_fir_r = cand_fr

    # 4. Strictly Held-Out Stereo Verification
    val_l, val_r = synthesize_heldout_musical_stereo(sr=sr, duration_s=2.6, seed=9105)
    backend.settle(full=True)
    ref_v_l, ref_v_r = backend.render_stereo(val_l, val_r)
    if onset > 0:
        ref_v_l, ref_v_r = ref_v_l[onset:], ref_v_r[onset:]
        val_l, val_r = val_l[: len(ref_v_l)], val_r[: len(ref_v_r)]
    est_v_l, est_v_r = eval_tape_machine(
        val_l, val_r, best_p, sr=float(sr), head_fir_l=head_fir_l, head_fir_r=head_fir_r
    )
    metrics = _stereo_null_metrics(ref_v_l, ref_v_r, est_v_l, est_v_r, sr=sr, label="Jiles-Atherton Tape Machine + Wow/Flutter")

    out_dict: dict[str, Any] = {
        "fx_type": "tape_machine",
        "sr": int(sr),
        "params_12": best_p[:12].copy(),
        "params_13": best_p,
        "named_params": {
            "drive": round(float(best_p[0]), 4),
            "hysteresis_c": round(float(best_p[1]), 4),
            "hysteresis_k": round(float(best_p[2]), 4),
            "alpha_fb": round(float(best_p[3]), 4),
            "hf_erasure_db": round(float(best_p[4]), 3),
            "head_bump_hz": round(float(best_p[5]), 2),
            "head_bump_db": round(float(best_p[6]), 3),
            "wow_rate_hz": round(float(best_p[7]), 4),
            "wow_depth_samples": round(float(best_p[8]), 3),
            "flutter_rate_hz": round(float(best_p[9]), 4),
            "flutter_depth_samples": round(float(best_p[10]), 3),
            "output_gain": round(float(best_p[11]), 4),
            "dc_hpf_hz": round(float(best_p[12]), 2),
        },
        "held_out_metrics": metrics,
    }
    if head_fir_l is not None and head_fir_r is not None:
        out_dict["head_fir_l"] = head_fir_l
        out_dict["head_fir_r"] = head_fir_r
    return out_dict


# =============================================================================
# 6. BIAS-STARVE SPUTTER FUZZ & ANALOG OCTAVE-UP RECTIFIER PROFILER
# =============================================================================


def _synthesize_fuzz_guitar_di(sr: int = 48_000, duration_s: float = 2.4, seed: int = 7601) -> np.ndarray:
    """
    Synthesizes a clean guitar DI test signal covering sharp pick transients, sustained fifths,
    and long exponential decay tails down to `-65 dBFS` (essential to expose Velcro sputter gating).
    """
    rng = np.random.default_rng(seed)
    n = int(sr * duration_s)
    t = np.arange(n, dtype=np.float64) / float(sr)
    di = np.zeros(n, dtype=np.float64)

    events = [
        (0.04, 0.85, [110.0], 0.16),          # Single-note A2 sustain + sputter decay tail!
        (0.90, 1.65, [164.81, 246.94], 0.22), # E3 + B3 power fifth intermodulation
        (1.70, 2.36, [220.0], 0.11),          # A3 high-register octave-up bloom + gate shutoff
    ]
    for t0, t1, notes, tau in events:
        i0 = int(t0 * sr)
        i1 = min(int(t1 * sr), n)
        dt = t[i0:i1] - t0
        env = (1.0 - np.exp(-dt / 0.0018)) * np.exp(-dt / tau)
        for f0 in notes:
            for h in range(1, 7):
                ph = float(rng.uniform(0.0, 2.0 * math.pi))
                di[i0:i1] += (1.0 / (h ** 1.35)) * env * np.sin(2.0 * math.pi * (h * f0) * dt + ph)

    di /= max(float(np.max(np.abs(di))), 1e-6)
    return (0.55 * di).astype(np.float32)


def profile_fuzz_rectifier(
    backend: TargetBackend,
    sr: int = SR_DEFAULT,
    onset: int = 0,
) -> dict:
    """
    Black-box profiler for dead-zone bias-starve germanium/silicon fuzz & analog octave-up rectifiers.
    """
    # 1. Pure 220 Hz steady + decaying sine probe -> `octave_rect_mix` & `gate_threshold / drive`
    n_p = int(sr * 1.2)
    tp = np.arange(n_p, dtype=np.float64) / float(sr)
    n_steady = int(0.45 * sr)
    env_p = np.ones(n_p, dtype=np.float64) * 0.35
    env_p[n_steady:] = 0.35 * np.exp(-np.linspace(0.0, 7.5, n_p - n_steady))
    probe = (env_p * np.sin(2.0 * math.pi * 220.0 * tp)).astype(np.float32)

    backend.settle(full=True)
    yp = backend.render_mono(probe)
    if onset > 0:
        yp = yp[onset:]
        env_p = env_p[: len(yp)]

    seg = yp[int(0.10 * sr) : int(0.42 * sr)].astype(np.float64)
    sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    fp = np.fft.rfftfreq(len(seg), d=1.0 / float(sr))
    a_f1 = float(np.max(sp[np.abs(fp - 220.0) <= 10.0])) + 1e-9
    a_f2 = float(np.max(sp[np.abs(fp - 440.0) <= 10.0]))
    oct_ratio = a_f2 / a_f1
    oct_inits = (0.65, 0.90, 0.25) if oct_ratio > 0.45 else (0.0, 0.20, 0.55)

    # 2. Calibration guitar DI render & multi-start Rust-FFI coordinate fit
    cal_di = _synthesize_fuzz_guitar_di(sr=sr, duration_s=2.3, seed=7601)
    backend.settle(full=True)
    ref_cal = backend.render_mono(cal_di)
    if onset > 0:
        ref_cal = ref_cal[onset:]
        cal_di = cal_di[: len(ref_cal)]
    s_cal = 1024

    bounds = [
        (1.0, 60.0),      # [0] drive
        (0.0, 1.40),      # [1] gate_threshold
        (-1.4, 1.4),      # [2] bias_shift
        (2.0, 220.0),     # [3] bias_tau_ms
        (0.0, 1.0),       # [4] octave_rect_mix
        (0.10, 1.8),      # [5] rail_cp
        (0.10, 1.8),      # [6] rail_cn
        (500.0, 18000.0), # [7] input_lpf_hz
        (500.0, 16000.0), # [8] tone_lpf_hz
        (0.05, 3.5),      # [9] output_gain
    ]

    def loss_fn(cand_10: np.ndarray) -> float:
        est = eval_fuzz_rectifier(cal_di, cand_10, sr=float(sr))
        d = ref_cal[s_cal:] - est[s_cal:]
        return float(np.mean(d * d))

    ref_peak = max(float(np.percentile(np.abs(ref_cal), 99)), 0.05)
    best_p = None
    best_loss = float("inf")

    for drv_c in (8.0, 16.0, 28.0):
        for oct_c in oct_inits:
            for gate_c in (0.05, 0.22):
                for bias_c in (0.25, -0.25):
                    p0 = np.array(
                        [
                            drv_c,
                            gate_c,
                            bias_c,
                            25.0,
                            oct_c,
                            0.60,
                            0.48,
                            4_800.0,
                            2_800.0,
                            ref_peak / 0.50,
                        ],
                        dtype=np.float32,
                    )
                    val = loss_fn(p0)
                    if val < best_loss:
                        best_loss = val
                        best_p = p0

    active = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    coarse_scales = [4.0, 0.08, 0.18, 12.0, 0.15, 0.14, 0.14, 1500.0, 800.0, 0.15]
    best_p, _ = _coordinate_polish(loss_fn, best_p, bounds, active, coarse_scales, n_rounds=6)
    fine_scales = [0.8, 0.02, 0.04, 3.0, 0.03, 0.03, 0.03, 350.0, 180.0, 0.03]
    best_p, _ = _coordinate_polish(loss_fn, best_p, bounds, active, fine_scales, n_rounds=6)
    ultra_scales = [0.15, 0.004, 0.008, 0.6, 0.006, 0.006, 0.006, 70.0, 35.0, 0.006]
    best_p, _ = _coordinate_polish(loss_fn, best_p, bounds, active, ultra_scales, n_rounds=5)

    # 3. Strictly Held-Out Guitar DI Verification
    val_di = _synthesize_fuzz_guitar_di(sr=sr, duration_s=2.6, seed=9106)
    backend.settle(full=True)
    ref_v = backend.render_mono(val_di)
    if onset > 0:
        ref_v = ref_v[onset:]
        val_di = val_di[: len(ref_v)]
    est_v = eval_fuzz_rectifier(val_di, best_p, sr=float(sr))
    metrics = compute_null_metrics(
        ref_v, est_v, sr=sr, label="Bias-Starve Sputter Fuzz & Octave Rectifier", max_lag=64, skip_samples=1024
    )

    return {
        "fx_type": "fuzz_rectifier",
        "sr": int(sr),
        "params_10": best_p,
        "named_params": {
            "drive": round(float(best_p[0]), 4),
            "gate_threshold": round(float(best_p[1]), 4),
            "bias_shift": round(float(best_p[2]), 4),
            "bias_tau_ms": round(float(best_p[3]), 3),
            "octave_rect_mix": round(float(best_p[4]), 4),
            "rail_cp": round(float(best_p[5]), 4),
            "rail_cn": round(float(best_p[6]), 4),
            "input_lpf_hz": round(float(best_p[7]), 1),
            "tone_lpf_hz": round(float(best_p[8]), 1),
            "output_gain": round(float(best_p[9]), 4),
        },
        "held_out_metrics": metrics,
    }
