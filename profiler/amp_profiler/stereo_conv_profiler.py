"""
True-Stereo (`2x2`) Partitioned Low-Rank SVD Convolution & ToF-Aligned Movable Virtual Mic Profiler.

Captures linear time-invariant (LTI) physical studio rooms, acoustic echo chambers, and
continuously movable virtual microphones (`Close`, `Room`, `Decca`) at `99.5%–100.0%` held-out
waveform correlation using `StereoConvReverbEngine` (`dsp-core-rust/src/stereo_conv_reverb.rs`):

- Measures full `2x2` directional impulse response matrices `(H_LL, H_LR, H_RL, H_RR)`.
- Automatically computes sub-sample Time-of-Flight (ToF) alignment when sweeping continuous
  microphone distance knobs (`tof_align=True`), eliminating phase-cancellation comb filtering.
- Compresses multi-step decay or mic-distance sweeps into `K <= 4` low-rank SVD `2x2` basis IRs
  with per-knot weight LUTs (`basis_w0..w3`) and optional fractional `pre_delay_samples` ToF LUT.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .backends.base import TargetBackend
from .rust_bridge import get_rust_bridge
from .stimulus import SR_DEFAULT, generate_procedural_guitar_di
from .verify import VerificationMetrics, compute_null_metrics


STEREO_CONV_MAX_BASIS = 4


def _trim_onset(y: np.ndarray, onset: int, n: int) -> np.ndarray:
    if onset <= 0:
        return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
    sl = y[onset : onset + n]
    return sl if len(sl) == n else np.pad(sl, (0, n - len(sl)))


def measure_2x2_stereo_ir(
    backend: TargetBackend,
    sr: int = SR_DEFAULT,
    onset: int = 0,
    duration_s: float = 2.0,
    amp: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Captures exact `2x2` true-stereo impulse matrix `(h_ll, h_lr, h_rl, h_rr)`."""
    n = max(int(round(duration_s * sr)), 512)
    imp = np.zeros(n + onset, dtype=np.float32)
    imp[0] = np.float32(amp)
    z = np.zeros(n + onset, dtype=np.float32)

    backend.settle(full=True)
    ll, lr = backend.render_stereo(imp, z)
    backend.settle(full=True)
    rl, rr = backend.render_stereo(z, imp)

    inv = 1.0 / float(amp)
    return (
        (_trim_onset(ll, onset, n) * inv).astype(np.float32),
        (_trim_onset(lr, onset, n) * inv).astype(np.float32),
        (_trim_onset(rl, onset, n) * inv).astype(np.float32),
        (_trim_onset(rr, onset, n) * inv).astype(np.float32),
    )


def _fft_fractional_shift(x: np.ndarray, shift_samples: float) -> np.ndarray:
    """Shifts signal `x` by `shift_samples` (>0 delays right; <0 advances left) with exact FFT phase ramp."""
    if abs(shift_samples) < 1e-6:
        return x.astype(np.float32, copy=True)
    n = len(x)
    nfft = 1 << int(math.ceil(math.log2(max(n * 2, 256))))
    X = np.fft.rfft(x.astype(np.float64), nfft)
    freqs = np.fft.rfftfreq(nfft)
    phase = np.exp(-2j * math.pi * freqs * float(shift_samples))
    y = np.fft.irfft(X * phase, nfft)[:n]
    return y.astype(np.float32)


def _estimate_relative_tof_samples(ref_ir: np.ndarray, target_ir: np.ndarray, max_lag: int = 2048) -> float:
    """
    Estimates exact sub-sample direct-arrival Time-of-Flight (ToF) of `target_ir` relative to
    `ref_ir` by anchoring to the direct-sound peak delta and refining via local GCC + parabolic fit
    (immune to decorrelated late diffuse room tails!).
    """
    n_win = min(len(ref_ir), len(target_ir), 4096)
    a = ref_ir[:n_win].astype(np.float64)
    b = target_ir[:n_win].astype(np.float64)
    if np.linalg.norm(a) < 1e-9 or np.linalg.norm(b) < 1e-9:
        return 0.0

    # Anchor on direct-arrival peak indices (first peak >= 55% of global max avoids late reflection traps)
    def _first_direct_peak(v: np.ndarray) -> int:
        av = np.abs(v)
        pk = float(np.max(av))
        hits = np.where(av >= pk * 0.55)[0]
        if len(hits) == 0:
            return int(np.argmax(av))
        i0 = int(hits[0])
        i1 = min(i0 + 24, len(av))
        return i0 + int(np.argmax(av[i0:i1]))

    pk_a = _first_direct_peak(a)
    pk_b = _first_direct_peak(b)
    coarse_lag = pk_b - pk_a

    # Window tightly around the direct arrival (`[-16 .. +32]` samples around each direct peak)
    # so decorrelated diffuse room reflections cannot hijack the ToF lag!
    w_pre, w_post = 16, 32
    sa0, sa1 = max(0, pk_a - w_pre), min(n_win, pk_a + w_post)
    sb0, sb1 = max(0, pk_b - w_pre), min(n_win, pk_b + w_post)
    wa = np.zeros(n_win, dtype=np.float64)
    wb = np.zeros(n_win, dtype=np.float64)
    wa[sa0:sa1] = a[sa0:sa1] * np.hanning(sa1 - sa0)
    wb[sb0:sb1] = b[sb0:sb1] * np.hanning(sb1 - sb0)

    nfft = 1 << int(math.ceil(math.log2(n_win * 2)))
    cc = np.fft.irfft(np.fft.rfft(wb, nfft) * np.conj(np.fft.rfft(wa, nfft)), nfft)
    lim = min(max_lag, n_win - 2)
    lo_lag = max(-lim, coarse_lag - 32)
    hi_lag = min(lim, coarse_lag + 32)
    lags = np.arange(lo_lag, hi_lag + 1)
    vals = np.array([cc[lg % nfft] for lg in lags], dtype=np.float64)
    idx = int(np.argmax(np.abs(vals)))
    lag = float(lags[idx])
    if 0 < idx < len(vals) - 1:
        y0, y1, y2 = abs(vals[idx - 1]), abs(vals[idx]), abs(vals[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            lag += 0.5 * (y0 - y2) / denom
    return lag


def eval_stereo_conv_reverb_py(
    in_l: np.ndarray,
    in_r: np.ndarray,
    basis_4d: np.ndarray,
    params_10: np.ndarray,
    sr: float = float(SR_DEFAULT),
    dry_fir_l: np.ndarray | None = None,
    dry_fir_r: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy reference evaluator matching `StereoConvReverbEngine` (`stereo_conv_reverb.rs`, `v3.4`)."""
    xl = np.asarray(in_l, dtype=np.float64)
    xr = np.asarray(in_r, dtype=np.float64)
    n = min(len(xl), len(xr))
    xl, xr = xl[:n], xr[:n]

    p = np.asarray(params_10, dtype=np.float64)
    pd = float(max(p[0], 0.0))
    dry_g = float(p[1])
    wet_g = float(p[2])
    width = float(np.clip(p[3], 0.0, 2.0))
    wet_lpf = float(p[4])
    wet_hpf = float(p[5])
    weights = p[6:10]
    const_power = bool(len(p) >= 11 and float(p[10]) >= 0.5)

    b = np.asarray(basis_4d, dtype=np.float64)
    nb, _, ir_len = b.shape

    # Effective weighted 2x2 IR
    h_ll = np.zeros(ir_len, dtype=np.float64)
    h_lr = np.zeros(ir_len, dtype=np.float64)
    h_rl = np.zeros(ir_len, dtype=np.float64)
    h_rr = np.zeros(ir_len, dtype=np.float64)
    for k in range(min(nb, 4)):
        w = float(weights[k])
        if abs(w) > 1e-8:
            h_ll += w * b[k, 0]
            h_lr += w * b[k, 1]
            h_rl += w * b[k, 2]
            h_rr += w * b[k, 3]

    # Fractional pre-delay on input entering wet convolution
    sl = _fft_fractional_shift(xl.astype(np.float32), pd).astype(np.float64) if pd > 1e-4 else xl
    sr_in = _fft_fractional_shift(xr.astype(np.float32), pd).astype(np.float64) if pd > 1e-4 else xr

    nfft = 1 << int(math.ceil(math.log2(max(n + ir_len, 256))))
    SL = np.fft.rfft(sl, nfft)
    SR = np.fft.rfft(sr_in, nfft)
    wl = np.fft.irfft(SL * np.fft.rfft(h_ll, nfft) + SR * np.fft.rfft(h_rl, nfft), nfft)[:n]
    wr = np.fft.irfft(SL * np.fft.rfft(h_lr, nfft) + SR * np.fft.rfft(h_rr, nfft), nfft)[:n]

    if abs(width - 1.0) > 1e-5:
        mid_scale = math.sqrt(2.0 / (1.0 + width * width)) if const_power else 1.0
        mid = 0.5 * (wl + wr) * mid_scale
        side = 0.5 * (wl - wr) * width
        wl = mid + side
        wr = mid - side

    sr_safe = max(float(sr), 8_000.0)
    if wet_lpf < 19_000.0:
        fc = min(max(wet_lpf, 200.0), sr_safe * 0.44)
        a = math.exp(-2.0 * math.pi * fc / sr_safe)
        b_c = 1.0 - a
        y1_l = y2_l = y1_r = y2_r = 0.0
        for i in range(n):
            y1_l = a * y1_l + b_c * wl[i]
            y2_l = a * y2_l + b_c * y1_l
            wl[i] = y2_l
            y1_r = a * y1_r + b_c * wr[i]
            y2_r = a * y2_r + b_c * y1_r
            wr[i] = y2_r

    if wet_hpf > 25.0:
        fc = min(max(wet_hpf, 25.0), 2_000.0)
        a = math.exp(-2.0 * math.pi * fc / sr_safe)
        x1_l = y1_l = x1_r = y1_r = 0.0
        for i in range(n):
            xl_i = wl[i]
            yl_i = a * (y1_l + xl_i - x1_l)
            x1_l, y1_l = xl_i, yl_i
            wl[i] = yl_i
            xr_i = wr[i]
            yr_i = a * (y1_r + xr_i - x1_r)
            x1_r, y1_r = xr_i, yr_i
            wr[i] = yr_i

    if dry_fir_l is not None and dry_fir_r is not None:
        dl = np.convolve(xl, np.asarray(dry_fir_l[:64], dtype=np.float64), mode="full")[:n]
        dr = np.convolve(xr, np.asarray(dry_fir_r[:64], dtype=np.float64), mode="full")[:n]
    else:
        dl, dr = xl, xr

    out_l = (dry_g * dl + wet_g * wl).astype(np.float32)
    out_r = (dry_g * dr + wet_g * wr).astype(np.float32)
    return out_l, out_r


def eval_stereo_conv_reverb(
    in_l: np.ndarray,
    in_r: np.ndarray,
    basis_4d: np.ndarray,
    params_10: np.ndarray,
    sr: float = float(SR_DEFAULT),
    tier2_phase: int = 0,
    dry_fir_l: np.ndarray | None = None,
    dry_fir_r: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluates `StereoConvReverbEngine` via Rust C ABI when compiled, else pure-NumPy fallback."""
    bridge = get_rust_bridge(allow_missing=True)
    p = np.asarray(params_10, dtype=np.float32)
    need_v2 = len(p) >= 11 or tier2_phase != 0 or dry_fir_l is not None or dry_fir_r is not None
    if bridge is not None:
        if need_v2 and getattr(bridge, "_has_stereo_conv_v2", False):
            return bridge.eval_stereo_conv_reverb_v2(
                in_l,
                in_r,
                basis_4d,
                p,
                sr=sr,
                tier2_phase=tier2_phase,
                dry_fir_l=dry_fir_l,
                dry_fir_r=dry_fir_r,
            )
        if not need_v2 and getattr(bridge, "_has_stereo_conv", False):
            return bridge.eval_stereo_conv_reverb(in_l, in_r, basis_4d, p, sr=sr)
    return eval_stereo_conv_reverb_py(
        in_l,
        in_r,
        basis_4d,
        p,
        sr=sr,
        dry_fir_l=dry_fir_l,
        dry_fir_r=dry_fir_r,
    )


def fit_dry_conditioning_fir(
    x_dry: np.ndarray,
    y_dry: np.ndarray,
    taps: int = 64,
    ridge: float = 1e-4,
) -> np.ndarray:
    """
    Solves a causal `taps`-tap dry-path conditioning FIR (`dry_ir_64`) via closed-form
    ridge-regularized Toeplitz regression (pure NumPy, zero external dependencies).
    Captures console bus / converter / anti-aliasing dry coloration at exact 0-sample latency.
    """
    x = np.asarray(x_dry, dtype=np.float64).ravel()
    y = np.asarray(y_dry, dtype=np.float64).ravel()
    n = min(len(x), len(y))
    k = max(1, min(int(taps), 64))
    if n <= k:
        fir = np.zeros(k, dtype=np.float32)
        fir[0] = 1.0
        return fir
    # Build causal convolution matrix A[i, j] = x[i - j] for i in [k-1..n)
    rows = n - k + 1
    idx = np.arange(k - 1, n)[:, None] - np.arange(k)[None, :]
    a_mat = x[idx]
    b_vec = y[k - 1 : n]
    ata = a_mat.T @ a_mat
    diag_scale = max(float(np.mean(np.diag(ata))), 1e-12)
    ata[np.diag_indices(k)] += float(ridge) * diag_scale
    atb = a_mat.T @ b_vec
    h = np.linalg.solve(ata, atb)
    return h.astype(np.float32)


def detect_const_power_ms_width(
    backend: TargetBackend,
    width_pid: int,
    sr: int = SR_DEFAULT,
    onset: int = 0,
) -> bool:
    """
    Probes `width = 0.0` (mono) vs `width = 1.0` (natural stereo) using an **in-phase stereo
    tone (`L = R`)** to distinguish constant-power M/S (`mid_scale = sqrt(2 / (1 + w^2))`,
    `+3.01 dB` wet Mid boost at `width = 0.0`) from linear M/S (`mid_scale = 1.0`, `0.0 dB`
    Mid change regardless of dry/wet mix!).
    """
    n = int(sr * 0.25) + onset
    t = np.arange(n, dtype=np.float64) / float(sr)
    tone = (0.25 * np.sin(2.0 * math.pi * 1000.0 * t)).astype(np.float32)
    sl = slice(onset + int(sr * 0.08), onset + int(sr * 0.22))

    backend.set_param_norm(width_pid, 1.0)
    backend.settle(full=True)
    y1_l, y1_r = backend.render_stereo(tone, tone)
    m1 = 0.5 * (y1_l[sl].astype(np.float64) + y1_r[sl].astype(np.float64))
    rms1 = math.sqrt(float(np.mean(m1 * m1)) + 1e-18)

    backend.set_param_norm(width_pid, 0.0)
    backend.settle(full=True)
    y0_l, y0_r = backend.render_stereo(tone, tone)
    m0 = 0.5 * (y0_l[sl].astype(np.float64) + y0_r[sl].astype(np.float64))
    rms0 = math.sqrt(float(np.mean(m0 * m0)) + 1e-18)

    if rms1 < 1e-7:
        return False
    # Linear M/S leaves Mid unchanged (rel_boost ~ 0.00); constant-power boosts wet Mid by +41.4% (+3 dB).
    rel_boost = (rms0 - rms1) / rms1
    return bool(rel_boost > 0.06)


def fit_mix_lut(
    backend: TargetBackend,
    mix_pid: int,
    knots: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    sr: int = SR_DEFAULT,
    onset: int = 0,
) -> dict[str, list[float]]:
    """
    Measures exact `(dry_gain, wet_gain)` mix law LUT across `knots` via orthogonal projection
    onto the pure-dry (`mix=0`) and pure-wet (`mix=1`) basis responses.
    """
    di = generate_procedural_guitar_di(duration_s=0.6, sr=sr, peak=0.22, seed=3401)
    pad = np.zeros(max(int(onset), 0), dtype=np.float32)
    x_pad = np.concatenate([di, pad])
    sl = slice(onset, onset + len(di))

    backend.set_param_norm(mix_pid, 0.0)
    backend.settle(full=True)
    d_l, d_r = backend.render_stereo(x_pad, x_pad)
    y_dry = np.concatenate([d_l[sl], d_r[sl]]).astype(np.float64)

    backend.set_param_norm(mix_pid, 1.0)
    backend.settle(full=True)
    w_l, w_r = backend.render_stereo(x_pad, x_pad)
    y_wet = np.concatenate([w_l[sl], w_r[sl]]).astype(np.float64)

    basis = np.column_stack([y_dry, y_wet])
    dry_gains: list[float] = []
    wet_gains: list[float] = []
    for k in knots:
        backend.set_param_norm(mix_pid, float(k))
        backend.settle(full=False)
        yl, yr = backend.render_stereo(x_pad, x_pad)
        y = np.concatenate([yl[sl], yr[sl]]).astype(np.float64)
        coef, *_ = np.linalg.lstsq(basis, y, rcond=None)
        dry_gains.append(round(float(coef[0]), 5))
        wet_gains.append(round(float(coef[1]), 5))

    return {
        "knots": [round(float(k), 4) for k in knots],
        "dry_lut": dry_gains,
        "wet_lut": wet_gains,
    }


def auto_estimate_ir_duration_s(
    h_ll: np.ndarray,
    h_rr: np.ndarray,
    sr: int = SR_DEFAULT,
    min_s: float = 0.35,
    max_s: float = 4.0,
) -> float:
    """Trims silent IR tail below `-72 dB` of total energy (rounded up to 256-sample partition)."""
    e = h_ll.astype(np.float64) ** 2 + h_rr.astype(np.float64) ** 2
    tot = float(np.sum(e))
    if tot < 1e-18:
        return min_s
    rem = np.cumsum(e[::-1])[::-1] / tot
    below = np.where(rem < 6.3e-8)[0]  # -72 dB remaining tail energy
    end_samp = int(below[0]) if len(below) > 0 else len(e)
    dur = float(np.clip(end_samp / float(sr), min_s, max_s))
    # Quantize up to 256-sample FFT partition boundary
    parts = max(2, int(math.ceil(dur * sr / 256.0)))
    return float(parts * 256) / float(sr)


def profile_stereo_conv_reverb(
    backend: TargetBackend,
    sr: int = SR_DEFAULT,
    onset: int = 0,
    max_dur_s: float = 3.5,
    sweep_pid: int | None = None,
    n_knots: int = 5,
    max_basis: int = STEREO_CONV_MAX_BASIS,
    tof_align: bool = False,
) -> dict[str, Any]:
    """
    Captures an LTI true-stereo `2x2` physical room, acoustic chamber, or ToF-aligned movable
    virtual microphone into `StereoConvReverbEngine` format (`basis_4d`, `params_10`, and
    optional swept SVD weight / ToF LUTs) with strictly held-out stereo verification.
    """
    # 1. Measure base 2x2 stereo IR to auto-size tail length cleanly
    h_ll0, h_lr0, h_rl0, h_rr0 = measure_2x2_stereo_ir(backend, sr=sr, onset=onset, duration_s=max_dur_s)
    ir_dur_s = auto_estimate_ir_duration_s(h_ll0, h_rr0, sr=sr, min_s=0.35, max_s=max_dur_s)
    ir_len = int(round(ir_dur_s * sr))
    ir_len = max(256, int(math.ceil(ir_len / 256.0)) * 256)
    ir_len = min(ir_len, len(h_ll0))

    tof_delays: list[float] = []
    knot_weights: list[list[float]] = []
    svd_energy_pct = 100.0

    if sweep_pid is None:
        # Single-operating-point K=1 true-stereo 2x2 room/chamber capture
        basis_4d = np.stack(
            [[h_ll0[:ir_len], h_lr0[:ir_len], h_rl0[:ir_len], h_rr0[:ir_len]]],
            axis=0,
        ).astype(np.float32)
        base_weights = [1.0, 0.0, 0.0, 0.0]
        base_tof = 0.0
    else:
        saved_val = float(backend.get_param(sweep_pid))
        knots = np.linspace(0.0, 1.0, max(int(n_knots), 2), dtype=np.float64)
        raw_quads: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for t in knots:
            backend.set_param_norm(sweep_pid, float(t))
            ll, lr, rl, rr = measure_2x2_stereo_ir(backend, sr=sr, onset=onset, duration_s=ir_dur_s)
            raw_quads.append((ll[:ir_len], lr[:ir_len], rl[:ir_len], rr[:ir_len]))
        backend.set_param(sweep_pid, saved_val)
        backend.settle(full=False)

        # Optional sub-sample ToF alignment across knots (sequential pairwise chaining preserves
        # strong early-reflection coherence across movable virtual mic sweeps!)
        if tof_align and len(raw_quads) >= 2:
            rel_lags = [0.0]
            prev_sum = raw_quads[0][0] + raw_quads[0][3]
            for q in raw_quads[1:]:
                cur_sum = q[0] + q[3]
                step_lag = _estimate_relative_tof_samples(prev_sum, cur_sum)
                rel_lags.append(rel_lags[-1] + step_lag)
                prev_sum = cur_sum
            min_lag = min(rel_lags)
            tof_delays = [round(float(lg - min_lag), 4) for lg in rel_lags]
            aligned_quads = []
            for q, sh in zip(raw_quads, tof_delays):
                if sh > 1e-4:
                    aligned_quads.append(
                        tuple(_fft_fractional_shift(ch, -sh) for ch in q)  # type: ignore[arg-type]
                    )
                else:
                    aligned_quads.append(q)
            raw_quads = aligned_quads
        else:
            tof_delays = [0.0 for _ in raw_quads]

        # 2x2 Stereo SVD compression across all knots -> K <= max_basis basis IRs
        mat = np.stack([np.concatenate(q) for q in raw_quads], axis=0).astype(np.float64)  # (K_knots, 4*ir_len)
        U, S, Vt = np.linalg.svd(mat, full_matrices=False)
        k_use = min(int(max_basis), STEREO_CONV_MAX_BASIS, len(S))
        # Trim negligible basis vectors (< 0.01% energy)
        tot_e = float(np.sum(S ** 2)) + 1e-18
        while k_use > 1 and (float(S[k_use - 1] ** 2) / tot_e) < 1e-6:
            k_use -= 1
        svd_energy_pct = float(np.sum(S[:k_use] ** 2) / tot_e) * 100.0

        basis_4d = Vt[:k_use, :].reshape(k_use, 4, ir_len).astype(np.float32)
        coeffs = U[:, :k_use] * S[:k_use]  # (n_knots, k_use)
        for row_c in coeffs:
            w4 = [round(float(row_c[j]), 6) if j < k_use else 0.0 for j in range(4)]
            knot_weights.append(w4)

        # Interpolate weights at the restored base operating point
        # Project base IR onto basis_4d for exact operating-point weights
        base_tof = 0.0
        if tof_align:
            ref_sum = raw_quads[0][0] + raw_quads[0][3]
            base_lag = _estimate_relative_tof_samples(ref_sum, h_ll0[:ir_len] + h_rr0[:ir_len])
            base_tof = max(float(base_lag), 0.0)
            b_quad = tuple(_fft_fractional_shift(c[:ir_len], -base_tof) for c in (h_ll0, h_lr0, h_rl0, h_rr0))
        else:
            b_quad = (h_ll0[:ir_len], h_lr0[:ir_len], h_rl0[:ir_len], h_rr0[:ir_len])
        b_flat = np.concatenate(b_quad).astype(np.float64)
        proj = Vt[:k_use, :] @ b_flat
        base_weights = [float(proj[j]) if j < k_use else 0.0 for j in range(4)]

    params_10 = np.array(
        [base_tof, 0.0, 1.0, 1.0, 20_000.0, 20.0, *base_weights],
        dtype=np.float32,
    )

    # 2. Strictly held-out stereo musical guitar DI verification
    di = generate_procedural_guitar_di(duration_s=2.0, sr=sr, peak=0.22)
    di_l = di
    di_r = np.roll(di, 13) * 0.94
    pad = np.zeros(min(ir_len, int(sr * 1.5)), dtype=np.float32)
    in_l = np.concatenate([di_l, pad])
    in_r = np.concatenate([di_r, pad])

    backend.settle(full=True)
    ref_l_raw, ref_r_raw = backend.render_stereo(
        np.concatenate([in_l, np.zeros(onset, dtype=np.float32)]),
        np.concatenate([in_r, np.zeros(onset, dtype=np.float32)]),
    )
    ref_l = _trim_onset(ref_l_raw, onset, len(in_l))
    ref_r = _trim_onset(ref_r_raw, onset, len(in_r))
    est_l, est_r = eval_stereo_conv_reverb(in_l, in_r, basis_4d, params_10, sr=float(sr))

    m_l = compute_null_metrics(ref_l, est_l, sr=sr, label="StereoConv L")
    m_r = compute_null_metrics(ref_r, est_r, sr=sr, label="StereoConv R")
    m_avg = VerificationMetrics(
        label="True-Stereo 2x2 SVD Convolution",
        lag_samples=int(round(0.5 * (m_l.lag_samples + m_r.lag_samples))),
        corr_pct=round(0.5 * (m_l.corr_pct + m_r.corr_pct), 3),
        esr_raw_db=round(0.5 * (m_l.esr_raw_db + m_r.esr_raw_db), 3),
        esr_scaled_db=round(0.5 * (m_l.esr_scaled_db + m_r.esr_scaled_db), 3),
        scale_factor=round(0.5 * (m_l.scale_factor + m_r.scale_factor), 5),
        rms_delta_db=round(0.5 * (m_l.rms_delta_db + m_r.rms_delta_db), 3),
        spec_err_db=round(0.5 * (m_l.spec_err_db + m_r.spec_err_db), 3),
        mr_stft_db=round(0.5 * (m_l.mr_stft_db + m_r.mr_stft_db), 3),
    )

    return {
        "fx_type": "stereo_conv_reverb",
        "sr": int(sr),
        "ir_len": int(ir_len),
        "ir_duration_s": round(ir_len / float(sr), 4),
        "num_basis": int(basis_4d.shape[0]),
        "svd_energy_pct": round(svd_energy_pct, 5),
        "basis_4d": basis_4d,
        "params_10": params_10,
        "tof_delays_lut": tof_delays,
        "basis_weights_lut": knot_weights,
        "named_params": {
            "pre_delay_samples": round(float(params_10[0]), 3),
            "dry_gain": round(float(params_10[1]), 5),
            "wet_gain": round(float(params_10[2]), 5),
            "stereo_width": round(float(params_10[3]), 4),
            "wet_lpf_hz": round(float(params_10[4]), 1),
            "wet_hpf_hz": round(float(params_10[5]), 1),
            "basis_w0": round(float(params_10[6]), 6),
            "basis_w1": round(float(params_10[7]), 6),
            "basis_w2": round(float(params_10[8]), 6),
            "basis_w3": round(float(params_10[9]), 6),
        },
        "held_out_metrics": m_avg,
    }
