"""
Linear Transfer-Function Extraction & Wiener-Hammerstein Cepstral Factorization.

Implements:
  - Settled bipolar symmetric small-signal impulse capture (`±1e-4`), cancelling DC/bias drift
    and preventing high-gain clipping during linear Bode measurement.
  - Hard-saturated log-spaced sine-sweep quadrature lock-in measurement of `H_post(f)` and
    FFT deconvolution `H_pre(f) = H_tot(f) / H_post(f)`.
  - Real-cepstrum Hilbert folding into causal minimum-phase FIRs (matching `cepstral_fir.rs`).
  - Non-additive `2^K` front-end switch-combination tensor capture.
  - Coupled 3D `(Bass x Middle x Treble)` tone-stack tensor capture indexed by cap switches.
  - 21-point Gain / Master / Presence bright-cap taper sweeps.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Sequence
import numpy as np

if TYPE_CHECKING:
    from .backends.base import TargetBackend

SR_DEFAULT = 48_000
NUM_FREQS = 64
FREQS_64 = np.logspace(math.log10(20.0), math.log10(20_000.0), NUM_FREQS).astype(np.float32)


def capture_bipolar_ir(
    backend: TargetBackend,
    ir_len: int = 1024,
    onset: int = 0,
    imp_amp: float = 1e-4,
    pre_pad: int = 128,
    auto_scale: bool = True,
) -> np.ndarray:
    """
    Captures a linear small-signal impulse response using symmetric bipolar impulses:
      h[n] = 0.5 * (y_+[n] - y_-[n]) / imp_amp

    When `auto_scale=True` (default), automatically steps `imp_amp` down if the output peak
    exceeds `0.05` (`-26 dBFS`), preventing high-gain amps (`+60 dB`) from clipping during
    linear Bode extraction.
    """
    total = pre_pad + onset + ir_len + 256
    start = pre_pad + onset

    def _run(amp: float) -> tuple[np.ndarray, float, float, float]:
        imp_pos = np.zeros(total, dtype=np.float32)
        imp_neg = np.zeros(total, dtype=np.float32)
        imp_pos[pre_pad] = np.float32(amp)
        imp_neg[pre_pad] = np.float32(-amp)

        backend.settle(full=False)
        y_pos = backend.render_mono(imp_pos)
        backend.settle(full=False)
        y_neg = backend.render_mono(imp_neg)

        yp = y_pos[start : start + ir_len].astype(np.float64)
        yn = y_neg[start : start + ir_len].astype(np.float64)
        pk = max(float(np.max(np.abs(yp))), float(np.max(np.abs(yn))))
        diff_half = 0.5 * (yp - yn)
        sig_pk = float(np.max(np.abs(diff_half)))
        # Pre-impulse differential window `[onset : start]` isolates true stochastic thermal hiss /
        # free-running hum (cancelling deterministic DC offset and never confusing post-impulse x^2 asymmetry!).
        if start - onset >= 16:
            pre_diff = 0.5 * (
                y_pos[onset:start].astype(np.float64) - y_neg[onset:start].astype(np.float64)
            )
            noise_rms = float(np.std(pre_diff))
        else:
            noise_rms = 0.0
        return (diff_half / amp).astype(np.float32), pk, sig_pk, noise_rms

    ir, pk_out, sig_pk, noise_rms = _run(float(imp_amp))
    if auto_scale and pk_out > 0.05 and imp_amp > 1e-6:
        safe_amp = max(1e-6, float(imp_amp) * (0.015 / pk_out))
        ir, _, _, _ = _run(safe_amp)
    elif (
        auto_scale
        and noise_rms > 1.0e-6
        and sig_pk < 35.0 * noise_rms
        and pk_out < 0.04
        and imp_amp < 0.05
    ):
        # Analog-modeled plugin has simulated tube/tape hiss comparable to `1e-4` impulse response:
        # step impulse amplitude UP into the clean small-signal linear region (`pk_out <= 0.05`)
        # and average 8 symmetric bipolar captures (+38 dB SNR boost, zero change on noiseless targets!).
        est_gain = max((sig_pk - 4.2 * noise_rms) / max(float(imp_amp), 1e-7), 0.35)
        sig_target = max(0.025, 35.0 * noise_rms)
        up_amp = min(0.12, max(float(imp_amp) * 25.0, sig_target / est_gain))
        ir_u0, pk_u0, _, _ = _run(up_amp)
        if pk_u0 > 0.14:
            up_amp = max(float(imp_amp) * 2.0, up_amp * (0.045 / pk_u0))
            ir_u0, _, _, _ = _run(up_amp)
        acc = ir_u0.astype(np.float64)
        for _ in range(7):
            ir_u, _, _, _ = _run(up_amp)
            acc += ir_u.astype(np.float64)
        ir = (acc / 8.0).astype(np.float32)
    return ir


def ir_to_bode64(ir: np.ndarray, sr: int = SR_DEFAULT, fft_n: int = 4096) -> np.ndarray:
    """Evaluates magnitude response (in dB) of an impulse response on `FREQS_64`."""
    spec = np.abs(np.fft.rfft(ir.astype(np.float64), n=fft_n)) + 1e-9
    freqs = np.fft.rfftfreq(fft_n, d=1.0 / sr)
    mag = np.interp(FREQS_64.astype(np.float64), freqs, spec)
    return (20.0 * np.log10(np.maximum(mag, 1e-9))).astype(np.float32)


def synthesize_min_phase_ir(
    base_ir: np.ndarray,
    delta_db_64: np.ndarray,
    sr: int = SR_DEFAULT,
    polarity: float = 1.0,
    out_len: int | None = None,
    fade_len: int = 64,
    fft_n: int = 2048,
) -> np.ndarray:
    """
    Synthesizes a causal minimum-phase FIR by folding `delta_db_64` via the real cepstrum
    and convolving with `base_ir`. Matches `dsp-core-rust/src/cepstral_fir.rs`.
    """
    if out_len is None:
        out_len = len(base_ir)
    half = fft_n // 2
    freqs_fft = np.arange(half + 1, dtype=np.float64) * sr / fft_n
    d_db = np.interp(freqs_fft, FREQS_64.astype(np.float64), delta_db_64.astype(np.float64))

    cep = np.zeros(fft_n, dtype=np.complex128)
    cep[: half + 1] = d_db * (math.log(10.0) / 20.0)
    cep[half + 1 :] = cep[1:half][::-1]

    c_time = np.fft.ifft(cep).real
    c_min = np.zeros(fft_n, dtype=np.float64)
    c_min[0] = c_time[0]
    c_min[1:half] = 2.0 * c_time[1:half]
    c_min[half] = c_time[half]
    h_min = np.exp(np.fft.fft(c_min))

    base_pad = np.zeros(fft_n, dtype=np.float64)
    base_pad[: min(len(base_ir), fft_n)] = base_ir[: min(len(base_ir), fft_n)]
    h = np.fft.ifft(np.fft.fft(base_pad) * h_min).real[:out_len] * polarity

    if fade_len > 1 and out_len >= fade_len:
        fade = np.ones(out_len, dtype=np.float64)
        fade[out_len - fade_len :] = 0.5 * (1.0 + np.cos(np.pi * np.arange(fade_len) / (fade_len - 1)))
        h *= fade
    return h.astype(np.float32)


def measure_post_ir_hard_sat(
    backend: TargetBackend,
    post_len: int = 64,
    drive_amp: float = 0.30,
    n_tones: int = 32,
    sr: int = SR_DEFAULT,
) -> np.ndarray:
    """
    Measures the post-clipping filter `H_post(f)` via hard-saturated quadrature lock-in sine tones.

    When a nonlinear stage is driven hard into its rails, its fundamental output amplitude
    converges toward a frequency-flat square-wave fundamental `(4/pi) * rail`, so output
    magnitude variation across frequency directly reveals the post-clipping filter `H_post(f)`.
    """
    test_freqs = np.logspace(math.log10(30.0), math.log10(16_000.0), n_tones)
    amps = np.zeros(n_tones, dtype=np.float64)
    dur_n = int(0.08 * sr)
    skip_n = int(0.025 * sr)
    t = np.arange(dur_n, dtype=np.float64) / sr
    t_eval = t[skip_n:]

    for idx, f in enumerate(test_freqs):
        tone = (drive_amp * np.sin(2.0 * math.pi * f * t)).astype(np.float32)
        backend.settle(full=False)
        y = backend.render_mono(tone).astype(np.float64)[skip_n:]
        # Quadrature lock-in fundamental extraction
        c = np.cos(2.0 * math.pi * f * t_eval)
        s = np.sin(2.0 * math.pi * f * t_eval)
        a_cos = 2.0 * np.mean(y * c)
        a_sin = 2.0 * np.mean(y * s)
        amps[idx] = math.hypot(a_cos, a_sin)

    # Normalize to 0 dB at ~400 Hz passband reference so gain stays in H_pre
    ref_idx = int(np.argmin(np.abs(test_freqs - 400.0)))
    ref_amp = max(amps[ref_idx], 1e-7)
    post_db_tones = np.clip(20.0 * np.log10(np.maximum(amps, 1e-7) / ref_amp), -36.0, 12.0)
    post_db_64 = np.interp(FREQS_64.astype(np.float64), test_freqs, post_db_tones).astype(np.float32)

    dirac = np.zeros(post_len, dtype=np.float32)
    dirac[0] = 1.0
    ir_post = synthesize_min_phase_ir(dirac, post_db_64, sr=sr, out_len=post_len, fade_len=12)
    return ir_post


def deconvolve_pre_from_total(
    h_tot: np.ndarray,
    h_post: np.ndarray,
    pre_len: int = 1024,
    eps: float = 1e-4,
) -> np.ndarray:
    """Computes `H_pre(f) = H_tot(f) / H_post(f)` so `H_pre * H_post == H_tot` linearly."""
    nfft = 1 << (max(len(h_tot), len(h_post), pre_len) * 2 - 1).bit_length()
    H_tot = np.fft.rfft(h_tot.astype(np.float64), n=nfft)
    H_post = np.fft.rfft(h_post.astype(np.float64), n=nfft)
    H_pre = H_tot * np.conj(H_post) / (np.abs(H_post) ** 2 + eps * eps)
    h_pre = np.fft.irfft(H_pre, n=nfft)[:pre_len]
    fade = np.ones(pre_len, dtype=np.float64)
    if pre_len >= 64:
        fade[-64:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(64) / 63.0))
    return (h_pre * fade).astype(np.float32)


def capture_switch_combo_tensor(
    backend: TargetBackend,
    switch_pids: list[int],
    ref_bode_64: np.ndarray,
    onset: int = 0,
    imp_amp: float = 1e-4,
) -> np.ndarray:
    """
    Captures exact non-additive dB deltas across all `2^K` combinations of coupled
    front-end passive switches (`shape = (2**K, 64)`).
    """
    k = len(switch_pids)
    n_combos = 1 << k
    combos = np.zeros((n_combos, NUM_FREQS), dtype=np.float32)
    for mask in range(n_combos):
        for bit, pid in enumerate(switch_pids):
            backend.set_param_norm(pid, 1.0 if ((mask >> bit) & 1) else 0.0)
        backend.settle(full=False)
        ir = capture_bipolar_ir(backend, ir_len=1024, onset=onset, imp_amp=imp_amp)
        combos[mask] = np.clip(ir_to_bode64(ir, sr=backend.sr) - ref_bode_64, -36.0, 36.0)
    return combos


def capture_tonestack_3d(
    backend: TargetBackend,
    pid_bass: int,
    pid_mid: int,
    pid_treble: int,
    onset: int = 0,
    imp_amp: float = 1e-4,
    grid_pts: list[float] | None = None,
) -> np.ndarray:
    """Captures a coupled `5x5x5` `(Bass x Middle x Treble)` Bode tensor (`shape = (5,5,5,64)`)."""
    pts = grid_pts or [0.0, 0.25, 0.5, 0.75, 1.0]
    n = len(pts)
    cube = np.zeros((n, n, n, NUM_FREQS), dtype=np.float32)
    for bi, b in enumerate(pts):
        backend.set_param(pid_bass, b)
        for mi, m in enumerate(pts):
            backend.set_param(pid_mid, m)
            for ti, t in enumerate(pts):
                backend.set_param(pid_treble, t)
                ir = capture_bipolar_ir(backend, ir_len=1024, onset=onset, imp_amp=imp_amp)
                cube[bi, mi, ti] = ir_to_bode64(ir, sr=backend.sr)
    return cube


def capture_knob_bode_21(
    backend: TargetBackend,
    pid: int,
    onset: int = 0,
    imp_amp: float = 1e-4,
    min_val: float = 0.01,
) -> np.ndarray:
    """Captures a 21-point `[0.0 .. 1.0]` Bode taper curve (`shape = (21, 64)`)."""
    table = np.zeros((21, NUM_FREQS), dtype=np.float32)
    for i in range(21):
        val = max(min_val, i * 0.05)
        backend.set_param(pid, val)
        ir = capture_bipolar_ir(backend, ir_len=1024, onset=onset, imp_amp=imp_amp)
        table[i] = ir_to_bode64(ir, sr=backend.sr)
    return table


# ==============================================================================
# v3.5 Hum-Immune Schroeder Multi-Sine Complex Bode, Midband Gain Calibration,
# Coarse-Delay Phase Unwrapping, Interactive 2D Pot Grids & Kink Sampling
# ==============================================================================


def build_hum_immune_multisine(
    n_fft: int = 8192,
    sr: int = SR_DEFAULT,
    mains_hz: float = 60.0,
    f_min: float = 28.0,
    f_max: float = 19_500.0,
    n_tones: int = 62,
    guard_hz: float = 7.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs a low-crest-factor Schroeder-phase orthogonal multi-sine whose FFT bins
    explicitly exclude mains hum harmonics (`mains_hz * 1..5`, plus `50 Hz * 1..4`).

    Prevents `-85..-110 dBFS` simulated analog mains hum in vintage tube plugins from
    corrupting low-frequency (`80–300 Hz`) phase measurements during complex Bode ID.
    """
    raw_freqs = np.geomspace(f_min, min(f_max, sr * 0.45), n_tones)
    bins = sorted(set(int(round(f * n_fft / sr)) for f in raw_freqs))
    hum_freqs = [mains_hz * k for k in range(1, 6)] + [50.0 * k for k in range(1, 5)]
    clean_bins = [
        k
        for k in bins
        if 4 <= k < n_fft // 2 - 2
        and not any(abs(k * sr / n_fft - h) < guard_hz for h in hum_freqs)
    ]
    bins_arr = np.array(clean_bins, dtype=np.int32)
    freqs_arr = (bins_arr * (sr / n_fft)).astype(np.float64)
    k_cnt = len(bins_arr)
    phases = np.array([-math.pi * i * (i + 1) / max(k_cnt, 1) for i in range(k_cnt)], dtype=np.float64)
    t = np.arange(n_fft, dtype=np.float64) / sr
    sig = np.zeros(n_fft, dtype=np.float64)
    for k, ph in zip(bins_arr, phases):
        sig += np.cos(2.0 * math.pi * (k * sr / n_fft) * t + ph)
    sig /= float(np.max(np.abs(sig)) + 1e-12)
    return bins_arr, freqs_arr, sig.astype(np.float32)


def measure_hum_immune_bode(
    backend: TargetBackend,
    ms_sig: np.ndarray,
    bins_arr: np.ndarray,
    onset: int = 0,
    amp: float = 0.005,
    pad_pre: int = 2048,
    pad_post: int = 512,
) -> np.ndarray:
    """
    Measures complex transfer function `H(f)` at `bins_arr` by averaging 2 steady-state
    periods of a 3-period hum-immune Schroeder multi-sine (zero spectral leakage).
    """
    n = len(ms_sig)
    x = np.tile(ms_sig, 3) * np.float32(amp)
    buf = np.zeros(pad_pre + len(x) + onset + pad_post, dtype=np.float32)
    buf[pad_pre : pad_pre + len(x)] = x
    y = backend.render_mono(buf)
    start = pad_pre + onset
    yl = y[start : start + len(x)]
    X = np.fft.rfft(ms_sig.astype(np.float64) * float(amp))
    Y1 = np.fft.rfft(yl[n : 2 * n].astype(np.float64))
    Y2 = np.fft.rfft(yl[2 * n : 3 * n].astype(np.float64))
    Y = 0.5 * (Y1 + Y2)
    return (Y[bins_arr] / (X[bins_arr] + 1e-18)).astype(np.complex128)


def measure_midband_linear_gain(
    backend: TargetBackend,
    freq_hz: float = 600.0,
    amp: float = 0.002,
    onset: int = 0,
    n_samples: int = 4096,
    pad_pre: int = 2048,
) -> tuple[float, float]:
    """
    Coherent quadrature lock-in probe at `freq_hz` (`600 Hz` default, off mains harmonics)
    for bias-free linear speaker-cab / room / spring IR gain calibration and pot taper mapping.
    Returns `(mag_l, mag_r)`.
    """
    sr = float(backend.sr)
    t = np.arange(n_samples, dtype=np.float64) / sr
    c = np.cos(2.0 * math.pi * freq_hz * t)
    s = np.sin(2.0 * math.pi * freq_hz * t)
    x = (amp * c).astype(np.float32)
    buf = np.zeros(pad_pre + n_samples + onset + 512, dtype=np.float32)
    buf[pad_pre : pad_pre + n_samples] = x
    yl, yr = backend.render_stereo(buf, buf)
    st = pad_pre + onset
    yl = yl[st : st + n_samples].astype(np.float64)
    yr = yr[st : st + n_samples].astype(np.float64)
    sl = slice(n_samples // 4, 3 * n_samples // 4)
    ml = math.hypot(2.0 * float(np.mean(yl[sl] * c[sl])), 2.0 * float(np.mean(yl[sl] * s[sl]))) / amp
    mr = math.hypot(2.0 * float(np.mean(yr[sl] * c[sl])), 2.0 * float(np.mean(yr[sl] * s[sl]))) / amp
    return ml, mr


def build_kink_aware_knots(
    default_val: float | None = None,
    n_uniform: int = 21,
) -> np.ndarray:
    """
    Returns sorted `[0.0 .. 1.0]` pot sampling knots guaranteed to include `0.5` (center-tap
    taper kink) and `default_val` alongside `n_uniform` uniform points.
    """
    pts = set(round(float(v), 6) for v in np.linspace(0.0, 1.0, n_uniform))
    pts.add(0.5)
    if default_val is not None and 0.0 <= float(default_val) <= 1.0:
        pts.add(round(float(default_val), 6))
    return np.array(sorted(pts), dtype=np.float32)


def sample_interactive_2d_gain_grid(
    backend: TargetBackend,
    pid_a: int,
    pid_b: int,
    knots: Sequence[float] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    freq_hz: float = 600.0,
    amp: float = 0.001,
    onset: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Measures a 2D coupled linear gain matrix across interactive passive dual-volume circuits
    (e.g., 5E3 tweed Inst x Mic cross-loading or jumpered dual-channel amps).
    """
    k_arr = np.array(list(knots), dtype=np.float32)
    grid = np.zeros((len(k_arr), len(k_arr)), dtype=np.float32)
    for ia, va in enumerate(k_arr):
        backend.set_param_norm(pid_a, float(va))
        for ib, vb in enumerate(k_arr):
            backend.set_param_norm(pid_b, float(vb))
            backend.settle(full=False)
            ml, _ = measure_midband_linear_gain(backend, freq_hz=freq_hz, amp=amp, onset=onset)
            grid[ia, ib] = ml
    return k_arr, grid


def extract_empirical_opto_bulb_lut(
    env_1khz: np.ndarray,
    env_sr: float = 1000.0,
    lut_len: int = 64,
) -> dict[str, Any]:
    """
    Extracts empirical optical tremolo LFO rate (`Hz`), modulation depth, and a normalized
    `lut_len`-point bulb transfer table (`0.0 = peak gain`, `1.0 = deepest trough`) from a
    demodulated carrier envelope.
    """
    e = np.asarray(env_1khz, dtype=np.float64)
    if len(e) > 250:
        e = e[200:]  # trim initial transient
    e0 = e - np.mean(e)
    spec = np.abs(np.fft.rfft(e0 * np.hanning(len(e0))))
    freqs = np.fft.rfftfreq(len(e0), 1.0 / env_sr)
    mask = (freqs >= 0.4) & (freqs <= 25.0)
    rate_hz = float(freqs[mask][int(np.argmax(spec[mask]))])
    e_max = float(np.percentile(e, 99.5))
    e_min = float(np.percentile(e, 0.5))
    depth = float(np.clip((e_max - e_min) / (e_max + 1e-12), 0.0, 0.995))

    # Fold cycles at `rate_hz` onto `lut_len` phase bins aligned with peak gain at phase 0
    period = env_sr / max(rate_hz, 0.25)
    t_idx = np.arange(len(e), dtype=np.float64)
    # Find dominant fundamental phase to align crest at bin 0
    z = np.mean(e0 * np.exp(-2j * math.pi * rate_hz * t_idx / env_sr))
    ph0 = float(np.angle(z))
    phases = ((2.0 * math.pi * rate_hz * t_idx / env_sr) + ph0) % (2.0 * math.pi)
    bins = np.floor(phases / (2.0 * math.pi) * lut_len).astype(np.int32) % lut_len
    acc = np.zeros(lut_len, dtype=np.float64)
    cnt = np.zeros(lut_len, dtype=np.float64)
    for b, val in zip(bins, e):
        acc[b] += val
        cnt[b] += 1.0
    valid = cnt > 0
    prof = np.interp(
        np.arange(lut_len),
        np.where(valid)[0],
        acc[valid] / cnt[valid],
        period=lut_len,
    )
    # Normalize to bulb attenuation `0.0 = peak gain, 1.0 = deepest trough`
    p_hi, p_lo = float(np.max(prof)), float(np.min(prof))
    bulb_lut = np.clip((p_hi - prof) / (p_hi - p_lo + 1e-12), 0.0, 1.0)
    return {
        "rate_hz": rate_hz,
        "depth": depth,
        "bulb_lut": bulb_lut.astype(np.float32),
    }
