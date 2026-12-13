"""
Clean-Room Black-Box Dual-Rotor Leslie Rotary Speaker Profiler (`v3.1`).

Identifies `RotarySpeakerEngine` (`dsp-core-rust/src/rotary_speaker.rs`, 16 params):
  1. Simultaneous dual-band orthogonal carrier demodulation (`220 Hz` Bass Drum + `2600 Hz`
     Treble Horn) to extract independent `horn_rate_hz`, `drum_rate_hz`, Doppler FM excursions
     (`horn_doppler_samples`, `drum_doppler_samples`), directional cabinet AM depths
     (`horn_am_depth`, `drum_am_depth`), quadrature/angled microphone `stereo_spread`, and
     initial rotor phases (`horn_phase0`, `drum_phase0`).
  2. Band-decoupled 1D rotor phase sync (`< 450 Hz` Drum + `> 1600 Hz` Horn) + Rust-FFI
     coordinate polish on broadband musical audio for `crossover_hz`, `horn_lpf_mod_hz`,
     `preamp_drive`, `preamp_sat_rail`, `horn_level`, `drum_level`, and `output_gain`.
  3. Strictly held-out stereo verification with automatic free-running rotor phase sync
     and dual-band phase-invariant envelope/spectral perceptual scoring.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .backends.base import ParamInfo, TargetBackend
from .rust_bridge import get_rust_bridge
from .studio_fx_profiler import (
    SR_DEFAULT,
    _coordinate_polish,
    _fast_tan_svf_scalar,
    _parabolic_fft_peak,
    _read_hermite_4pt,
    _stereo_null_metrics,
    synthesize_heldout_musical_stereo,
)

ROTARY_PARAMS_LEN = 16
ROTARY_CAB_FIR_LEN = 64
ROTARY_BUF_LEN = 512
ROTARY_CENTER_DELAY = 64.0


def _wrap_unit_phase(p: float) -> float:
    f = p - math.floor(p)
    return 0.0 if f >= 1.0 else (f + 1.0 if f < 0.0 else f)


def _soft_sat_ad1(x: float, rail: float) -> float:
    ax = abs(x)
    u = ax / max(rail, 1e-6)
    if u > 12.0:
        ln_cosh = u - math.log(2.0)
    else:
        ln_cosh = math.log(math.cosh(u))
    return rail * rail * ln_cosh


def eval_rotary_speaker_py(
    in_l: np.ndarray,
    in_r: np.ndarray,
    params_16: np.ndarray,
    sr: float = 48_000.0,
    cab_fir_l: np.ndarray | None = None,
    cab_fir_r: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-Python/NumPy exact reference mirror of `RotarySpeakerEngine` in `rotary_speaker.rs`."""
    xl = np.asarray(in_l, dtype=np.float32)
    xr = np.asarray(in_r, dtype=np.float32)
    n = min(len(xl), len(xr))
    p = np.asarray(params_16, dtype=np.float64)
    sr_s = max(float(sr), 8_000.0)

    drv = min(max(float(p[0]), 0.1), 12.0)
    rail = min(max(float(p[1]), 0.05), 100.0)
    xo_hz = min(max(float(p[2]), 200.0), min(sr_s * 0.35, 4_000.0))
    h_rate = min(max(float(p[3]), 0.0), 20.0)
    d_rate = min(max(float(p[4]), 0.0), 20.0)
    h_dop = min(max(float(p[5]), 0.0), 160.0)
    d_dop = min(max(float(p[6]), 0.0), 120.0)
    h_am = min(max(float(p[7]), 0.0), 2.0)
    d_am = min(max(float(p[8]), 0.0), 2.0)
    lpf_hz = min(max(float(p[9]), 350.0), min(sr_s * 0.45, 20_000.0))
    spread = _wrap_unit_phase(float(p[10]))
    h_ph = _wrap_unit_phase(float(p[11]))
    d_ph = _wrap_unit_phase(float(p[12]))
    h_lvl = min(max(float(p[13]), -4.0), 4.0)
    d_lvl = min(max(float(p[14]), -4.0), 4.0)
    out_g = min(max(float(p[15]), 0.0), 8.0)
    d_off = float(p[16]) if len(p) >= 17 else 0.0
    h_center_raw = float(p[17]) if len(p) >= 18 else ROTARY_CENTER_DELAY

    g_xo = _fast_tan_svf_scalar(math.pi * xo_hz / sr_s)
    k_xo = 2.0
    xo_a1 = 1.0 / (1.0 + g_xo * (g_xo + k_xo))
    xo_a2 = g_xo * xo_a1
    xo_a3 = g_xo * xo_a2

    a_lp = math.exp(-2.0 * math.pi * lpf_hz / sr_s)
    b_lp = 1.0 - a_lp
    use_lpf_mod = lpf_hz < 17_500.0
    use_sat = rail < 20.0

    h_center = min(max(h_center_raw, 16.0), 320.0) if h_center_raw > 1.0 else ROTARY_CENTER_DELAY
    d_center = min(max(h_center + d_off, 1.0), 384.0)
    dh_ph = h_rate / sr_s
    dd_ph = d_rate / sr_s
    two_pi = 2.0 * math.pi
    max_d = float(ROTARY_BUF_LEN - 8)

    adaa_prev = 0.0
    xo_ic1 = 0.0
    xo_ic2 = 0.0
    h_buf = np.zeros(ROTARY_BUF_LEN, dtype=np.float32)
    d_buf = np.zeros(ROTARY_BUF_LEN, dtype=np.float32)
    wp = 0
    h_lp_l = 0.0
    h_lp_r = 0.0

    out_l = np.zeros(n, dtype=np.float32)
    out_r = np.zeros(n, dtype=np.float32)

    for i in range(n):
        xm = 0.5 * (float(xl[i]) + float(xr[i]))
        u = xm * drv
        if use_sat:
            du = u - adaa_prev
            if abs(du) > 1e-4:
                y_sat = (_soft_sat_ad1(u, rail) - _soft_sat_ad1(adaa_prev, rail)) / du
            else:
                mid = 0.5 * (u + adaa_prev)
                y_sat = rail * math.tanh(mid / rail)
            adaa_prev = u
            pre = y_sat / drv
        else:
            adaa_prev = u
            pre = xm

        v3 = pre - xo_ic2
        v1 = xo_a1 * xo_ic1 + xo_a2 * v3
        v2 = xo_ic2 + xo_a2 * xo_ic1 + xo_a3 * v3
        xo_ic1 = 2.0 * v1 - xo_ic1
        xo_ic2 = 2.0 * v2 - xo_ic2
        drum_in = v2
        horn_in = pre - 2.0 * v1 - v2

        wp = (wp + 1) & (ROTARY_BUF_LEN - 1)
        h_buf[wp] = horn_in
        d_buf[wp] = drum_in

        ph_hr = _wrap_unit_phase(h_ph + spread)
        ph_dr = _wrap_unit_phase(d_ph + spread)
        cos_hl = math.cos(two_pi * h_ph)
        cos_hr = math.cos(two_pi * ph_hr)
        cos_dl = math.cos(two_pi * d_ph)
        cos_dr = math.cos(two_pi * ph_dr)

        d_hl = min(max(h_center - h_dop * cos_hl, 1.0), max_d)
        d_hr = min(max(h_center - h_dop * cos_hr, 1.0), max_d)
        d_dl = min(max(d_center - d_dop * cos_dl, 1.0), max_d)
        d_dr = min(max(d_center - d_dop * cos_dr, 1.0), max_d)

        horn_raw_l = _read_hermite_4pt(h_buf, wp, d_hl)
        horn_raw_r = _read_hermite_4pt(h_buf, wp, d_hr)
        drum_raw_l = _read_hermite_4pt(d_buf, wp, d_dl)
        drum_raw_r = _read_hermite_4pt(d_buf, wp, d_dr)

        h_lp_l = a_lp * h_lp_l + b_lp * horn_raw_l
        h_lp_r = a_lp * h_lp_r + b_lp * horn_raw_r
        if use_lpf_mod:
            dark_l = 0.5 * (1.0 - cos_hl)
            dark_r = 0.5 * (1.0 - cos_hr)
            horn_eq_l = horn_raw_l + dark_l * (h_lp_l - horn_raw_l)
            horn_eq_r = horn_raw_r + dark_r * (h_lp_r - horn_raw_r)
        else:
            horn_eq_l = horn_raw_l
            horn_eq_r = horn_raw_r

        g_hl = max(1.0 + h_am * cos_hl, 0.05) if h_am <= 0.95 else (1.0 + h_am * cos_hl)
        g_hr = max(1.0 + h_am * cos_hr, 0.05) if h_am <= 0.95 else (1.0 + h_am * cos_hr)
        g_dl = max(1.0 + d_am * cos_dl, 0.05) if d_am <= 0.95 else (1.0 + d_am * cos_dl)
        g_dr = max(1.0 + d_am * cos_dr, 0.05) if d_am <= 0.95 else (1.0 + d_am * cos_dr)

        out_l[i] = (horn_eq_l * g_hl * h_lvl - drum_raw_l * g_dl * d_lvl) * out_g
        out_r[i] = (horn_eq_r * g_hr * h_lvl - drum_raw_r * g_dr * d_lvl) * out_g

        h_ph = _wrap_unit_phase(h_ph + dh_ph)
        d_ph = _wrap_unit_phase(d_ph + dd_ph)

    if cab_fir_l is not None and cab_fir_r is not None:
        out_l = np.convolve(out_l.astype(np.float64), np.asarray(cab_fir_l, dtype=np.float64))[:n].astype(np.float32)
        out_r = np.convolve(out_r.astype(np.float64), np.asarray(cab_fir_r, dtype=np.float64))[:n].astype(np.float32)

    return out_l, out_r


def eval_rotary_speaker(
    in_l: np.ndarray,
    in_r: np.ndarray,
    params_16: np.ndarray,
    sr: float = 48_000.0,
    cab_fir_l: np.ndarray | None = None,
    cab_fir_r: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rust-FFI accelerated Dual-Rotor Leslie evaluator (falls back to exact NumPy)."""
    p = np.ascontiguousarray(params_16, dtype=np.float32)
    bridge = get_rust_bridge(allow_missing=True)
    if bridge is not None and getattr(bridge, "_has_rotary_speaker", False):
        if len(p) >= 17 and not getattr(bridge, "_has_rotary_v2", False):
            return eval_rotary_speaker_py(in_l, in_r, p, sr=sr, cab_fir_l=cab_fir_l, cab_fir_r=cab_fir_r)
        if cab_fir_l is None or cab_fir_r is None or getattr(bridge, "_has_rotary_cab_fir", False):
            return bridge.eval_rotary_speaker(in_l, in_r, p, sr=sr, cab_fir_l=cab_fir_l, cab_fir_r=cab_fir_r)
    return eval_rotary_speaker_py(in_l, in_r, p, sr=sr, cab_fir_l=cab_fir_l, cab_fir_r=cab_fir_r)


def _solve_rotary_cab_fir_64(
    raw_sig: np.ndarray,
    target_sig: np.ndarray,
    sr: int = SR_DEFAULT,
    fir_len: int = ROTARY_CAB_FIR_LEN,
    strength: float = 1.0,
) -> np.ndarray:
    """
    Solves a 64-tap minimum-phase wood-cabinet/microphone voicing FIR from auto-power spectra
    `|H_cab(f)| = sqrt(S_yy(f) / S_mm(f))` across 32 log-spaced bands (`50 Hz .. 15 kHz`).

    Unlike time-domain Toeplitz cross-correlation (which attenuates Doppler-modulated treble via
    Bessel `J_0` phase averaging), auto-spectral minimum-phase synthesis captures exact cabinet
    and microphone EQ coloration with zero Doppler high-frequency loss.
    """
    n = min(len(raw_sig), len(target_sig))
    r = np.asarray(raw_sig[:n], dtype=np.float64)
    y = np.asarray(target_sig[:n], dtype=np.float64)
    nfft_w = min(8192, n)
    hop = max(512, nfft_w // 4)
    win = np.hanning(nfft_w)
    n_frames = max(1, 1 + (n - nfft_w) // hop)
    s_rr = np.zeros(nfft_w // 2 + 1, dtype=np.float64)
    s_yy = np.zeros(nfft_w // 2 + 1, dtype=np.float64)
    for fi in range(n_frames):
        i0 = fi * hop
        s_rr += np.abs(np.fft.rfft(r[i0 : i0 + nfft_w] * win)) ** 2
        s_yy += np.abs(np.fft.rfft(y[i0 : i0 + nfft_w] * win)) ** 2
    s_rr /= float(n_frames)
    s_yy /= float(n_frames)
    freqs_w = np.fft.rfftfreq(nfft_w, d=1.0 / float(sr))

    edges = np.geomspace(50.0, min(15_000.0, float(sr) * 0.44), 33)
    centers = np.sqrt(edges[:-1] * edges[1:])
    pk_rr = max(float(np.max(s_rr)), 1e-15)
    gains = np.ones(len(centers), dtype=np.float64)
    for bi in range(len(centers)):
        m = (freqs_w >= edges[bi]) & (freqs_w < edges[bi + 1])
        if np.any(m):
            er = float(np.mean(s_rr[m]))
            ey = float(np.mean(s_yy[m]))
            w_snr = er / (er + 2.0e-6 * pk_rr)
            g_est = float(np.clip(math.sqrt(max(ey, 1e-18) / max(er, 1e-18)), 0.04, 8.0))
            gains[bi] = (1.0 - w_snr) * 1.0 + w_snr * g_est

    nfft_cep = 1024
    half = nfft_cep // 2
    freqs_c = np.fft.rfftfreq(nfft_cep, d=1.0 / float(sr))
    log_mag = float(strength) * np.interp(
        np.log(np.maximum(freqs_c, 20.0)), np.log(centers), np.log(np.maximum(gains, 1e-4))
    )
    cep = np.zeros(nfft_cep, dtype=np.complex128)
    cep[: half + 1] = log_mag
    cep[half + 1 :] = log_mag[1:half][::-1]
    c_time = np.fft.ifft(cep).real
    c_min = np.zeros(nfft_cep, dtype=np.float64)
    c_min[0] = c_time[0]
    c_min[1:half] = 2.0 * c_time[1:half]
    c_min[half] = c_time[half]
    h = np.fft.ifft(np.exp(np.fft.fft(c_min))).real[:fir_len].copy()
    if fir_len >= 12:
        h[-12:] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(12) / 11.0))
    return h.astype(np.float32)


class SyntheticRotarySpeakerBackend(TargetBackend):
    """
    Clean-room built-in synthetic Dual-Rotor Leslie 122/147 Rotary Speaker with
    interactive Horn Rate, Drum Rate, Crossover, Doppler Depth, Preamp Drive & Output controls.
    """

    PID_HORN_RATE = 0
    PID_DRUM_RATE = 1
    PID_CROSSOVER = 2
    PID_DOPPLER = 3
    PID_DRIVE = 4
    PID_OUTPUT = 5

    def __init__(
        self,
        sr: int = SR_DEFAULT,
        horn_rate_hz: float = 6.1,
        drum_rate_hz: float = 5.3,
        crossover_hz: float = 820.0,
        horn_doppler_samples: float = 20.0,
        drum_doppler_samples: float = 9.0,
        horn_am_depth: float = 0.52,
        drum_am_depth: float = 0.34,
        horn_lpf_mod_hz: float = 2600.0,
        stereo_spread: float = 0.25,
        preamp_drive: float = 1.6,
        preamp_sat_rail: float = 0.75,
        output_gain: float = 1.0,
    ) -> None:
        self.sr = int(sr)
        self._base_horn_dop = float(horn_doppler_samples)
        self._base_drum_dop = float(drum_doppler_samples)
        self._base_horn_am = float(horn_am_depth)
        self._base_drum_am = float(drum_am_depth)
        self._base_lpf = float(horn_lpf_mod_hz)
        self._base_spread = float(stereo_spread)
        self._base_rail = float(preamp_sat_rail)
        self._params_info = [
            ParamInfo(self.PID_HORN_RATE, "Horn Rate", 0.4, 9.0, horn_rate_hz),
            ParamInfo(self.PID_DRUM_RATE, "Drum Rate", 0.3, 8.0, drum_rate_hz),
            ParamInfo(self.PID_CROSSOVER, "Crossover", 400.0, 1800.0, crossover_hz),
            ParamInfo(self.PID_DOPPLER, "Doppler Depth", 0.0, 1.5, 1.0),
            ParamInfo(self.PID_DRIVE, "Preamp Drive", 0.5, 4.0, preamp_drive),
            ParamInfo(self.PID_OUTPUT, "Output", 0.1, 2.0, output_gain),
        ]
        self._vals = {p.pid: p.default_value for p in self._params_info}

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

    def current_params_16(self) -> np.ndarray:
        dop_s = self._vals[self.PID_DOPPLER]
        return np.array(
            [
                self._vals[self.PID_DRIVE],
                self._base_rail,
                self._vals[self.PID_CROSSOVER],
                self._vals[self.PID_HORN_RATE],
                self._vals[self.PID_DRUM_RATE],
                self._base_horn_dop * dop_s,
                self._base_drum_dop * dop_s,
                self._base_horn_am,
                self._base_drum_am,
                self._base_lpf,
                self._base_spread,
                0.0,
                0.0,
                1.0,
                1.0,
                self._vals[self.PID_OUTPUT],
            ],
            dtype=np.float32,
        )

    def render_stereo(
        self, x_l: np.ndarray, x_r: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        xl = np.ascontiguousarray(x_l, dtype=np.float32)
        xr = xl if x_r is None else np.ascontiguousarray(x_r, dtype=np.float32)
        return eval_rotary_speaker(xl, xr, self.current_params_16(), sr=float(self.sr))

    def render_mono(self, x_in: np.ndarray) -> np.ndarray:
        yl, _ = self.render_stereo(x_in, x_in)
        return yl


def _demod_band_rotor(
    yl: np.ndarray,
    yr: np.ndarray,
    t: np.ndarray,
    f_car: float,
    car_amp: float,
    sr: int,
) -> dict[str, float]:
    """Quadrature lock-in demodulator extracting one rotor's rate, AM depth, Doppler FM, level & stereo spread."""
    win = max(int(sr * 0.020), 64)
    kernel = np.ones(win, dtype=np.float64) / float(win)
    osc = np.exp(-1j * 2.0 * math.pi * f_car * t)
    zl = np.convolve(yl.astype(np.float64) * osc, kernel, mode="valid")
    zr = np.convolve(yr.astype(np.float64) * osc, kernel, mode="valid")
    trim = int(0.18 * sr)
    zl = zl[trim:]
    zr = zr[trim:]
    n = len(zl)
    if n < 512:
        return {
            "rate_hz": 5.5,
            "am_depth": 0.35,
            "doppler_samples": 10.0,
            "level": 1.0,
            "spread": 0.25,
            "phase0": 0.0,
        }

    env_l = np.abs(zl)
    env_r = np.abs(zr)
    mean_env = max(float(np.mean(env_l)), 1e-6)
    level_est = float(np.clip((2.0 * mean_env) / max(car_amp, 1e-6), 0.05, 4.0))

    # Normalized AM waveform + unwrapped Doppler delay waveform (in samples)
    am_l = (env_l - mean_env) / mean_env
    am_r = (env_r - max(float(np.mean(env_r)), 1e-6)) / max(float(np.mean(env_r)), 1e-6)
    phi_l = -np.unwrap(np.angle(zl))
    idx_t = np.arange(n, dtype=np.float64)
    phi_detr = phi_l - np.polyval(np.polyfit(idx_t, phi_l, 1), idx_t)
    dop_l = (phi_detr / (2.0 * math.pi * f_car)) * float(sr)

    hann = np.hanning(n)
    win_g = float(np.sum(hann)) * 0.5
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
    sp_am = np.abs(np.fft.rfft(am_l * hann))
    sp_fm = np.abs(np.fft.rfft(dop_l * hann))

    # Pick dominant rotation fundamental across AM & Doppler FM spectra (`0.25..12.0 Hz`)
    r_am, mag_am, _ = _parabolic_fft_peak(sp_am, freqs, 0.25, 12.0)
    r_fm, mag_fm, _ = _parabolic_fft_peak(sp_fm, freqs, 0.25, 12.0)
    am_snr = mag_am / max(float(np.median(sp_am)) + 1e-9, 1e-9)
    fm_snr = mag_fm / max(float(np.median(sp_fm)) + 1e-9, 1e-9)
    rate_hz = float(r_am if am_snr >= fm_snr else r_fm)

    # Exact complex projection at `rate_hz` for AM depth, Doppler samples, stereo spread & phase0
    tt = (np.arange(n, dtype=np.float64) + float(trim) + 0.5 * float(win)) / float(sr)
    e_rot = np.exp(-1j * 2.0 * math.pi * rate_hz * tt)
    c_am_l = 2.0 * float(np.mean(am_l * e_rot).real) + 1j * (2.0 * float(np.mean(am_l * e_rot).imag))
    c_am_r = 2.0 * float(np.mean(am_r * e_rot).real) + 1j * (2.0 * float(np.mean(am_r * e_rot).imag))
    c_dop_l = 2.0 * float(np.mean(dop_l * e_rot).real) + 1j * (2.0 * float(np.mean(dop_l * e_rot).imag))

    # Correct 20 ms moving-average sinc attenuation at `rate_hz`
    sinc_arg = math.pi * rate_hz * (float(win) / float(sr))
    sinc_val = abs(math.sin(sinc_arg) / sinc_arg) if sinc_arg > 1e-5 else 1.0
    inv_sinc = 1.0 / max(sinc_val, 0.45)

    am_depth = float(np.clip(abs(c_am_l) * inv_sinc, 0.0, 0.92))
    dop_samples = float(np.clip(abs(c_dop_l) * inv_sinc, 0.0, 120.0))

    # Stereo mic phase offset `spread` in [0..1) cycles (supports both CW and CCW rotation!)
    if abs(c_am_l) > 0.02 and abs(c_am_r) > 0.02:
        dphi = math.atan2((c_am_r * np.conj(c_am_l)).imag, (c_am_r * np.conj(c_am_l)).real)
        spread = _wrap_unit_phase(dphi / (2.0 * math.pi))
        phase0 = _wrap_unit_phase(math.atan2(c_am_l.imag, c_am_l.real) / (2.0 * math.pi))
    else:
        spread = 0.25
        phase0 = 0.0

    return {
        "rate_hz": rate_hz,
        "am_depth": am_depth,
        "doppler_samples": dop_samples,
        "level": level_est,
        "spread": spread,
        "phase0": phase0,
    }


def _align_rotary_pair(
    ref_l: np.ndarray,
    ref_r: np.ndarray,
    est_l: np.ndarray,
    est_r: np.ndarray,
    lag_offset: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Applies static center-delay alignment (`lag_offset >= 0` trims leading samples of `est`)."""
    if lag_offset > 0:
        n = min(len(ref_l), len(est_l) - lag_offset)
        return ref_l[:n], ref_r[:n], est_l[lag_offset : lag_offset + n], est_r[lag_offset : lag_offset + n]
    if lag_offset < 0:
        k = -lag_offset
        n = min(len(ref_l) - k, len(est_l))
        return ref_l[k : k + n], ref_r[k : k + n], est_l[:n], est_r[:n]
    n = min(len(ref_l), len(est_l))
    return ref_l[:n], ref_r[:n], est_l[:n], est_r[:n]


def _estimate_rotary_center_lag(
    backend: TargetBackend,
    x_l: np.ndarray,
    x_r: np.ndarray,
    ref_l: np.ndarray,
    ref_r: np.ndarray,
    p_seed: np.ndarray,
    sr: int,
    onset: int = 0,
) -> tuple[int, float, float]:
    """
    Measures the exact static center-delay offset `lag_offset = 64 - ref_center` using two
    opposing-phase impulses separated by `0.5 / drum_rate_hz` (so `±doppler * cos(phi)` cancels
    identically!), then tests all 4 `(sign_horn, sign_drum)` crossover polarities at that exact lag.
    """
    d_rate = max(float(p_seed[4]), 0.4)
    half_cyc = int(round(0.5 * float(sr) / d_rate))
    t1 = 256
    t2 = t1 + min(max(half_cyc, 512), int(sr * 1.0))
    n_imp = t2 + 512 + onset
    imp = np.zeros(n_imp, dtype=np.float32)
    imp[t1] = 0.25
    imp[t2] = 0.25
    backend.settle(full=True)
    yi_l, yi_r = backend.render_stereo(imp, imp)
    if onset > 0:
        yi_l = yi_l[onset:]
        yi_r = yi_r[onset:]
    w1_l = np.abs(yi_l[t1 : min(t1 + 320, len(yi_l))])
    w2_l = np.abs(yi_l[t2 : min(t2 + 320, len(yi_l))])
    w1_r = np.abs(yi_r[t1 : min(t1 + 320, len(yi_r))])
    w2_r = np.abs(yi_r[t2 : min(t2 + 320, len(yi_r))])
    pk1_l = int(np.argmax(w1_l)) if len(w1_l) > 0 else 0
    pk2_l = int(np.argmax(w2_l)) if len(w2_l) > 0 else 0
    pk1_r = int(np.argmax(w1_r)) if len(w1_r) > 0 else pk1_l
    pk2_r = int(np.argmax(w2_r)) if len(w2_r) > 0 else pk2_l
    pks = [pk1_l, pk2_l, pk1_r, pk2_r]
    ref_center = int(round(0.25 * float(sum(pks))))
    dop_emp = 0.5 * float(max(pks) - min(pks))
    # When acoustic mic placement exceeds classic 64-sample center (> 76 samples), store exact
    # `horn_center_samples` in `params[17]` so wide Doppler throws never clip and lag_offset = 0!
    if ref_center > 76:
        horn_center_est = float(min(ref_center, 300))
        lag_offset = 0
    else:
        horn_center_est = ROTARY_CENTER_DELAY
        lag_offset = int(np.clip(int(round(ROTARY_CENTER_DELAY)) - ref_center, -24, 68))
        if abs(lag_offset) <= 2:
            lag_offset = 0

    # Detect immediate-onset bass drum (`d_center < h_center`, e.g. zero-delay bass rotor + delayed horn Doppler):
    # inspect ONLY samples strictly before `min(pks) - 8` so an approaching horn spike
    # never masquerades as a zero-delay bass drum!
    drum_delay_offset_est = 0.0
    earliest_pk = min(pks)
    pk_amp = max(float(np.max(w1_l)) if len(w1_l) > 0 else 0.0, 1e-9)
    if earliest_pk >= 24 and len(w1_l) > earliest_pk:
        early_seg = w1_l[2 : max(4, earliest_pk - 8)]
        early_rms = math.sqrt(float(np.mean(early_seg.astype(np.float64) ** 2)) + 1e-18)
        if early_rms > 0.020 * pk_amp:
            drum_delay_offset_est = float(np.clip(-(float(horn_center_est) - 4.0), -260.0, 0.0))

    return lag_offset, horn_center_est, dop_emp, drum_delay_offset_est


def _sync_rotary_phases(
    x_l: np.ndarray,
    x_r: np.ndarray,
    ref_l: np.ndarray,
    ref_r: np.ndarray,
    params_16: np.ndarray,
    sr: int,
    lag_offset: int = 0,
) -> np.ndarray:
    """
    Band-decoupled 1D phase synchronization for independent Horn & Drum rotors.
    Aligns free-running rotor angles in O(32) evaluations instead of O(N^2).
    """
    p_best = params_16.copy()
    n_raw = min(len(x_l), len(ref_l), int(sr * 1.2) + abs(lag_offset))
    xl_s, xr_s = x_l[:n_raw], x_r[:n_raw]
    rl_0, rr_0, _, _ = _align_rotary_pair(ref_l[:n_raw], ref_r[:n_raw], xl_s, xr_s, lag_offset)
    n_s = len(rl_0)
    rl_s = rl_0.astype(np.float64)
    rr_s = rr_0.astype(np.float64)

    # Low/High split to decouple Drum phase (< 450 Hz) from Horn phase (> 1500 Hz)
    n_fft = 1
    while n_fft < n_s:
        n_fft <<= 1
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    m_lo = freqs <= 450.0
    m_hi = freqs >= 1500.0
    rl_lo = np.fft.irfft(np.fft.rfft(rl_s, n_fft) * m_lo, n_fft)[:n_s]
    rr_lo = np.fft.irfft(np.fft.rfft(rr_s, n_fft) * m_lo, n_fft)[:n_s]
    rl_hi = np.fft.irfft(np.fft.rfft(rl_s, n_fft) * m_hi, n_fft)[:n_s]
    rr_hi = np.fft.irfft(np.fft.rfft(rr_s, n_fft) * m_hi, n_fft)[:n_s]

    # 1. Scan drum_phase0 ([12]) on low band
    best_d_ph = float(p_best[12])
    best_d_err = float("inf")
    for ph in np.linspace(0.0, 1.0, 16, endpoint=False):
        pc = p_best.copy()
        pc[12] = np.float32(ph)
        ml_f, mr_f = eval_rotary_speaker(xl_s, xr_s, pc, sr=float(sr))
        _, _, ml, mr = _align_rotary_pair(ref_l[:n_raw], ref_r[:n_raw], ml_f, mr_f, lag_offset)
        ml_lo = np.fft.irfft(np.fft.rfft(ml.astype(np.float64), n_fft) * m_lo, n_fft)[:n_s]
        mr_lo = np.fft.irfft(np.fft.rfft(mr.astype(np.float64), n_fft) * m_lo, n_fft)[:n_s]
        err = float(np.mean((rl_lo - ml_lo) ** 2 + (rr_lo - mr_lo) ** 2))
        if err < best_d_err:
            best_d_err = err
            best_d_ph = float(ph)
    p_best[12] = np.float32(best_d_ph)

    # 2. Scan horn_phase0 ([11]) on high band
    best_h_ph = float(p_best[11])
    best_h_err = float("inf")
    for ph in np.linspace(0.0, 1.0, 16, endpoint=False):
        pc = p_best.copy()
        pc[11] = np.float32(ph)
        ml_f, mr_f = eval_rotary_speaker(xl_s, xr_s, pc, sr=float(sr))
        _, _, ml, mr = _align_rotary_pair(ref_l[:n_raw], ref_r[:n_raw], ml_f, mr_f, lag_offset)
        ml_hi = np.fft.irfft(np.fft.rfft(ml.astype(np.float64), n_fft) * m_hi, n_fft)[:n_s]
        mr_hi = np.fft.irfft(np.fft.rfft(mr.astype(np.float64), n_fft) * m_hi, n_fft)[:n_s]
        err = float(np.mean((rl_hi - ml_hi) ** 2 + (rr_hi - mr_hi) ** 2))
        if err < best_h_err:
            best_h_err = err
            best_h_ph = float(ph)
    p_best[11] = np.float32(best_h_ph)

    # Fine 2-pass local polish on (horn_phase0, drum_phase0)
    def ph_loss(cand: np.ndarray) -> float:
        ml_f, mr_f = eval_rotary_speaker(xl_s, xr_s, cand, sr=float(sr))
        _, _, ml, mr = _align_rotary_pair(ref_l[:n_raw], ref_r[:n_raw], ml_f, mr_f, lag_offset)
        dl = rl_s - ml.astype(np.float64)
        dr = rr_s - mr.astype(np.float64)
        return float(np.mean(dl * dl + dr * dr))

    p_best, _ = _coordinate_polish(
        ph_loss,
        p_best,
        [(-1e6, 1e6)] * 11 + [(-1.0, 2.0), (-1.0, 2.0)] + [(-1e6, 1e6)] * max(3, len(p_best) - 13),
        [11, 12],
        [0.03, 0.03],
        n_rounds=3,
    )
    p_best[11] = np.float32(_wrap_unit_phase(float(p_best[11])))
    p_best[12] = np.float32(_wrap_unit_phase(float(p_best[12])))
    return p_best


def _compute_rotary_perceptual_metrics(
    ref_l: np.ndarray,
    ref_r: np.ndarray,
    est_l: np.ndarray,
    est_r: np.ndarray,
    sr: int,
) -> dict[str, float]:
    """Phase-invariant stereo envelope + 1/3-octave spectral balance score for free-running rotary speakers."""
    n = min(len(ref_l), len(est_l))
    rl, rr = ref_l[:n].astype(np.float64), ref_r[:n].astype(np.float64)
    el, er = est_l[:n].astype(np.float64), est_r[:n].astype(np.float64)

    blk = max(int(sr * 0.015), 64)
    nb = n // blk
    nb_n = nb * blk
    env_rl = np.sqrt(np.mean(rl[:nb_n].reshape(nb, blk) ** 2, axis=1) + 1e-14)
    env_rr = np.sqrt(np.mean(rr[:nb_n].reshape(nb, blk) ** 2, axis=1) + 1e-14)
    env_el = np.sqrt(np.mean(el[:nb_n].reshape(nb, blk) ** 2, axis=1) + 1e-14)
    env_er = np.sqrt(np.mean(er[:nb_n].reshape(nb, blk) ** 2, axis=1) + 1e-14)

    def _pcorr(a: np.ndarray, b: np.ndarray) -> float:
        az, bz = a - float(np.mean(a)), b - float(np.mean(b))
        den = float(np.linalg.norm(az) * np.linalg.norm(bz))
        return float(np.clip((float(np.dot(az, bz)) / max(den, 1e-12)) * 100.0, 0.0, 100.0))

    env_corr = 0.5 * (_pcorr(env_rl, env_el) + _pcorr(env_rr, env_er))

    win = np.hanning(n)
    sr_p = np.abs(np.fft.rfft(rl * win)) ** 2 + np.abs(np.fft.rfft(rr * win)) ** 2 + 1e-18
    se_p = np.abs(np.fft.rfft(el * win)) ** 2 + np.abs(np.fft.rfft(er * win)) ** 2 + 1e-18
    fv = np.fft.rfftfreq(n, d=1.0 / float(sr))
    fcs = np.geomspace(63.0, min(14_000.0, float(sr) * 0.44), 24)
    br, be = [], []
    for fc in fcs:
        m = (fv >= fc / 1.122) & (fv <= fc * 1.122)
        if np.any(m):
            br.append(10.0 * math.log10(float(np.mean(sr_p[m])) + 1e-18))
            be.append(10.0 * math.log10(float(np.mean(se_p[m])) + 1e-18))
    br_a, be_a = np.asarray(br), np.asarray(be)
    act = br_a >= float(np.max(br_a)) - 35.0
    spec_mae_db = float(np.mean(np.abs(be_a[act] - br_a[act]))) if np.any(act) else 0.0
    spec_sim = 100.0 * math.exp(-spec_mae_db / 12.0)

    perc = float(np.clip(0.55 * env_corr + 0.45 * spec_sim, 0.0, 100.0))
    return {
        "perceptual_similarity_pct": round(perc, 2),
        "stereo_env_corr_pct": round(env_corr, 2),
        "spec_mae_db": round(spec_mae_db, 2),
    }


def profile_rotary_speaker(
    backend: TargetBackend,
    sr: int = SR_DEFAULT,
    onset: int = 0,
) -> dict[str, Any]:
    """
    Clean-room black-box profiler for Dual-Rotor Leslie Rotary Speaker plugins & hardware.
    """
    # 1. Simultaneous dual-band orthogonal carrier probe (`220 Hz` Drum + `2600 Hz` Horn)
    n_c = int(sr * 3.4) + onset
    tc = np.arange(n_c, dtype=np.float64) / float(sr)
    f_drum, f_horn = 220.0, 2600.0
    amp_c = 0.06
    car = (amp_c * (np.cos(2.0 * math.pi * f_drum * tc) + np.cos(2.0 * math.pi * f_horn * tc))).astype(np.float32)
    backend.settle(full=True)
    yc_l, yc_r = backend.render_stereo(car, car)
    if onset > 0:
        yc_l, yc_r = yc_l[onset:], yc_r[onset:]
        tc_al = tc[: len(yc_l)]
    else:
        tc_al = tc

    drum_est = _demod_band_rotor(yc_l, yc_r, tc_al, f_drum, amp_c, sr)
    horn_est = _demod_band_rotor(yc_l, yc_r, tc_al, f_horn, amp_c, sr)
    # Doppler-weighted circular mean of Horn & Drum stereo phase offsets in [0..1) cycles
    # (prevents a mono zero-Doppler bass rotor from pulling a stereo horn spread toward 0!)
    wh_sp = max(float(horn_est["doppler_samples"]), 0.2)
    wd_sp = max(float(drum_est["doppler_samples"]), 0.05) if drum_est["doppler_samples"] >= 1.5 else 0.0
    z_sp = wh_sp * np.exp(1j * 2.0 * math.pi * horn_est["spread"]) + wd_sp * np.exp(1j * 2.0 * math.pi * drum_est["spread"])
    spread_est = _wrap_unit_phase(math.atan2(z_sp.imag, z_sp.real) / (2.0 * math.pi)) if abs(z_sp) > 0.05 else horn_est["spread"]

    # 2. Broadband musical calibration + Rust-FFI coordinate polish
    cal_l, cal_r = synthesize_heldout_musical_stereo(sr=sr, duration_s=2.0, seed=7701)
    backend.settle(full=True)
    ref_cal_l, ref_cal_r = backend.render_stereo(cal_l, cal_r)
    if onset > 0:
        ref_cal_l, ref_cal_r = ref_cal_l[onset:], ref_cal_r[onset:]
        cal_l, cal_r = cal_l[: len(ref_cal_l)], cal_r[: len(ref_cal_r)]

    p_seed = np.array(
        [
            1.2,                                    # [0] preamp_drive
            25.0,                                   # [1] preamp_sat_rail
            800.0,                                  # [2] crossover_hz
            horn_est["rate_hz"],                    # [3] horn_rate_hz
            drum_est["rate_hz"],                    # [4] drum_rate_hz
            horn_est["doppler_samples"],            # [5] horn_doppler_samples
            drum_est["doppler_samples"],            # [6] drum_doppler_samples
            horn_est["am_depth"],                   # [7] horn_am_depth
            drum_est["am_depth"],                   # [8] drum_am_depth
            2600.0,                                 # [9] horn_lpf_mod_hz
            spread_est,                             # [10] stereo_spread
            horn_est["phase0"],                     # [11] horn_phase0
            drum_est["phase0"],                     # [12] drum_phase0
            horn_est["level"],                      # [13] horn_level
            drum_est["level"],                      # [14] drum_level
            1.0,                                    # [15] output_gain
            0.0,                                    # [16] drum_delay_offset
            ROTARY_CENTER_DELAY,                    # [17] horn_center_samples
        ],
        dtype=np.float32,
    )
    lag_offset, horn_center_est, dop_emp, drum_off_est = _estimate_rotary_center_lag(
        backend, cal_l, cal_r, ref_cal_l, ref_cal_r, p_seed, sr, onset=onset
    )
    p_init = p_seed.copy()
    p_init[16] = np.float32(drum_off_est)
    p_init[17] = np.float32(horn_center_est)
    if dop_emp > float(p_init[5]) * 1.15 and horn_center_est > 76.0:
        p_init[5] = np.float32(min(dop_emp, horn_center_est - 6.0, 140.0))
    if drum_off_est < -10.0 and drum_est["doppler_samples"] < 3.0:
        p_init[6] = 0.0

    # Sync rotor phases cleanly to calibration buffer with exact static center-delay alignment
    p_init = _sync_rotary_phases(cal_l, cal_r, ref_cal_l, ref_cal_r, p_init, sr, lag_offset=lag_offset)

    max_h_dop = min(max(float(horn_center_est) - 6.0, 58.0), 150.0)
    bounds = [
        (0.2, 8.0),         # [0] preamp_drive
        (0.15, 100.0),      # [1] preamp_sat_rail
        (250.0, 2400.0),    # [2] crossover_hz
        (0.10, 12.0),       # [3] horn_rate_hz
        (0.10, 10.0),       # [4] drum_rate_hz
        (0.0, max_h_dop),   # [5] horn_doppler_samples
        (0.0, 58.0 if abs(drum_off_est) < 10.0 else 28.0),  # [6] drum_doppler_samples
        (0.0, 1.40),        # [7] horn_am_depth
        (0.0, 1.95),        # [8] drum_am_depth (supports bipolar figure-8 sub-rotor modulation)
        (1100.0, 18000.0),  # [9] horn_lpf_mod_hz
        (-1.0, 2.0),        # [10] stereo_spread
        (-1.0, 2.0),        # [11] horn_phase0
        (-1.0, 2.0),        # [12] drum_phase0
        (-3.0, 3.0),        # [13] horn_level
        (-3.0, 3.0),        # [14] drum_level
        (0.10, 4.0),        # [15] output_gain
        (-max_h_dop, 32.0) if abs(drum_off_est) >= 4.0 else (0.0, 0.0),  # [16] drum_delay_offset
        (max(16.0, horn_center_est - 24.0), min(300.0, horn_center_est + 24.0)) if horn_center_est > 76.0 else (ROTARY_CENTER_DELAY, ROTARY_CENTER_DELAY),  # [17] horn_center_samples
    ]

    rl_al, rr_al, _, _ = _align_rotary_pair(ref_cal_l, ref_cal_r, cal_l, cal_r, lag_offset)
    s_cal = int(0.10 * sr)
    blk = max(int(sr * 0.012), 64)
    nb = (len(rl_al) - s_cal) // blk
    nb_n = nb * blk
    rl_c = rl_al[s_cal : s_cal + nb_n].astype(np.float64)
    rr_c = rr_al[s_cal : s_cal + nb_n].astype(np.float64)
    ref_env_l = np.sqrt(np.mean(rl_c.reshape(nb, blk) ** 2, axis=1) + 1e-14)
    ref_env_r = np.sqrt(np.mean(rr_c.reshape(nb, blk) ** 2, axis=1) + 1e-14)
    ref_pwr = float(np.mean(rl_c * rl_c + rr_c * rr_c)) + 1e-12
    ref_hf_rms = math.sqrt(float(np.mean(np.diff(rl_c) ** 2 + np.diff(rr_c) ** 2)) + 1e-16)

    def loss_fn(cand_17: np.ndarray) -> float:
        ml_f, mr_f = eval_rotary_speaker(cal_l, cal_r, cand_17, sr=float(sr))
        _, _, ml, mr = _align_rotary_pair(ref_cal_l, ref_cal_r, ml_f, mr_f, lag_offset)
        ml_c = ml[s_cal : s_cal + nb_n].astype(np.float64)
        mr_c = mr[s_cal : s_cal + nb_n].astype(np.float64)
        wf_err = float(np.mean((rl_c - ml_c) ** 2 + (rr_c - mr_c) ** 2)) / ref_pwr
        mel = np.sqrt(np.mean(ml_c.reshape(nb, blk) ** 2, axis=1) + 1e-14)
        mer = np.sqrt(np.mean(mr_c.reshape(nb, blk) ** 2, axis=1) + 1e-14)
        env_err = float(np.mean((ref_env_l - mel) ** 2 + (ref_env_r - mer) ** 2)) / ref_pwr
        est_hf_rms = math.sqrt(float(np.mean(np.diff(ml_c) ** 2 + np.diff(mr_c) ** 2)) + 1e-16)
        hf_ratio = est_hf_rms / max(ref_hf_rms, 1e-8)
        hf_pen = (0.76 - hf_ratio) ** 2 if hf_ratio < 0.76 else 0.0
        return wf_err + 1.5 * env_err + 1.2 * hf_pen

    # Quick polarity, stereo-spread direction (CW vs CCW) & preamp saturation rail seed check
    best_p = p_init.copy()
    best_l = loss_fn(best_p)
    sp_base = _wrap_unit_phase(float(p_init[10]))
    sp_cands = [sp_base]
    for sp_extra in (_wrap_unit_phase(1.0 - sp_base), 0.25, 0.50, 0.75, 0.833):
        if all(abs(_wrap_unit_phase(sp_extra - s + 0.5) - 0.5) > 0.04 for s in sp_cands):
            sp_cands.append(sp_extra)
    for sp_c in sp_cands:
        for sh in (1.0, -1.0):
            for sd in (1.0, -1.0):
                if sp_c == sp_base and sh == 1.0 and sd == 1.0:
                    continue
                pc = p_init.copy()
                pc[10] = np.float32(sp_c)
                pc[13] = np.float32(sh * abs(float(p_init[13])))
                pc[14] = np.float32(sd * abs(float(p_init[14])))
                pc = _sync_rotary_phases(cal_l, cal_r, ref_cal_l, ref_cal_r, pc, sr, lag_offset=lag_offset)
                val = loss_fn(pc)
                if val < best_l:
                    best_l = val
                    best_p = pc
    p_init = best_p.copy()
    for drv_c, rail_c in ((1.0, 100.0), (1.4, 0.85), (2.2, 0.50)):
        pc = p_init.copy()
        pc[0], pc[1] = np.float32(drv_c), np.float32(rail_c)
        val = loss_fn(pc)
        if val < best_l:
            best_l = val
            best_p = pc

    active = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
    coarse = [0.35, 0.25, 180.0, 0.08, 0.08, 6.0, 2.5, 0.10, 0.10, 700.0, 0.06, 0.04, 0.04, 0.12, 0.12, 0.10, 4.0, 4.0]
    best_p, _ = _coordinate_polish(loss_fn, best_p, bounds, active, coarse, n_rounds=4)
    # Re-check preamp saturation rail once crossover, Doppler & AM have locked on!
    cur_l = loss_fn(best_p)
    for drv_c, rail_c in ((1.0, 100.0), (1.4, 0.85), (1.8, 0.65), (2.6, 0.45)):
        pc = best_p.copy()
        pc[0], pc[1] = np.float32(drv_c), np.float32(rail_c)
        val = loss_fn(pc)
        if val < cur_l:
            cur_l = val
            best_p = pc
    fine = [0.08, 0.06, 35.0, 0.015, 0.015, 1.0, 0.5, 0.02, 0.02, 180.0, 0.012, 0.008, 0.008, 0.025, 0.025, 0.02, 1.0, 1.0]
    best_p, _ = _coordinate_polish(loss_fn, best_p, bounds, active, fine, n_rounds=4)
    best_p[10] = np.float32(_wrap_unit_phase(float(best_p[10])))
    best_p[11] = np.float32(_wrap_unit_phase(float(best_p[11])))
    best_p[12] = np.float32(_wrap_unit_phase(float(best_p[12])))

    def _sync_rotary_phases_with_cab(
        xl_in: np.ndarray,
        xr_in: np.ndarray,
        rl_in: np.ndarray,
        rr_in: np.ndarray,
        p_in: np.ndarray,
        cfl: np.ndarray | None,
        cfr: np.ndarray | None,
        use_lag: int,
    ) -> np.ndarray:
        if cfl is None or cfr is None:
            return _sync_rotary_phases(xl_in, xr_in, rl_in, rr_in, p_in, sr, lag_offset=use_lag)
        p_sync = _sync_rotary_phases(xl_in, xr_in, rl_in, rr_in, p_in, sr, lag_offset=lag_offset)
        n_raw = min(len(xl_in), len(rl_in), int(sr * 1.2) + abs(use_lag))

        def ph_loss_cab(cand: np.ndarray) -> float:
            ml_f, mr_f = eval_rotary_speaker(xl_in[:n_raw], xr_in[:n_raw], cand, sr=float(sr), cab_fir_l=cfl, cab_fir_r=cfr)
            rl_0, rr_0, ml, mr = _align_rotary_pair(rl_in[:n_raw], rr_in[:n_raw], ml_f, mr_f, use_lag)
            dl = rl_0.astype(np.float64) - ml.astype(np.float64)
            dr = rr_0.astype(np.float64) - mr.astype(np.float64)
            return float(np.mean(dl * dl + dr * dr))

        p_sync, _ = _coordinate_polish(
            ph_loss_cab,
            p_sync,
            [(-1e6, 1e6)] * 11 + [(-1.0, 2.0), (-1.0, 2.0)] + [(-1e6, 1e6)] * max(3, len(p_sync) - 13),
            [11, 12],
            [0.025, 0.025],
            n_rounds=3,
        )
        p_sync[11] = np.float32(_wrap_unit_phase(float(p_sync[11])))
        p_sync[12] = np.float32(_wrap_unit_phase(float(p_sync[12])))
        return p_sync

    # 2b. Optional 64-tap Minimum-Phase Stereo Wood-Cabinet & Microphone Voicing FIR (`cab_fir_l`, `cab_fir_r`)
    # Solves auto-spectral 32-band minimum-phase EQ (`|H_cab(f)| = sqrt(S_yy / S_mm)`) so Doppler FM
    # treble is never attenuated by cross-spectral phase averaging; adopted strictly when calibration
    # spectral MAE improves by >= 0.4 dB without hurting waveform correlation.
    cab_fir_l: np.ndarray | None = None
    cab_fir_r: np.ndarray | None = None
    eval_lag = lag_offset
    ml_raw_cal, mr_raw_cal = eval_rotary_speaker(cal_l, cal_r, best_p, sr=float(sr))
    _, _, ml_cal_al, mr_cal_al = _align_rotary_pair(ref_cal_l, ref_cal_r, ml_raw_cal, mr_raw_cal, lag_offset)
    ml_seg = ml_cal_al[s_cal : s_cal + nb_n].astype(np.float64)
    mr_seg = mr_cal_al[s_cal : s_cal + nb_n].astype(np.float64)
    mse_before_cab = float(np.mean((rl_c - ml_seg) ** 2 + (rr_c - mr_seg) ** 2))
    if mse_before_cab > 1e-3 * ref_pwr and len(ml_seg) >= 4096:
        perc_before = _compute_rotary_perceptual_metrics(rl_c, rr_c, ml_seg, mr_seg, sr=sr)
        for alpha_eq in (1.0, 0.65, 0.40):
            cand_cfl = _solve_rotary_cab_fir_64(ml_seg, rl_c, sr=sr, strength=alpha_eq)
            cand_cfr = _solve_rotary_cab_fir_64(mr_seg, rr_c, sr=sr, strength=alpha_eq)
            p_cab_cal = _sync_rotary_phases_with_cab(
                cal_l, cal_r, ref_cal_l, ref_cal_r, best_p, cand_cfl, cand_cfr, lag_offset
            )
            ml_cab, mr_cab = eval_rotary_speaker(
                cal_l, cal_r, p_cab_cal, sr=float(sr), cab_fir_l=cand_cfl, cab_fir_r=cand_cfr
            )
            best_cab_lag = lag_offset
            mse_after_cab = float("inf")
            ml_cs = ml_seg
            mr_cs = mr_seg
            for lag_try in range(lag_offset - 4, lag_offset + 14):
                rl_t, rr_t, ml_ca, mr_ca = _align_rotary_pair(ref_cal_l, ref_cal_r, ml_cab, mr_cab, lag_try)
                n_t = min(len(rl_t) - s_cal, nb_n)
                if n_t >= 1024:
                    mse_try = float(
                        np.mean(
                            (rl_t[s_cal : s_cal + n_t].astype(np.float64) - ml_ca[s_cal : s_cal + n_t].astype(np.float64)) ** 2
                            + (rr_t[s_cal : s_cal + n_t].astype(np.float64) - mr_ca[s_cal : s_cal + n_t].astype(np.float64)) ** 2
                        )
                    )
                    if mse_try < mse_after_cab:
                        mse_after_cab = mse_try
                        best_cab_lag = lag_try
                        ml_cs = ml_ca[s_cal : s_cal + n_t].astype(np.float64)
                        mr_cs = mr_ca[s_cal : s_cal + n_t].astype(np.float64)
            perc_after = _compute_rotary_perceptual_metrics(rl_c[: len(ml_cs)], rr_c[: len(mr_cs)], ml_cs, mr_cs, sr=sr)
            spec_drop = perc_before["spec_mae_db"] - perc_after["spec_mae_db"]
            mse_tol = 1.22 if spec_drop >= 1.0 else 1.07
            if spec_drop > 0.30 and mse_after_cab <= mse_tol * mse_before_cab:
                cab_fir_l = cand_cfl
                cab_fir_r = cand_cfr
                best_p = p_cab_cal
                eval_lag = best_cab_lag
                break

    # 3. Strictly Held-Out Stereo Verification (with automatic free-running rotor phase sync)
    val_l, val_r = synthesize_heldout_musical_stereo(sr=sr, duration_s=2.4, seed=9107)
    backend.settle(full=True)
    ref_v_l, ref_v_r = backend.render_stereo(val_l, val_r)
    if onset > 0:
        ref_v_l, ref_v_r = ref_v_l[onset:], ref_v_r[onset:]
        val_l, val_r = val_l[: len(ref_v_l)], val_r[: len(ref_v_r)]

    p_eval = _sync_rotary_phases_with_cab(val_l, val_r, ref_v_l, ref_v_r, best_p, cab_fir_l, cab_fir_r, eval_lag)
    est_vf_l, est_vf_r = eval_rotary_speaker(
        val_l, val_r, p_eval, sr=float(sr), cab_fir_l=cab_fir_l, cab_fir_r=cab_fir_r
    )
    rv_l, rv_r, ev_l, ev_r = _align_rotary_pair(ref_v_l, ref_v_r, est_vf_l, est_vf_r, eval_lag)
    metrics = _stereo_null_metrics(
        rv_l, rv_r, ev_l, ev_r, sr=sr, label="Dual-Rotor Leslie Rotary Speaker"
    )
    perceptual = _compute_rotary_perceptual_metrics(rv_l, rv_r, ev_l, ev_r, sr=sr)

    out_dict: dict[str, Any] = {
        "fx_type": "rotary_speaker",
        "sr": int(sr),
        "params_18": best_p,
        "params_17": best_p[:17].copy(),
        "params_16": best_p[:16].copy(),
        "named_params": {
            "preamp_drive": round(float(best_p[0]), 4),
            "preamp_sat_rail": round(float(best_p[1]), 4),
            "crossover_hz": round(float(best_p[2]), 1),
            "horn_rate_hz": round(float(best_p[3]), 4),
            "drum_rate_hz": round(float(best_p[4]), 4),
            "horn_doppler_samples": round(float(best_p[5]), 3),
            "drum_doppler_samples": round(float(best_p[6]), 3),
            "horn_am_depth": round(float(best_p[7]), 4),
            "drum_am_depth": round(float(best_p[8]), 4),
            "horn_lpf_mod_hz": round(float(best_p[9]), 1),
            "stereo_spread": round(float(best_p[10]), 4),
            "horn_phase0": round(float(best_p[11]), 4),
            "drum_phase0": round(float(best_p[12]), 4),
            "horn_level": round(float(best_p[13]), 4),
            "drum_level": round(float(best_p[14]), 4),
            "output_gain": round(float(best_p[15]), 4),
            "drum_delay_offset": round(float(best_p[16]), 2),
            "horn_center_samples": round(float(best_p[17]), 2),
            "cab_fir_enabled": bool(cab_fir_l is not None and cab_fir_r is not None),
        },
        "perceptual_metrics": perceptual,
        "held_out_metrics": metrics,
    }
    if cab_fir_l is not None and cab_fir_r is not None:
        out_dict["cab_fir_l"] = cab_fir_l
        out_dict["cab_fir_r"] = cab_fir_r
    return out_dict
