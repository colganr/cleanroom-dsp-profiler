"""
Clean-Room Black-Box Synthesizer Capture & System-Identification Profiler (`v2.0`).

Captures modern wavetable, virtual-analog (VA) subtractive, and 2-operator FM/PM synthesizers
(e.g., Vital, Surge XT, Diva/OB-Xd-class instruments) strictly via black-box MIDI + Stereo
Audio I/O into a zero-allocation, zero-`libm` Pure-Rust `CleanroomSynthEngine` patch:

  - Stage S1 (`profile_synth_onset_and_velocity`): MIDI onset latency, pitch tuning,
    phase retrigger vs. free-running detection, and velocity-to-amplitude curve fitting.
  - Stage S2 (`profile_synth_wavetable`): Pitch-synchronous least-squares harmonic projection
    across `1..N` wavetable morph frames (`cos_k`, `sin_k` anchored to exact note onset) +
    residual noise floor & spectral tilt.
  - Stage S3 (`profile_synth_unison_and_drift`): High-resolution Mid/Side stereo spread,
    unison sub-voice count & detune cents estimation, and inter-note analog pitch drift.
  - Stage S4 (`profile_synth_envelope`): Pitch-synchronous moving-RMS envelope extraction +
    window-matched 9-parameter curved DADSR optimization (Rust FFI accelerated).
  - Stage S5 (`profile_synth_filter`): Black-box nonlinear ZDF filter topology classification
    (`Ladder24` / `Svf12` / `Diode24` / `Comb`), cutoff/resonance/drive/stage_sat/bass_comp
    optimization, keytracking, filter DADSR envelope depth & curve, and optional cutoff LUT.
  - Stage S6 (`profile_synth_fm`): Analytical Bessel sideband `J_n(beta)` C:M ratio, time-varying
    modulation index `beta(t)`, and operator feedback identification.
  - Strictly Held-Out Polyphonic Stereo Verification (`verify_synth_capture`): Zero test-set
    leakage on an unseen polyphonic chord/melody MIDI phrase (`L/R` Corr %, ESR, MR-STFT).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np

from .backends.base import MidiEvent, TargetBackend
from .rust_bridge import SYNTH_PARAMS_LEN, get_rust_bridge
from .stimulus import SR_DEFAULT
from .verify import VerificationMetrics, compute_mr_stft_loss, compute_null_metrics


# =============================================================================
# Pure-NumPy Reference Evaluators (Zero SciPy/PyTorch, Bit-Exact Rust Parity)
# =============================================================================

def _shape_env_curve_py(u: float, curve: float) -> float:
    uc = min(max(u, 0.0), 1.0)
    if abs(curve) < 1e-4:
        return uc
    c = min(max(curve, -12.0), 12.0)
    return min(max((1.0 - math.exp(c * uc)) / (1.0 - math.exp(c)), 0.0), 1.0)


def eval_dadsr_curve_py(
    n_samples: int,
    sr: float,
    note_on_idx: int,
    note_off_idx: int,
    params_9: np.ndarray,
) -> np.ndarray:
    """Pure-Python 6-stage curved DADSR matching `cleanroom_eval_dadsr_curve` bit-exact."""
    d_s, a_s, h_s, dec_s, sus, rel_s, a_c, d_c, r_c = [float(v) for v in params_9]
    sus = min(max(sus, 0.0), 1.0)
    sr_safe = max(float(sr), 8000.0)
    n_del = max(1, int(round(d_s * sr_safe)))
    n_atk = max(1, int(round(max(a_s, 1e-5) * sr_safe)))
    n_hld = max(1, int(round(h_s * sr_safe)))
    n_dec = max(1, int(round(max(dec_s, 1e-5) * sr_safe)))
    n_rel = max(1, int(round(max(rel_s, 1e-5) * sr_safe)))
    out = np.zeros(int(n_samples), dtype=np.float32)

    stage = 0  # 0=Idle,1=Delay,2=Atk,3=Hold,4=Dec,5=Sus,6=Rel
    stage_samples = 0
    level = 0.0
    start_level = 0.0

    for i in range(int(n_samples)):
        if i == note_on_idx:
            stage_samples = 0
            start_level = 0.0
            level = 0.0
            if d_s > 1e-5:
                stage = 1
            elif a_s > 1e-5:
                stage = 2
            else:
                level = 1.0
                if h_s > 1e-5:
                    stage = 3
                elif dec_s > 1e-5:
                    stage = 4
                else:
                    level = sus
                    stage = 5
        if i == note_off_idx and stage != 0:
            start_level = level
            stage_samples = 0
            if rel_s > 1e-5 and start_level > 1e-6:
                stage = 6
            else:
                level = 0.0
                stage = 0

        if stage == 0:
            level = 0.0
        elif stage == 1:
            level = 0.0
            stage_samples += 1
            if stage_samples >= n_del:
                stage_samples = 0
                if a_s > 1e-5:
                    stage = 2
                else:
                    level = 1.0
                    stage = 3 if h_s > 1e-5 else (4 if dec_s > 1e-5 else 5)
                    if stage == 5:
                        level = sus
        elif stage == 2:
            level = start_level + (1.0 - start_level) * _shape_env_curve_py(stage_samples / float(n_atk), a_c)
            stage_samples += 1
            if stage_samples >= n_atk:
                level = 1.0
                stage_samples = 0
                stage = 3 if h_s > 1e-5 else (4 if dec_s > 1e-5 else 5)
                if stage == 5:
                    level = sus
        elif stage == 3:
            level = 1.0
            stage_samples += 1
            if stage_samples >= n_hld:
                stage_samples = 0
                stage = 4 if dec_s > 1e-5 else 5
                if stage == 5:
                    level = sus
        elif stage == 4:
            level = 1.0 - (1.0 - sus) * _shape_env_curve_py(stage_samples / float(n_dec), d_c)
            stage_samples += 1
            if stage_samples >= n_dec:
                level = sus
                stage_samples = 0
                stage = 5
        elif stage == 5:
            level = sus
        elif stage == 6:
            level = start_level * (1.0 - _shape_env_curve_py(stage_samples / float(n_rel), r_c))
            stage_samples += 1
            if stage_samples >= n_rel or level < 1e-6:
                level = 0.0
                stage = 0

        out[i] = level
    return out


def eval_zdf_filter_py(
    x_in: np.ndarray,
    fc_hz: np.ndarray,
    sr: float,
    res_01: float,
    params_6: np.ndarray,
) -> np.ndarray:
    """Pure-Python 4-topology ZDF synth filter matching `cleanroom_eval_zdf_filter` bit-tightly."""
    topo = int(max(0.0, float(params_6[0])))
    drive = max(float(params_6[1]), 0.05)
    rail = float(params_6[2])
    bass_comp = min(max(float(params_6[3]), 0.0), 1.0)
    svf_morph = min(max(float(params_6[4]), 0.0), 1.0)
    trim = float(params_6[5])

    sr_safe = max(float(sr), 8000.0)
    res = min(max(float(res_01), 0.0), 1.05)
    x = np.asarray(x_in, dtype=np.float64)
    fc_arr = np.clip(np.asarray(fc_hz, dtype=np.float64), 18.0, sr_safe * 0.43)
    n = min(len(x), len(fc_arr))
    out = np.zeros(n, dtype=np.float32)

    use_sat = 1e-4 < rail < 20.0
    inv_rail = 1.0 / rail if use_sat else 0.0
    inv_drive = 1.0 / drive

    if topo == 0:  # Ladder24
        s0 = s1 = s2 = s3 = 0.0
        k = (res * 4.20) if use_sat else min(res * 4.20, 3.92)
        bass_boost = 1.0 + bass_comp * k * 0.25
        for i in range(n):
            g = math.tan(math.pi * fc_arr[i] / sr_safe)
            g1 = g / (1.0 + g)
            inv_1pg = 1.0 - g1
            g2 = g1 * g1
            g3 = g2 * g1
            g4 = g2 * g2
            xd = x[i] * drive
            s_fb = inv_1pg * (g3 * s0 + g2 * s1 + g1 * s2 + s3)
            u = (xd * bass_boost - k * s_fb) / (1.0 + k * g4)
            u_nl = rail * math.tanh(u * inv_rail) if use_sat else u

            v0 = (u_nl - s0) * g1
            y0 = rail * math.tanh((v0 + s0) * inv_rail) if use_sat else (v0 + s0)
            s0 = y0 + v0

            v1 = (y0 - s1) * g1
            y1 = rail * math.tanh((v1 + s1) * inv_rail) if use_sat else (v1 + s1)
            s1 = y1 + v1

            v2 = (y1 - s2) * g1
            y2 = rail * math.tanh((v2 + s2) * inv_rail) if use_sat else (v2 + s2)
            s2 = y2 + v2

            v3 = (y2 - s3) * g1
            y3 = rail * math.tanh((v3 + s3) * inv_rail) if use_sat else (v3 + s3)
            s3 = y3 + v3

            out[i] = y3 * inv_drive * trim
    elif topo == 1:  # Svf12
        ic1 = ic2 = 0.0
        k = max(2.0 * (1.0 - 0.992 * min(res, 1.0)), 0.012)
        for i in range(n):
            g = math.tan(math.pi * fc_arr[i] / sr_safe)
            a1 = 1.0 / (1.0 + g * (g + k))
            a2 = g * a1
            a3 = g * a2
            ic1_nl = rail * math.tanh(ic1 * inv_rail) if use_sat else ic1
            v3 = x[i] * drive - ic2
            v1 = a1 * ic1_nl + a2 * v3
            v2 = ic2 + a2 * ic1_nl + a3 * v3
            ic1 = 2.0 * v1 - ic1_nl
            ic2 = 2.0 * v2 - ic2
            lp = v2
            bp = v1
            hp = x[i] * drive - k * v1 - v2
            if svf_morph <= 0.5:
                y = lp + (svf_morph * 2.0) * (bp - lp)
            else:
                y = bp + ((svf_morph - 0.5) * 2.0) * (hp - bp)
            out[i] = y * inv_drive * trim
    elif topo == 2:  # Diode24
        s0 = s1 = s2 = s3 = 0.0
        k = res * 8.2
        for i in range(n):
            g = math.tan(math.pi * fc_arr[i] / sr_safe)
            g1 = g / (1.0 + g)
            s_fb = 0.5 * (g1 * s2 + s3)
            u_raw = (x[i] * drive - k * s_fb) / (1.0 + 0.18 * k * g1 * g1)
            u = rail * math.tanh(u_raw * inv_rail) if use_sat else u_raw
            v0 = (u + 0.5 * s1 - s0) * g1
            y0 = rail * math.tanh((v0 + s0) * inv_rail) if use_sat else (v0 + s0)
            s0 = y0 + v0
            v1 = (0.5 * (y0 + s2) - s1) * g1
            y1 = rail * math.tanh((v1 + s1) * inv_rail) if use_sat else (v1 + s1)
            s1 = y1 + v1
            v2 = (0.5 * (y1 + s3) - s2) * g1
            y2 = rail * math.tanh((v2 + s2) * inv_rail) if use_sat else (v2 + s2)
            s2 = y2 + v2
            v3 = (y2 - s3) * g1
            y3 = rail * math.tanh((v3 + s3) * inv_rail) if use_sat else (v3 + s3)
            s3 = y3 + v3
            out[i] = y3 * 2.0 * inv_drive * trim
    else:  # Comb
        buf = np.zeros(2048, dtype=np.float64)
        wp = 0
        lp_s = 0.0
        damp = min(bass_comp, 0.95)
        sign_fb = -1.0 if svf_morph > 0.5 else 1.0
        fb = min(res, 0.985) * sign_fb
        for i in range(n):
            d = min(max(sr_safe / fc_arr[i], 2.0), 2040.0)
            di = int(d)
            t = d - di
            i0 = (wp - di) & 2047
            im1 = i0 if di == 0 else (i0 + 1) & 2047
            i1 = (i0 - 1) & 2047
            i2 = (i0 - 2) & 2047
            ym1, y0, y1, y2 = buf[im1], buf[i0], buf[i1], buf[i2]
            c0 = y0
            c1 = 0.5 * (y1 - ym1)
            c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2
            c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1)
            delayed = ((c3 * t + c2) * t + c1) * t + c0
            lp_s = damp * lp_s + (1.0 - damp) * delayed
            raw = x[i] * drive + fb * lp_s
            y = rail * math.tanh(raw * inv_rail) if use_sat else raw
            wp = (wp + 1) & 2047
            buf[wp] = y
            out[i] = y * inv_drive * trim
    return out


def _eval_dadsr(
    n_samples: int,
    sr: float,
    note_on_idx: int,
    note_off_idx: int,
    params_9: np.ndarray,
) -> np.ndarray:
    bridge = get_rust_bridge(allow_missing=True)
    if bridge is not None and getattr(bridge, "_has_synth_v2", False):
        return bridge.eval_dadsr_curve(n_samples, sr, note_on_idx, note_off_idx, params_9)
    return eval_dadsr_curve_py(n_samples, sr, note_on_idx, note_off_idx, params_9)


def _eval_zdf_filter(
    x_in: np.ndarray,
    fc_hz: np.ndarray,
    sr: float,
    res_01: float,
    params_6: np.ndarray,
) -> np.ndarray:
    bridge = get_rust_bridge(allow_missing=True)
    if bridge is not None and getattr(bridge, "_has_synth_v2", False):
        return bridge.eval_zdf_filter(x_in, fc_hz, sr, res_01, params_6)
    return eval_zdf_filter_py(x_in, fc_hz, sr, res_01, params_6)


def _bessel_jn(n: int, x: float) -> float:
    """Pure-Python exact Bessel function J_n(x) for |n| <= 12, |x| <= 10 (zero SciPy)."""
    an = abs(int(n))
    half = 0.5 * float(x)
    half2 = half * half
    term = (half ** an) / math.factorial(an)
    total = term
    for m in range(1, 24):
        term *= -half2 / (m * (m + an))
        total += term
        if abs(term) < 1e-14:
            break
    if n < 0 and (an % 2 == 1):
        total = -total
    return total


# =============================================================================
# Captured Synth Model Schema
# =============================================================================

@dataclass
class SynthPatchModel:
    """Complete captured clean-room synthesizer patch consumable by `CleanroomSynthEngine`."""

    name: str = "Captured Synth"
    sr: int = SR_DEFAULT
    onset_samples: int = 0

    # Wavetable harmonic tensors: shape (n_frames, n_harmonics)
    wt_cos: np.ndarray = field(default_factory=lambda: np.zeros((1, 64), dtype=np.float32))
    wt_sin: np.ndarray = field(default_factory=lambda: np.zeros((1, 64), dtype=np.float32))

    # Flat 60-element parameter vector matching `SynthPatchParams::from_slice_60`
    params_60: np.ndarray = field(default_factory=lambda: np.zeros(SYNTH_PARAMS_LEN, dtype=np.float32))

    # Optional interactive knob curves (knob [0..1] -> physical units)
    cutoff_hz_lut: np.ndarray | None = None
    voicing_fir_l: np.ndarray | None = None
    voicing_fir_r: np.ndarray | None = None
    diagnostics: dict = field(default_factory=dict)

    @staticmethod
    def default_params_60() -> np.ndarray:
        p = np.zeros(SYNTH_PARAMS_LEN, dtype=np.float32)
        p[0] = 1.0       # osc1_level
        p[5] = 1.0       # unison_voices
        p[8] = 1.0       # phase_retrigger
        p[11] = 1.0      # fm_ratio
        p[17] = 0.5      # noise_tilt
        p[18] = 0.0      # filter_topology (Ladder24)
        p[19] = 1.0      # filter_drive
        p[20] = 25.0     # filter_stage_sat (linear default until fitted)
        p[21] = 0.5      # filter_bass_comp
        p[22] = 0.0      # filter_svf_morph
        p[23] = 1.0      # filter_output_trim
        p[24] = 18_000.0 # filter_cutoff_hz
        p[25] = 0.0      # filter_resonance
        # Amp DADSR [29..37]
        p[29:38] = [0.0, 0.005, 0.0, 0.25, 0.70, 0.20, -1.5, -3.5, -3.5]
        # Filter DADSR [38..46]
        p[38:47] = [0.0, 0.005, 0.0, 0.20, 0.20, 0.15, -1.5, -3.5, -3.5]
        p[47] = 2.0      # lfo_rate_hz
        p[52] = 0.8      # vel_amp_depth
        p[53] = 1.0      # vel_amp_curve
        p[56] = 1.0      # master_gain
        p[57] = 100.0    # bus_sat_rail
        return p

    def render_midi_stereo(
        self,
        events: list[MidiEvent],
        n_samples: int,
        prefer_rust: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Renders MIDI events through `CleanroomSynthEngine` (Rust FFI or pure-NumPy fallback)."""
        if prefer_rust:
            bridge = get_rust_bridge(allow_missing=True)
            if bridge is not None and getattr(bridge, "_has_synth_v2", False):
                return bridge.render_synth_midi(
                    n_samples=n_samples,
                    sr=float(self.sr),
                    params_60=self.params_60,
                    events=events,
                    wt_cos=self.wt_cos,
                    wt_sin=self.wt_sin,
                    voicing_fir_l=self.voicing_fir_l,
                    voicing_fir_r=self.voicing_fir_r,
                )
        return render_synth_midi_py(
            n_samples=n_samples,
            sr=float(self.sr),
            params_60=self.params_60,
            events=events,
            wt_cos=self.wt_cos,
            wt_sin=self.wt_sin,
        )


def render_synth_midi_py(
    n_samples: int,
    sr: float,
    params_60: np.ndarray,
    events: list[MidiEvent],
    wt_cos: np.ndarray,
    wt_sin: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-Python fallback renderer matching `CleanroomSynthEngine` when `rustc` is unavailable."""
    p = np.asarray(params_60, dtype=np.float64)
    c2 = np.asarray(wt_cos, dtype=np.float64)
    s2 = np.asarray(wt_sin, dtype=np.float64)
    if c2.ndim == 1:
        c2 = c2[None, :]
        s2 = s2[None, :]
    n_frames, n_harm = c2.shape
    f_scaled = min(max(p[1], 0.0), 1.0) * max(n_frames - 1, 0)
    f0_i = min(int(f_scaled), n_frames - 1)
    f1_i = min(f0_i + 1, n_frames - 1)
    ff = f_scaled - f0_i
    c_h = (1.0 - ff) * c2[f0_i] + ff * c2[f1_i]
    s_h = (1.0 - ff) * s2[f0_i] + ff * s2[f1_i]

    n = int(n_samples)
    dt = 1.0 / sr
    n_uni = max(1, min(8, int(round(p[5]))))
    det_cents = p[6]
    spread = min(max(p[7], 0.0), 1.0)
    uni_norm = 1.0 / math.sqrt(n_uni)

    sorted_ev = sorted(events, key=lambda e: int(e.sample_offset))
    active: dict[int, tuple[int, int]] = {}
    spans: list[tuple[int, int, int, int]] = []
    bend_ev: list[tuple[int, float]] = []
    for ev in sorted_ev:
        st = ev.status & 0xF0
        if st == 0x90 and ev.data2 > 0:
            active[ev.data1] = (ev.sample_offset, ev.data2)
        elif st == 0x80 or (st == 0x90 and ev.data2 == 0):
            if ev.data1 in active:
                on_i, vel_i = active.pop(ev.data1)
                spans.append((ev.data1, vel_i, on_i, ev.sample_offset))
        elif st == 0xE0:
            v14 = ((ev.data2 & 0x7F) << 7) | (ev.data1 & 0x7F)
            bend_ev.append((ev.sample_offset, ((v14 - 8192.0) / 8192.0) * 2.0))
    for note, (on_i, vel_i) in active.items():
        spans.append((note, vel_i, on_i, n))

    bend_semi = np.zeros(n, dtype=np.float64)
    if bend_ev:
        cb = 0.0
        li = 0
        for bi, bv in bend_ev:
            bi = max(0, min(n, int(bi)))
            bend_semi[li:bi] = cb
            cb = bv
            li = bi
        bend_semi[li:] = cb

    out_l = np.zeros(n, dtype=np.float64)
    out_r = np.zeros(n, dtype=np.float64)
    ks = np.arange(1, n_harm + 1, dtype=np.float64)
    a_p9 = p[29:38].astype(np.float32)
    f_p9 = p[38:47].astype(np.float32)
    flt_p6 = p[18:24].astype(np.float32)

    for note, vel_u7, on_i, off_i in spans:
        if on_i >= n:
            continue
        end_i = min(n, off_i + int(math.ceil((float(a_p9[5]) + 0.05) * sr)))
        sn = end_i - on_i
        if sn <= 0:
            continue
        rel_local = max(0, off_i - on_i)
        a_env = eval_dadsr_curve_py(sn, sr, 0, rel_local, a_p9).astype(np.float64)
        f_env = eval_dadsr_curve_py(sn, sr, 0, rel_local, f_p9).astype(np.float64)

        f0_vec = 440.0 * (2.0 ** ((note + bend_semi[on_i:end_i] + p[2] * 0.01 - 69.0) / 12.0))
        max_h = int(min(n_harm, max(1, math.floor(0.46 * sr / max(float(np.max(f0_vec)), 20.0)))))
        k_sub = ks[:max_h]

        # Optional FM phase modulation
        fm_idx = p[12] + p[13] * f_env
        if abs(p[10]) > 1e-6 or float(np.max(np.abs(fm_idx))) > 1e-6:
            ph_m = np.cumsum(np.concatenate([[0.0], f0_vec[:-1] * max(p[11], 0.01) * dt]))
            if abs(p[14]) > 1e-6:
                mod = np.zeros(sn, dtype=np.float64)
                mp = 0.0
                for i in range(sn):
                    mp = math.sin(2.0 * math.pi * ph_m[i] + p[14] * mp)
                    mod[i] = mp
            else:
                mod = np.sin(2.0 * math.pi * ph_m)
            pm_cyc = (fm_idx * mod) / (2.0 * math.pi)
        else:
            mod = np.zeros(sn, dtype=np.float64)
            pm_cyc = np.zeros(sn, dtype=np.float64)

        osc_l = np.zeros(sn, dtype=np.float64)
        osc_r = np.zeros(sn, dtype=np.float64)
        if n_uni == 1:
            ph = np.cumsum(np.concatenate([[0.0], f0_vec[:-1] * dt])) + pm_cyc
            ang = (2.0 * math.pi) * ph[:, None] * k_sub[None, :]
            sig = (np.cos(ang) @ c_h[:max_h] + np.sin(ang) @ s_h[:max_h]) * p[0] + p[10] * mod
            osc_l = sig
            osc_r = sig.copy()
        else:
            for u in range(n_uni):
                pos = (2.0 * u / (n_uni - 1)) - 1.0
                um = 2.0 ** ((pos * 0.5 * det_cents) / 1200.0)
                p0 = (u / n_uni) * min(max(p[58], 0.0), 1.0)
                ph = p0 + np.cumsum(np.concatenate([[0.0], f0_vec[:-1] * (um * dt)])) + pm_cyc
                ang = (2.0 * math.pi) * ph[:, None] * k_sub[None, :]
                sig = (np.cos(ang) @ c_h[:max_h] + np.sin(ang) @ s_h[:max_h]) * p[0] * uni_norm
                theta = 0.25 * math.pi * (pos * spread + 1.0)
                osc_l += sig * (math.cos(theta) * math.sqrt(2.0))
                osc_r += sig * (math.sin(theta) * math.sqrt(2.0))
            osc_l += p[10] * mod
            osc_r += p[10] * mod

        vel = vel_u7 / 127.0
        key_oct = p[26] * ((note - 60.0) / 12.0)
        fc_vec = p[24] * (2.0 ** (key_oct + p[27] * f_env + p[28] * (vel - 1.0)))
        bypass_flt = (
            int(p[18]) != 3
            and float(np.min(fc_vec)) >= 20_000.0
            and p[25] <= 1e-4
            and p[20] >= 20.0
            and abs(p[19] - 1.0) < 1e-4
        )
        if bypass_flt:
            yl_v = osc_l * p[23]
            yr_v = osc_r * p[23]
        else:
            yl_v = eval_zdf_filter_py(osc_l, fc_vec, sr, float(p[25]), flt_p6).astype(np.float64)
            yr_v = (
                eval_zdf_filter_py(osc_r, fc_vec, sr, float(p[25]), flt_p6).astype(np.float64)
                if (n_uni > 1 and spread > 1e-5)
                else yl_v
            )
        vel_g = (1.0 - p[52]) + p[52] * (max(vel, 1e-4) ** max(p[53], 0.1))
        vca = a_env * vel_g * p[56]
        out_l[on_i:end_i] += yl_v * vca
        out_r[on_i:end_i] += yr_v * vca

    if p[59] > 0.5:
        a_hp = math.exp(-2.0 * math.pi * min(p[59], 400.0) / sr)
        for ch_arr in (out_l, out_r):
            for _st in range(2):
                x1 = 0.0
                y1 = 0.0
                for i in range(n):
                    xv = ch_arr[i]
                    y1 = a_hp * (y1 + xv - x1)
                    x1 = xv
                    ch_arr[i] = y1

    return out_l.astype(np.float32), out_r.astype(np.float32)


# =============================================================================
# Canonical Zero-Leakage MIDI Calibration & Held-Out Musical Test Suites
# =============================================================================

def build_synth_calibration_midi(sr: int = SR_DEFAULT) -> tuple[list[MidiEvent], int]:
    """
    Constructs a compact deterministic calibration MIDI sequence (for offline DAW/VST3/CLAP
    bouncing): C2 harmonic probe, C4 velocity ladder, and envelope gate probe.
    Strictly disjoint from `build_synth_heldout_midi()`.
    """
    ev: list[MidiEvent] = []
    # 0.05s - 1.15s: C2 (36) vel 127 for rich harmonic / filter probing
    ev.append(MidiEvent.note_on(int(0.05 * sr), 36, 127))
    ev.append(MidiEvent.note_off(int(1.15 * sr), 36))
    # 1.60s - 2.60s: C4 (60) vel 127 long sustain + release tail for DADSR envelope
    ev.append(MidiEvent.note_on(int(1.60 * sr), 60, 127))
    ev.append(MidiEvent.note_off(int(2.60 * sr), 60))
    # 3.40s - 5.80s: Velocity ladder [40, 80, 110] on C4
    for idx, vel in enumerate([40, 80, 110]):
        t0 = 3.40 + idx * 0.80
        ev.append(MidiEvent.note_on(int(t0 * sr), 60, vel))
        ev.append(MidiEvent.note_off(int((t0 + 0.45) * sr), 60))
    return ev, int(6.40 * sr)


def build_synth_heldout_midi(sr: int = SR_DEFAULT) -> tuple[list[MidiEvent], int]:
    """
    Constructs a strictly held-out polyphonic musical phrase (NEVER used in calibration):
    varied notes, triads/7th chords, bass lines, velocities [48..122], overlapping gates & pitch bend.
    """
    ev: list[MidiEvent] = []
    # (start_s, dur_s, notes, vel)
    phrase = [
        (0.05, 0.55, [45, 57, 64, 67], 112),  # A minor 7 chord
        (0.68, 0.28, [69], 86),                # A4 pluck
        (1.00, 0.25, [72], 104),               # C5 accent
        (1.30, 0.65, [41, 53, 60, 64], 94),   # Fmaj7 chord
        (2.05, 0.30, [50], 62),                # D3 soft bass
        (2.40, 0.55, [43, 55, 59, 62, 67], 122),  # G major full voicing
        (3.05, 0.45, [48, 60, 64, 67], 78),   # C major soft
    ]
    for start_s, dur_s, notes, vel in phrase:
        on_i = int(start_s * sr)
        off_i = int((start_s + dur_s) * sr)
        for n in notes:
            ev.append(MidiEvent.note_on(on_i, n, vel))
            ev.append(MidiEvent.note_off(off_i, n))
    # Subtle pitch bend sweep on the final C major chord
    ev.append(MidiEvent.pitch_bend(int(3.18 * sr), 9200))
    ev.append(MidiEvent.pitch_bend(int(3.38 * sr), 8192))
    return ev, int(4.10 * sr)


# =============================================================================
# Stage S1: MIDI Onset, Pitch Tuning, Phase Retrigger & Velocity Curve
# =============================================================================

def _estimate_pitch_hz(y: np.ndarray, f_nom: float, sr: int) -> float:
    """Refines fundamental pitch to sub-0.05-cent precision via zero-padded parabolic FFT + harmonic search."""
    x = np.asarray(y, dtype=np.float64)
    n = len(x)
    if n < 512:
        return f_nom
    win = np.hanning(n)
    xw = x * win
    nfft = 1 << max(16, (n * 4 - 1).bit_length())
    spec = np.abs(np.fft.rfft(xw, n=nfft))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)
    lo = f_nom * (2.0 ** (-50.0 / 1200.0))
    hi = f_nom * (2.0 ** (50.0 / 1200.0))
    mask = (freqs >= lo) & (freqs <= hi)
    if not np.any(mask):
        return f_nom
    idxs = np.where(mask)[0]
    pk_local = int(idxs[int(np.argmax(spec[idxs]))])
    if 0 < pk_local < len(spec) - 1:
        y0, y1, y2 = spec[pk_local - 1], spec[pk_local], spec[pk_local + 1]
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        f_est = (pk_local + max(-0.5, min(0.5, delta))) * (sr / nfft)
    else:
        f_est = float(freqs[pk_local])
    return float(f_est)


def profile_synth_onset_and_velocity(
    backend: TargetBackend,
    probe_note: int = 60,
    sr: int | None = None,
) -> dict:
    """
    Stage S1: Measures MIDI-to-audio onset latency, fine tuning (cents), phase-retrigger vs.
    free-running oscillator mode, and velocity-to-amplitude depth & curve exponent.
    """
    fs = int(sr or backend.sr)
    note_on = 256
    note_off = note_on + int(0.45 * fs)
    total = int(0.65 * fs)
    f_nom = 440.0 * (2.0 ** ((probe_note - 69.0) / 12.0))

    # 1. Measure exact onset latency & phase retrigger across two identical C4 hits
    ev = [MidiEvent.note_on(note_on, probe_note, 127), MidiEvent.note_off(note_off, probe_note)]
    backend.settle(full=False)
    y1_l, _ = backend.render_midi_stereo(ev, total)
    backend.settle(full=False)
    y2_l, _ = backend.render_midi_stereo(ev, total)

    tail = np.abs(y1_l[note_on:])
    pk = float(np.max(tail)) + 1e-12
    if pk > 1e-7:
        # Detect first strictly active sample; account for exact-zero t=0 when attack/sine starts at 0.0
        first_nz = int(np.argmax(tail > max(1e-7, pk * 1e-6)))
        if first_nz > 0 and tail[first_nz - 1] <= 1e-9 and tail[first_nz] < 0.05 * pk:
            onset = first_nz - 1
        else:
            onset = first_nz
    else:
        onset = 0

    # Check phase retrigger consistency between two back-to-back renders
    s0 = note_on + onset + int(0.08 * fs)
    s1 = min(note_off - 128, s0 + int(0.25 * fs))
    a = y1_l[s0:s1].astype(np.float64)
    b = y2_l[s0:s1].astype(np.float64)
    retrig_corr = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    phase_retrigger = bool(retrig_corr > 0.95)

    f_meas = _estimate_pitch_hz(a, f_nom, fs)
    tune_cents = 1200.0 * math.log2(max(f_meas, 1.0) / f_nom)
    if abs(tune_cents) < 0.15:
        tune_cents = 0.0

    # 1b. Cross-octave (C2 -> C5) joint group-delay onset (`tau`) AND 2-stage output DC-blocker
    # (`output_hpf_hz`) identification for 2x-oversampled / DC-blocked C++ synths (Surge XT, Vital, Diva):
    # Linear-phase oversampling downsamplers emit tiny pre-ringing taps before t_0, while fixed
    # scene/voice DC-blocking HPFs rotate low-note fundamentals by +20..+40 deg (`2 * atan(f_hp / f)`).
    output_hpf_hz = 0.0
    if phase_retrigger and pk > 1e-6:
        ev_lo = [MidiEvent.note_on(note_on, 36, 127), MidiEvent.note_off(note_on + int(0.22 * fs), 36)]
        ev_hi = [MidiEvent.note_on(note_on, 72, 127), MidiEvent.note_off(note_on + int(0.22 * fs), 72)]
        backend.settle(full=False)
        y_lo, _ = backend.render_midi_stereo(ev_lo, note_on + int(0.26 * fs))
        backend.settle(full=False)
        y_hi, _ = backend.render_midi_stereo(ev_hi, note_on + int(0.26 * fs))

        f_lo = 440.0 * (2.0 ** ((36 + tune_cents * 0.01 - 69.0) / 12.0))
        f_hi = 440.0 * (2.0 ** ((72 + tune_cents * 0.01 - 69.0) / 12.0))
        skip_o = int(0.06 * fs)
        len_o = int(0.12 * fs)
        t_o = (np.arange(len_o, dtype=np.float64) + float(skip_o)) / float(fs)
        n_h_test = 16
        ks_o = np.arange(1, n_h_test + 1, dtype=np.float64)
        ang_hi = (2.0 * math.pi * f_hi) * t_o[:, None] * ks_o[None, :]
        cos_hi = np.cos(ang_hi)
        sin_hi = np.sin(ang_hi)

        def _hpf2_deconv_and_apply(c_arr: np.ndarray, s_arr: np.ndarray, f_base: float, f_target: float, f_hp: float) -> tuple[np.ndarray, np.ndarray]:
            if f_hp <= 0.5:
                return c_arr.astype(np.float64), s_arr.astype(np.float64)
            # For s(t) = c*cos(wt) + s*sin(wt) = Re{(c - j*s) e^{jwt}}, filter H(jw) multiplies (c - j*s) by H(jw)
            z = c_arr.astype(np.float64) - 1j * s_arr.astype(np.float64)
            H_src = (1.0 / (1.0 - 1j * (f_hp / (ks_o * f_base)))) ** 2
            H_dst = (1.0 / (1.0 - 1j * (f_hp / (ks_o * f_target)))) ** 2
            z_adj = z * (H_dst / H_src)
            return z_adj.real, -z_adj.imag

        best_tau = onset
        best_hpf = 0.0
        best_oct_corr = -2.0
        hpf_grid = (0.0, 8.0, 14.0, 18.0, 21.5, 25.0, 30.0, 38.0, 50.0)
        for tau in range(max(0, onset - 1), onset + 16):
            s_lo = y_lo[note_on + tau + skip_o : note_on + tau + skip_o + len_o]
            s_hi = y_hi[note_on + tau + skip_o : note_on + tau + skip_o + len_o].astype(np.float64)
            if len(s_lo) < len_o or len(s_hi) < len_o:
                continue
            c_l, s_l, _, _ = extract_harmonics_lsq(
                s_lo, f0_hz=f_lo, sr=fs, t0_offset_samples=skip_o, n_harmonics=n_h_test
            )
            for f_hp in hpf_grid:
                ca, sa = _hpf2_deconv_and_apply(c_l, s_l, f_lo, f_hi, f_hp)
                pred_hi = cos_hi @ ca + sin_hi @ sa
                c_oct = float(np.dot(s_hi, pred_hi) / (np.linalg.norm(s_hi) * np.linalg.norm(pred_hi) + 1e-12))
                if c_oct > best_oct_corr + 1e-4:
                    best_oct_corr = c_oct
                    best_tau = tau
                    best_hpf = float(f_hp)
        if best_oct_corr > 0.94:
            onset = int(best_tau)
            output_hpf_hz = best_hpf

    # 2. Velocity ladder [32, 64, 96, 127] -> fit vel_gain = (1 - depth) + depth * (v/127)^curve
    vels = [32, 64, 96, 127]
    rms_vals = []
    for v in vels:
        ev_v = [MidiEvent.note_on(note_on, probe_note, v), MidiEvent.note_off(note_off, probe_note)]
        backend.settle(full=False)
        yl, _ = backend.render_midi_stereo(ev_v, total)
        seg = yl[s0:s1].astype(np.float64)
        rms_vals.append(math.sqrt(float(np.mean(seg * seg)) + 1e-18))

    ref_rms = max(rms_vals[-1], 1e-9)
    ratios = np.array([r / ref_rms for r in rms_vals], dtype=np.float64)
    vn = np.array([v / 127.0 for v in vels], dtype=np.float64)

    best_err = 1e9
    best_depth = 0.8
    best_curve = 1.0
    for curve in np.linspace(0.35, 3.0, 54):
        vc = vn ** curve
        # Linear least squares for depth given curve: (1 - d) + d * vc = 1 + d * (vc - 1)
        x_col = vc - 1.0
        y_col = ratios - 1.0
        denom = float(np.dot(x_col, x_col)) + 1e-12
        d = float(np.clip(np.dot(x_col, y_col) / denom, 0.0, 1.0))
        pred = 1.0 + d * x_col
        err = float(np.mean((pred - ratios) ** 2))
        if err < best_err:
            best_err = err
            best_depth = d
            best_curve = float(curve)

    return {
        "onset_samples": int(onset),
        "output_hpf_hz": round(float(output_hpf_hz), 2),
        "tune_cents": round(float(tune_cents), 3),
        "phase_retrigger": phase_retrigger,
        "retrigger_corr": round(retrig_corr, 4),
        "vel_amp_depth": round(float(best_depth), 4),
        "vel_amp_curve": round(float(best_curve), 4),
        "velocity_rms_ratios": [round(float(x), 4) for x in ratios],
    }


# =============================================================================
# Stage S2: Pitch-Synchronous 2D Wavetable Harmonic Extractor & Noise Floor
# =============================================================================

def extract_harmonics_lsq(
    y_mono: np.ndarray,
    f0_hz: float,
    sr: int,
    t0_offset_samples: int = 0,
    n_harmonics: int = 64,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Extracts exact harmonic Fourier tensors `(cos_k, sin_k)` anchored to phase `t = 0` at
    `t0_offset_samples` via Hann-weighted least squares (zero non-integer period leakage).

    Returns `(cos_h, sin_h, noise_rms, noise_tilt)`.
    """
    y = np.asarray(y_mono, dtype=np.float64)
    n = len(y)
    max_h = int(min(n_harmonics, max(1, math.floor(0.45 * sr / max(f0_hz, 15.0)))))
    t_rel = (np.arange(n, dtype=np.float64) + float(t0_offset_samples)) / float(sr)
    ks = np.arange(1, max_h + 1, dtype=np.float64)
    ang = (2.0 * math.pi * f0_hz) * t_rel[:, None] * ks[None, :]

    B = np.empty((n, 2 * max_h), dtype=np.float64)
    B[:, :max_h] = np.cos(ang)
    B[:, max_h:] = np.sin(ang)

    w_sqrt = np.sqrt(np.hanning(n) + 1e-6)
    coeffs, _, _, _ = np.linalg.lstsq(B * w_sqrt[:, None], y * w_sqrt, rcond=None)

    cos_h = np.zeros(n_harmonics, dtype=np.float32)
    sin_h = np.zeros(n_harmonics, dtype=np.float32)
    cos_h[:max_h] = coeffs[:max_h].astype(np.float32)
    sin_h[:max_h] = coeffs[max_h:].astype(np.float32)

    recon = B @ coeffs
    resid = y - recon
    noise_rms = math.sqrt(float(np.mean(resid * resid)) + 1e-18)
    # 1-pole spectral tilt estimate from lag-1 autocorrelation of residual
    if n > 2 and noise_rms > 1e-6:
        r1 = float(np.dot(resid[:-1], resid[1:]) / (np.dot(resid[:-1], resid[:-1]) + 1e-18))
        noise_tilt = float(np.clip(r1, 0.0, 0.96))
    else:
        noise_tilt = 0.5

    return cos_h, sin_h, noise_rms, noise_tilt


def profile_synth_wavetable(
    backend: TargetBackend,
    onset: int = 0,
    pid_frame: int | None = None,
    n_frames: int = 5,
    n_harmonics: int = 64,
    probe_note: int = 36,  # C2 = 65.41 Hz (captures up to 128+ harmonics cleanly below Nyquist)
    amp_scale: float = 1.0,
    tune_cents: float = 0.0,
    output_hpf_hz: float = 0.0,
    sr: int | None = None,
) -> dict:
    """
    Stage S2: Captures a 1D/2D band-limited wavetable harmonic tensor `(wt_cos, wt_sin)` across
    `n_frames` morph positions with exact onset-anchored phase preservation.
    """
    fs = int(sr or backend.sr)
    f0 = 440.0 * (2.0 ** ((probe_note + tune_cents * 0.01 - 69.0) / 12.0))
    note_on = 256
    # Wait past typical attack+decay settling into sustain plateau
    skip = int(0.45 * fs)
    seg_len = int(0.35 * fs)
    note_off = note_on + onset + skip + seg_len + 1024
    total = note_off + 2048

    ev = [MidiEvent.note_on(note_on, probe_note, 127), MidiEvent.note_off(note_off, probe_note)]
    frame_vals = np.linspace(0.0, 1.0, n_frames) if (pid_frame is not None and n_frames > 1) else np.array([0.0])

    wt_cos = np.zeros((len(frame_vals), n_harmonics), dtype=np.float32)
    wt_sin = np.zeros((len(frame_vals), n_harmonics), dtype=np.float32)
    noise_levels: list[float] = []
    noise_tilts: list[float] = []
    frame_corrs: list[float] = []

    saved_frame = backend.get_param(pid_frame) if pid_frame is not None else None
    for idx, fv in enumerate(frame_vals):
        if pid_frame is not None and len(frame_vals) > 1:
            backend.set_param_norm(pid_frame, float(fv))
        backend.settle(full=False)
        yl, _ = backend.render_midi_stereo(ev, total)

        s0 = note_on + onset + skip
        seg = yl[s0 : s0 + seg_len].astype(np.float64) / max(float(amp_scale), 1e-6)
        c_h, s_h, n_rms, n_tilt = extract_harmonics_lsq(
            seg, f0_hz=f0, sr=fs, t0_offset_samples=skip, n_harmonics=n_harmonics
        )
        # Deconvolve fixed 2-stage output DC-blocker HPF so stored wavetable harmonics stay
        # pitch-invariant across C1..C7 (CleanroomSynthEngine re-applies output_hpf_hz at output!)
        if output_hpf_hz > 0.5:
            ks_h = np.arange(1, n_harmonics + 1, dtype=np.float64)
            H_hp = (1.0 / (1.0 - 1j * (float(output_hpf_hz) / (ks_h * f0)))) ** 2
            z_deconv = (c_h.astype(np.float64) - 1j * s_h.astype(np.float64)) / H_hp
            c_deconv = z_deconv.real.astype(np.float32)
            s_deconv = (-z_deconv.imag).astype(np.float32)
        else:
            c_deconv = c_h
            s_deconv = s_h
        wt_cos[idx] = c_deconv
        wt_sin[idx] = s_deconv
        noise_levels.append(n_rms)
        noise_tilts.append(n_tilt)

        # Measure reconstruction fidelity on this steady-state frame
        t_rel = (np.arange(seg_len, dtype=np.float64) + float(skip)) / float(fs)
        ks = np.arange(1, n_harmonics + 1, dtype=np.float64)
        ang = (2.0 * math.pi * f0) * t_rel[:, None] * ks[None, :]
        rec = np.cos(ang) @ c_h.astype(np.float64) + np.sin(ang) @ s_h.astype(np.float64)
        corr = float(np.dot(seg, rec) / (np.linalg.norm(seg) * np.linalg.norm(rec) + 1e-12)) * 100.0
        frame_corrs.append(corr)

    if saved_frame is not None and pid_frame is not None:
        backend.set_param(pid_frame, saved_frame)

    # Normalize wavetable energy so frame 0 has standard analog osc RMS ~0.50, returning master_gain scalar
    rms0 = math.sqrt(0.5 * float(np.sum(wt_cos[0].astype(np.float64) ** 2 + wt_sin[0].astype(np.float64) ** 2)) + 1e-18)
    target_rms = 0.50
    osc_norm = target_rms / max(rms0, 1e-6)
    wt_cos_norm = (wt_cos * osc_norm).astype(np.float32)
    wt_sin_norm = (wt_sin * osc_norm).astype(np.float32)
    master_gain = float(1.0 / osc_norm)
    noise_level = float(np.median(noise_levels)) * osc_norm
    if noise_level < 1e-4:
        noise_level = 0.0

    return {
        "wt_cos": wt_cos_norm,
        "wt_sin": wt_sin_norm,
        "master_gain": master_gain,
        "noise_level": noise_level,
        "noise_tilt": float(np.median(noise_tilts)),
        "frame_min_corr_pct": round(float(min(frame_corrs)), 3),
        "frame_vals": frame_vals.astype(np.float32),
    }


# =============================================================================
# Stage S3: Unison Stereo Spread, Sub-Voice Detune & Analog Pitch Drift
# =============================================================================

def profile_synth_unison_and_drift(
    backend: TargetBackend,
    onset: int = 0,
    probe_note: int = 48,  # C3 = 130.81 Hz
    n_drift_trials: int = 4,
    wt_cos: np.ndarray | None = None,
    wt_sin: np.ndarray | None = None,
    amp_dadsr_9: np.ndarray | None = None,
    master_gain: float = 1.0,
    frame_pos: float = 0.0,
    sr: int | None = None,
) -> dict:
    """
    Stage S3: Measures stereo Mid/Side unison width, resolves unison sub-voice count & detune
    cents around high-order harmonics (`k = 8, 12, 16`), optionally refines `(voices, detune,
    spread)` via Rust FFI stereo matching, and estimates inter-note analog pitch drift.
    """
    fs = int(sr or backend.sr)
    f0 = 440.0 * (2.0 ** ((probe_note - 69.0) / 12.0))
    note_on = 256
    dur_s = 1.5
    note_off = note_on + onset + int(dur_s * fs)
    total = note_off + 2048
    ev = [MidiEvent.note_on(note_on, probe_note, 127), MidiEvent.note_off(note_off, probe_note)]

    backend.settle(full=False)
    yl, yr = backend.render_midi_stereo(ev, total)
    s0 = note_on + onset + int(0.10 * fs)
    s1 = note_off - 512
    a_l = yl[s0:s1].astype(np.float64)
    a_r = yr[s0:s1].astype(np.float64)

    mid = 0.5 * (a_l + a_r)
    side = 0.5 * (a_l - a_r)
    mid_rms = math.sqrt(float(np.mean(mid * mid)) + 1e-18)
    side_rms = math.sqrt(float(np.mean(side * side)) + 1e-18)
    side_ratio = side_rms / mid_rms

    # Inspect narrowband spectral peaks across high-order harmonics (k = 8, 12, 16)
    # where cent spacing magnifies k-fold in Hz, resolving closely spaced unison voices cleanly
    n_seg = len(a_l)
    win = np.hanning(n_seg)
    nfft = 1 << max(18, (n_seg * 4 - 1).bit_length())
    spec = np.abs(np.fft.rfft(a_l * win, n=nfft)) + np.abs(np.fft.rfft(a_r * win, n=nfft))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)

    best_peaks: list[float] = []
    for k_harm in (12, 16, 8, 4):
        f_probe = float(k_harm) * f0
        if f_probe > 0.35 * fs:
            continue
        lo = f_probe * (2.0 ** (-60.0 / 1200.0))
        hi = f_probe * (2.0 ** (60.0 / 1200.0))
        band = np.where((freqs >= lo) & (freqs <= hi))[0]
        if len(band) < 8:
            continue
        mag = spec[band]
        bf = freqs[band]
        pk_max = float(np.max(mag)) + 1e-12
        if pk_max < 1e-5:
            continue
        peaks: list[float] = []
        for i in range(1, len(mag) - 1):
            if mag[i] > mag[i - 1] and mag[i] >= mag[i + 1] and mag[i] > 0.18 * pk_max:
                cents = 1200.0 * math.log2(bf[i] / f_probe)
                if not peaks or abs(cents - peaks[-1]) > 1.2:
                    peaks.append(cents)
        if len(peaks) > len(best_peaks):
            best_peaks = peaks

    if len(best_peaks) <= 1 and side_ratio < 0.02:
        unison_voices = 1
        detune_cents = 0.0
        stereo_spread = 0.0
    else:
        unison_voices = int(max(2, min(8, len(best_peaks))))
        detune_cents = float(max(best_peaks) - min(best_peaks)) if len(best_peaks) >= 2 else 10.0
        stereo_spread = float(np.clip(side_ratio / 0.72, 0.0, 1.0))

        # Direct Rust-FFI stereo refinement of (unison_voices, detune_cents, stereo_spread)
        bridge = get_rust_bridge(allow_missing=True)
        if (
            bridge is not None
            and getattr(bridge, "_has_synth_v2", False)
            and wt_cos is not None
            and wt_sin is not None
            and amp_dadsr_9 is not None
        ):
            n_ref = min(int(0.55 * fs), note_off - (note_on + onset))
            ref_l = yl[note_on + onset : note_on + onset + n_ref].astype(np.float64)
            ref_r = yr[note_on + onset : note_on + onset + n_ref].astype(np.float64)
            ref_e = float(np.mean(ref_l * ref_l + ref_r * ref_r)) + 1e-12
            ev_z = [MidiEvent.note_on(0, probe_note, 127), MidiEvent.note_off(n_ref, probe_note)]
            p_base = SynthPatchModel.default_params_60()
            p_base[1] = float(frame_pos)
            p_base[29:38] = amp_dadsr_9
            p_base[56] = float(master_gain)

            def _uni_loss(nv: int, det: float, spr: float) -> float:
                p = p_base.copy()
                p[5] = float(nv)
                p[6] = float(det)
                p[7] = float(spr)
                pl, pr = bridge.render_synth_midi(n_ref, float(fs), p, ev_z, wt_cos, wt_sin)
                el = ref_l - pl.astype(np.float64)
                er = ref_r - pr.astype(np.float64)
                return float(np.mean(el * el + er * er)) / ref_e

            cand_v = sorted(set([unison_voices, 2, 3, 4, 5, 6, 7, 8]))
            best_u = (1e9, unison_voices, detune_cents, stereo_spread)
            for nv in cand_v:
                for det_try in sorted(set([detune_cents, max(2.0, detune_cents * 0.85), detune_cents * 1.15, 8.0, 14.0, 22.0])):
                    lc = _uni_loss(nv, det_try, stereo_spread)
                    if lc < best_u[0]:
                        best_u = (lc, nv, det_try, stereo_spread)
            _, unison_voices, detune_cents, stereo_spread = best_u
            bl = best_u[0]
            # Fine coordinate polish on (detune_cents, stereo_spread)
            st_det, st_spr = 2.0, 0.15
            for _ in range(5):
                for d in (-1.0, 1.0):
                    cand_d = float(np.clip(detune_cents + d * st_det, 0.5, 80.0))
                    lc = _uni_loss(unison_voices, cand_d, stereo_spread)
                    if lc < bl - 1e-8:
                        bl = lc
                        detune_cents = cand_d
                for d in (-1.0, 1.0):
                    cand_s = float(np.clip(stereo_spread + d * st_spr, 0.0, 1.0))
                    lc = _uni_loss(unison_voices, detune_cents, cand_s)
                    if lc < bl - 1e-8:
                        bl = lc
                        stereo_spread = cand_s
                st_det *= 0.42
                st_spr *= 0.42

    # Measure inter-note analog pitch drift across short repeated hits
    pitches: list[float] = []
    short_ev = [MidiEvent.note_on(256, 60, 127), MidiEvent.note_off(256 + int(0.28 * fs), 60)]
    f_c4 = 261.625565
    for _ in range(max(2, int(n_drift_trials))):
        backend.settle(full=False)
        tl, _ = backend.render_midi_stereo(short_ev, int(0.38 * fs))
        p_seg = tl[256 + onset + int(0.06 * fs) : 256 + onset + int(0.26 * fs)]
        pitches.append(1200.0 * math.log2(max(_estimate_pitch_hz(p_seg, f_c4, fs), 1.0) / f_c4))
    drift_std = float(np.std(pitches)) if len(pitches) >= 2 else 0.0
    if drift_std < 0.10:
        drift_std = 0.0

    return {
        "unison_voices": unison_voices,
        "unison_detune_cents": round(detune_cents, 3),
        "unison_stereo_spread": round(stereo_spread, 4),
        "side_to_mid_ratio": round(side_ratio, 4),
        "analog_drift_cents": round(drift_std, 3),
    }


# =============================================================================
# Stage S4: Pitch-Synchronous Window-Matched Curved DADSR Envelope Solver
# =============================================================================

def _moving_rms_boxcar(sig_sq: np.ndarray, win_len: int) -> np.ndarray:
    """Fast O(N) centered moving-RMS of squared signal via cumulative sums."""
    w = max(1, int(win_len))
    n = len(sig_sq)
    pad_l = w // 2
    pad_r = w - 1 - pad_l
    padded = np.pad(sig_sq, (pad_l, pad_r), mode="edge")
    cs = np.concatenate([[0.0], np.cumsum(padded, dtype=np.float64)])
    mean_sq = np.maximum((cs[w : w + n] - cs[:n]) / float(w), 0.0)
    return np.sqrt(mean_sq)


def profile_synth_envelope(
    backend: TargetBackend,
    onset: int = 0,
    probe_note: int = 60,  # C4 = 261.63 Hz (period = 183 samples = 3.8 ms!)
    gate_s: float = 0.75,
    tail_s: float = 0.85,
    sr: int | None = None,
) -> dict:
    """
    Stage S4: Extracts a ripple-free pitch-synchronous RMS envelope and fits all 9 parameters
    of `CurvedDadsrParams` (`delay, attack, hold, decay, sustain, release, atk/dec/rel curves`)
    by matching the exact moving-RMS kernel (zero window-blur bias on snappy attacks!).
    """
    fs = int(sr or backend.sr)
    f0 = 440.0 * (2.0 ** ((probe_note - 69.0) / 12.0))
    period = max(16, int(round(fs / f0)))

    note_on = 256
    gate_n = int(gate_s * fs)
    tail_n = int(tail_s * fs)
    total = note_on + onset + gate_n + tail_n + 512

    ev = [
        MidiEvent.note_on(note_on, probe_note, 127),
        MidiEvent.note_off(note_on + gate_n, probe_note),
    ]
    backend.settle(full=False)
    yl, _ = backend.render_midi_stereo(ev, total)

    n_eval = gate_n + tail_n
    y = yl[note_on + onset : note_on + onset + n_eval].astype(np.float64)
    env_raw = _moving_rms_boxcar(y * y, period)
    env_peak = float(np.max(env_raw)) + 1e-12
    env_norm = env_raw / env_peak

    # Downsample by 4x (~12 kHz) for ultra-fast coordinate optimization while keeping <0.1 ms precision
    ds = 4
    sr_ds = fs / float(ds)
    env_ds = env_norm[::ds].astype(np.float64)
    n_ds = len(env_ds)
    off_ds = gate_n // ds
    per_ds = max(4, period // ds)

    # Smart analytical initial guess directly from envelope landmarks
    pk_idx = int(np.argmax(env_ds[:off_ds]))
    delay_init = float(np.argmax(env_ds > 0.02)) / sr_ds
    if delay_init < 0.004:
        delay_init = 0.0
    atk_init = max(0.002, (pk_idx / sr_ds) - delay_init)

    # Sustain plateau = median over last 20% of gate
    sus_s0 = int(off_ds * 0.78)
    sus_s1 = max(sus_s0 + 10, off_ds - per_ds)
    sus_init = float(np.clip(np.median(env_ds[sus_s0:sus_s1]), 0.0, 1.0))

    # Initial decay & release durations from 10% remaining distance
    dec_seg = env_ds[pk_idx:off_ds]
    dec_thr = sus_init + 0.08 * max(1.0 - sus_init, 0.05)
    dec_cross = np.where(dec_seg <= dec_thr)[0]
    dec_init = float(dec_cross[0]) / sr_ds * 1.45 if len(dec_cross) > 0 else 0.25

    rel_seg = env_ds[off_ds:]
    rel_thr = max(0.05 * max(sus_init, 0.1), 0.01)
    rel_cross = np.where(rel_seg <= rel_thr)[0]
    rel_init = float(rel_cross[0]) / sr_ds * 1.35 if len(rel_cross) > 0 else 0.20

    # [delay, attack, hold, decay, sustain, release, atk_curve, dec_curve, rel_curve]
    p = np.array(
        [
            delay_init,
            min(max(atk_init, 0.001), 0.5),
            0.0,
            min(max(dec_init, 0.01), 1.5),
            sus_init,
            min(max(rel_init, 0.01), 1.5),
            -1.5,
            -3.0,
            -3.0,
        ],
        dtype=np.float64,
    )
    bounds = [
        (0.0, 0.15),    # delay
        (0.0005, 0.8),  # attack
        (0.0, 0.15),    # hold
        (0.005, 2.0),   # decay
        (0.0, 1.0),     # sustain
        (0.005, 2.0),   # release
        (-8.0, 4.0),    # atk_curve
        (-9.0, 3.0),    # dec_curve
        (-9.0, 3.0),    # rel_curve
    ]

    def _loss(cand: np.ndarray) -> tuple[float, float]:
        e = _eval_dadsr(n_ds, sr_ds, 0, off_ds, cand.astype(np.float32)).astype(np.float64)
        e_sm = _moving_rms_boxcar(e * e, per_ds)
        # Allow optimal scale factor (peak smoothing can depress max(e_sm) by ~1-2% on sharp attacks)
        sc = float(np.dot(env_ds, e_sm) / (np.dot(e_sm, e_sm) + 1e-12))
        diff = env_ds - sc * e_sm
        return float(np.mean(diff * diff)), sc

    best_loss, best_scale = _loss(p)
    # Multi-scale coordinate descent over [attack, decay, sustain, release, atk_curve, dec_curve, rel_curve]
    opt_indices = [1, 3, 4, 5, 6, 7, 8]
    if delay_init > 0.004:
        opt_indices = [0] + opt_indices

    steps = np.array([0.01, 0.015, 0.01, 0.08, 0.06, 0.08, 1.2, 1.5, 1.5], dtype=np.float64)
    for _round in range(5):
        for idx in opt_indices:
            step = steps[idx]
            lo, hi = bounds[idx]
            improved = True
            while improved:
                improved = False
                for direction in (-1.0, 1.0):
                    cand = p.copy()
                    cand[idx] = float(np.clip(p[idx] + direction * step, lo, hi))
                    if cand[idx] == p[idx]:
                        continue
                    l_c, sc_c = _loss(cand)
                    if l_c < best_loss - 1e-9:
                        p = cand
                        best_loss = l_c
                        best_scale = sc_c
                        improved = True
                        break
        steps *= 0.42

    # Final full-rate verification & sustain amplitude scale
    e_full = _eval_dadsr(n_eval, float(fs), 0, gate_n, p.astype(np.float32)).astype(np.float64)
    e_full_sm = _moving_rms_boxcar(e_full * e_full, period)
    env_corr = float(
        np.dot(env_norm, e_full_sm) / (np.linalg.norm(env_norm) * np.linalg.norm(e_full_sm) + 1e-12)
    ) * 100.0
    # True steady-state peak-to-sustain scale for Stage S2 normalization
    sustain_level = float(p[4])

    return {
        "dadsr_9": p.astype(np.float32),
        "env_corr_pct": round(env_corr, 3),
        "sustain": round(sustain_level, 4),
        "peak_rms": float(env_peak * best_scale),
    }


# =============================================================================
# Stage S5: Nonlinear Self-Oscillating ZDF Filter & Filter Envelope Solver
# =============================================================================

def _synth_osc_mono(
    wt_cos: np.ndarray,
    wt_sin: np.ndarray,
    frame_pos: float,
    note: int,
    n_samples: int,
    sr: int,
    tune_cents: float = 0.0,
    output_hpf_hz: float = 0.0,
) -> np.ndarray:
    c2 = np.asarray(wt_cos, dtype=np.float64)
    s2 = np.asarray(wt_sin, dtype=np.float64)
    if c2.ndim == 1:
        c2 = c2[None, :]
        s2 = s2[None, :]
    nf, nh = c2.shape
    fs = min(max(frame_pos, 0.0), 1.0) * max(nf - 1, 0)
    f0_i = min(int(fs), nf - 1)
    f1_i = min(f0_i + 1, nf - 1)
    ff = fs - f0_i
    ch = (1.0 - ff) * c2[f0_i] + ff * c2[f1_i]
    sh = (1.0 - ff) * s2[f0_i] + ff * s2[f1_i]

    f0_hz = 440.0 * (2.0 ** ((note + tune_cents * 0.01 - 69.0) / 12.0))
    max_h = int(min(nh, max(1, math.floor(0.46 * sr / max(f0_hz, 15.0)))))
    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    ks = np.arange(1, max_h + 1, dtype=np.float64)
    ang = (2.0 * math.pi * f0_hz) * t[:, None] * ks[None, :]
    sig = np.cos(ang) @ ch[:max_h] + np.sin(ang) @ sh[:max_h]
    if output_hpf_hz > 0.5:
        a_hp = math.exp(-2.0 * math.pi * min(float(output_hpf_hz), 400.0) / float(sr))
        for _st in range(2):
            x1 = 0.0
            y1 = 0.0
            for i in range(n_samples):
                xv = sig[i]
                y1 = a_hp * (y1 + xv - x1)
                x1 = xv
                sig[i] = y1
    return sig.astype(np.float32)


def profile_synth_filter(
    backend: TargetBackend,
    wt_cos: np.ndarray,
    wt_sin: np.ndarray,
    amp_dadsr_9: np.ndarray,
    master_gain: float,
    onset: int = 0,
    frame_pos: float = 0.0,
    tune_cents: float = 0.0,
    output_hpf_hz: float = 0.0,
    pid_cutoff: int | None = None,
    pid_filter_env_depth: int | None = None,
    filter_env_neutral: float = 0.0,
    candidate_topologies: tuple[int, ...] = (0, 1),  # 0=Ladder24, 1=Svf12
    cutoff_steps: int = 9,
    phase_retrigger: bool = True,
    sr: int | None = None,
) -> dict:
    """
    Stage S5: Black-box nonlinear ZDF filter topology classification & parameter solver.

    Uses the Stage S2 captured oscillator as a known broadband harmonic comb to solve:
      1. Filter topology (`Ladder24`, `Svf12`, `Diode24`, `Comb`)
      2. Base cutoff Hz, resonance, drive, internal `tanh` stage saturation rail, bass-loss comp
      3. Keytracking ratio (`C2` vs `C4`)
      4. Filter envelope depth (octaves) and filter DADSR (`attack, decay, sustain, release, curve`)
      5. Optional 9-point `cutoff_knob -> Hz` taper LUT
    """
    fs = int(sr or backend.sr)
    note_on = 256
    gate_n = int(0.55 * fs)
    tail_n = int(0.30 * fs)
    n_eval = gate_n + tail_n
    total = note_on + onset + n_eval + 512

    # 1. Static filter capture (neutralize filter env if PID exposed)
    saved_fenv = backend.get_param(pid_filter_env_depth) if pid_filter_env_depth is not None else None
    if pid_filter_env_depth is not None:
        backend.set_param(pid_filter_env_depth, float(filter_env_neutral))

    ev_c2 = [MidiEvent.note_on(note_on, 36, 127), MidiEvent.note_off(note_on + gate_n, 36)]
    backend.settle(full=False)
    y_c2_raw, _ = backend.render_midi_stereo(ev_c2, total)
    y_c2 = y_c2_raw[note_on + onset : note_on + onset + n_eval].astype(np.float64)

    a_env = _eval_dadsr(n_eval, float(fs), 0, gate_n, amp_dadsr_9).astype(np.float64)
    x_c2 = _synth_osc_mono(
        wt_cos, wt_sin, frame_pos, 36, n_eval, fs, tune_cents=tune_cents, output_hpf_hz=output_hpf_hz
    )

    # Active analysis window (skip first 40ms transient, evaluate 0.25s steady-state for ultra-fast static ID)
    w0 = int(0.05 * fs)
    w1 = min(gate_n - 512, w0 + int(0.32 * fs))
    y_seg = y_c2[w0:w1]
    a_seg = a_env[w0:w1] * float(master_gain)
    x_win = x_c2[:w1]

    # Phase-aware window comparison: exact time-domain ESR when oscillator phase retriggers
    # deterministically; phase-invariant log-magnitude FFT spectrum MSE when free-running
    # (prevents random-phase saw/VA synths like Surge XT from collapsing cutoff to ~100 Hz!).
    _win_seg = np.hanning(len(y_seg))

    def _log_mag_spec(sig: np.ndarray) -> np.ndarray:
        n_s = len(sig)
        w_s = _win_seg if n_s == len(_win_seg) else np.hanning(n_s)
        mag = np.abs(np.fft.rfft(sig * w_s)) / max(float(n_s), 1.0)
        return np.log(mag + 1e-4)

    _y_seg_lms = _log_mag_spec(y_seg) if not phase_retrigger else None
    _y_seg_rms = math.sqrt(float(np.mean(y_seg * y_seg)) + 1e-18)

    def _window_loss(ref: np.ndarray, pred: np.ndarray, ref_lms: np.ndarray | None = None) -> float:
        if phase_retrigger:
            err = ref - pred
            return float(np.mean(err * err)) / (float(np.mean(ref * ref)) + 1e-12)
        rl = ref_lms if ref_lms is not None else _log_mag_spec(ref)
        pl = _log_mag_spec(pred)
        # Weight musical bins (<= 16 kHz)
        max_b = min(len(rl), max(32, int(len(rl) * (16_000.0 / (0.5 * float(fs))))))
        spec_mse = float(np.mean((rl[:max_b] - pl[:max_b]) ** 2))
        rms_r = math.sqrt(float(np.mean(ref * ref)) + 1e-18)
        rms_p = math.sqrt(float(np.mean(pred * pred)) + 1e-18)
        rms_err = (math.log(rms_p + 1e-6) - math.log(rms_r + 1e-6)) ** 2
        return spec_mse + 0.5 * rms_err

    def _opt_trim(ref: np.ndarray, pred: np.ndarray, lo_t: float, hi_t: float) -> float:
        if phase_retrigger:
            denom = float(np.dot(pred, pred)) + 1e-12
            return float(np.clip(float(np.dot(ref, pred)) / denom, lo_t, hi_t))
        rms_r = math.sqrt(float(np.mean(ref * ref)) + 1e-18)
        rms_p = math.sqrt(float(np.mean(pred * pred)) + 1e-18)
        return float(np.clip(rms_r / max(rms_p, 1e-9), lo_t, hi_t))

    # Coarse frequency-domain initialization of cutoff Hz from harmonic attenuation ratio
    f_c2 = 440.0 * (2.0 ** ((36 + tune_cents * 0.01 - 69.0) / 12.0))
    c_x, s_x, _, _ = extract_harmonics_lsq(x_win[w0:w1], f_c2, fs, t0_offset_samples=w0, n_harmonics=64)
    c_y, s_y, _, _ = extract_harmonics_lsq(
        y_seg / np.maximum(a_seg, 1e-4), f_c2, fs, t0_offset_samples=w0, n_harmonics=64
    )
    mag_x = np.hypot(c_x, s_x) + 1e-8
    mag_y = np.hypot(c_y, s_y)
    h_rat = mag_y / mag_x
    pk_h = int(np.argmax(h_rat[:48]))
    if h_rat[pk_h] > 1.35 * max(h_rat[0], 1e-4):
        fc_init = float((pk_h + 1) * f_c2)
        res_init = float(np.clip(0.25 + 0.18 * math.log(max(h_rat[pk_h] / max(h_rat[0], 1e-4), 1.0)), 0.1, 0.88))
    else:
        below = np.where(h_rat[:48] < 0.707 * max(h_rat[0], 1e-4))[0]
        fc_init = float((int(below[0]) + 1) * f_c2) if len(below) > 0 else 1500.0
        res_init = 0.15
    fc_init = float(np.clip(fc_init, 60.0, 14_000.0))

    # Evaluate each candidate topology via Rust-FFI-accelerated coordinate search
    best_overall = None
    for topo in candidate_topologies:
        # Vector: [log2(fc_c2), res, drive, stage_sat, bass_comp, trim]
        vec = np.array([math.log2(fc_init), res_init, 1.4, 1.8, 0.45, 1.0], dtype=np.float64)
        bnds = [
            (math.log2(30.0), math.log2(18_000.0)),
            (0.0, 0.99),
            (0.25, 6.0),
            (0.35, 25.0),
            (0.0, 1.0),
            (0.4, 2.5),
        ]

        def _static_loss(v: np.ndarray, _topo: int = topo) -> float:
            fc_val = 2.0 ** float(v[0])
            fc_arr = np.full(w1, fc_val, dtype=np.float32)
            p6 = np.array([float(_topo), v[2], v[3], v[4], 0.0, v[5]], dtype=np.float32)
            yf = _eval_zdf_filter(x_win, fc_arr, float(fs), float(v[1]), p6)[w0:w1].astype(np.float64)
            pred = yf * a_seg
            return _window_loss(y_seg, pred, _y_seg_lms)

        bl = _static_loss(vec)
        # Coarse grid warm-start on (log2(fc), res) with analytic optimal output trim so
        # amplitude mismatches never bias resonance/cutoff into a false local valley.
        for df in (-0.8, -0.4, 0.0, 0.4, 0.8):
            for r_c in (0.05, 0.25, 0.45, 0.68, 0.85):
                cand = vec.copy()
                cand[0] = float(np.clip(math.log2(fc_init) + df, bnds[0][0], bnds[0][1]))
                cand[1] = r_c
                fc_val = 2.0 ** float(cand[0])
                fc_arr = np.full(w1, fc_val, dtype=np.float32)
                p6 = np.array([float(topo), cand[2], cand[3], cand[4], 0.0, 1.0], dtype=np.float32)
                yf = _eval_zdf_filter(x_win, fc_arr, float(fs), float(cand[1]), p6)[w0:w1].astype(np.float64)
                pred1 = yf * a_seg
                opt_trim = _opt_trim(y_seg, pred1, bnds[5][0], bnds[5][1])
                cand[5] = opt_trim
                lc = _window_loss(y_seg, pred1 * opt_trim, _y_seg_lms)
                if lc < bl:
                    bl = lc
                    vec = cand

        steps = np.array([0.25, 0.12, 0.50, 0.60, 0.20, 0.10], dtype=np.float64)
        for _rd in range(5):
            for idx in range(len(vec)):
                st = steps[idx]
                lo, hi = bnds[idx]
                improved = True
                while improved:
                    improved = False
                    for d in (-1.0, 1.0):
                        cand = vec.copy()
                        cand[idx] = float(np.clip(vec[idx] + d * st, lo, hi))
                        if cand[idx] == vec[idx]:
                            continue
                        lc = _static_loss(cand)
                        if lc < bl - 1e-8:
                            bl = lc
                            vec = cand
                            improved = True
                            break
            # Coupled diagonal (log2(fc), res) moves break the classic cutoff-vs-Q valley cleanly
            for df_s, dr_s in ((-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (1.0, 1.0)):
                cand = vec.copy()
                cand[0] = float(np.clip(vec[0] + df_s * steps[0], bnds[0][0], bnds[0][1]))
                cand[1] = float(np.clip(vec[1] + dr_s * steps[1], bnds[1][0], bnds[1][1]))
                lc = _static_loss(cand)
                if lc < bl - 1e-8:
                    bl = lc
                    vec = cand
            steps *= 0.42

        if best_overall is None or bl < best_overall[0]:
            best_overall = (bl, topo, vec.copy())

    assert best_overall is not None
    static_esr, best_topo, best_v = best_overall

    # Compare against transparent open-filter bypass baseline (prevents hallucinating a 20 kHz
    # resonant filter when the target patch's filter is actually bypassed or completely open!)
    pred_bypass = x_win[w0:w1].astype(np.float64) * a_seg
    bypass_trim = _opt_trim(y_seg, pred_bypass, 0.5, 2.0)
    bypass_esr = _window_loss(y_seg, pred_bypass * bypass_trim, _y_seg_lms)
    bypass_thresh = 0.015 if phase_retrigger else 0.12
    if bypass_esr < bypass_thresh and bypass_esr <= static_esr * 1.25:
        static_esr = bypass_esr
        best_topo = 0
        fc_c2 = 22_000.0
        best_res = 0.0
        best_p6 = np.array([0.0, 1.0, 25.0, 0.5, 0.0, bypass_trim], dtype=np.float32)
        filter_is_bypassed = True
    else:
        fc_c2 = 2.0 ** float(best_v[0])
        best_res = float(best_v[1])
        best_p6 = np.array(
            [float(best_topo), best_v[2], best_v[3], best_v[4], 0.0, best_v[5]], dtype=np.float32
        )
        filter_is_bypassed = False

    # 2. Keytracking measurement: compare C2 (36) vs C4 (60) static cutoff
    ev_c4 = [MidiEvent.note_on(note_on, 60, 127), MidiEvent.note_off(note_on + gate_n, 60)]
    backend.settle(full=False)
    y_c4_raw, _ = backend.render_midi_stereo(ev_c4, total)
    y_c4_seg = y_c4_raw[note_on + onset + w0 : note_on + onset + w1].astype(np.float64)
    x_c4 = _synth_osc_mono(
        wt_cos, wt_sin, frame_pos, 60, w1, fs, tune_cents=tune_cents, output_hpf_hz=output_hpf_hz
    )

    best_kt = 0.0
    if not filter_is_bypassed:
        _y_c4_lms = _log_mag_spec(y_c4_seg) if not phase_retrigger else None
        best_kt_loss = 1e9
        for kt_try in np.linspace(0.0, 1.0, 21):
            fc_c4_try = fc_c2 * (2.0 ** (2.0 * kt_try))
            yf = _eval_zdf_filter(
                x_c4, np.full(w1, fc_c4_try, dtype=np.float32), float(fs), best_res, best_p6
            )[w0:w1].astype(np.float64)
            pred = yf * a_seg
            lc = _window_loss(y_c4_seg, pred, _y_c4_lms)
            if lc < best_kt_loss:
                best_kt_loss = lc
                best_kt = float(kt_try)
        # Local refinement of keytrack to 0.01 precision
        step_kt = 0.04
        for _ in range(4):
            for d in (-1.0, 1.0):
                kt_c = float(np.clip(best_kt + d * step_kt, 0.0, 1.0))
                fc_c4_try = fc_c2 * (2.0 ** (2.0 * kt_c))
                yf = _eval_zdf_filter(
                    x_c4, np.full(w1, fc_c4_try, dtype=np.float32), float(fs), best_res, best_p6
                )[w0:w1].astype(np.float64)
                lc = _window_loss(y_c4_seg, yf * a_seg, _y_c4_lms)
                if lc < best_kt_loss - 1e-10:
                    best_kt_loss = lc
                    best_kt = kt_c
            step_kt *= 0.45

    # Anchor base cutoff to C4 (60) matching CleanroomSynthEngine convention:
    # fc(note) = filter_cutoff_hz * 2^(keytrack * (note - 60) / 12)
    fc_base_c4 = 22_000.0 if filter_is_bypassed else fc_c2 * (2.0 ** (best_kt * 2.0))

    # 3. Restore Filter Envelope and solve [filter_env_depth_oct, f_atk, f_dec, f_sus, f_rel, f_dec_curve]
    if saved_fenv is not None and pid_filter_env_depth is not None:
        backend.set_param(pid_filter_env_depth, saved_fenv)

    backend.settle(full=False)
    y_dyn_raw, _ = backend.render_midi_stereo(ev_c2, total)
    y_dyn = y_dyn_raw[note_on + onset : note_on + onset + n_eval].astype(np.float64)
    a_full = a_env * float(master_gain)
    y_dyn_energy = float(np.mean(y_dyn * y_dyn)) + 1e-12

    # Check if filter envelope is active at all (compare y_dyn vs static y_c2)
    if phase_retrigger:
        dyn_diff = float(np.mean((y_dyn - y_c2) ** 2)) / y_dyn_energy
    else:
        dyn_diff = _window_loss(y_dyn[:gate_n], y_c2[:gate_n])
    f_dadsr = np.array([0.0, 0.006, 0.0, 0.20, 0.20, 0.16, -1.5, -3.5, -3.5], dtype=np.float64)
    f_depth_oct = 0.0

    if not filter_is_bypassed and (dyn_diff > (1e-3 if phase_retrigger else 0.03) or pid_filter_env_depth is None):
        # Jointly optimize [depth_oct, f_atk, f_dec, f_sus, f_rel, f_dec_curve]
        fv = np.array([2.0, 0.008, 0.20, 0.20, 0.16, -3.5], dtype=np.float64)
        fbnds = [
            (-5.0, 6.5),
            (0.0005, 0.50),
            (0.010, 1.20),
            (0.0, 1.0),
            (0.010, 1.20),
            (-8.0, 2.0),
        ]

        _dyn_slices = [
            slice(0, min(gate_n, int(0.06 * fs))),
            slice(int(0.06 * fs), min(gate_n, int(0.18 * fs))),
            slice(int(0.18 * fs), min(gate_n, int(0.45 * fs))),
            slice(gate_n, min(n_eval, gate_n + int(0.18 * fs))),
        ]
        _dyn_lms = [_log_mag_spec(y_dyn[sl]) for sl in _dyn_slices] if not phase_retrigger else []

        def _fenv_loss(v: np.ndarray) -> float:
            ep9 = np.array([0.0, v[1], 0.0, v[2], v[3], v[4], -1.5, v[5], -3.5], dtype=np.float32)
            fe = _eval_dadsr(n_eval, float(fs), 0, gate_n, ep9).astype(np.float64)
            fc_t = (fc_c2 * (2.0 ** (float(v[0]) * fe))).astype(np.float32)
            yf = _eval_zdf_filter(x_c2, fc_t, float(fs), best_res, best_p6).astype(np.float64)
            pred = yf * a_full
            if phase_retrigger:
                return float(np.mean((y_dyn - pred) ** 2)) / y_dyn_energy
            return float(np.mean([_window_loss(y_dyn[sl], pred[sl], lms) for sl, lms in zip(_dyn_slices, _dyn_lms)]))

        fl_best = _fenv_loss(fv)
        for d_try in (-3.0, -1.5, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0):
            cand = fv.copy()
            cand[0] = d_try
            lc = _fenv_loss(cand)
            if lc < fl_best:
                fl_best = lc
                fv = cand

        fsteps = np.array([0.60, 0.010, 0.08, 0.12, 0.08, 1.2], dtype=np.float64)
        for _rd in range(5):
            for idx in range(len(fv)):
                st = fsteps[idx]
                lo, hi = fbnds[idx]
                improved = True
                while improved:
                    improved = False
                    for d in (-1.0, 1.0):
                        cand = fv.copy()
                        cand[idx] = float(np.clip(fv[idx] + d * st, lo, hi))
                        if cand[idx] == fv[idx]:
                            continue
                        lc = _fenv_loss(cand)
                        if lc < fl_best - 1e-8:
                            fl_best = lc
                            fv = cand
                            improved = True
                            break
            fsteps *= 0.42

        f_depth_oct = float(fv[0])
        f_dadsr = np.array([0.0, fv[1], 0.0, fv[2], fv[3], fv[4], -1.5, fv[5], -3.5], dtype=np.float64)

    # Final correlation on dynamic C2 sweep
    fe_fin = _eval_dadsr(n_eval, float(fs), 0, gate_n, f_dadsr.astype(np.float32)).astype(np.float64)
    fc_fin = (fc_c2 * (2.0 ** (f_depth_oct * fe_fin))).astype(np.float32)
    y_pred_fin = _eval_zdf_filter(x_c2, fc_fin, float(fs), best_res, best_p6).astype(np.float64) * a_full
    flt_corr = float(
        np.dot(y_dyn, y_pred_fin) / (np.linalg.norm(y_dyn) * np.linalg.norm(y_pred_fin) + 1e-12)
    ) * 100.0

    # 4. Optional N-point Cutoff Knob -> Hz Taper LUT (normalized 0..1 across plugin native range)
    cutoff_lut = None
    if pid_cutoff is not None and not filter_is_bypassed:
        saved_co = backend.get_param(pid_cutoff)
        if pid_filter_env_depth is not None:
            backend.set_param(pid_filter_env_depth, float(filter_env_neutral))
        knobs = np.linspace(0.0, 1.0, max(3, int(cutoff_steps)))
        hz_vals = []
        for kv in knobs:
            backend.set_param_norm(pid_cutoff, float(kv))
            backend.settle(full=False)
            yk_raw, _ = backend.render_midi_stereo(ev_c2, total)
            yk = yk_raw[note_on + onset + w0 : note_on + onset + w1].astype(np.float64)
            # 1D log2(fc) search at C2 -> shift to C4 anchor
            _yk_lms = _log_mag_spec(yk) if not phase_retrigger else None
            log_grid = np.linspace(math.log2(25.0), math.log2(18_500.0), 25)
            b_lf = log_grid[0]
            b_err = 1e9
            for lf in log_grid:
                yf = _eval_zdf_filter(
                    x_win, np.full(w1, 2.0 ** lf, dtype=np.float32), float(fs), best_res, best_p6
                )[w0:w1].astype(np.float64)
                err = _window_loss(yk, yf * a_seg, _yk_lms)
                if err < b_err:
                    b_err = err
                    b_lf = float(lf)
            hz_vals.append((2.0 ** b_lf) * (2.0 ** (best_kt * 2.0)))
        cutoff_lut = np.array(hz_vals, dtype=np.float32)
        backend.set_param(pid_cutoff, saved_co)
        if saved_fenv is not None and pid_filter_env_depth is not None:
            backend.set_param(pid_filter_env_depth, saved_fenv)

    return {
        "topology": int(best_topo),
        "filter_params_6": best_p6,
        "filter_cutoff_hz": round(float(fc_base_c4), 2),
        "filter_resonance": round(float(best_res), 4),
        "filter_keytrack": round(float(best_kt), 4),
        "filter_env_depth_oct": round(float(f_depth_oct), 4),
        "filter_dadsr_9": f_dadsr.astype(np.float32),
        "static_esr_db": round(10.0 * math.log10(static_esr + 1e-12), 2),
        "dynamic_filter_corr_pct": round(flt_corr, 3),
        "cutoff_hz_lut": cutoff_lut,
    }


# =============================================================================
# Stage S6: 2-Operator FM / PM Bessel Sideband & Feedback Identification
# =============================================================================

def profile_synth_fm(
    backend: TargetBackend,
    onset: int | None = None,
    probe_note: int = 60,  # C4 = 261.63 Hz
    sr: int | None = None,
) -> dict:
    """
    Stage S6: Identifies 2-operator Phase-Modulation / FM parameters (`fm_ratio`, `fm_index`,
    `fm_env_depth`, `fm_feedback`, `amp_dadsr`, `mod_dadsr`, `master_gain`) using analytical
    Bessel sideband `|J_n(beta)|` matching followed by time-domain refinement.
    """
    fs = int(sr or backend.sr)
    s1_info = profile_synth_onset_and_velocity(backend, probe_note=probe_note, sr=fs)
    if onset is None:
        onset = int(s1_info["onset_samples"])
    f_c = 440.0 * (2.0 ** ((probe_note + float(s1_info["tune_cents"]) * 0.01 - 69.0) / 12.0))
    note_on = 256
    gate_n = int(0.65 * fs)
    tail_n = int(0.35 * fs)
    n_eval = gate_n + tail_n
    total = note_on + onset + n_eval + 512

    ev = [
        MidiEvent.note_on(note_on, probe_note, 127),
        MidiEvent.note_off(note_on + gate_n, probe_note),
    ]
    backend.settle(full=False)
    yl, _ = backend.render_midi_stereo(ev, total)
    y = yl[note_on + onset : note_on + onset + n_eval].astype(np.float64)

    # 1. Estimate C:M ratio from steady-state spectrum (0.35s .. 0.62s)
    s0 = int(0.35 * fs)
    s1 = min(gate_n - 256, int(0.62 * fs))
    seg = y[s0:s1]
    win = np.hanning(len(seg))
    nfft = 1 << max(16, (len(seg) * 4 - 1).bit_length())
    spec = np.abs(np.fft.rfft(seg * win, n=nfft))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)

    def _bin_mag(freq_hz: float) -> float:
        af = abs(freq_hz)
        if af < 15.0 or af > 0.45 * fs:
            return 0.0
        idx = int(round(af * nfft / fs))
        lo = max(0, idx - 2)
        hi = min(len(spec), idx + 3)
        return float(np.max(spec[lo:hi]))

    # Score candidate harmonic C:M ratios via Bessel fit quality
    cand_ratios = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0]
    best_ratio = 2.0
    best_beta_sus = 1.0
    best_score = 1e9

    total_spec_e = float(np.sum(spec * spec)) + 1e-18
    for ratio in cand_ratios:
        f_m = f_c * ratio
        # Measure fraction of total spectral energy sitting on carrier + FM sidebands f_c + n * f_m
        sb_freqs = set()
        sb_mags = []
        for n_ord in range(-6, 7):
            f_sb = abs(f_c + n_ord * f_m)
            key = int(round(f_sb))
            if key not in sb_freqs:
                sb_freqs.add(key)
            sb_mags.append(_bin_mag(f_sb))
        sb_arr = np.array(sb_mags, dtype=np.float64)
        sb_norm = sb_arr / (np.linalg.norm(sb_arr) + 1e-12)
        # Check how much of the signal energy is captured by this ratio's sidebands
        explained = float(np.sum(sb_arr * sb_arr)) / (total_spec_e / (nfft / max(len(seg), 1)) + 1e-12)

        for beta in np.linspace(0.0, 5.5, 56):
            # Fold negative-frequency Bessel components into positive frequency bins
            pred_map: dict[int, float] = {}
            for n_ord in range(-8, 9):
                f_sb = f_c + n_ord * f_m
                jn = _bessel_jn(n_ord, float(beta))
                key = int(round(abs(f_sb)))
                sign = -1.0 if f_sb < 0 else 1.0
                pred_map[key] = pred_map.get(key, 0.0) + sign * jn
            pred_vec = np.array([abs(pred_map.get(int(round(abs(f_c + n_ord * f_m))), 0.0)) for n_ord in range(-6, 7)])
            pred_norm = pred_vec / (np.linalg.norm(pred_vec) + 1e-12)
            # Combine Bessel shape MSE with penalty for ratios missing major spectral peaks
            mse = float(np.mean((sb_norm - pred_norm) ** 2)) - 0.03 * min(explained, 2.0)
            if mse < best_score:
                best_score = mse
                best_ratio = ratio
                best_beta_sus = float(beta)

    # 2. Estimate Amp envelope via Stage S4 (pitch-synchronous RMS works on FM too!)
    env_info = profile_synth_envelope(backend, onset=onset, probe_note=probe_note, gate_s=0.65, tail_s=0.35, sr=fs)
    amp_p9 = env_info["dadsr_9"]

    # Estimate master gain from steady-state RMS (unit FM sine always has RMS = 1/sqrt(2) ≈ 0.7071!)
    a_env_seg = _eval_dadsr(n_eval, float(fs), 0, gate_n, amp_p9)[s0:s1].astype(np.float64)
    y_rms = math.sqrt(float(np.mean(seg * seg)) + 1e-18)
    e_rms = math.sqrt(float(np.mean(a_env_seg * a_env_seg)) + 1e-18)
    master_gain = y_rms / max(e_rms * 0.70710678, 1e-6)

    #3. Direct time-domain refinement of FM + Mod Env + Amp Env (decouples 2:1 Bessel RMS shift!)
    p60_base = SynthPatchModel.default_params_60()
    p60_base[8] = 1.0
    p60_base[11] = float(best_ratio)
    p60_base[24] = 22_000.0  # Transparent filter bypass for pure FM synth
    p60_base[29:38] = amp_p9
    p60_base[52] = float(s1_info["vel_amp_depth"])
    p60_base[53] = float(s1_info["vel_amp_curve"])
    wt_cos = np.zeros((1, 1), dtype=np.float32)
    wt_sin = np.ones((1, 1), dtype=np.float32)
    ev_zero = [MidiEvent.note_on(0, probe_note, 127), MidiEvent.note_off(gate_n, probe_note)]
    y_energy = float(np.mean(y * y)) + 1e-12

    fv = np.array(
        [
            best_beta_sus, 1.0, 0.15, 0.005, 0.20, 0.15, 0.15,
            master_gain, float(amp_p9[1]), 0.25, 0.72, float(amp_p9[5]),
        ],
        dtype=np.float64,
    )
    bnds = [
        (0.0, 6.0),    # fm_index
        (0.0, 6.0),    # fm_env_depth
        (0.0, 1.5),    # fm_feedback
        (0.001, 0.30), # mod_atk
        (0.010, 1.00), # mod_dec
        (0.0, 1.0),    # mod_sus
        (0.010, 1.00), # mod_rel
        (0.05, 3.0),   # master_gain
        (0.001, 0.30), # amp_atk
        (0.010, 1.20), # amp_dec
        (0.0, 1.0),    # amp_sus
        (0.010, 1.20), # amp_rel
    ]

    bridge = get_rust_bridge(allow_missing=True)
    use_rust = bridge is not None and getattr(bridge, "_has_synth_v2", False)

    def _fm_loss(v: np.ndarray) -> float:
        p = p60_base.copy()
        p[12] = float(v[0])
        p[13] = float(v[1])
        p[14] = float(v[2])
        p[29:38] = [0.0, v[8], 0.0, v[9], v[10], v[11], -1.2, -3.0, -3.0]
        p[38:47] = [0.0, v[3], 0.0, v[4], v[5], v[6], -1.2, -3.5, -3.5]
        p[56] = float(v[7])
        if use_rust and bridge is not None:
            pred, _ = bridge.render_synth_midi(n_eval, float(fs), p, ev_zero, wt_cos, wt_sin)
        else:
            pred, _ = render_synth_midi_py(n_eval, float(fs), p, ev_zero, wt_cos, wt_sin)
        err = y - pred.astype(np.float64)
        return float(np.mean(err * err)) / y_energy

    best_l = _fm_loss(fv)
    for b0_c in (max(0.0, best_beta_sus - 0.5), best_beta_sus * 0.7, best_beta_sus):
        for be_c in (0.0, 1.0, 2.0, 3.0):
            for fb_c in (0.0, 0.25, 0.55):
                cand = fv.copy()
                cand[0], cand[1], cand[2] = b0_c, be_c, fb_c
                lc = _fm_loss(cand)
                if lc < best_l:
                    best_l = lc
                    fv = cand

    steps = np.array([0.35, 0.45, 0.15, 0.008, 0.06, 0.10, 0.06, 0.12, 0.008, 0.08, 0.12, 0.06], dtype=np.float64)
    for _rd in range(5):
        for idx in range(len(fv)):
            st = steps[idx]
            lo, hi = bnds[idx]
            improved = True
            while improved:
                improved = False
                for d in (-1.0, 1.0):
                    cand = fv.copy()
                    cand[idx] = float(np.clip(fv[idx] + d * st, lo, hi))
                    if cand[idx] == fv[idx]:
                        continue
                    lc = _fm_loss(cand)
                    if lc < best_l - 1e-8:
                        best_l = lc
                        fv = cand
                        improved = True
                        break
        steps *= 0.42

    p_final = p60_base.copy()
    p_final[12] = float(fv[0])
    p_final[13] = float(fv[1])
    p_final[14] = float(fv[2])
    p_final[29:38] = [0.0, fv[8], 0.0, fv[9], fv[10], fv[11], -1.2, -3.0, -3.0]
    p_final[38:47] = [0.0, fv[3], 0.0, fv[4], fv[5], fv[6], -1.2, -3.5, -3.5]
    p_final[56] = float(fv[7])

    model = SynthPatchModel(
        name="Captured FM Synth",
        sr=fs,
        onset_samples=int(onset),
        wt_cos=wt_cos,
        wt_sin=wt_sin,
        params_60=p_final,
        diagnostics={
            "fm_ratio": float(best_ratio),
            "fm_index": round(float(fv[0]), 4),
            "fm_env_depth": round(float(fv[1]), 4),
            "fm_feedback": round(float(fv[2]), 4),
            "fit_esr_db": round(10.0 * math.log10(best_l + 1e-12), 2),
        },
    )
    return {"model": model, **model.diagnostics}


# =============================================================================
# End-to-End Subtractive / Wavetable Orchestrator & Strictly Held-Out Verifier
# =============================================================================

def profile_synth_patch(
    backend: TargetBackend,
    name: str = "Captured Synth",
    pid_frame: int | None = None,
    pid_cutoff: int | None = None,
    pid_resonance: int | None = None,
    pid_filter_drive: int | None = None,
    pid_filter_on: int | None = None,
    pid_filter_env_depth: int | None = None,
    filter_env_neutral: float | None = None,
    pid_unison_voices: int | None = None,
    n_frames: int = 5,
    n_harmonics: int = 64,
    cutoff_steps: int = 9,
    sr: int | None = None,
) -> SynthPatchModel:
    """
    Runs Stages S1 -> S4 -> S2 -> S3 -> S5 end-to-end on any live MIDI synth backend
    (macOS AudioUnit `aumu` like Vital/Surge XT/Diva or clean-room `SyntheticWavetableVaSynthBackend`)
    and returns a complete `SynthPatchModel` ready for Rust playback & weight export.
    """
    fs = int(sr or backend.sr)
    params_by_pid = {p.pid: p for p in backend.list_parameters()}

    # Auto-detect bipolar filter-envelope neutral value in native parameter units
    fenv_zero = 0.0
    if filter_env_neutral is not None:
        fenv_zero = float(filter_env_neutral)
    elif pid_filter_env_depth is not None and pid_filter_env_depth in params_by_pid:
        p_info = params_by_pid[pid_filter_env_depth]
        pname = p_info.name.lower()
        if p_info.min_value < 0.0 < p_info.max_value:
            fenv_zero = 0.0
        elif any(k in pname for k in ("feg", "bipolar", "modulation")):
            fenv_zero = 0.5 * (p_info.min_value + p_info.max_value)
        else:
            fenv_zero = float(p_info.min_value)

    # Save target's active patch state before opening/bypassing filter for dry osc/envelope capture
    saved: dict[int, float] = {}
    for pid in (
        pid_frame,
        pid_cutoff,
        pid_resonance,
        pid_filter_drive,
        pid_filter_on,
        pid_filter_env_depth,
        pid_unison_voices,
    ):
        if pid is not None:
            saved[pid] = backend.get_param(pid)

    # Bypass or fully open filter & disable unison temporarily using normalized [0..1] bounds
    # so native-unit CLAP synths (e.g. Surge XT cutoff [-60..+70] st) actually open fully!
    if pid_filter_on is not None:
        backend.set_param_norm(pid_filter_on, 0.0)
    if pid_cutoff is not None:
        backend.set_param_norm(pid_cutoff, 1.0)
    if pid_resonance is not None:
        backend.set_param_norm(pid_resonance, 0.0)
    if pid_filter_drive is not None:
        backend.set_param_norm(pid_filter_drive, 0.0)
    if pid_filter_env_depth is not None:
        backend.set_param(pid_filter_env_depth, fenv_zero)
    if pid_unison_voices is not None:
        backend.set_param_norm(pid_unison_voices, 0.0)

    # Stage S1: Onset, pitch tuning, retrigger & velocity curve
    s1 = profile_synth_onset_and_velocity(backend, probe_note=60, sr=fs)
    onset = int(s1["onset_samples"])

    # Stage S4: Curved DADSR Amp Envelope (dry open filter)
    s4 = profile_synth_envelope(backend, onset=onset, probe_note=60, sr=fs)

    # Stage S2: 2D Mipmapped Wavetable Harmonic Tensor (normalized by amp sustain level!)
    s2 = profile_synth_wavetable(
        backend,
        onset=onset,
        pid_frame=pid_frame,
        n_frames=n_frames,
        n_harmonics=n_harmonics,
        probe_note=36,
        amp_scale=max(float(s4["sustain"]), 0.05),
        tune_cents=float(s1["tune_cents"]),
        output_hpf_hz=float(s1["output_hpf_hz"]),
        sr=fs,
    )

    active_frame = 0.0
    if pid_frame is not None:
        p_fr = params_by_pid.get(pid_frame)
        if p_fr is not None and (p_fr.max_value - p_fr.min_value) > 1e-12:
            active_frame = float(np.clip((saved[pid_frame] - p_fr.min_value) / (p_fr.max_value - p_fr.min_value), 0.0, 1.0))
        else:
            active_frame = float(np.clip(saved[pid_frame], 0.0, 1.0))

    # Restore unison & active frame (keeping filter bypassed/open) for Stage S3 Unison & Drift
    if pid_frame is not None:
        backend.set_param(pid_frame, saved[pid_frame])
    if pid_unison_voices is not None:
        backend.set_param(pid_unison_voices, saved[pid_unison_voices])
    s3 = profile_synth_unison_and_drift(
        backend,
        onset=onset,
        probe_note=48,
        wt_cos=s2["wt_cos"],
        wt_sin=s2["wt_sin"],
        amp_dadsr_9=s4["dadsr_9"],
        master_gain=float(s2["master_gain"]),
        frame_pos=active_frame,
        sr=fs,
    )

    # Restore target filter settings (keeping unison=1 for crisp single-voice filter ID)
    if pid_filter_on is not None:
        backend.set_param(pid_filter_on, saved[pid_filter_on])
    if pid_cutoff is not None:
        backend.set_param(pid_cutoff, saved[pid_cutoff])
    if pid_resonance is not None:
        backend.set_param(pid_resonance, saved[pid_resonance])
    if pid_filter_drive is not None:
        backend.set_param(pid_filter_drive, saved[pid_filter_drive])
    if pid_filter_env_depth is not None:
        backend.set_param(pid_filter_env_depth, saved[pid_filter_env_depth])
    if pid_unison_voices is not None:
        backend.set_param_norm(pid_unison_voices, 0.0)

    # Stage S5: Nonlinear ZDF Filter + Keytrack + Filter Envelope
    s5 = profile_synth_filter(
        backend,
        wt_cos=s2["wt_cos"],
        wt_sin=s2["wt_sin"],
        amp_dadsr_9=s4["dadsr_9"],
        master_gain=float(s2["master_gain"]),
        onset=onset,
        frame_pos=active_frame,
        tune_cents=float(s1["tune_cents"]),
        output_hpf_hz=float(s1["output_hpf_hz"]),
        pid_cutoff=pid_cutoff,
        pid_filter_env_depth=pid_filter_env_depth,
        filter_env_neutral=fenv_zero,
        cutoff_steps=cutoff_steps,
        phase_retrigger=bool(s1["phase_retrigger"]),
        sr=fs,
    )

    # Restore all saved parameters so backend sits exactly on the target patch for held-out testing
    for pid, val in saved.items():
        backend.set_param(pid, val)

    # Assemble 60-element parameter vector
    p60 = SynthPatchModel.default_params_60()
    p60[0] = 1.0
    p60[1] = active_frame
    p60[2] = float(s1["tune_cents"])
    p60[5] = float(s3["unison_voices"])
    p60[6] = float(s3["unison_detune_cents"])
    p60[7] = float(s3["unison_stereo_spread"])
    p60[8] = 1.0 if s1["phase_retrigger"] else 0.0
    p60[9] = float(s3["analog_drift_cents"])
    p60[16] = float(s2["noise_level"])
    p60[17] = float(s2["noise_tilt"])
    p60[18:24] = s5["filter_params_6"]
    p60[24] = float(s5["filter_cutoff_hz"])
    p60[25] = float(s5["filter_resonance"])
    p60[26] = float(s5["filter_keytrack"])
    p60[27] = float(s5["filter_env_depth_oct"])
    p60[29:38] = s4["dadsr_9"]
    p60[38:47] = s5["filter_dadsr_9"]
    p60[52] = float(s1["vel_amp_depth"])
    p60[53] = float(s1["vel_amp_curve"])
    p60[56] = float(s2["master_gain"])
    p60[59] = float(s1["output_hpf_hz"])

    return SynthPatchModel(
        name=name,
        sr=fs,
        onset_samples=onset,
        wt_cos=s2["wt_cos"],
        wt_sin=s2["wt_sin"],
        params_60=p60,
        cutoff_hz_lut=s5["cutoff_hz_lut"],
        diagnostics={
            "stage_s1_onset_vel": s1,
            "stage_s2_wavetable": {
                "n_frames": int(s2["wt_cos"].shape[0]),
                "n_harmonics": int(s2["wt_cos"].shape[1]),
                "frame_min_corr_pct": s2["frame_min_corr_pct"],
                "master_gain": round(float(s2["master_gain"]), 4),
            },
            "stage_s3_unison_drift": s3,
            "stage_s4_amp_env": {
                "env_corr_pct": s4["env_corr_pct"],
                "sustain": s4["sustain"],
            },
            "stage_s5_filter": {
                "topology": s5["topology"],
                "filter_cutoff_hz": s5["filter_cutoff_hz"],
                "filter_resonance": s5["filter_resonance"],
                "filter_keytrack": s5["filter_keytrack"],
                "filter_env_depth_oct": s5["filter_env_depth_oct"],
                "static_esr_db": s5["static_esr_db"],
                "dynamic_filter_corr_pct": s5["dynamic_filter_corr_pct"],
            },
        },
    )


def verify_synth_capture(
    backend: TargetBackend,
    model: SynthPatchModel,
    label: str | None = None,
    events: list[MidiEvent] | None = None,
    n_samples: int | None = None,
) -> dict:
    """
    Strictly held-out stereo verification on unseen musical MIDI chords/melodies.

    Returns Left & Right `VerificationMetrics`, stereo width delta (dB), phase-invariant
    MR-STFT (dB), RMS envelope correlation (`mean_env_corr_pct`), and 1/12-oct log-spectral
    correlation (`mean_spec_corr_pct`) so both phase-locked AND free-running analog VCO
    patches are scored honestly. Automatically detects monophonic synths (`is_monophonic`)
    when no explicit `events` are supplied so mono synths are verified on a held-out melody
    instead of 3-note chords.
    """
    fs = int(model.sr)
    is_mono = False
    if events is None or n_samples is None:
        # Probe monophonic vs polyphonic voice architecture (C4 + G4 simultaneous note-on)
        ev_chk = [
            MidiEvent.note_on(128, 60, 100),
            MidiEvent.note_on(256, 67, 100),
            MidiEvent.note_off(int(0.45 * fs), 60),
            MidiEvent.note_off(int(0.45 * fs), 67),
        ]
        backend.settle(full=False)
        pl_chk, _ = backend.render_midi_stereo(ev_chk, int(0.55 * fs) + model.onset_samples)
        seg_chk = pl_chk[model.onset_samples + int(0.10 * fs) : model.onset_samples + int(0.42 * fs)]
        if len(seg_chk) >= 4096 and float(np.sqrt(np.mean(seg_chk.astype(np.float64) ** 2))) > 1e-4:
            sp_c = np.abs(np.fft.rfft(seg_chk.astype(np.float64) * np.hanning(len(seg_chk))))
            f_c = np.fft.rfftfreq(len(seg_chk), d=1.0 / float(fs))
            c4_e = float(np.max(sp_c[(f_c >= 250.0) & (f_c <= 275.0)])) if np.any((f_c >= 250.0) & (f_c <= 275.0)) else 0.0
            g4_e = float(np.max(sp_c[(f_c >= 380.0) & (f_c <= 405.0)])) if np.any((f_c >= 380.0) & (f_c <= 405.0)) else 0.0
            if g4_e > 1e-4 and c4_e < 0.15 * g4_e:
                is_mono = True

        if is_mono:
            # Strictly held-out monophonic melody across 4 unseen notes & velocities
            ev_ho = [
                MidiEvent.note_on(int(0.02 * fs), 50, 95),
                MidiEvent.note_off(int(0.46 * fs), 50),
                MidiEvent.note_on(int(0.58 * fs), 57, 110),
                MidiEvent.note_off(int(1.04 * fs), 57),
                MidiEvent.note_on(int(1.16 * fs), 65, 85),
                MidiEvent.note_off(int(1.62 * fs), 65),
                MidiEvent.note_on(int(1.74 * fs), 72, 120),
                MidiEvent.note_off(int(2.20 * fs), 72),
            ]
            n_ho = int(2.60 * fs)
        else:
            ev_ho, n_ho = build_synth_heldout_midi(sr=fs)
    else:
        ev_ho, n_ho = events, int(n_samples)

    backend.settle(full=False)
    ref_l_raw, ref_r_raw = backend.render_midi_stereo(ev_ho, n_ho + model.onset_samples)
    ref_l = ref_l_raw[model.onset_samples : model.onset_samples + n_ho]
    ref_r = ref_r_raw[model.onset_samples : model.onset_samples + n_ho]

    pred_l, pred_r = model.render_midi_stereo(ev_ho, n_ho, prefer_rust=True)

    tag = label or model.name
    m_l = compute_null_metrics(ref_l, pred_l, sr=fs, label=f"{tag} (L)", max_lag=64, skip_samples=256)
    m_r = compute_null_metrics(ref_r, pred_r, sr=fs, label=f"{tag} (R)", max_lag=64, skip_samples=256)

    # Phase-invariant 10 ms RMS envelope correlation & 1/12-oct log-spectral correlation
    w_env = np.ones(max(int(0.010 * fs), 32), dtype=np.float64)
    w_env /= float(len(w_env))

    def _env_spec_corr(ref_ch: np.ndarray, pred_ch: np.ndarray) -> tuple[float, float]:
        r64 = ref_ch.astype(np.float64)
        p64 = pred_ch.astype(np.float64)
        er = np.sqrt(np.convolve(r64 * r64, w_env, mode="valid") + 1e-12)
        ep = np.sqrt(np.convolve(p64 * p64, w_env, mode="valid") + 1e-12)
        e_c = float(np.corrcoef(er, ep)[0, 1]) * 100.0 if (np.std(er) > 1e-8 and np.std(ep) > 1e-8) else 0.0
        n_s = min(len(r64), len(p64))
        hann_s = np.hanning(n_s)
        Sr = np.log10(np.abs(np.fft.rfft(r64[:n_s] * hann_s)) + 1e-4)
        Sp = np.log10(np.abs(np.fft.rfft(p64[:n_s] * hann_s)) + 1e-4)
        fr_s = np.fft.rfftfreq(n_s, d=1.0 / float(fs))
        bands = np.geomspace(50.0, min(12_000.0, fs * 0.42), 64)
        br_v = [float(np.mean(Sr[(fr_s >= bands[i]) & (fr_s < bands[i + 1])])) for i in range(63)]
        bp_v = [float(np.mean(Sp[(fr_s >= bands[i]) & (fr_s < bands[i + 1])])) for i in range(63)]
        s_c = float(np.corrcoef(br_v, bp_v)[0, 1]) * 100.0 if (np.std(br_v) > 1e-8 and np.std(bp_v) > 1e-8) else 0.0
        return e_c, s_c

    env_l, spec_l = _env_spec_corr(ref_l, pred_l)
    env_r, spec_r = _env_spec_corr(ref_r, pred_r)

    # Stereo width (Side/Mid) fidelity
    ref_mid = 0.5 * (ref_l.astype(np.float64) + ref_r.astype(np.float64))
    ref_side = 0.5 * (ref_l.astype(np.float64) - ref_r.astype(np.float64))
    pred_mid = 0.5 * (pred_l.astype(np.float64) + pred_r.astype(np.float64))
    pred_side = 0.5 * (pred_l.astype(np.float64) - pred_r.astype(np.float64))
    mr_stft_stereo = 0.5 * (
        compute_mr_stft_loss(ref_l, pred_l, sr=fs) + compute_mr_stft_loss(ref_r, pred_r, sr=fs)
    )
    ref_w = math.sqrt(float(np.mean(ref_side * ref_side)) + 1e-18) / math.sqrt(float(np.mean(ref_mid * ref_mid)) + 1e-18)
    pred_w = math.sqrt(float(np.mean(pred_side * pred_side)) + 1e-18) / math.sqrt(float(np.mean(pred_mid * pred_mid)) + 1e-18)
    width_err_db = 20.0 * math.log10((pred_w + 1e-4) / (ref_w + 1e-4))

    return {
        "metrics_l": m_l,
        "metrics_r": m_r,
        "is_monophonic": bool(is_mono),
        "mean_corr_pct": round(0.5 * (m_l.corr_pct + m_r.corr_pct), 3),
        "mean_env_corr_pct": round(0.5 * (env_l + env_r), 3),
        "mean_spec_corr_pct": round(0.5 * (spec_l + spec_r), 3),
        "mean_esr_db": round(0.5 * (m_l.esr_raw_db + m_r.esr_raw_db), 3),
        "mean_mr_stft_db": round(mr_stft_stereo, 3),
        "stereo_width_delta_db": round(width_err_db, 3),
    }
