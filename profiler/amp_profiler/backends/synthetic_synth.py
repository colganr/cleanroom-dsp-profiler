"""
Clean-Room Synthetic Synthesizer Reference Backends for End-to-End Profiling, CI & Demo.

Provides two independent, deterministic MIDI-driven stereo synthesizer targets (`supports_midi = True`):
  1. `SyntheticWavetableVaSynthBackend`:
     - 2D morphing band-limited wavetable oscillator (analog warm saw -> vocal formant -> asymmetric pulse)
     - Optional multi-voice detuned stereo unison + velocity sensitivity
     - 4-pole nonlinear self-oscillating ZDF transistor ladder (or 2-pole nonlinear SVF) with bass-loss comp
     - Curved 6-stage DADSR Amp & Filter envelopes + keytracking + causal sample onset latency
  2. `SyntheticFmSynthBackend`:
     - 2-operator Phase-Modulation / FM synthesizer with configurable C:M ratio, base modulation
       index, time-varying modulator envelope depth, operator feedback, and velocity scaling
"""

from __future__ import annotations

import math
import numpy as np
from .base import MidiEvent, ParamInfo, TargetBackend


def _shape_curve_f64(u: float, curve: float) -> float:
    uc = min(max(u, 0.0), 1.0)
    if abs(curve) < 1e-4:
        return uc
    return (1.0 - math.exp(curve * uc)) / (1.0 - math.exp(curve))


class _RefDadsr:
    """Independent double-precision reference 6-stage curved DADSR envelope."""

    def __init__(self) -> None:
        self.stage = 0  # 0=idle,1=delay,2=atk,3=hold,4=dec,5=sus,6=rel
        self.t = 0.0
        self.level = 0.0
        self.start = 0.0

    def trigger(self, delay_s: float, attack_s: float, hold_s: float, decay_s: float, sustain: float) -> None:
        self.t = 0.0
        self.start = 0.0
        self.level = 0.0
        if delay_s > 1e-5:
            self.stage = 1
        elif attack_s > 1e-5:
            self.stage = 2
        else:
            self.level = 1.0
            if hold_s > 1e-5:
                self.stage = 3
            elif decay_s > 1e-5:
                self.stage = 4
            else:
                self.level = sustain
                self.stage = 5

    def release(self, release_s: float) -> None:
        if self.stage == 0:
            return
        self.start = self.level
        self.t = 0.0
        if release_s > 1e-5 and self.start > 1e-6:
            self.stage = 6
        else:
            self.level = 0.0
            self.stage = 0

    def step(
        self,
        dt: float,
        delay_s: float,
        attack_s: float,
        hold_s: float,
        decay_s: float,
        sustain: float,
        release_s: float,
        atk_curve: float,
        dec_curve: float,
        rel_curve: float,
    ) -> float:
        st = self.stage
        if st == 0:
            self.level = 0.0
        elif st == 1:
            self.level = 0.0
            self.t += dt
            if self.t >= delay_s:
                self.t = 0.0
                self.stage = 2 if attack_s > 1e-5 else 4
        elif st == 2:
            dur = max(attack_s, 1e-5)
            self.level = self.start + (1.0 - self.start) * _shape_curve_f64(self.t / dur, atk_curve)
            self.t += dt
            if self.t >= dur:
                self.level = 1.0
                self.t = 0.0
                self.stage = 3 if hold_s > 1e-5 else (4 if decay_s > 1e-5 else 5)
        elif st == 3:
            self.level = 1.0
            self.t += dt
            if self.t >= hold_s:
                self.t = 0.0
                self.stage = 4 if decay_s > 1e-5 else 5
        elif st == 4:
            dur = max(decay_s, 1e-5)
            self.level = 1.0 - (1.0 - sustain) * _shape_curve_f64(self.t / dur, dec_curve)
            self.t += dt
            if self.t >= dur:
                self.level = sustain
                self.t = 0.0
                self.stage = 5
        elif st == 5:
            self.level = sustain
        elif st == 6:
            dur = max(release_s, 1e-5)
            self.level = self.start * (1.0 - _shape_curve_f64(self.t / dur, rel_curve))
            self.t += dt
            if self.t >= dur or self.level < 1e-6:
                self.level = 0.0
                self.stage = 0
        return self.level


class SyntheticWavetableVaSynthBackend(TargetBackend):
    """
    Independent clean-room Wavetable + VA Subtractive Synth reference target.

    Exposes Vital/VA-style normalized `[0..1]` parameters so the profiler can run live
    multi-knob sweeps and strictly held-out polyphonic stereo verification without any
    third-party binary installed.
    """

    supports_midi = True

    PID_WT_FRAME = 1
    PID_CUTOFF = 2
    PID_RESONANCE = 3
    PID_FILTER_DRIVE = 4
    PID_FILTER_ENV_DEPTH = 5
    PID_KEYTRACK = 6
    PID_AMP_ATTACK = 7
    PID_AMP_DECAY = 8
    PID_AMP_SUSTAIN = 9
    PID_AMP_RELEASE = 10
    PID_UNISON_VOICES = 11
    PID_UNISON_DETUNE = 12
    PID_UNISON_SPREAD = 13
    PID_FILTER_TOPOLOGY = 14  # 0.0 = Ladder24, 1.0 = Svf12
    PID_FILTER_ON = 15        # 1.0 = active, 0.0 = bypassed (just like Vital Filter 1 On)

    def __init__(self, sr: int = 48_000, onset_latency: int = 16):
        self.sr = int(sr)
        self.onset_latency = int(onset_latency)
        self._params: dict[int, float] = {
            self.PID_WT_FRAME: 0.25,
            self.PID_CUTOFF: 0.52,        # ~835 Hz
            self.PID_RESONANCE: 0.42,
            self.PID_FILTER_DRIVE: 0.35,  # ~1.71x
            self.PID_FILTER_ENV_DEPTH: 0.55,  # ~2.75 octaves
            self.PID_KEYTRACK: 0.50,
            self.PID_AMP_ATTACK: 0.12,    # ~12 ms
            self.PID_AMP_DECAY: 0.35,     # ~216 ms
            self.PID_AMP_SUSTAIN: 0.68,
            self.PID_AMP_RELEASE: 0.30,   # ~168 ms
            self.PID_UNISON_VOICES: 0.0,  # 0 -> 1 voice; >0 maps to 1..4 voices
            self.PID_UNISON_DETUNE: 0.30, # 12 cents
            self.PID_UNISON_SPREAD: 0.80,
            self.PID_FILTER_TOPOLOGY: 0.0,
            self.PID_FILTER_ON: 1.0,
        }
        # Ground-truth hidden physical constants (unknown to the black-box profiler)
        self.true_stage_sat = 1.55
        self.true_bass_comp = 0.48
        self.true_atk_curve = -1.8
        self.true_dec_curve = -3.4
        self.true_rel_curve = -3.6
        self.true_vel_depth = 0.75
        self.true_vel_curve = 1.35
        self.true_master_gain = 0.62

        # 3-anchor clean-room wavetable spectrum (64 harmonics):
        # Frame 0.0: warm analog sawtooth with gentle rolloff
        # Frame 0.5: formant-peaked brass/vocal harmonic wave
        # Frame 1.0: hollow asymmetric pulse-like wave
        self._n_harm = 64
        ks = np.arange(1, self._n_harm + 1, dtype=np.float64)
        # Frame 0: warm analog saw
        s0 = (0.58 / ks) * np.exp(-ks / 44.0)
        c0 = 0.06 / (ks ** 1.3)
        # Frame 1: formant peak around harmonics 4..7 + odd warmth
        s1 = (0.44 / (ks ** 1.05)) * (1.0 + 1.45 * np.exp(-0.5 * ((ks - 5.0) / 1.8) ** 2))
        c1 = -0.14 * np.exp(-0.5 * ((ks - 3.0) / 2.2) ** 2)
        # Frame 2: hollow odd-heavy pulse with slight phase skew
        s2 = np.where((ks.astype(int) % 2) == 1, 0.70 / ks, 0.14 / (ks ** 1.2))
        c2 = 0.10 * np.sin(0.6 * ks) / ks

        self._wt_cos = np.stack([c0, c1, c2], axis=0)  # (3, 64)
        self._wt_sin = np.stack([s0, s1, s2], axis=0)  # (3, 64)

    def list_parameters(self) -> list[ParamInfo]:
        specs = [
            (self.PID_WT_FRAME, "Wavetable Frame", 0.0, 1.0, 0.25),
            (self.PID_CUTOFF, "Filter Cutoff", 0.0, 1.0, 0.52),
            (self.PID_RESONANCE, "Filter Resonance", 0.0, 1.0, 0.42),
            (self.PID_FILTER_DRIVE, "Filter Drive", 0.0, 1.0, 0.35),
            (self.PID_FILTER_ENV_DEPTH, "Filter Env Depth", 0.0, 1.0, 0.55),
            (self.PID_KEYTRACK, "Filter Keytrack", 0.0, 1.0, 0.50),
            (self.PID_AMP_ATTACK, "Amp Attack", 0.0, 1.0, 0.12),
            (self.PID_AMP_DECAY, "Amp Decay", 0.0, 1.0, 0.35),
            (self.PID_AMP_SUSTAIN, "Amp Sustain", 0.0, 1.0, 0.68),
            (self.PID_AMP_RELEASE, "Amp Release", 0.0, 1.0, 0.30),
            (self.PID_UNISON_VOICES, "Unison Voices", 0.0, 1.0, 0.0),
            (self.PID_UNISON_DETUNE, "Unison Detune", 0.0, 1.0, 0.30),
            (self.PID_UNISON_SPREAD, "Unison Spread", 0.0, 1.0, 0.80),
            (self.PID_FILTER_TOPOLOGY, "Filter Topology", 0.0, 1.0, 0.0),
            (self.PID_FILTER_ON, "Filter On", 0.0, 1.0, 1.0),
        ]
        return [ParamInfo(*s) for s in specs]

    def set_param(self, pid: int, value: float) -> None:
        self._params[int(pid)] = float(np.clip(value, 0.0, 1.0))

    def get_param(self, pid: int) -> float:
        return float(self._params.get(int(pid), 0.0))

    def cutoff_hz_from_knob(self, knob: float) -> float:
        return 30.0 * (600.0 ** float(np.clip(knob, 0.0, 1.0)))  # 30 Hz .. 18,000 Hz

    def _amp_times(self) -> tuple[float, float, float, float]:
        atk = 0.002 + 0.30 * (self._params[self.PID_AMP_ATTACK] ** 1.6)
        dec = 0.020 + 0.85 * (self._params[self.PID_AMP_DECAY] ** 1.4)
        sus = self._params[self.PID_AMP_SUSTAIN]
        rel = 0.020 + 0.90 * (self._params[self.PID_AMP_RELEASE] ** 1.5)
        return atk, dec, sus, rel

    def _interp_harmonics(self, frame_01: float) -> tuple[np.ndarray, np.ndarray]:
        pos = float(np.clip(frame_01, 0.0, 1.0)) * 2.0
        i0 = min(int(pos), 1)
        frac = pos - i0
        c = (1.0 - frac) * self._wt_cos[i0] + frac * self._wt_cos[i0 + 1]
        s = (1.0 - frac) * self._wt_sin[i0] + frac * self._wt_sin[i0 + 1]
        return c, s

    def render_mono(self, x_in: np.ndarray) -> np.ndarray:
        return np.zeros(len(x_in), dtype=np.float32)

    def render_midi_stereo(
        self,
        events: list[MidiEvent],
        n_samples: int,
        x_l: np.ndarray | None = None,
        x_r: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        sr = float(self.sr)
        dt = 1.0 / sr
        n = int(n_samples)
        c_h, s_h = self._interp_harmonics(self._params[self.PID_WT_FRAME])
        fc_base = self.cutoff_hz_from_knob(self._params[self.PID_CUTOFF])
        res = self._params[self.PID_RESONANCE]
        drive = 0.8 + 2.6 * self._params[self.PID_FILTER_DRIVE]
        f_env_oct = 5.0 * self._params[self.PID_FILTER_ENV_DEPTH]
        keytrack = self._params[self.PID_KEYTRACK]
        atk, dec, sus, rel = self._amp_times()
        f_atk, f_dec, f_sus, f_rel = 0.006, 0.190, 0.20, 0.160
        n_uni = 1 + int(round(self._params[self.PID_UNISON_VOICES] * 3.0))
        det_cents = 40.0 * self._params[self.PID_UNISON_DETUNE]
        spread = self._params[self.PID_UNISON_SPREAD]
        use_svf = self._params[self.PID_FILTER_TOPOLOGY] >= 0.5
        uni_norm = 1.0 / math.sqrt(n_uni)

        # Build event-grouped note segments (supports full polyphony!)
        sorted_ev = sorted(events, key=lambda e: int(e.sample_offset))
        active_notes: dict[int, tuple[int, int]] = {}
        note_spans: list[tuple[int, int, int, int]] = []  # (note, vel, on_idx, off_idx)
        bend_events: list[tuple[int, float]] = []

        for ev in sorted_ev:
            st = ev.status & 0xF0
            if st == 0x90 and ev.data2 > 0:
                if ev.data1 in active_notes:
                    on_i, vel_i = active_notes.pop(ev.data1)
                    note_spans.append((ev.data1, vel_i, on_i, ev.sample_offset))
                active_notes[ev.data1] = (ev.sample_offset, ev.data2)
            elif st == 0x80 or (st == 0x90 and ev.data2 == 0):
                if ev.data1 in active_notes:
                    on_i, vel_i = active_notes.pop(ev.data1)
                    note_spans.append((ev.data1, vel_i, on_i, ev.sample_offset))
            elif st == 0xE0:
                v14 = ((ev.data2 & 0x7F) << 7) | (ev.data1 & 0x7F)
                bend_events.append((ev.sample_offset, ((v14 - 8192.0) / 8192.0) * 2.0))

        for note, (on_i, vel_i) in active_notes.items():
            note_spans.append((note, vel_i, on_i, n))

        # Pitch bend curve (samples)
        bend_semi = np.zeros(n, dtype=np.float64)
        if bend_events:
            cur_b = 0.0
            last_i = 0
            for b_i, b_v in bend_events:
                bi = max(0, min(n, int(b_i)))
                bend_semi[last_i:bi] = cur_b
                cur_b = b_v
                last_i = bi
            bend_semi[last_i:] = cur_b

        out_l = np.zeros(n, dtype=np.float64)
        out_r = np.zeros(n, dtype=np.float64)
        ks = np.arange(1, self._n_harm + 1, dtype=np.float64)

        for note, vel_u7, on_i, off_i in note_spans:
            if on_i >= n:
                continue
            end_i = min(n, off_i + int(math.ceil((rel + 0.05) * sr)))
            span_n = end_i - on_i
            if span_n <= 0:
                continue

            vel = vel_u7 / 127.0
            vel_gain = (1.0 - self.true_vel_depth) + self.true_vel_depth * (vel ** self.true_vel_curve)

            # Envelopes (double-precision reference)
            a_env = np.zeros(span_n, dtype=np.float64)
            f_env = np.zeros(span_n, dtype=np.float64)
            ae = _RefDadsr()
            fe = _RefDadsr()
            ae.trigger(0.0, atk, 0.0, dec, sus)
            fe.trigger(0.0, f_atk, 0.0, f_dec, f_sus)
            rel_local = off_i - on_i
            for i in range(span_n):
                if i == rel_local:
                    ae.release(rel)
                    fe.release(f_rel)
                a_env[i] = ae.step(dt, 0.0, atk, 0.0, dec, sus, rel, self.true_atk_curve, self.true_dec_curve, self.true_rel_curve)
                f_env[i] = fe.step(dt, 0.0, f_atk, 0.0, f_dec, f_sus, f_rel, -1.5, -3.5, -3.5)

            # Vectorized band-limited harmonic oscillator + unison stack
            f0_vec = 440.0 * (2.0 ** ((note + bend_semi[on_i:end_i] - 69.0) / 12.0))
            max_h = int(min(self._n_harm, max(1, math.floor(0.46 * sr / max(float(np.max(f0_vec)), 20.0)))))
            k_sub = ks[:max_h]
            c_sub = c_h[:max_h]
            s_sub = s_h[:max_h]

            osc_l = np.zeros(span_n, dtype=np.float64)
            osc_r = np.zeros(span_n, dtype=np.float64)
            if n_uni == 1:
                ph = np.cumsum(np.concatenate([[0.0], f0_vec[:-1] * dt]))
                ang = (2.0 * math.pi) * ph[:, None] * k_sub[None, :]
                sig = np.cos(ang) @ c_sub + np.sin(ang) @ s_sub
                osc_l = sig
                osc_r = sig.copy()
            else:
                for u in range(n_uni):
                    pos = (2.0 * u / (n_uni - 1)) - 1.0
                    u_mult = 2.0 ** ((pos * 0.5 * det_cents) / 1200.0)
                    ph = np.cumsum(np.concatenate([[0.0], f0_vec[:-1] * (u_mult * dt)]))
                    ang = (2.0 * math.pi) * ph[:, None] * k_sub[None, :]
                    sig = (np.cos(ang) @ c_sub + np.sin(ang) @ s_sub) * uni_norm
                    pan = pos * spread
                    theta = 0.25 * math.pi * (pan + 1.0)
                    osc_l += sig * (math.cos(theta) * math.sqrt(2.0))
                    osc_r += sig * (math.sin(theta) * math.sqrt(2.0))

            # Nonlinear ZDF Filter (per-channel)
            key_oct = keytrack * ((note - 60.0) / 12.0)
            fc_vec = np.clip(fc_base * (2.0 ** (key_oct + f_env_oct * f_env)), 18.0, 0.43 * sr)

            def _run_flt(x_arr: np.ndarray) -> np.ndarray:
                y_arr = np.zeros(span_n, dtype=np.float64)
                rail = self.true_stage_sat
                inv_d = 1.0 / drive
                if not use_svf:
                    s0 = s1 = s2 = s3 = 0.0
                    k_fb = res * 4.08
                    bass_b = 1.0 + self.true_bass_comp * k_fb * 0.25
                    for i in range(span_n):
                        g = math.tan(math.pi * fc_vec[i] / sr)
                        g1 = g / (1.0 + g)
                        inv_1pg = 1.0 - g1
                        g2 = g1 * g1
                        g3 = g2 * g1
                        g4 = g2 * g2
                        xd = x_arr[i] * drive
                        s_fb = inv_1pg * (g3 * s0 + g2 * s1 + g1 * s2 + s3)
                        u = (xd * bass_b - k_fb * s_fb) / (1.0 + k_fb * g4)
                        u_nl = rail * math.tanh(u / rail)
                        v0 = (u_nl - s0) * g1
                        y0 = rail * math.tanh((v0 + s0) / rail)
                        s0 = y0 + v0
                        v1 = (y0 - s1) * g1
                        y1 = rail * math.tanh((v1 + s1) / rail)
                        s1 = y1 + v1
                        v2 = (y1 - s2) * g1
                        y2 = rail * math.tanh((v2 + s2) / rail)
                        s2 = y2 + v2
                        v3 = (y2 - s3) * g1
                        y3 = rail * math.tanh((v3 + s3) / rail)
                        s3 = y3 + v3
                        y_arr[i] = y3 * inv_d
                else:
                    ic1 = ic2 = 0.0
                    k_svf = max(2.0 * (1.0 - 0.992 * min(res, 1.0)), 0.012)
                    for i in range(span_n):
                        g = math.tan(math.pi * fc_vec[i] / sr)
                        a1 = 1.0 / (1.0 + g * (g + k_svf))
                        a2 = g * a1
                        a3 = g * a2
                        ic1_nl = rail * math.tanh(ic1 / rail)
                        v3 = x_arr[i] * drive - ic2
                        v1 = a1 * ic1_nl + a2 * v3
                        v2 = ic2 + a2 * ic1_nl + a3 * v3
                        ic1 = 2.0 * v1 - ic1_nl
                        ic2 = 2.0 * v2 - ic2
                        y_arr[i] = v2 * inv_d
                return y_arr

            if self._params.get(self.PID_FILTER_ON, 1.0) >= 0.5:
                yl_v = _run_flt(osc_l)
                yr_v = _run_flt(osc_r) if (n_uni > 1 and spread > 1e-5) else yl_v
            else:
                yl_v = osc_l
                yr_v = osc_r
            vca = a_env * vel_gain * self.true_master_gain
            out_l[on_i:end_i] += yl_v * vca
            out_r[on_i:end_i] += yr_v * vca

        # Apply fixed causal AudioUnit onset latency
        if self.onset_latency > 0:
            dl = np.zeros(n, dtype=np.float32)
            dr = np.zeros(n, dtype=np.float32)
            if self.onset_latency < n:
                dl[self.onset_latency :] = out_l[: n - self.onset_latency].astype(np.float32)
                dr[self.onset_latency :] = out_r[: n - self.onset_latency].astype(np.float32)
            return dl, dr
        return out_l.astype(np.float32), out_r.astype(np.float32)


class SyntheticFmSynthBackend(TargetBackend):
    """Independent clean-room 2-Operator Phase-Modulation / FM Synthesizer reference target."""

    supports_midi = True

    PID_FM_RATIO = 1
    PID_FM_INDEX = 2
    PID_FM_ENV_DEPTH = 3
    PID_FM_FEEDBACK = 4

    def __init__(
        self,
        sr: int = 48_000,
        fm_ratio: float = 2.0,
        fm_index: float = 1.15,
        fm_env_depth: float = 1.85,
        fm_feedback: float = 0.25,
        onset_latency: int = 8,
    ):
        self.sr = int(sr)
        self.onset_latency = int(onset_latency)
        self._params = {
            self.PID_FM_RATIO: float(fm_ratio),
            self.PID_FM_INDEX: float(fm_index),
            self.PID_FM_ENV_DEPTH: float(fm_env_depth),
            self.PID_FM_FEEDBACK: float(fm_feedback),
        }
        self.master_gain = 0.65

    def list_parameters(self) -> list[ParamInfo]:
        return [
            ParamInfo(self.PID_FM_RATIO, "FM Ratio", 0.5, 8.0, self._params[self.PID_FM_RATIO]),
            ParamInfo(self.PID_FM_INDEX, "FM Index", 0.0, 6.0, self._params[self.PID_FM_INDEX]),
            ParamInfo(self.PID_FM_ENV_DEPTH, "FM Env Depth", 0.0, 6.0, self._params[self.PID_FM_ENV_DEPTH]),
            ParamInfo(self.PID_FM_FEEDBACK, "FM Feedback", 0.0, 1.5, self._params[self.PID_FM_FEEDBACK]),
        ]

    def set_param(self, pid: int, value: float) -> None:
        self._params[int(pid)] = float(value)

    def get_param(self, pid: int) -> float:
        return float(self._params.get(int(pid), 0.0))

    def render_mono(self, x_in: np.ndarray) -> np.ndarray:
        return np.zeros(len(x_in), dtype=np.float32)

    def render_midi_stereo(
        self,
        events: list[MidiEvent],
        n_samples: int,
        x_l: np.ndarray | None = None,
        x_r: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        sr = float(self.sr)
        dt = 1.0 / sr
        n = int(n_samples)
        ratio = self._params[self.PID_FM_RATIO]
        beta0 = self._params[self.PID_FM_INDEX]
        beta_env = self._params[self.PID_FM_ENV_DEPTH]
        fb = self._params[self.PID_FM_FEEDBACK]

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

        out = np.zeros(n, dtype=np.float64)
        for note, vel_u7, on_i, off_i in spans:
            if on_i >= n:
                continue
            end_i = min(n, off_i + int(0.30 * sr))
            span_n = end_i - on_i
            vel = vel_u7 / 127.0
            ae = _RefDadsr()
            me = _RefDadsr()
            ae.trigger(0.0, 0.005, 0.0, 0.28, 0.72)
            me.trigger(0.0, 0.004, 0.0, 0.20, 0.15)
            rel_local = off_i - on_i

            ph_c = 0.0
            ph_m = 0.0
            m_prev = 0.0
            b_slice = bend_semi[on_i:end_i]
            for i in range(span_n):
                if i == rel_local:
                    ae.release(0.18)
                    me.release(0.14)
                f_c = 440.0 * (2.0 ** ((note + b_slice[i] - 69.0) / 12.0))
                f_m = f_c * ratio
                a_v = ae.step(dt, 0.0, 0.005, 0.0, 0.28, 0.72, 0.18, -1.2, -3.0, -3.0)
                m_v = me.step(dt, 0.0, 0.004, 0.0, 0.20, 0.15, 0.14, -1.2, -3.5, -3.5)
                mod = math.sin(2.0 * math.pi * ph_m + fb * m_prev)
                m_prev = mod
                car = math.sin(2.0 * math.pi * ph_c + (beta0 + beta_env * m_v) * mod)
                out[on_i + i] += car * a_v * (0.3 + 0.7 * vel) * self.master_gain
                ph_c += f_c * dt
                if ph_c >= 1.0:
                    ph_c -= 1.0
                ph_m += f_m * dt
                if ph_m >= 1.0:
                    ph_m -= 1.0

        y = np.zeros(n, dtype=np.float32)
        if self.onset_latency < n:
            y[self.onset_latency :] = out[: n - self.onset_latency].astype(np.float32)
        return y, y.copy()
