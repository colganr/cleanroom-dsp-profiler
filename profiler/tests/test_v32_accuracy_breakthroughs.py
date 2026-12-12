"""
v3.2.0 Verification Test Suite — Four Sub-95% Real-World Accuracy Breakthroughs:
  1. Multi-Voice Stereo-Panned Triangle Ensemble & Wet SVF Bandpass (`ChorusFlangerEngine` v2, 14 params)
     + 32-impulse Stereo-Difference Delay Moment (`L^2 - R^2`) LFO rate recovery (`1x`, not `3x`).
  2. Twin Left/Right Stereo Delay-Time Linking, Adaptive Read-Head Slew Convergence & 128-Tap
     `wet_base_fir` Inner-Product Mix Calibration (`DelayBbdEngine`, `DELAY_FIR_LEN = 128`).
  3. 1024-Tap Canonical Cepstral All-Pass Post-Transfer & 1/12-Octave Speaker/Room Deconvolution
     (`WienerHammersteinAmp`, `POST_IR_LEN = 1024`) + Vintage `"Inst Vol"` Preamp Role Disambiguation
     + Inverting-Triode Polarity Preservation.
  4. `RotarySpeakerEngine` v2 (17 params: `drum_delay_offset`, bipolar rotor AM, and 64-tap SIMD
     minimum-phase stereo wood-cabinet voicing FIR).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from amp_profiler.auto_detect import _assign_role
from amp_profiler.backends.base import ParamInfo, TargetBackend
from amp_profiler.export_rust import export_interactive_rust_weights
from amp_profiler.manifest import (
    build_studio_fx_manifest,
    validate_capture_manifest,
)
from amp_profiler.nonlinear_fit import factor_minphase_pre_allpass_post_1024
from amp_profiler.rotary_profiler import (
    eval_rotary_speaker,
    eval_rotary_speaker_py,
    profile_rotary_speaker,
)
from amp_profiler.rust_bridge import get_rust_bridge
from amp_profiler.stimulus import SR_DEFAULT
from amp_profiler.studio_fx_profiler import (
    eval_chorus_flanger,
    eval_chorus_flanger_py,
    profile_chorus_flanger,
)
from amp_profiler.universal_profiler import auto_profile_backend


class _SyntheticEnsembleTriangleChorusBackend(TargetBackend):
    """3-voice full-circle L-R-C panned symmetric-triangle ensemble chorus with wet SVF bandpass."""

    def __init__(self, sr: int = SR_DEFAULT) -> None:
        self.sr = int(sr)
        self.mix = 0.50
        # 14-param ChorusFlangerParams v2 (samples & normalized phase):
        # [0] base_delay_samples=260.0 (5.4 ms), [1] depth_samples=96.0 (2.0 ms),
        # [2] lfo_rate_hz=0.25, [3] lfo_harm2=0.0, [4] stereo_phase_offset=0.3333,
        # [5] feedback=0.12, [6] wet_lpf_hz=3400.0, [7] sat_rail=50.0,
        # [8] dry_gain=0.72, [9] wet_gain=0.68, [10] num_voices=3.0,
        # [11] wet_hpf_hz=110.0, [12] lfo_tri_mix=1.0, [13] ensemble_width=1.0 (L-R-C)
        self.params_14 = np.array(
            [260.0, 96.0, 0.25, 0.0, 1.0 / 3.0, 0.12, 3400.0, 50.0, 0.72, 0.68, 3.0, 110.0, 1.0, 1.0],
            dtype=np.float32,
        )

    def list_parameters(self) -> list[ParamInfo]:
        return [ParamInfo(pid=0, name="Mix", min_value=0.0, max_value=1.0, default_value=0.50)]

    def get_param(self, pid: int) -> float:
        return self.mix

    def set_param(self, pid: int, value: float) -> None:
        self.mix = float(np.clip(value, 0.0, 1.0))

    def settle(self, full: bool = True) -> None:
        pass

    def render_stereo(self, x_l: np.ndarray, x_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return eval_chorus_flanger(x_l, x_r, self.params_14, sr=float(self.sr), init_phase=0.15)

    def render_mono(self, x: np.ndarray) -> np.ndarray:
        return self.render_stereo(x, x)[0]


class _SyntheticTwinSlewBandpassDelayBackend(TargetBackend):
    """Stereo delay with twin Left/Right delay controls, read-head inertia, and bandpass wet voicing."""

    def __init__(self, sr: int = SR_DEFAULT) -> None:
        self.sr = int(sr)
        self.time_l = 0.22
        self.time_r = 0.22
        self.feedback = 0.42
        self.mix = 0.45
        self._cur_time_l = 0.22
        self._cur_time_r = 0.22

        # 96-tap minimum-phase bandpass wet FIR (140 Hz HPF + 3.6 kHz LPF)
        n_fft = 1024
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(self.sr))
        mag = (freqs / np.hypot(freqs, 140.0)) * (3600.0 / np.hypot(freqs, 3600.0))
        mag = np.maximum(mag, 1e-4)
        log_mag = np.log(mag)
        cep = np.fft.irfft(log_mag, n=n_fft)
        cep_mp = np.zeros_like(cep)
        cep_mp[0] = cep[0]
        cep_mp[1 : n_fft // 2] = 2.0 * cep[1 : n_fft // 2]
        cep_mp[n_fft // 2] = cep[n_fft // 2]
        h_mp = np.fft.irfft(np.exp(np.fft.rfft(cep_mp)), n=n_fft)[:96]
        self.wet_fir = (h_mp / max(float(np.sqrt(np.sum(h_mp * h_mp))), 1e-9)).astype(np.float64)

    def list_parameters(self) -> list[ParamInfo]:
        return [
            ParamInfo(pid=0, name="Delay Time Left", min_value=0.0, max_value=1.0, default_value=0.22),
            ParamInfo(pid=1, name="Delay Time Right", min_value=0.0, max_value=1.0, default_value=0.22),
            ParamInfo(pid=2, name="Feedback", min_value=0.0, max_value=1.0, default_value=0.42),
            ParamInfo(pid=3, name="Mix", min_value=0.0, max_value=1.0, default_value=0.45),
        ]

    def get_param(self, pid: int) -> float:
        return [self.time_l, self.time_r, self.feedback, self.mix][pid]

    def set_param(self, pid: int, value: float) -> None:
        v = float(np.clip(value, 0.0, 1.0))
        if pid == 0:
            self.time_l = v
        elif pid == 1:
            self.time_r = v
        elif pid == 2:
            self.feedback = v
        elif pid == 3:
            self.mix = v

    def settle(self, full: bool = True) -> None:
        # Simulate slow capstan/read-head smoothing on quick settle, converging over repeated blocks
        alpha = 0.92 if full else 0.35
        self._cur_time_l += alpha * (self.time_l - self._cur_time_l)
        self._cur_time_r += alpha * (self.time_r - self._cur_time_r)

    def _advance_slew(self, n_samples: int) -> None:
        # Smoothly converge read-head position across rendered audio blocks (~0.25s tau)
        step = 1.0 - math.exp(-float(n_samples) / (0.22 * float(self.sr)))
        self._cur_time_l += step * (self.time_l - self._cur_time_l)
        self._cur_time_r += step * (self.time_r - self._cur_time_r)

    def _render_channel(self, x: np.ndarray, t_norm: float) -> np.ndarray:
        n = len(x)
        d_samp = int(round((0.035 + 0.55 * t_norm) * float(self.sr)))
        fb_lin = 0.85 * (self.feedback**1.6)
        wet = np.zeros(n, dtype=np.float64)
        cur = np.convolve(x.astype(np.float64), self.wet_fir)[:n]
        acc_delay = d_samp
        gain = 1.0
        while acc_delay < n and abs(gain) > 1e-5:
            wet[acc_delay:] += gain * cur[: n - acc_delay]
            cur = np.convolve(cur, self.wet_fir)[:n]
            gain *= fb_lin
            acc_delay += d_samp
        dry_g = 1.0 - 0.5 * self.mix
        wet_g = 0.95 * self.mix
        return (dry_g * x.astype(np.float64) + wet_g * wet).astype(np.float32)

    def render_stereo(self, x_l: np.ndarray, x_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._advance_slew(len(x_l))
        yl = self._render_channel(x_l, self._cur_time_l)
        yr = self._render_channel(x_r, self._cur_time_r)
        return yl, yr

    def render_mono(self, x: np.ndarray) -> np.ndarray:
        yl, yr = self.render_stereo(x, x)
        return (0.5 * (yl + yr)).astype(np.float32)


class _SyntheticCrankedTweedCabRoomBackend(TargetBackend):
    """5E3-style Tweed preamp ('Inst Vol' + 'Tone') into non-minimum-phase speaker cab + room reflections."""

    def __init__(self, sr: int = SR_DEFAULT) -> None:
        self.sr = int(sr)
        self.inst_vol = 0.62
        self.tone = 0.55

        # Preamp coupling HPF (~95 Hz)
        n_pre = 128
        t_pre = np.arange(n_pre, dtype=np.float64) / float(self.sr)
        h_pre = np.zeros(n_pre, dtype=np.float64)
        h_pre[0] = 1.0
        h_pre -= (2.0 * math.pi * 95.0 / float(self.sr)) * np.exp(-2.0 * math.pi * 95.0 * t_pre)
        self.h_pre = h_pre

        # Non-minimum-phase 720-tap post speaker cabinet + dual-mic phase bounce + early room reflections
        n_fft = 2048
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(self.sr))
        cab_mag = (
            (freqs / np.hypot(freqs, 110.0))
            * (3400.0 / np.hypot(freqs, 3400.0))
            * (4800.0 / np.hypot(freqs, 4800.0))
            * (1.0 + 0.35 * np.exp(-(((freqs - 2100.0) / 550.0) ** 2)))
        )
        cab_mag = np.maximum(cab_mag, 1e-4)
        cep = np.fft.irfft(np.log(cab_mag), n=n_fft)
        cep_mp = np.zeros_like(cep)
        cep_mp[0] = cep[0]
        cep_mp[1 : n_fft // 2] = 2.0 * cep[1 : n_fft // 2]
        h_cab_mp = np.fft.irfft(np.exp(np.fft.rfft(cep_mp)), n=n_fft)[:512]

        room = np.zeros(260, dtype=np.float64)
        room[0] = 0.72
        room[37] = -0.34  # Off-axis second mic phase cancellation
        room[138] = 0.58  # Strong non-minimum-phase floor bounce (> 0.72 * 0.75!)
        room[224] = -0.26  # Back-wall reflection
        h_post = np.convolve(h_cab_mp, room)[:768]
        self.h_post = h_post / max(float(np.sqrt(np.sum(h_post * h_post))), 1e-9) * 0.45

    def list_parameters(self) -> list[ParamInfo]:
        return [
            ParamInfo(pid=0, name="Inst Vol", min_value=0.0, max_value=1.0, default_value=0.62),
            ParamInfo(pid=1, name="Tone", min_value=0.0, max_value=1.0, default_value=0.55),
        ]

    def get_param(self, pid: int) -> float:
        return self.inst_vol if pid == 0 else self.tone

    def set_param(self, pid: int, value: float) -> None:
        v = float(np.clip(value, 0.0, 1.0))
        if pid == 0:
            self.inst_vol = v
        else:
            self.tone = v

    def settle(self, full: bool = True) -> None:
        pass

    def render_mono(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        u = np.convolve(x.astype(np.float64), self.h_pre)[:n]
        # Interactive pre-emphasis tone tilt
        fc = 900.0 + 3600.0 * self.tone
        a = math.exp(-2.0 * math.pi * fc / float(self.sr))
        lp = np.zeros(n, dtype=np.float64)
        s = 0.0
        b = 1.0 - a
        for i in range(n):
            s = a * s + b * u[i]
            lp[i] = s
        u_toned = 0.65 * lp + (0.35 + 0.55 * self.tone) * (u - lp)

        drv = 0.8 + 11.5 * (self.inst_vol**1.8)
        v = drv * u_toned
        # Asymmetric inverting 12AX7 + 6V6 soft-clipping transfer
        nl = -np.where(v >= 0.0, 0.92 * np.tanh(v / 0.92), 1.18 * np.tanh(v / 1.18)) / max(drv, 1.0) * min(drv, 3.2)
        y = np.convolve(nl, self.h_post)[:n]
        return y.astype(np.float32)


class _SyntheticWoodCabRotaryBackend(TargetBackend):
    """Dual-rotor rotary speaker inside a resonant birch-plywood cabinet (64-tap min-phase voicing)."""

    def __init__(self, sr: int = SR_DEFAULT) -> None:
        self.sr = int(sr)
        self.speed = 1.0
        self.params_17 = np.array(
            [
                1.30,   # [0] drive_gain
                1.20,   # [1] sat_rail
                800.0,  # [2] crossover_hz
                6.20,   # [3] horn_rate_hz
                5.40,   # [4] drum_rate_hz
                18.5,   # [5] horn_doppler_samples
                4.2,    # [6] drum_doppler_samples
                0.65,   # [7] horn_am_depth
                0.28,   # [8] drum_am_depth
                2600.0, # [9] horn_lpf_hz
                0.50,   # [10] mic_spread_phase
                0.15,   # [11] init_horn_phase
                0.35,   # [12] init_drum_phase
                1.00,   # [13] horn_level
                0.95,   # [14] drum_level
                1.00,   # [15] output_gain
                -56.0,  # [16] drum_delay_offset (zero-delay bass drum)
            ],
            dtype=np.float32,
        )
        n_fft = 512
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(self.sr))
        mag = (
            (freqs / np.hypot(freqs, 95.0))
            * (4200.0 / np.hypot(freqs, 4200.0))
            * (1.0 + 0.55 * np.exp(-(((freqs - 680.0) / 260.0) ** 2)))
        )
        mag = np.maximum(mag, 1e-3)
        cep = np.fft.irfft(np.log(mag), n=n_fft)
        cep_mp = np.zeros_like(cep)
        cep_mp[0] = cep[0]
        cep_mp[1 : n_fft // 2] = 2.0 * cep[1 : n_fft // 2]
        h_cab = np.fft.irfft(np.exp(np.fft.rfft(cep_mp)), n=n_fft)[:64]
        self.cab_fir = (h_cab / max(float(np.sqrt(np.sum(h_cab * h_cab))), 1e-9)).astype(np.float32)

    def list_parameters(self) -> list[ParamInfo]:
        return [ParamInfo(pid=0, name="Rotor Speed", min_value=0.0, max_value=1.0, default_value=1.0)]

    def get_param(self, pid: int) -> float:
        return self.speed

    def set_param(self, pid: int, value: float) -> None:
        self.speed = float(np.clip(value, 0.0, 1.0))

    def settle(self, full: bool = True) -> None:
        pass

    def render_stereo(self, x_l: np.ndarray, x_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = self.params_17.copy()
        if self.speed < 0.5:
            p[3] = 0.85
            p[4] = 0.72
        return eval_rotary_speaker(
            x_l, x_r, p, sr=float(self.sr), cab_fir_l=self.cab_fir, cab_fir_r=self.cab_fir
        )

    def render_mono(self, x: np.ndarray) -> np.ndarray:
        return self.render_stereo(x, x)[0]


def test_chorus_flanger_v2_ensemble_parity_and_profile(tmp_path: Path) -> None:
    be = _SyntheticEnsembleTriangleChorusBackend()
    rng = np.random.default_rng(3201)
    xl = (0.25 * rng.standard_normal(6144)).astype(np.float32)
    xr = (0.25 * rng.standard_normal(6144)).astype(np.float32)

    for p14 in [
        be.params_14,
        np.array([295.0, 115.0, 0.40, 0.0, 0.25, -0.18, 4100.0, 0.90, 0.70, 0.65, 4.0, 145.0, 0.65, -0.80], dtype=np.float32),
    ]:
        py_l, py_r = eval_chorus_flanger_py(xl, xr, p14, sr=48_000.0, init_phase=0.22)
        bridge = get_rust_bridge(allow_missing=True)
        if bridge is not None and getattr(bridge, "_has_chorus_v2", False):
            rs_l, rs_r = bridge.eval_chorus_flanger(xl, xr, p14, sr=48_000.0, init_phase=0.22)
            max_diff = float(max(np.max(np.abs(py_l - rs_l)), np.max(np.abs(py_r - rs_r))))
            corr_l = float(np.corrcoef(py_l, rs_l)[0, 1]) * 100.0
            assert max_diff < 2e-3, f"ChorusFlangerEngine v2 Python vs Rust mismatch: {max_diff}"
            assert corr_l > 99.999

    cap = profile_chorus_flanger(be, sr=48_000, onset=0)
    m = cap["held_out_metrics"]
    assert m.corr_pct > 98.5, f"Ensemble triangle chorus held-out corr={m.corr_pct}%"
    # Verify 32-impulse L^2 - R^2 tracker recovered true 1x rate (~0.25 Hz), not 3x (0.75 Hz)!
    rate_est = cap["named_params"].get("lfo_rate_hz", cap["named_params"].get("rate_hz", 0.0))
    assert abs(float(rate_est) - 0.25) < 0.04, f"Mis-estimated ensemble LFO rate: {cap['named_params']}"

    man = build_studio_fx_manifest("Test Ensemble Chorus", "chorus_flanger", cap)
    assert validate_capture_manifest(man) == []
    out_rs = export_interactive_rust_weights(tmp_path / "chorus_v2_weights.rs", man)
    txt = out_rs.read_text(encoding="utf-8")
    assert "ChorusFlangerParams::from_slice_14" in txt


def test_twin_stereo_slew_bandpass_delay_128tap(tmp_path: Path) -> None:
    be = _SyntheticTwinSlewBandpassDelayBackend()
    res = auto_profile_backend(
        be,
        out_dir=tmp_path / "cap_twin_delay",
        plugin_name="Test Twin Stereo Delay",
        engine_override="delay_bbd",
        sweep_steps=5,
    )
    man = res["manifest"]
    assert validate_capture_manifest(man) == []
    assert len(man["base_params"]["wet_base_fir"]) == 128
    corr = float(man["verification"]["held_out_corr_pct"])
    assert corr > 98.5, f"Twin stereo slewing bandpass delay held-out corr={corr}%"

    txt = (tmp_path / "cap_twin_delay" / man["weights_file"]).read_text(encoding="utf-8")
    assert "DELAY_FIR_LEN" in txt


def test_amp_1024tap_cepstral_allpass_post_and_inst_vol_role(tmp_path: Path) -> None:
    # 1. Vintage Tweed/Plexi preamp volume role disambiguation ("Inst Vol" / "Mic Vol")
    assert _assign_role(
        "amp",
        ParamInfo(0, "Inst Vol", 0.0, 1.0, 0.5),
        False,
        {"delta_thd_pct": 6.5, "delta_tilt_db": 0.3, "linearity_corr": 0.94},
    ) == ("gain", None)
    assert _assign_role(
        "amp",
        ParamInfo(1, "Output Vol", 0.0, 1.0, 0.5),
        False,
        {"delta_thd_pct": 0.1, "delta_tilt_db": 0.05, "linearity_corr": 0.999},
    ) == ("output_gain", "output_gain")

    # 2. Inverting-triode polarity preservation + exact small-signal factorization
    be = _SyntheticCrankedTweedCabRoomBackend()
    h_tot = -np.convolve(be.h_pre, be.h_post)[:1024]
    post_mag = np.abs(np.fft.rfft(be.h_post, n=4096))
    ref_pre = np.zeros(1024, dtype=np.float64)
    ref_pre[0] = -1.0
    h_pre_1024, h_post_1024 = factor_minphase_pre_allpass_post_1024(
        h_tot, post_mag, nfft=4096, pre_len=1024, post_len=1024, ref_h_pre=ref_pre
    )
    assert len(h_post_1024) == 1024
    # Inverting polarity preserved on H_pre while H_post remains positive-polarity cab+room IR
    assert float(np.sum(h_pre_1024[:8])) < 0.0
    recon = np.convolve(h_pre_1024, h_post_1024)[:768]
    prod_corr = float(np.corrcoef(h_tot[:768], recon)[0, 1]) * 100.0
    assert prod_corr > 99.8, f"H_pre * H_post small-signal product corr={prod_corr}%"

    # 3. End-to-end cranked Tweed + non-minimum-phase cab/room capture
    res = auto_profile_backend(
        be,
        out_dir=tmp_path / "cap_tweed_room",
        plugin_name="Test Cranked Tweed Room",
        engine_override="amp",
        sweep_steps=5,
    )
    man = res["manifest"]
    assert validate_capture_manifest(man) == []
    assert len(man["base_params"]["base_post_ir"]) == 1024
    corr = float(man["verification"]["held_out_corr_pct"])
    esr_db = float(man["verification"]["esr_raw_db"])
    assert corr > 96.0, f"Cranked Tweed + non-min-phase room cab corr={corr}% (ESR={esr_db} dB)"
    assert esr_db < -11.0, f"Expected ESR < -11 dB with 1024-tap all-pass H_post, got {esr_db} dB"


def test_rotary_v2_zero_delay_drum_and_wood_cab_fir(tmp_path: Path) -> None:
    be = _SyntheticWoodCabRotaryBackend()
    rng = np.random.default_rng(3204)
    xl = (0.25 * rng.standard_normal(6144)).astype(np.float32)
    xr = (0.25 * rng.standard_normal(6144)).astype(np.float32)

    py_l, py_r = eval_rotary_speaker_py(
        xl, xr, be.params_17, sr=48_000.0, cab_fir_l=be.cab_fir, cab_fir_r=be.cab_fir
    )
    bridge = get_rust_bridge(allow_missing=True)
    if bridge is not None and getattr(bridge, "_has_rotary_v2", False):
        rs_l, rs_r = bridge.eval_rotary_speaker(
            xl, xr, be.params_17, sr=48_000.0, cab_fir_l=be.cab_fir, cab_fir_r=be.cab_fir
        )
        max_diff = float(max(np.max(np.abs(py_l - rs_l)), np.max(np.abs(py_r - rs_r))))
        corr_l = float(np.corrcoef(py_l, rs_l)[0, 1]) * 100.0
        assert max_diff < 5e-3, f"RotarySpeakerEngine v2 Python vs Rust mismatch: {max_diff}"
        assert corr_l > 99.995

    cap = profile_rotary_speaker(be, sr=48_000, onset=0)
    assert cap.get("cab_fir_l") is not None
    pm = cap["perceptual_metrics"]
    assert pm["perceptual_similarity_pct"] > 93.5, f"Wood-cab rotary perceptual={pm}"
    assert pm["stereo_env_corr_pct"] > 98.5, f"Wood-cab rotary stereo env={pm}"
    assert pm["spec_mae_db"] < 1.8, f"Wood-cab rotary SpecMAE too high: {pm['spec_mae_db']} dB"

    man = build_studio_fx_manifest("Test Wood Cab Rotary", "rotary_speaker", cap)
    assert validate_capture_manifest(man) == []
    out_rs = export_interactive_rust_weights(tmp_path / "rotary_v2_weights.rs", man)
    txt = out_rs.read_text(encoding="utf-8")
    assert "RotarySpeakerParams::from_slice_17" in txt
    assert "inner.cab_fir_enabled = true;" in txt
