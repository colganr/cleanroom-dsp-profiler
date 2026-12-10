"""
End-to-End Tests for Milestone 1 (True-Stereo & MIDI Infrastructure) & v2.0 Synthesizer Capture:
  1. Stereo 24-bit WAV I/O & WavPairBackend true-stereo lag alignment
  2. Standard MIDI File (.mid) export validity
  3. 2x2 Stereo Matrix impulse probe (`TargetBackend.probe_stereo_matrix`)
  4. Wavetable/VA Subtractive Synth (Nonlinear 4-Pole Ladder + Curved DADSR + Keytrack) held-out test
  5. 4-Voice Detuned Stereo Unison Synth capture + stereo width fidelity
  6. 2-Operator FM / Phase-Modulation Synth (Bessel J_n(beta) + Feedback) held-out test
  7. Pure-Rust synth weight codegen (`export_synth_rust_weights`)
"""

from __future__ import annotations

import numpy as np

from amp_profiler.backends.base import MidiEvent, ParamInfo, TargetBackend
from amp_profiler.backends.synthetic_synth import (
    SyntheticFmSynthBackend,
    SyntheticWavetableVaSynthBackend,
)
from amp_profiler.backends.wav_pair import WavPairBackend
from amp_profiler.export_rust import export_synth_rust_weights
from amp_profiler.stimulus import (
    SR_DEFAULT,
    load_wav_stereo,
    save_midi_file,
    save_wav_stereo_24bit_pcm,
)
from amp_profiler.synth_profiler import (
    build_synth_calibration_midi,
    profile_synth_fm,
    profile_synth_patch,
    verify_synth_capture,
)


class _CrossFeedStereoBackend(TargetBackend):
    """Minimal true-stereo 2x2 cross-feed test backend."""

    def list_parameters(self) -> list[ParamInfo]:
        return []

    def set_param(self, pid: int, value: float) -> None:
        pass

    def get_param(self, pid: int) -> float:
        return 0.0

    def render_mono(self, x_in: np.ndarray) -> np.ndarray:
        return x_in.astype(np.float32)

    def render_stereo(
        self, x_l: np.ndarray, x_r: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        xl = np.asarray(x_l, dtype=np.float32)
        xr = xl if x_r is None else np.asarray(x_r, dtype=np.float32)
        yl = (0.85 * xl + 0.25 * xr).astype(np.float32)
        yr = (0.15 * xl + 0.90 * xr).astype(np.float32)
        return yl, yr


def test_stereo_wav_io_and_wav_pair_stereo(tmp_path):
    sr = SR_DEFAULT
    t = np.arange(8192, dtype=np.float32) / float(sr)
    xl = (0.4 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    xr = (0.3 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)

    p_in = tmp_path / "in_st.wav"
    p_out = tmp_path / "out_st.wav"
    save_wav_stereo_24bit_pcm(p_in, xl, xr, sr=sr)

    lag = 24
    yl = np.concatenate([np.zeros(lag, dtype=np.float32), xl[:-lag] * 0.7])
    yr = np.concatenate([np.zeros(lag, dtype=np.float32), xr[:-lag] * 0.5])
    save_wav_stereo_24bit_pcm(p_out, yl, yr, sr=sr)

    rl, rr, rsr = load_wav_stereo(p_in)
    assert rsr == sr
    assert float(np.max(np.abs(rl - xl))) < 1e-4
    assert float(np.max(np.abs(rr - xr))) < 1e-4

    wp = WavPairBackend(p_in, p_out)
    assert wp.lag == lag
    ol, or_ = wp.render_stereo(xl, xr)
    assert float(np.max(np.abs(ol[:4000] - xl[:4000] * 0.7))) < 2e-4
    assert float(np.max(np.abs(or_[:4000] - xr[:4000] * 0.5))) < 2e-4


def test_probe_stereo_matrix_and_midi_file_export(tmp_path):
    st = _CrossFeedStereoBackend()
    mat = st.probe_stereo_matrix(ir_len=128)
    assert mat["is_stereo_coupled"] is True
    assert abs(float(mat["h_ll"][0]) - 0.85) < 1e-3
    assert abs(float(mat["h_lr"][0]) - 0.25) < 1e-3
    assert abs(float(mat["h_rl"][0]) - 0.15) < 1e-3
    assert abs(float(mat["h_rr"][0]) - 0.90) < 1e-3

    events, _ = build_synth_calibration_midi(sr=SR_DEFAULT)
    mid_path = save_midi_file(tmp_path / "cal.mid", events, sr=SR_DEFAULT, bpm=120.0)
    raw = mid_path.read_bytes()
    assert raw[:4] == b"MThd" and b"MTrk" in raw and len(raw) > 64


def test_wavetable_va_ladder_synth_heldout_capture(tmp_path):
    va = SyntheticWavetableVaSynthBackend(sr=SR_DEFAULT, onset_latency=16)
    model = profile_synth_patch(
        va,
        name="CI Wavetable VA Ladder",
        pid_frame=va.PID_WT_FRAME,
        pid_cutoff=va.PID_CUTOFF,
        pid_resonance=va.PID_RESONANCE,
        pid_filter_drive=va.PID_FILTER_DRIVE,
        pid_filter_on=va.PID_FILTER_ON,
        pid_filter_env_depth=va.PID_FILTER_ENV_DEPTH,
        pid_unison_voices=va.PID_UNISON_VOICES,
        n_frames=5,
        n_harmonics=64,
        sr=SR_DEFAULT,
    )
    assert model.onset_samples == 16
    assert model.diagnostics["stage_s5_filter"]["topology"] == 0  # Ladder24
    assert abs(float(model.params_60[26]) - 0.50) < 0.06  # Keytrack
    assert model.cutoff_hz_lut is not None and len(model.cutoff_hz_lut) == 9

    ver = verify_synth_capture(va, model)
    assert ver["mean_corr_pct"] > 99.0, f"Low held-out VA synth corr: {ver}"
    assert ver["mean_esr_db"] < -20.0, f"High held-out VA synth ESR: {ver}"

    rs_path = export_synth_rust_weights(
        tmp_path / "va_synth_weights.rs",
        model.params_60,
        model.wt_cos,
        model.wt_sin,
        cutoff_hz_lut=model.cutoff_hz_lut,
    )
    txt = rs_path.read_text(encoding="utf-8")
    assert "CAPTURED_SYNTH_PARAMS_60" in txt and "CAPTURED_SYNTH_WT_COS" in txt


def test_unison_stereo_synth_heldout_capture():
    va_u = SyntheticWavetableVaSynthBackend(sr=SR_DEFAULT, onset_latency=16)
    va_u.set_param(va_u.PID_WT_FRAME, 0.50)
    va_u.set_param(va_u.PID_UNISON_VOICES, 1.0)  # 4 unison voices
    va_u.set_param(va_u.PID_UNISON_DETUNE, 0.35) # 14 cents
    va_u.set_param(va_u.PID_UNISON_SPREAD, 0.85)

    model = profile_synth_patch(
        va_u,
        name="CI Unison Stereo Synth",
        pid_frame=va_u.PID_WT_FRAME,
        pid_cutoff=va_u.PID_CUTOFF,
        pid_resonance=va_u.PID_RESONANCE,
        pid_filter_drive=va_u.PID_FILTER_DRIVE,
        pid_filter_on=va_u.PID_FILTER_ON,
        pid_filter_env_depth=va_u.PID_FILTER_ENV_DEPTH,
        pid_unison_voices=va_u.PID_UNISON_VOICES,
        n_frames=3,
        n_harmonics=64,
        sr=SR_DEFAULT,
    )
    assert int(model.params_60[5]) == 4, f"Expected 4 unison voices, got {model.params_60[5]}"
    assert abs(float(model.params_60[6]) - 14.0) < 2.0, f"Detune mismatch: {model.params_60[6]}"
    assert abs(float(model.params_60[7]) - 0.85) < 0.15, f"Spread mismatch: {model.params_60[7]}"

    ver = verify_synth_capture(va_u, model)
    assert ver["mean_corr_pct"] > 97.5, f"Low held-out unison synth corr: {ver}"
    assert abs(ver["stereo_width_delta_db"]) < 1.5, f"Stereo width mismatch: {ver}"


def test_fm_2op_bessel_synth_heldout_capture():
    fm = SyntheticFmSynthBackend(
        sr=SR_DEFAULT,
        fm_ratio=2.0,
        fm_index=1.15,
        fm_env_depth=1.85,
        fm_feedback=0.25,
        onset_latency=8,
    )
    res = profile_synth_fm(fm, onset=8, probe_note=60, sr=SR_DEFAULT)
    assert abs(res["fm_ratio"] - 2.0) < 0.05
    assert abs(res["fm_index"] - 1.15) < 0.15
    assert abs(res["fm_env_depth"] - 1.85) < 0.25
    assert abs(res["fm_feedback"] - 0.25) < 0.10

    ver = verify_synth_capture(fm, res["model"])
    assert ver["mean_corr_pct"] > 99.0, f"Low held-out FM synth corr: {ver}"
    assert ver["mean_esr_db"] < -20.0, f"High held-out FM synth ESR: {ver}"
