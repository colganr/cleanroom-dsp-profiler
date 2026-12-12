"""
Unified Cross-Platform CLI for `cleanroom-dsp-profiler`.

Subcommands:
  - `list-claps`       : List installed cross-platform CLAP 1.2 plugins (Windows / macOS / Linux).
  - `discover-clap`    : Inspect any `.clap` plugin's parameters, ports, latency & audio/MIDI probe.
  - `profile-amp-clap` : Profile any `.clap` guitar amp/overdrive/distortion cross-platform into Pure-Rust + NAM.
  - `profile-synth-clap`: Profile any `.clap` synthesizer cross-platform into Pure-Rust weights.
  - `profile-studio-fx-clap`: Profile any `.clap` Studio FX plugin cross-platform into Pure-Rust v2.1 weights.
  - `list-aus`         : List installed macOS AudioUnits (`aumu`, `aumf`, `aufx`) with FourCC codes.
  - `discover`         : Inspect installed macOS AudioUnit parameters, onset latency & MIDI probe.
  - `export-stimulus`  : Write the 15s Zero-Leakage Composite Stimulus (24-bit WAV) for DAW/hardware re-amping.
  - `export-synth-midi`: Write calibration + strictly held-out `.mid` files for cross-platform synth bouncing.
  - `profile-wav-pair` : Profile ANY VST3/CLAP/AAX plugin or hardware rig on Windows/macOS/Linux from a WAV pair.
  - `profile-synth-au` : Profile any installed macOS `aumu` synth AudioUnit (e.g. Vital, Surge XT, Diva).
  - `demo`             : Run end-to-end clean-room synthetic Amp + Overdrive capture, Rust export & held-out null test.
  - `demo-fx`          : Run all 5 clean-room synthetic Time-Based, Modulation & Dynamics FX profilers.
  - `demo-synth`       : Run clean-room Wavetable/VA + Ladder Filter + Unison + 2-Op FM synth capture demos.
  - `demo-studio-fx`   : Run all 6 v2.1 clean-room Studio FX profilers (Chorus, Phaser, FDN Reverb, Program Dynamics, Tape, Fuzz).
  - `demo-interactive-reverb`: Run end-to-end interactive Send/Return/Dry/Decay/Dampen/Pre-Delay reverb capture & manifest export.
  - `scaffold-plugin`  : Generate a ready-to-compile cross-platform VST3 + CLAP plugin with decoupled custom UI from `capture_manifest.json`.
  - `profile-studio-fx-au`: Profile an installed macOS `aufx` stereo/mono Studio FX AudioUnit into Pure-Rust + manifest.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
import numpy as np

from .backends.base import MidiEvent
from .backends.clap_host import ClapHostBackend, find_clap_by_id, list_installed_claps
from .backends.macos_au import MacOSAudioUnitBackend, list_installed_aus
from .backends.synthetic import SyntheticAmpBackend, SyntheticOverdriveBackend
from .backends.vst3_host import Vst3HostBackend, list_vst3_plugins
from .backends.wav_pair import WavPairBackend
from .export_rust import (
    export_amp_rust_weights,
    export_studio_fx_rust_weights,
    export_synth_rust_weights,
)
from .knob_sweep import (
    SweepControlSpec,
    SyntheticSendReturnReverbBackend,
    parse_sweep_arg,
    sweep_controls,
)
from .manifest import build_studio_fx_manifest, write_capture_bundle
from .scaffold import AVAILABLE_THEMES, scaffold_plugin_project
from .universal_profiler import QUALITY_PRESETS, auto_profile_backend
from .linear_bode import (
    capture_bipolar_ir,
    deconvolve_pre_from_total,
    measure_post_ir_hard_sat,
)
from .nam_export import distill_nam_v054, save_nam_and_ir
from .nonlinear_fit import (
    apply_post_inv_shelf,
    eval_amp_features,
    fit_amp_180_weights,
    fit_pedal_126_weights,
)
from .rust_bridge import get_rust_bridge
from .stimulus import (
    SR_DEFAULT,
    build_15s_composite_stimulus,
    load_wav_mono,
    save_midi_file,
    save_wav_24bit_pcm,
)
from .verify import compute_null_metrics, format_scorecard_markdown


def cmd_list_aus(args: argparse.Namespace) -> int:
    comp_type = None if args.type == "all" else args.type
    aus = list_installed_aus(comp_type=comp_type)
    print(json.dumps({"count": len(aus), "audiounits": aus}, indent=2))
    return 0


def cmd_discover(args: argparse.Namespace) -> int:
    au = MacOSAudioUnitBackend(args.type, args.subtype, args.mfg, sr=args.sr)
    params = [
        {
            "pid": p.pid,
            "name": p.name,
            "min": p.min_value,
            "max": p.max_value,
            "default": p.default_value,
        }
        for p in au.list_parameters()
    ]
    out: dict = {
        "type": args.type,
        "subtype": args.subtype,
        "manufacturer": args.mfg,
        "supports_midi": au.supports_midi,
        "parameter_count": len(params),
        "parameters": params,
    }
    if args.probe_impulse and args.type != "aumu":
        onset, peak = au.probe_onset_latency()
        out["onset_latency_samples"] = onset
        out["impulse_peak"] = peak
    if args.probe_midi_note is not None and au.supports_midi:
        au.settle(full=True)
        ev = [
            MidiEvent.note_on(256, int(args.probe_midi_note), 110),
            MidiEvent.note_off(256 + int(0.45 * args.sr), int(args.probe_midi_note)),
        ]
        yl, yr = au.render_midi_stereo(ev, int(0.75 * args.sr))
        out["midi_probe"] = {
            "note": int(args.probe_midi_note),
            "left_peak": round(float(np.max(np.abs(yl))), 5),
            "right_peak": round(float(np.max(np.abs(yr))), 5),
            "stereo_diff_peak": round(float(np.max(np.abs(yl - yr))), 5),
        }
    print(json.dumps(out, indent=2))
    return 0


def cmd_export_stimulus(args: argparse.Namespace) -> int:
    di = None
    if args.di_wav:
        di, sr = load_wav_mono(args.di_wav)
        if sr != args.sr:
            raise ValueError(f"DI WAV sample rate is {sr} Hz; expected {args.sr} Hz.")
    stim, slices = build_15s_composite_stimulus(di_audio=di, sr=args.sr, di_peak=args.di_peak)
    save_wav_24bit_pcm(args.out, stim, sr=args.sr)
    print(f"Wrote 15.0s zero-leakage composite stimulus ({len(stim)} samples @ {args.sr} Hz) -> {args.out}")
    print(json.dumps({"segment_slices": slices}, indent=2))
    return 0


def _estimate_h_tot_from_linear_sweep(x_sw: np.ndarray, y_sw: np.ndarray, ir_len: int = 1024) -> np.ndarray:
    """Deconvolves linear impulse response `H_tot` from the -36 dBFS sweep segment."""
    n = min(len(x_sw), len(y_sw))
    nfft = 1 << (n * 2 - 1).bit_length()
    X = np.fft.rfft(x_sw[:n].astype(np.float64), n=nfft)
    Y = np.fft.rfft(y_sw[:n].astype(np.float64), n=nfft)
    mag2 = np.abs(X) ** 2
    reg = max(float(np.max(mag2)) * 1e-5, 1e-12)
    H = (Y * np.conj(X)) / (mag2 + reg)
    ir = np.fft.irfft(H, n=nfft)[:ir_len]
    fade = np.ones(ir_len, dtype=np.float64)
    if ir_len >= 64:
        fade[-64:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(64) / 63.0))
    return (ir * fade).astype(np.float32)


def _estimate_h_post_from_sweeps(
    y_lin: np.ndarray, y_drv: np.ndarray, post_len: int = 64, sr: int = SR_DEFAULT
) -> np.ndarray:
    """Estimates post-clipping filter `H_post` from linear vs. driven sweep spectral ratio."""
    n = min(len(y_lin), len(y_drv))
    nfft = 2048
    win = np.hanning(min(n, nfft))
    # Average Welch power spectrum across both sweeps
    step = nfft // 2
    p_lin = np.zeros(nfft // 2 + 1, dtype=np.float64)
    p_drv = np.zeros(nfft // 2 + 1, dtype=np.float64)
    cnt = 0
    for pos in range(0, n - nfft, step):
        p_lin += np.abs(np.fft.rfft(y_lin[pos : pos + nfft] * win)) ** 2
        p_drv += np.abs(np.fft.rfft(y_drv[pos : pos + nfft] * win)) ** 2
        cnt += 1
    p_lin = np.sqrt(p_lin / max(cnt, 1)) + 1e-8
    p_drv = np.sqrt(p_drv / max(cnt, 1)) + 1e-8

    freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)
    # Driven spectrum decays faster above post-clipping cutoff; isolate gentle post rolloff
    ref_bin = int(np.argmin(np.abs(freqs - 400.0)))
    ratio_db = 20.0 * np.log10(p_drv / max(p_drv[ref_bin], 1e-8))
    ratio_db = np.clip(ratio_db, -24.0, 6.0)
    # Only retain post-clipping high-frequency rolloff (above 1.5 kHz) so linear bass stays in H_pre
    hp_blend = np.clip((freqs - 1200.0) / 1800.0, 0.0, 1.0)
    post_db = np.minimum(ratio_db, 0.0) * hp_blend

    ln_mag = post_db * (np.log(10.0) / 20.0)
    full_ln = np.concatenate([ln_mag, ln_mag[-2:0:-1]])
    cep = np.fft.ifft(full_ln).real
    c_min = np.zeros_like(cep)
    c_min[0] = cep[0]
    c_min[1 : nfft // 2] = 2.0 * cep[1 : nfft // 2]
    c_min[nfft // 2] = cep[nfft // 2]
    ir = np.fft.ifft(np.exp(np.fft.fft(c_min))).real[:post_len].astype(np.float32)
    return ir


def _run_15s_amp_capture_pipeline(
    x_all: np.ndarray,
    y_all: np.ndarray,
    sr: int,
    name: str,
    out_dir: Path,
    spectral_polish: bool = False,
    export_nam: bool = False,
    nam_preset: str = "feather",
) -> None:
    """Shared Wiener-Hammerstein + 180-ch Bloom+Sag+96 kHz KONE calibration & held-out verification."""
    s_lin = slice(0, 2 * sr)
    s_drv = slice(2 * sr, 4 * sr)
    s_cal = slice(4 * sr, 8 * sr)
    s_ho = slice(8 * sr, min(len(x_all), len(y_all), 15 * sr))

    h_tot = _estimate_h_tot_from_linear_sweep(x_all[s_lin], y_all[s_lin], ir_len=1024)
    h_post = _estimate_h_post_from_sweeps(y_all[s_lin], y_all[s_drv], post_len=64, sr=sr)
    h_pre = deconvolve_pre_from_total(h_tot, h_post, pre_len=1024)

    u_cal = np.convolve(x_all[s_cal].astype(np.float64), h_pre.astype(np.float64))[: len(x_all[s_cal])].astype(np.float32)
    w_180 = fit_amp_180_weights(
        u_cal,
        y_all[s_cal],
        h_post=h_post,
        sr=sr,
        spectral_polish=bool(spectral_polish),
    )

    # Strictly held-out verification on Segment 3 (8.0s - 15.0s)
    u_ho = np.convolve(x_all[s_ho].astype(np.float64), h_pre.astype(np.float64))[: len(x_all[s_ho])].astype(np.float32)
    bridge = get_rust_bridge(allow_missing=True)
    if bridge is not None:
        y_nl_ho = bridge.render_amp_core(u_ho, w_180, sr=sr)
    else:
        phi_ho, sat0_ho, pp, pz = eval_amp_features(u_ho, sr=sr, prefer_rust=False)
        y_nl_ho = apply_post_inv_shelf(sat0_ho + phi_ho @ w_180, pp, pz)
    y_pred_ho = np.convolve(y_nl_ho.astype(np.float64), h_post.astype(np.float64))[: len(y_nl_ho)].astype(np.float32)

    m = compute_null_metrics(y_all[s_ho], y_pred_ho, sr=sr, label=name)
    print("\n" + format_scorecard_markdown([m]) + "\n")

    out_dir.mkdir(parents=True, exist_ok=True)
    rs_path = export_amp_rust_weights(out_dir / "captured_amp_weights.rs", h_pre, h_post, [0.5], w_180)
    print(f"Exported Pure-Rust weights -> {rs_path}")

    if export_nam:
        nam_doc, nam_m = distill_nam_v054(x_all[s_cal], y_all[s_cal], preset=nam_preset, sr=sr, model_name=name)
        nam_out, _ = save_nam_and_ir(out_dir / f"{name.lower().replace(' ', '_')}.nam", nam_doc, sr=sr)
        print(f"Exported NAM v0.5.4 ({nam_m['preset']}, {nam_m['weight_count']} weights, corr={nam_m['corr_pct']:.2f}%) -> {nam_out}")


def cmd_profile_wav_pair(args: argparse.Namespace) -> int:
    wp = WavPairBackend(args.input_wav, args.output_wav)
    sr = wp.sr
    x_all = wp.x_in
    y_all = wp.y_aligned

    if len(x_all) < 12 * sr:
        raise ValueError(
            f"Expected a 15-second composite stimulus WAV (>= 12s), got {len(x_all) / sr:.2f}s."
        )

    print(f"Loaded WAV pair @ {sr} Hz (auto-aligned lag = {wp.lag} samples)")
    _run_15s_amp_capture_pipeline(
        x_all,
        y_all,
        sr=sr,
        name=args.name,
        out_dir=Path(args.out_dir),
        spectral_polish=bool(getattr(args, "spectral_polish", False)),
        export_nam=bool(args.export_nam),
        nam_preset=str(args.nam_preset),
    )

    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """Runs a complete clean-room synthetic Amp + Overdrive capture & held-out verification demo."""
    sr = SR_DEFAULT
    stim, slices = build_15s_composite_stimulus(sr=sr)
    s_cal = slice(*slices["calibration"])
    s_ho = slice(*slices["heldout_test"])
    bridge = get_rust_bridge(allow_missing=True)
    accel = f"Rust FFI ({bridge.path.name})" if bridge is not None else "Pure-Python NumPy"
    print(f"=== Clean-Room DSP Profiler Demo (Accelerator: {accel}) ===\n")

    results = []

    # 1. Synthetic Tube Amp (Clean-to-Crunch Gain = 0.55)
    amp = SyntheticAmpBackend(sr=sr)
    onset_amp, _ = amp.probe_onset_latency()
    amp.set_param(SyntheticAmpBackend.PID_GAIN, 0.55)
    amp.set_param(SyntheticAmpBackend.PID_BRIGHT, 1.0)

    h_tot = capture_bipolar_ir(amp, ir_len=1024, onset=onset_amp, imp_amp=1e-4)
    h_post = measure_post_ir_hard_sat(amp, post_len=64, drive_amp=0.35, n_tones=24, sr=sr)
    h_pre = deconvolve_pre_from_total(h_tot, h_post, pre_len=1024)

    y_amp_full = amp.render_mono(stim)
    # Strip known onset latency
    y_amp = np.zeros_like(y_amp_full)
    y_amp[: len(y_amp_full) - onset_amp] = y_amp_full[onset_amp:]

    u_cal = np.convolve(stim[s_cal].astype(np.float64), h_pre.astype(np.float64))[: len(stim[s_cal])].astype(np.float32)
    w_amp = fit_amp_180_weights(u_cal, y_amp[s_cal], h_post=h_post, sr=sr)

    u_ho = np.convolve(stim[s_ho].astype(np.float64), h_pre.astype(np.float64))[: len(stim[s_ho])].astype(np.float32)
    if bridge is not None:
        y_nl_ho = bridge.render_amp_core(u_ho, w_amp, sr=sr)
    else:
        phi_ho, sat0_ho, pp, pz = eval_amp_features(u_ho, sr=sr, prefer_rust=False)
        y_nl_ho = apply_post_inv_shelf(sat0_ho + phi_ho @ w_amp, pp, pz)
    y_pred_amp = np.convolve(y_nl_ho.astype(np.float64), h_post.astype(np.float64))[: len(y_nl_ho)].astype(np.float32)
    results.append(compute_null_metrics(y_amp[s_ho], y_pred_amp, sr=sr, label="Synthetic Tube Amp (180-Ch Bloom+Sag+KONE)"))

    # 2. Synthetic Overdrive Pedal (Drive = 0.60, Tone = 0.55)
    od = SyntheticOverdriveBackend(sr=sr)
    onset_od, _ = od.probe_onset_latency()
    od.set_param(SyntheticOverdriveBackend.PID_DRIVE, 0.60)
    od.set_param(SyntheticOverdriveBackend.PID_TONE, 0.55)
    od.set_param(SyntheticOverdriveBackend.PID_LEVEL, 0.50)

    h_od_tot = capture_bipolar_ir(od, ir_len=256, onset=onset_od, imp_amp=1e-4)
    h_od_post = measure_post_ir_hard_sat(od, post_len=256, drive_amp=0.35, n_tones=24, sr=sr)
    h_od_pre = deconvolve_pre_from_total(h_od_tot, h_od_post, pre_len=256)

    y_od_full = od.render_mono(stim)
    y_od = np.zeros_like(y_od_full)
    y_od[: len(y_od_full) - onset_od] = y_od_full[onset_od:]

    w_od = fit_pedal_126_weights(stim[s_cal], y_od[s_cal], h_od_pre, h_od_post, level_gain=1.0, subtract_dry=True)
    if bridge is not None:
        y_pred_od = bridge.render_pedal_engine(stim[s_ho], h_od_pre, h_od_post, w_od, subtract_dry=True)
    else:
        from .nonlinear_fit import eval_pedal_features
        u_ho_od = np.convolve(stim[s_ho].astype(np.float64), h_od_pre.astype(np.float64))[: len(stim[s_ho])].astype(np.float32)
        psi_ho, ub_ho = eval_pedal_features(stim[s_ho], u_ho_od, subtract_dry=True, prefer_rust=False)
        y_pred_od = np.convolve((ub_ho + psi_ho @ w_od).astype(np.float64), h_od_post.astype(np.float64))[: len(ub_ho)].astype(np.float32)
    results.append(compute_null_metrics(y_od[s_ho], y_pred_od, sr=sr, label="Synthetic Overdrive Pedal (126-Ch 3-Pole)"))

    print(format_scorecard_markdown(results))

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rs_path = export_amp_rust_weights(out_dir / "demo_amp_weights.rs", h_pre, h_post, [0.55], w_amp, prefix="DEMO_AMP")
        nam_doc, nam_m = distill_nam_v054(stim[s_cal][:12288], y_amp[s_cal][:12288], preset="feather", sr=sr, model_name="Demo Synthetic Amp")
        nam_out, _ = save_nam_and_ir(out_dir / "demo_amp.nam", nam_doc, sr=sr)
        print(f"\nExported demo Rust weights -> {rs_path}")
        print(f"Exported demo NAM v0.5.4 ({nam_m['weight_count']} weights, corr={nam_m['corr_pct']:.2f}%) -> {nam_out}")

    return 0


def cmd_demo_fx(_args: argparse.Namespace) -> int:
    """Runs all 5 clean-room synthetic Time-Based, Modulation & Dynamics FX profilers."""
    from .backends.synthetic_fx import (
        SyntheticBbdDelayBackend,
        SyntheticCompressorBackend,
        SyntheticEnvelopeFilterBackend,
        SyntheticHarmonicTremoloBackend,
        SyntheticSpringReverbBackend,
    )
    from .stimulus import generate_procedural_guitar_di
    from .time_mod_fx import (
        fit_bbd_30ch_saturation,
        profile_compressor,
        profile_delay_bbd,
        profile_envelope_filter,
        profile_harmonic_tremolo,
        profile_reverb_svd,
    )

    print("=== Clean-Room Time-Based, Modulation & Dynamics FX Profiler Demo ===\n")

    rev = SyntheticSpringReverbBackend(sr=SR_DEFAULT, onset_latency=16)
    r_rev = profile_reverb_svd(rev, rev.PID_DECAY, rev.PID_TONE, rev.PID_MIX, onset=16, ir_len=8192, n_steps=9)
    print(f"[1/5] Spring Reverb SVD (4-basis)   : min_corr={r_rev['svd_min_corr_pct']:.2f}%, tone_min_corr={r_rev['tone_min_corr_pct']:.2f}%")

    trem = SyntheticHarmonicTremoloBackend(sr=SR_DEFAULT, onset_latency=8)
    r_tr = profile_harmonic_tremolo(trem, trem.PID_SPEED, trem.PID_INTENSITY, onset=8, n_steps=5)
    print(f"[2/5] Harmonic Tremolo (SVD + FFT)  : 2-basis_energy={r_tr['svd_2basis_energy_pct']:.3f}%, LFO_Hz={[round(float(x), 2) for x in r_tr['freq_hz']]}")

    dly = SyntheticBbdDelayBackend(sr=SR_DEFAULT, onset_latency=12, loop_extra_delay=24)
    r_dly = profile_delay_bbd(dly, dly.PID_TIME, dly.PID_FEEDBACK, dly.PID_MIX, dly.PID_TONE, onset=12, n_steps=5)
    u_sat = generate_procedural_guitar_di(duration_s=1.0, sr=SR_DEFAULT, peak=0.45)
    _, bbd_corr = fit_bbd_30ch_saturation(u_sat, (0.28 * np.tanh(u_sat / 0.28)).astype(np.float32))
    print(f"[3/5] Analog BBD Delay              : extra_loop_delay={r_dly['loop_extra_delay']} samples, loop_FIR_corr={r_dly['loop_min_corr_pct']:.2f}%, BBD_sat_corr={bbd_corr:.2f}%")

    ef = SyntheticEnvelopeFilterBackend(sr=SR_DEFAULT, onset_latency=8)
    cal_di = generate_procedural_guitar_di(duration_s=1.2, sr=SR_DEFAULT, peak=0.22, seed=99)
    r_ef = profile_envelope_filter(ef, ef.PID_DRIVE, ef.PID_PEAK, cal_di, onset=8, n_q_steps=5, n_rounds=4)
    print(f"[4/5] Vactrol+SVF Envelope Filter   : 3-corner_mean_corr={r_ef['fit_mean_corr_pct']:.2f}%")

    comp = SyntheticCompressorBackend(sr=SR_DEFAULT, threshold_db=-20.0, ratio=4.0, knee_db=6.0, attack_ms=12.0, release_ms=110.0, makeup_db=4.5)
    r_cmp = profile_compressor(comp, onset=0, sr=SR_DEFAULT)
    print(f"[5/5] Soft-Knee Studio Compressor   : thresh={r_cmp['threshold_db']} dB, ratio={r_cmp['ratio']}:1, knee={r_cmp['knee_db']} dB, atk={r_cmp['attack_ms']} ms, rel={r_cmp['release_ms']} ms, makeup={r_cmp['makeup_db']} dB")
    return 0


def _resolve_pid(params: list, pid_val: int | None, name_substr: str | None) -> int | None:
    if pid_val is not None:
        return int(pid_val)
    if not name_substr:
        return None
    needle = name_substr.strip().lower()
    # Exact match first, then substring match
    for p in params:
        if p.name.strip().lower() == needle:
            return int(p.pid)
    for p in params:
        if needle in p.name.strip().lower():
            return int(p.pid)
    return None


def cmd_export_synth_midi(args: argparse.Namespace) -> int:
    from .synth_profiler import build_synth_calibration_midi, build_synth_heldout_midi

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cal_ev, cal_n = build_synth_calibration_midi(sr=args.sr)
    ho_ev, ho_n = build_synth_heldout_midi(sr=args.sr)
    p_cal = save_midi_file(out_dir / "synth_calibration.mid", cal_ev, sr=args.sr, bpm=args.bpm)
    p_ho = save_midi_file(out_dir / "synth_heldout_test.mid", ho_ev, sr=args.sr, bpm=args.bpm)
    print(f"Exported calibration MIDI ({cal_n / args.sr:.2f}s @ {args.bpm:.1f} BPM) -> {p_cal}")
    print(f"Exported held-out MIDI    ({ho_n / args.sr:.2f}s @ {args.bpm:.1f} BPM) -> {p_ho}")
    return 0


def cmd_demo_synth(args: argparse.Namespace) -> int:
    """Runs end-to-end clean-room Wavetable/VA + Unison + Ladder Filter + 2-Op FM synth demos."""
    from .backends.synthetic_synth import SyntheticFmSynthBackend, SyntheticWavetableVaSynthBackend
    from .synth_profiler import profile_synth_fm, profile_synth_patch, verify_synth_capture

    bridge = get_rust_bridge(allow_missing=True)
    accel = (
        f"Rust FFI ({bridge.path.name})"
        if (bridge is not None and getattr(bridge, "_has_synth_v2", False))
        else "Pure-Python NumPy"
    )
    print(f"=== Clean-Room Synthesizer Capture Profiler Demo (Accelerator: {accel}) ===\n")

    scorecards = []

    # 1. Wavetable + VA Subtractive Synth (Nonlinear 4-Pole Ladder + Curved DADSR + Keytrack)
    va = SyntheticWavetableVaSynthBackend(sr=SR_DEFAULT, onset_latency=16)
    va_model = profile_synth_patch(
        va,
        name="Synthetic Wavetable/VA Synth (Ladder24 + DADSR)",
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
    v_va = verify_synth_capture(va, va_model, label="Wavetable/VA Ladder24 (Held-Out Poly)")
    scorecards.append(v_va["metrics_l"])
    print(
        f"[1/3] Wavetable/VA Ladder24  : topo={va_model.diagnostics['stage_s5_filter']['topology']}, "
        f"fc={va_model.params_60[24]:.1f} Hz, res={va_model.params_60[25]:.2f}, "
        f"kt={va_model.params_60[26]:.2f}, env_oct={va_model.params_60[27]:.2f} | "
        f"Held-out Corr={v_va['mean_corr_pct']:.2f}%, MR-STFT={v_va['mean_mr_stft_db']:.2f} dB"
    )

    # 2. Stereo 4-Voice Detuned Unison Patch on Wavetable/VA Synth
    va_uni = SyntheticWavetableVaSynthBackend(sr=SR_DEFAULT, onset_latency=16)
    va_uni.set_param(va_uni.PID_WT_FRAME, 0.50)
    va_uni.set_param(va_uni.PID_UNISON_VOICES, 1.0)  # 4 stereo unison voices
    va_uni.set_param(va_uni.PID_UNISON_DETUNE, 0.35)
    va_uni.set_param(va_uni.PID_UNISON_SPREAD, 0.85)
    uni_model = profile_synth_patch(
        va_uni,
        name="Synthetic 4-Voice Stereo Unison Synth",
        pid_frame=va_uni.PID_WT_FRAME,
        pid_cutoff=va_uni.PID_CUTOFF,
        pid_resonance=va_uni.PID_RESONANCE,
        pid_filter_drive=va_uni.PID_FILTER_DRIVE,
        pid_filter_on=va_uni.PID_FILTER_ON,
        pid_filter_env_depth=va_uni.PID_FILTER_ENV_DEPTH,
        pid_unison_voices=va_uni.PID_UNISON_VOICES,
        n_frames=3,
        n_harmonics=64,
        sr=SR_DEFAULT,
    )
    v_uni = verify_synth_capture(va_uni, uni_model, label="4-Voice Stereo Unison (Held-Out Poly)")
    scorecards.append(v_uni["metrics_l"])
    print(
        f"[2/3] 4-Voice Stereo Unison  : voices={int(uni_model.params_60[5])}, "
        f"detune={uni_model.params_60[6]:.1f} cents, spread={uni_model.params_60[7]:.2f} | "
        f"Held-out Corr={v_uni['mean_corr_pct']:.2f}%, MR-STFT={v_uni['mean_mr_stft_db']:.2f} dB, "
        f"dWidth={v_uni['stereo_width_delta_db']:+.2f} dB"
    )

    # 3. 2-Operator FM / Phase-Modulation Synth (Bessel J_n(beta) + Feedback)
    fm = SyntheticFmSynthBackend(sr=SR_DEFAULT, fm_ratio=2.0, fm_index=1.15, fm_env_depth=1.85, fm_feedback=0.25, onset_latency=8)
    fm_res = profile_synth_fm(fm, onset=8, probe_note=60, sr=SR_DEFAULT)
    fm_model = fm_res["model"]
    v_fm = verify_synth_capture(fm, fm_model, label="2-Op FM Synth (Held-Out Poly)")
    scorecards.append(v_fm["metrics_l"])
    print(
        f"[3/3] 2-Operator FM/PM Synth : ratio={fm_res['fm_ratio']:.2f}, "
        f"beta0={fm_res['fm_index']:.2f}, beta_env={fm_res['fm_env_depth']:.2f}, fb={fm_res['fm_feedback']:.2f} | "
        f"Held-out Corr={v_fm['mean_corr_pct']:.2f}%, MR-STFT={v_fm['mean_mr_stft_db']:.2f} dB\n"
    )

    print(format_scorecard_markdown(scorecards))

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rs_path = export_synth_rust_weights(
            out_dir / "demo_synth_weights.rs",
            va_model.params_60,
            va_model.wt_cos,
            va_model.wt_sin,
            cutoff_hz_lut=va_model.cutoff_hz_lut,
            prefix="DEMO_SYNTH",
        )
        print(f"\nExported Pure-Rust synth weights -> {rs_path}")

    return 0


def cmd_profile_synth_au(args: argparse.Namespace) -> int:
    """Profiles any locally installed macOS `aumu` synthesizer AudioUnit (e.g., Vital, Surge XT, Diva)."""
    from .synth_profiler import profile_synth_patch, verify_synth_capture

    cfg: dict = {}
    if args.config:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    comp_type = args.type or cfg.get("backend", {}).get("component_type", "aumu")
    subtype = args.subtype or cfg.get("backend", {}).get("component_subtype")
    mfg = args.mfg or cfg.get("backend", {}).get("component_manufacturer")
    if not subtype or not mfg:
        raise ValueError("Provide --subtype and --mfg (or a JSON --config containing backend FourCCs).")

    au = MacOSAudioUnitBackend(comp_type, subtype, mfg, sr=args.sr)
    au.settle(full=True)
    params = au.list_parameters()
    for k_name, v_init in (cfg.get("init_params") or {}).items():
        pid_i = _resolve_pid(params, None, k_name)
        if pid_i is not None:
            au.set_param(pid_i, float(v_init))
    if cfg.get("init_params"):
        au.settle(full=True)

    ctrl = cfg.get("synth_controls", {})
    pid_frame = _resolve_pid(params, ctrl.get("pid_frame"), ctrl.get("frame_name"))
    pid_cutoff = _resolve_pid(params, ctrl.get("pid_cutoff"), ctrl.get("cutoff_name"))
    pid_res = _resolve_pid(params, ctrl.get("pid_resonance"), ctrl.get("resonance_name"))
    pid_fdrv = _resolve_pid(params, ctrl.get("pid_filter_drive"), ctrl.get("filter_drive_name"))
    pid_fon = _resolve_pid(params, ctrl.get("pid_filter_on"), ctrl.get("filter_on_name"))
    pid_fenv = _resolve_pid(params, ctrl.get("pid_filter_env_depth"), ctrl.get("filter_env_depth_name"))
    pid_uni = _resolve_pid(params, ctrl.get("pid_unison_voices"), ctrl.get("unison_voices_name"))

    print(
        json.dumps(
            {
                "target": args.name or cfg.get("target_name", f"{comp_type}/{subtype}/{mfg}"),
                "resolved_pids": {
                    "frame": pid_frame,
                    "cutoff": pid_cutoff,
                    "resonance": pid_res,
                    "filter_drive": pid_fdrv,
                    "filter_on": pid_fon,
                    "filter_env_depth": pid_fenv,
                    "unison_voices": pid_uni,
                },
            },
            indent=2,
        )
    )

    model = profile_synth_patch(
        au,
        name=args.name or cfg.get("target_name", "Captured AU Synth"),
        pid_frame=pid_frame,
        pid_cutoff=pid_cutoff,
        pid_resonance=pid_res,
        pid_filter_drive=pid_fdrv,
        pid_filter_on=pid_fon,
        pid_filter_env_depth=pid_fenv,
        pid_unison_voices=pid_uni,
        n_frames=int(args.n_frames),
        n_harmonics=int(args.n_harmonics),
        sr=args.sr,
    )
    ver = verify_synth_capture(au, model)
    print("\n" + format_scorecard_markdown([ver["metrics_l"], ver["metrics_r"]]) + "\n")
    print(
        f"Stereo Width Delta: {ver['stereo_width_delta_db']:+.2f} dB | "
        f"Mean MR-STFT: {ver['mean_mr_stft_db']:.2f} dB"
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rs_path = export_synth_rust_weights(
        out_dir / "captured_synth_weights.rs",
        model.params_60,
        model.wt_cos,
        model.wt_sin,
        cutoff_hz_lut=model.cutoff_hz_lut,
    )
    (out_dir / "synth_diagnostics.json").write_text(
        json.dumps(model.diagnostics, indent=2), encoding="utf-8"
    )
    print(f"Exported Pure-Rust synth weights -> {rs_path}")
    return 0


def cmd_demo_studio_fx(args: argparse.Namespace) -> int:
    """Runs all 6 clean-room v2.1 Studio, Modulation, FDN Reverb, Program Dynamics, Tape & Fuzz profilers."""
    from .backends.synthetic_studio_fx import (
        SyntheticAnalogPhaserBackend,
        SyntheticFuzzRectifierBackend,
        SyntheticModulatedFdnReverbBackend,
        SyntheticProgramDynamicsBackend,
        SyntheticStereoChorusFlangerBackend,
        SyntheticTapeMachineBackend,
    )
    from .studio_fx_profiler import (
        profile_chorus_flanger,
        profile_fdn_reverb,
        profile_fuzz_rectifier,
        profile_phaser,
        profile_program_dynamics,
        profile_tape_machine,
    )

    print("=== Clean-Room Studio, Modulation, FDN Reverb, Dynamics, Tape & Fuzz Suite (v2.1) ===\n")
    jobs = [
        ("[1/6] True-Stereo BBD Chorus / Flanger", profile_chorus_flanger, SyntheticStereoChorusFlangerBackend()),
        ("[2/6] Multi-Stage Staggered Analog Phaser", profile_phaser, SyntheticAnalogPhaserBackend()),
        ("[3/6] Modulated 8x8 Householder FDN Reverb", profile_fdn_reverb, SyntheticModulatedFdnReverbBackend()),
        ("[4/6] Program-Dependent Feedback/FF Dynamics", profile_program_dynamics, SyntheticProgramDynamicsBackend()),
        ("[5/6] Jiles-Atherton Magnetic Tape + Wow/Flutter", profile_tape_machine, SyntheticTapeMachineBackend()),
        ("[6/6] Bias-Starve Sputter Fuzz & Octave Rectifier", profile_fuzz_rectifier, SyntheticFuzzRectifierBackend()),
    ]
    captures: list[dict] = []
    scorecards = []
    for title, fn, be in jobs:
        cap = fn(be)
        captures.append(cap)
        m = cap["held_out_metrics"]
        scorecards.append(m)
        print(f"{title}: Held-out Corr={m.corr_pct:.2f}%, ESR={m.esr_raw_db:.2f} dB, MR-STFT={m.mr_stft_db:.2f} dB")
        print(f"      Params: {cap['named_params']}\n")

    print(format_scorecard_markdown(scorecards))

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rs_path = export_studio_fx_rust_weights(
            out_dir / "demo_studio_fx_weights.rs",
            captures,
            prefix="DEMO_STUDIO_FX",
        )
        print(f"\nExported Pure-Rust v2.1 Studio FX weights -> {rs_path}")
    return 0


def _apply_cli_set_params(backend, set_params: list[str] | None) -> None:
    """
    Applies `--set-param PID=VALUE` or `--set-param 'Param Name=VALUE'` pairs cleanly.
    Automatically settles and refreshes `list_parameters()` if an earlier parameter change
    triggers a dynamic CLAP/AU parameter rescan (e.g., Surge XT Effects `FX Type` switch).
    """
    if not set_params:
        return
    params = backend.list_parameters()
    for kv in set_params:
        key_s, val_s = kv.split("=", 1)
        key_s = key_s.strip()
        val_f = float(val_s)
        try:
            pid = int(key_s)
        except ValueError:
            pid = _resolve_pid(params, None, key_s)
            if pid is None:
                backend.settle(full=False)
                params = backend.list_parameters()
                pid = _resolve_pid(params, None, key_s)
            if pid is None:
                raise ValueError(f"Parameter {key_s!r} not found on hosted plugin.")
        backend.set_param(pid, val_f)


def cmd_profile_studio_fx_au(args: argparse.Namespace) -> int:
    """Profiles an installed macOS `aufx` Studio FX AudioUnit into Pure-Rust v2.1 weights."""
    from .rotary_profiler import profile_rotary_speaker
    from .studio_fx_profiler import (
        profile_chorus_flanger,
        profile_fdn_reverb,
        profile_fuzz_rectifier,
        profile_phaser,
        profile_program_dynamics,
        profile_tape_machine,
    )

    dispatch = {
        "chorus_flanger": profile_chorus_flanger,
        "phaser": profile_phaser,
        "fdn_reverb": profile_fdn_reverb,
        "program_dynamics": profile_program_dynamics,
        "tape_machine": profile_tape_machine,
        "fuzz_rectifier": profile_fuzz_rectifier,
        "rotary_speaker": profile_rotary_speaker,
    }
    au = MacOSAudioUnitBackend(args.type, args.subtype, args.mfg, sr=args.sr)
    _apply_cli_set_params(au, args.set_param)
    au.settle(full=True)

    onset = au.probe_onset_latency()[0] if args.auto_onset else int(args.onset)
    cap = dispatch[args.fx_type](au, sr=args.sr, onset=onset)
    m = cap["held_out_metrics"]
    display_name = args.name or m.label
    if args.name:
        m = dataclasses.replace(m, label=str(args.name))
    print(format_scorecard_markdown([m]) + "\n")

    sweep_res = None
    if getattr(args, "sweep", None):
        specs = [parse_sweep_arg(s) for s in args.sweep]
        sweep_res = sweep_controls(
            au,
            fx_type=args.fx_type,
            base_capture=cap,
            specs=specs,
            sr=args.sr,
            onset=onset,
            n_steps=int(getattr(args, "sweep_steps", 9)),
        )

    manifest = build_studio_fx_manifest(
        plugin_name=display_name,
        fx_type=args.fx_type,
        base_capture=cap,
        controls=sweep_res["controls"] if sweep_res else None,
        base_params_override=sweep_res["base_params_updated"] if sweep_res else None,
        latency_samples=onset,
        sweep_checks=sweep_res["sweep_checks"] if sweep_res else None,
    )
    out_dir = Path(args.out_dir)
    manifest_path, rs_path = write_capture_bundle(out_dir, manifest)

    print(
        json.dumps(
            {
                "name": display_name,
                "fx_type": args.fx_type,
                "onset_samples": onset,
                "named_params": manifest["base_params"]["named"],
                "controls_exported": [c["id"] for c in manifest["controls"]],
                "sweep_checks": sweep_res["sweep_checks"] if sweep_res else [],
            },
            indent=2,
        )
    )
    print(f"Exported Pure-Rust weights -> {rs_path}")
    print(f"Exported capture manifest  -> {manifest_path}")
    return 0


def _resolve_clap_target(path: str | None, plugin_id: str | None, plugin_index: int) -> tuple[str, str | None, int]:
    if path:
        return str(Path(path).expanduser()), plugin_id, int(plugin_index)
    if plugin_id:
        item = find_clap_by_id(plugin_id)
        if item is not None:
            return str(item["path"]), plugin_id, int(item.get("index", 0))
        raise ValueError(f"CLAP plugin ID {plugin_id!r} not found in standard CLAP directories; pass --path.")
    raise ValueError("Provide --path /path/to/Plugin.clap or --plugin-id <clap-id>.")


def cmd_list_claps(args: argparse.Namespace) -> int:
    extra = [args.dir] if args.dir else None
    claps = list_installed_claps(extra_dirs=extra)
    print(json.dumps({"count": len(claps), "claps": claps}, indent=2))
    return 0


def cmd_list_vst3s(args: argparse.Namespace) -> int:
    extra = [args.dir] if args.dir else None
    vst3s = list_vst3_plugins(extra_dirs=extra)
    print(json.dumps({"count": len(vst3s), "vst3s": vst3s}, indent=2))
    return 0


def cmd_discover_clap(args: argparse.Namespace) -> int:
    cpath, pid, pidx = _resolve_clap_target(args.path, args.plugin_id, args.plugin_index)
    with ClapHostBackend(cpath, plugin_id=pid, plugin_index=pidx, sr=args.sr) as clap:
        info = clap.get_info()
        out: dict = {
            "path": cpath,
            "id": info.get("id"),
            "name": info.get("name"),
            "vendor": info.get("vendor"),
            "version": info.get("version"),
            "audio_in_ports": info.get("audio_in_ports"),
            "audio_out_ports": info.get("audio_out_ports"),
            "supports_midi": clap.supports_midi,
            "reported_latency_samples": clap.latency_samples,
            "parameter_count": len(info.get("parameters", [])),
            "parameters": [
                {
                    "pid": p.pid,
                    "name": p.name,
                    "min": p.min_value,
                    "max": p.max_value,
                    "default": p.default_value,
                }
                for p in clap.list_parameters()
            ],
        }
        if args.probe_impulse and clap.audio_in_ports > 0:
            onset, peak = clap.probe_onset_latency()
            out["onset_latency_samples"] = onset
            out["impulse_peak"] = peak
        if args.probe_midi_note is not None and clap.supports_midi:
            clap.settle(full=True)
            ev = [
                MidiEvent.note_on(256, int(args.probe_midi_note), 110),
                MidiEvent.note_off(256 + int(0.45 * args.sr), int(args.probe_midi_note)),
            ]
            yl, yr = clap.render_midi_stereo(ev, int(0.75 * args.sr))
            out["midi_probe"] = {
                "note": int(args.probe_midi_note),
                "left_peak": round(float(np.max(np.abs(yl))), 5),
                "right_peak": round(float(np.max(np.abs(yr))), 5),
                "stereo_diff_peak": round(float(np.max(np.abs(yl - yr))), 5),
            }
        print(json.dumps(out, indent=2))
    return 0


def cmd_profile_synth_clap(args: argparse.Namespace) -> int:
    """Profiles any cross-platform `.clap` synthesizer (Windows, Linux, macOS) into Pure-Rust weights."""
    from .synth_profiler import profile_synth_patch, verify_synth_capture

    cfg: dict = {}
    if args.config:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    bcfg = cfg.get("backend", {})
    cpath, pid, pidx = _resolve_clap_target(
        args.path or bcfg.get("clap_path"),
        args.plugin_id or bcfg.get("clap_plugin_id"),
        args.plugin_index if args.plugin_index is not None else int(bcfg.get("clap_plugin_index", 0)),
    )
    with ClapHostBackend(cpath, plugin_id=pid, plugin_index=pidx, sr=args.sr) as clap:
        clap.settle(full=True)
        params = clap.list_parameters()
        for k_name, v_init in (cfg.get("init_params") or {}).items():
            pid_i = _resolve_pid(params, None, k_name)
            if pid_i is not None:
                clap.set_param(pid_i, float(v_init))
        _apply_cli_set_params(clap, args.set_param)
        if cfg.get("init_params") or args.set_param:
            clap.settle(full=True)
        ctrl = cfg.get("synth_controls", {})
        pid_frame = _resolve_pid(params, ctrl.get("pid_frame"), ctrl.get("frame_name"))
        pid_cutoff = _resolve_pid(params, ctrl.get("pid_cutoff"), ctrl.get("cutoff_name"))
        pid_res = _resolve_pid(params, ctrl.get("pid_resonance"), ctrl.get("resonance_name"))
        pid_fdrv = _resolve_pid(params, ctrl.get("pid_filter_drive"), ctrl.get("filter_drive_name"))
        pid_fon = _resolve_pid(params, ctrl.get("pid_filter_on"), ctrl.get("filter_on_name"))
        pid_fenv = _resolve_pid(params, ctrl.get("pid_filter_env_depth"), ctrl.get("filter_env_depth_name"))
        pid_uni = _resolve_pid(params, ctrl.get("pid_unison_voices"), ctrl.get("unison_voices_name"))

        model = profile_synth_patch(
            clap,
            name=args.name or cfg.get("target_name", clap.plugin_name or "Captured CLAP Synth"),
            pid_frame=pid_frame,
            pid_cutoff=pid_cutoff,
            pid_resonance=pid_res,
            pid_filter_drive=pid_fdrv,
            pid_filter_on=pid_fon,
            pid_filter_env_depth=pid_fenv,
            pid_unison_voices=pid_uni,
            n_frames=int(args.n_frames),
            n_harmonics=int(args.n_harmonics),
            sr=args.sr,
        )
        ver = verify_synth_capture(clap, model)
        print("\n" + format_scorecard_markdown([ver["metrics_l"], ver["metrics_r"]]) + "\n")
        print(
            f"Stereo Width Delta: {ver['stereo_width_delta_db']:+.2f} dB | "
            f"Mean MR-STFT: {ver['mean_mr_stft_db']:.2f} dB"
        )

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rs_path = export_synth_rust_weights(
            out_dir / "captured_synth_weights.rs",
            model.params_60,
            model.wt_cos,
            model.wt_sin,
            cutoff_hz_lut=model.cutoff_hz_lut,
        )
        (out_dir / "synth_diagnostics.json").write_text(
            json.dumps(model.diagnostics, indent=2), encoding="utf-8"
        )
        print(f"Exported Pure-Rust synth weights -> {rs_path}")
    return 0


def cmd_profile_studio_fx_clap(args: argparse.Namespace) -> int:
    """Profiles any cross-platform `.clap` Studio FX plugin (Windows, Linux, macOS) into Pure-Rust v2.1 weights."""
    from .rotary_profiler import profile_rotary_speaker
    from .studio_fx_profiler import (
        profile_chorus_flanger,
        profile_fdn_reverb,
        profile_fuzz_rectifier,
        profile_phaser,
        profile_program_dynamics,
        profile_tape_machine,
    )

    dispatch = {
        "chorus_flanger": profile_chorus_flanger,
        "phaser": profile_phaser,
        "fdn_reverb": profile_fdn_reverb,
        "program_dynamics": profile_program_dynamics,
        "tape_machine": profile_tape_machine,
        "fuzz_rectifier": profile_fuzz_rectifier,
        "rotary_speaker": profile_rotary_speaker,
    }
    cpath, pid, pidx = _resolve_clap_target(args.path, args.plugin_id, args.plugin_index)
    with ClapHostBackend(cpath, plugin_id=pid, plugin_index=pidx, sr=args.sr) as clap:
        _apply_cli_set_params(clap, args.set_param)
        clap.settle(full=True)

        if args.auto_onset:
            probed_onset, _ = clap.probe_onset_latency()
            # Guard 100%-wet time/modulation FX against mistaking an effect delay line for PDC latency
            if (
                (args.fx_type in ("chorus_flanger", "fdn_reverb") and clap.latency_samples == 0 and probed_onset > 64)
                or (args.fx_type == "rotary_speaker" and clap.latency_samples == 0)
            ):
                onset = 0
            else:
                onset = probed_onset
        else:
            onset = int(args.onset)
        cap = dispatch[args.fx_type](clap, sr=args.sr, onset=onset)
        m = cap["held_out_metrics"]
        display_name = args.name or clap.plugin_name or m.label
        if args.name:
            m = dataclasses.replace(m, label=str(args.name))
        print(format_scorecard_markdown([m]) + "\n")

        sweep_res = None
        if getattr(args, "sweep", None):
            specs = [parse_sweep_arg(s) for s in args.sweep]
            sweep_res = sweep_controls(
                clap,
                fx_type=args.fx_type,
                base_capture=cap,
                specs=specs,
                sr=args.sr,
                onset=onset,
                n_steps=int(getattr(args, "sweep_steps", 9)),
            )

        manifest = build_studio_fx_manifest(
            plugin_name=display_name,
            fx_type=args.fx_type,
            base_capture=cap,
            controls=sweep_res["controls"] if sweep_res else None,
            base_params_override=sweep_res["base_params_updated"] if sweep_res else None,
            latency_samples=max(onset, int(clap.latency_samples)),
            sweep_checks=sweep_res["sweep_checks"] if sweep_res else None,
        )
        out_dir = Path(args.out_dir)
        manifest_path, rs_path = write_capture_bundle(out_dir, manifest)

        print(
            json.dumps(
                {
                    "name": display_name,
                    "fx_type": args.fx_type,
                    "onset_samples": onset,
                    "named_params": manifest["base_params"]["named"],
                    "controls_exported": [c["id"] for c in manifest["controls"]],
                    "sweep_checks": sweep_res["sweep_checks"] if sweep_res else [],
                },
                indent=2,
            )
        )
        print(f"Exported Pure-Rust weights -> {rs_path}")
        print(f"Exported capture manifest  -> {manifest_path}")
    return 0


def cmd_profile_amp_clap(args: argparse.Namespace) -> int:
    """
    Profiles any cross-platform `.clap` guitar amp, overdrive, or distortion plugin
    (Windows, Linux, macOS) using the 15-second zero-leakage composite stimulus and
    Wiener-Hammerstein 180-ch Bloom + Sag + 96 kHz KONE engine.
    """
    cpath, pid, pidx = _resolve_clap_target(args.path, args.plugin_id, args.plugin_index)
    sr = int(args.sr)
    custom_di = load_wav_mono(args.di_wav, target_peak=args.di_peak)[0] if args.di_wav else None
    x_all, _ = build_15s_composite_stimulus(di_audio=custom_di, sr=sr, di_peak=float(args.di_peak))

    with ClapHostBackend(cpath, plugin_id=pid, plugin_index=pidx, sr=sr) as clap:
        _apply_cli_set_params(clap, args.set_param)
        clap.settle(full=True)
        onset = clap.probe_onset_latency()[0] if args.auto_onset else int(args.onset)
        clap.settle(full=True)
        # Pad tail by onset samples so the aligned wet buffer covers the full 15s
        x_pad = np.concatenate([x_all, np.zeros(max(onset, 0), dtype=np.float32)]) if onset > 0 else x_all
        y_raw = clap.render_mono(x_pad)
        y_al = y_raw[onset : onset + len(x_all)] if onset > 0 else y_raw[: len(x_all)]
        label = args.name or clap.plugin_name or "Captured CLAP Amp"
        print(f"Captured {label} via CLAP @ {sr} Hz (onset = {onset} samples, reported PDC = {clap.latency_samples})")

    _run_15s_amp_capture_pipeline(
        x_all,
        y_al,
        sr=sr,
        name=label,
        out_dir=Path(args.out_dir),
        spectral_polish=bool(args.spectral_polish),
        export_nam=bool(args.export_nam),
        nam_preset=str(args.nam_preset),
    )
    return 0


def cmd_demo_interactive_reverb(args: argparse.Namespace) -> int:
    """
    Runs a complete clean-room interactive Send/Return/Dry/Decay/Dampen/Pre-Delay reverb
    profiling run, writes `capture_manifest.json` + interactive Pure-Rust LUT weights,
    and optionally scaffolds a ready-to-compile VST3 + CLAP plugin project.
    """
    from .studio_fx_profiler import profile_fdn_reverb

    sr = int(args.sr)
    be = SyntheticSendReturnReverbBackend(sr=sr)
    cap = profile_fdn_reverb(be, sr=sr, onset=0)
    m = dataclasses.replace(cap["held_out_metrics"], label="Synthetic Send/Return Plate Reverb")
    print("\n" + format_scorecard_markdown([m]) + "\n")

    specs = [
        SweepControlSpec("send", "Send", "send_gain", "Send", "%", 0.0, 100.0),
        SweepControlSpec("return", "Return", "return_gain", "Return", "%", 0.0, 100.0),
        SweepControlSpec("dry", "Dry", "dry_gain", "Dry Level", "%", 0.0, 100.0),
        SweepControlSpec("decay", "Decay", "decay", "Decay", "s", 0.2, 6.0),
        SweepControlSpec("dampen", "Dampen", "dampen", "Dampen", "Hz", 600.0, 6500.0),
        SweepControlSpec("pre_delay", "Pre-Delay", "pre_delay", "Pre-Delay", "ms", 0.0, 60.0),
    ]
    sweep_res = sweep_controls(
        be,
        fx_type="fdn_reverb",
        base_capture=cap,
        specs=specs,
        sr=sr,
        onset=0,
        n_steps=int(args.sweep_steps),
    )
    manifest = build_studio_fx_manifest(
        plugin_name=args.name,
        fx_type="fdn_reverb",
        base_capture=cap,
        controls=sweep_res["controls"],
        base_params_override=sweep_res["base_params_updated"],
        latency_samples=0,
        sweep_checks=sweep_res["sweep_checks"],
    )
    out_dir = Path(args.out_dir)
    manifest_path, rs_path = write_capture_bundle(out_dir, manifest)
    print(json.dumps({"sweep_checks": sweep_res["sweep_checks"]}, indent=2))
    print(f"Exported interactive Pure-Rust weights -> {rs_path}")
    print(f"Exported capture manifest              -> {manifest_path}")

    if args.scaffold_dir:
        res = scaffold_plugin_project(
            manifest_path,
            args.scaffold_dir,
            theme=args.theme,
            dsp_crate_path=args.dsp_crate_path,
            crate_name=args.crate_name,
        )
        print(f"Scaffolded VST3/CLAP plugin crate ({args.theme}) -> {res['out_dir']}")
    return 0


def cmd_scaffold_plugin(args: argparse.Namespace) -> int:
    """Generates a compilable VST3 + CLAP plugin crate with decoupled UI from `capture_manifest.json`."""
    res = scaffold_plugin_project(
        args.manifest,
        args.out_dir,
        theme=args.theme,
        dsp_crate_path=args.dsp_crate_path,
        crate_name=args.crate_name,
    )
    print(f"Scaffolded clean-room VST3/CLAP plugin ({args.theme}) -> {res['out_dir']}")
    print(f"  Weights & LUTs : {res['weights_rs']}")
    print(f"  Audio Wrapper  : {res['lib_rs']}")
    print(f"  Custom UI Skin : {res['ui_theme_rs']}  <-- Edit ONLY this file to restyle!")
    print(f"  Manifest Copy  : {res['manifest']}")
    return 0


def cmd_auto_profile(args: argparse.Namespace) -> int:
    """
    Zero-config automatic device classification, active control discovery, multi-step knob/switch
    sweeping, manifest export, and optional VST3+CLAP plugin scaffolding for ANY CLAP or AU plugin.
    """
    sr = int(args.sr)
    coupled_override = True if getattr(args, "coupled_tonestack", False) else None
    common_kw = dict(
        out_dir=args.out_dir,
        engine_override=args.engine,
        sr=sr,
        quality=str(getattr(args, "quality", "standard")),
        sweep_steps=args.sweep_steps,
        gain_brackets=args.gain_brackets,
        coupled_tonestack=coupled_override,
        tonestack_grid=args.tonestack_grid,
        max_controls=int(args.max_controls),
    )
    if getattr(args, "vst3_path", None):
        be = Vst3HostBackend(args.vst3_path, sr=sr, auto_onset=True)
        _apply_cli_set_params(be, args.set_param)
        be.settle(full=True)
        meta = {
            "name": args.name or Path(args.vst3_path).stem,
            "audio_in_ports": 1,
        }
        res = auto_profile_backend(be, plugin_name=args.name or Path(args.vst3_path).stem, metadata=meta, **common_kw)
    elif args.au_subtype and args.au_mfg:
        be = MacOSAudioUnitBackend(args.au_type, args.au_subtype, args.au_mfg, sr=sr)
        _apply_cli_set_params(be, args.set_param)
        be.settle(full=True)
        meta = {
            "name": args.name or f"{args.au_type}/{args.au_subtype}/{args.au_mfg}",
            "audio_in_ports": 0 if args.au_type == "aumu" else 1,
        }
        res = auto_profile_backend(be, plugin_name=args.name, metadata=meta, **common_kw)
    else:
        cpath, pid, pidx = _resolve_clap_target(args.path, args.plugin_id, args.plugin_index)
        with ClapHostBackend(cpath, plugin_id=pid, plugin_index=pidx, sr=sr) as clap:
            _apply_cli_set_params(clap, args.set_param)
            clap.settle(full=True)
            meta = clap.get_info()
            res = auto_profile_backend(
                clap,
                plugin_name=args.name or clap.plugin_name,
                metadata=meta,
                **common_kw,
            )

    det = res["detection"]
    manifest = res["manifest"]
    print(
        json.dumps(
            {
                "plugin_name": manifest["plugin_name"],
                "detected_engine": det.engine,
                "device_family": det.device_family,
                "confidence": det.confidence,
                "onset_samples": det.onset_samples,
                "capture_resolution": manifest.get("capture_resolution", {}),
                "reasons": det.reasons,
                "controls": [
                    {
                        "id": c["id"],
                        "label": c["label"],
                        "kind": c.get("kind", "knob"),
                        "role": c.get("role"),
                        "unit": c.get("unit", ""),
                    }
                    for c in manifest["controls"]
                ],
                "verification": manifest.get("verification", {}),
                "manifest_path": str(res["manifest_path"]),
                "weights_path": str(res["weights_path"]),
            },
            indent=2,
        )
    )

    if args.scaffold_dir:
        sc = scaffold_plugin_project(
            res["manifest_path"],
            args.scaffold_dir,
            theme=args.theme,
            dsp_crate_path=args.dsp_crate_path,
            crate_name=args.crate_name,
        )
        print(f"\nScaffolded VST3/CLAP plugin crate ({args.theme}) -> {sc['out_dir']}")
        print(f"  Custom UI Skin : {sc['ui_theme_rs']}  <-- Edit ONLY this file to restyle!")
    return 0


def cmd_demo_auto_profile(args: argparse.Namespace) -> int:
    """Zero-config auto-detect + multi-knob sweep demo across built-in Amp, Pedal, Delay, Reverb & Synth."""
    from .backends.synthetic_fx import SyntheticBbdDelayBackend
    from .backends.synthetic_synth import SyntheticWavetableVaSynthBackend

    sr = int(args.sr)
    coupled_override = True if getattr(args, "coupled_tonestack", False) else None
    targets = {
        "amp": ("Cleanroom Tube Amp", SyntheticAmpBackend(sr=sr)),
        "pedal": ("Cleanroom Overdrive Pedal", SyntheticOverdriveBackend(sr=sr)),
        "delay": ("Cleanroom Analog BBD Delay", SyntheticBbdDelayBackend(sr=sr)),
        "reverb": ("Cleanroom Send/Return Reverb", SyntheticSendReturnReverbBackend(sr=sr)),
        "synth": ("Cleanroom Wavetable Synth", SyntheticWavetableVaSynthBackend(sr=sr)),
    }
    chosen = list(targets.keys()) if args.target == "all" else [args.target]
    root = Path(args.out_dir)
    summary = []
    for key in chosen:
        title, be = targets[key]
        sub_out = root / key
        res = auto_profile_backend(
            be,
            out_dir=sub_out,
            plugin_name=title,
            sr=sr,
            quality=str(getattr(args, "quality", "standard")),
            sweep_steps=args.sweep_steps,
            gain_brackets=args.gain_brackets,
            coupled_tonestack=coupled_override,
            tonestack_grid=args.tonestack_grid,
            max_controls=8,
        )
        det = res["detection"]
        m = res["manifest"]
        summary.append(
            {
                "target": key,
                "detected_engine": det.engine,
                "confidence": det.confidence,
                "capture_resolution": m.get("capture_resolution", {}),
                "controls": [f"{c['label']} ({c.get('kind', 'knob')})" for c in m["controls"]],
                "verification": m.get("verification", {}),
                "manifest": str(res["manifest_path"]),
            }
        )
        if args.scaffold_dir:
            theme = {"amp": "tweed-combo", "pedal": "neon-pedal", "synth": "neon-pedal"}.get(key, "vintage-rack")
            scaffold_plugin_project(res["manifest_path"], Path(args.scaffold_dir) / key, theme=theme)
    print(json.dumps(summary, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    # Ensure Windows cp1252 consoles never crash on Unicode plugin names or symbols.
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    parser = argparse.ArgumentParser(
        prog="cleanroom-profiler",
        description="Clean-room black-box audio DSP profiling & Pure-Rust export toolkit.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list-aus", help="List installed macOS AudioUnits and FourCC identifiers")
    p_list.add_argument("--type", default="aumu", choices=["aumu", "aumf", "aufx", "all"])
    p_list.set_defaults(func=cmd_list_aus)

    p_lclap = sub.add_parser("list-claps", help="List installed CLAP 1.2 plugins cross-platform (Windows / macOS / Linux)")
    p_lclap.add_argument("--dir", default=None, help="Optional extra directory to scan for .clap bundles")
    p_lclap.set_defaults(func=cmd_list_claps)

    p_dclap = sub.add_parser("discover-clap", help="Inspect a CLAP 1.2 plugin cross-platform (parameters, ports, latency, MIDI)")
    p_dclap.add_argument("--path", default=None, help="Path to .clap bundle or shared library")
    p_dclap.add_argument("--plugin-id", default=None, help="CLAP plugin ID (searches standard CLAP paths if --path omitted)")
    p_dclap.add_argument("--plugin-index", type=int, default=0)
    p_dclap.add_argument("--sr", type=int, default=SR_DEFAULT)
    p_dclap.add_argument("--probe-impulse", action="store_true")
    p_dclap.add_argument("--probe-midi-note", type=int, default=None)
    p_dclap.set_defaults(func=cmd_discover_clap)

    p_aclap = sub.add_parser(
        "profile-amp-clap",
        help="Profile any CLAP 1.2 guitar amp / overdrive / distortion plugin cross-platform into Pure-Rust + NAM",
    )
    p_aclap.add_argument("--path", default=None, help="Path to .clap bundle or shared library")
    p_aclap.add_argument("--plugin-id", default=None, help="CLAP plugin ID")
    p_aclap.add_argument("--plugin-index", type=int, default=0)
    p_aclap.add_argument("--name", default=None)
    p_aclap.add_argument("--set-param", action="append", default=[], help="Optional PID=VALUE or 'Param Name=VALUE' pairs before capture")
    p_aclap.add_argument("--di-wav", default=None, help="Optional user 48 kHz dry guitar DI WAV")
    p_aclap.add_argument("--di-peak", type=float, default=0.22)
    p_aclap.add_argument("--onset", type=int, default=0)
    p_aclap.add_argument("--auto-onset", action="store_true")
    p_aclap.add_argument("--out-dir", default="captures/amp_clap")
    p_aclap.add_argument("--spectral-polish", action="store_true", help="Enable coupled Pareto MR-STFT spectral polish")
    p_aclap.add_argument("--export-nam", action="store_true", help="Also distill a clean-room NAM v0.5.4 model")
    p_aclap.add_argument("--nam-preset", default="feather", choices=["nano", "feather", "lite", "standard"])
    p_aclap.add_argument("--sr", type=int, default=SR_DEFAULT)
    p_aclap.set_defaults(func=cmd_profile_amp_clap)

    p_sclap = sub.add_parser("profile-synth-clap", help="Profile a CLAP 1.2 synthesizer cross-platform (Windows / macOS / Linux)")
    p_sclap.add_argument("--path", default=None, help="Path to .clap bundle or shared library")
    p_sclap.add_argument("--plugin-id", default=None, help="CLAP plugin ID")
    p_sclap.add_argument("--plugin-index", type=int, default=None)
    p_sclap.add_argument("--config", default=None, help="Optional synth JSON config")
    p_sclap.add_argument("--set-param", action="append", default=[], help="Optional PID=VALUE pairs before capture")
    p_sclap.add_argument("--name", default=None)
    p_sclap.add_argument("--out-dir", default="captures/synth_clap")
    p_sclap.add_argument("--n-frames", type=int, default=5)
    p_sclap.add_argument("--n-harmonics", type=int, default=64)
    p_sclap.add_argument("--sr", type=int, default=SR_DEFAULT)
    p_sclap.set_defaults(func=cmd_profile_synth_clap)

    p_fclap = sub.add_parser("profile-studio-fx-clap", help="Profile a CLAP 1.2 Studio FX plugin cross-platform (Windows / macOS / Linux)")
    p_fclap.add_argument("--path", default=None, help="Path to .clap bundle or shared library")
    p_fclap.add_argument("--plugin-id", default=None, help="CLAP plugin ID")
    p_fclap.add_argument("--plugin-index", type=int, default=0)
    p_fclap.add_argument(
        "--fx-type",
        required=True,
        choices=["chorus_flanger", "phaser", "fdn_reverb", "program_dynamics", "tape_machine", "fuzz_rectifier", "rotary_speaker"],
    )
    p_fclap.add_argument("--name", default=None, help="Optional display label for scorecard output")
    p_fclap.add_argument("--set-param", action="append", default=[], help="Optional PID=VALUE or 'Param Name=VALUE' pairs before capture")
    p_fclap.add_argument(
        "--sweep",
        action="append",
        default=[],
        help="Interactive knob sweep: 'id=SourceParam:role[:Label[:unit[:min..max]]]' (repeatable)",
    )
    p_fclap.add_argument("--sweep-steps", type=int, default=9, help="Number of knots per swept knob LUT (default 9)")
    p_fclap.add_argument("--onset", type=int, default=0)
    p_fclap.add_argument("--auto-onset", action="store_true")
    p_fclap.add_argument("--out-dir", default="captures/studio_fx_clap")
    p_fclap.add_argument("--sr", type=int, default=SR_DEFAULT)
    p_fclap.set_defaults(func=cmd_profile_studio_fx_clap)

    p_disc = sub.add_parser("discover", help="Inspect a locally installed macOS AudioUnit")
    p_disc.add_argument("--type", default="aufx", help="4-char Component Type (aufx / aumf / aumu)")
    p_disc.add_argument("--subtype", required=True, help="4-char Component SubType")
    p_disc.add_argument("--mfg", required=True, help="4-char Component Manufacturer")
    p_disc.add_argument("--sr", type=int, default=SR_DEFAULT)
    p_disc.add_argument("--probe-impulse", action="store_true")
    p_disc.add_argument("--probe-midi-note", type=int, default=None, help="Send a test MIDI note (e.g. 60) to an aumu/aumf plugin")
    p_disc.set_defaults(func=cmd_discover)

    p_stim = sub.add_parser("export-stimulus", help="Export 15s zero-leakage composite WAV for DAW/hardware re-amping")
    p_stim.add_argument("--out", required=True, help="Output 24-bit WAV path")
    p_stim.add_argument("--di-wav", default=None, help="Optional custom 48 kHz dry guitar DI WAV")
    p_stim.add_argument("--di-peak", type=float, default=0.160, help="Target DI peak (0.160 single-coil, 0.280 humbucker)")
    p_stim.add_argument("--sr", type=int, default=SR_DEFAULT)
    p_stim.set_defaults(func=cmd_export_stimulus)

    p_smidi = sub.add_parser("export-synth-midi", help="Export calibration & strictly held-out MIDI files for offline synth capture")
    p_smidi.add_argument("--out-dir", default="captures/synth_midi")
    p_smidi.add_argument("--sr", type=int, default=SR_DEFAULT)
    p_smidi.add_argument("--bpm", type=float, default=120.0)
    p_smidi.set_defaults(func=cmd_export_synth_midi)

    p_wp = sub.add_parser("profile-wav-pair", help="Profile any plugin/hardware cross-platform from an input/output WAV pair")
    p_wp.add_argument("--input-wav", required=True)
    p_wp.add_argument("--output-wav", required=True)
    p_wp.add_argument("--out-dir", default="captures/wav_pair")
    p_wp.add_argument("--name", default="WAV Pair Capture")
    p_wp.add_argument("--export-nam", action="store_true")
    p_wp.add_argument("--nam-preset", default="standard", choices=["standard", "feather", "nano"])
    p_wp.add_argument(
        "--spectral-polish",
        action="store_true",
        help="Run coupled Pareto MR-STFT spectral polish after ridge Cholesky calibration",
    )
    p_wp.set_defaults(func=cmd_profile_wav_pair)

    p_sau = sub.add_parser("profile-synth-au", help="Profile an installed macOS aumu synthesizer AudioUnit (e.g. Vital, Surge XT, Diva)")
    p_sau.add_argument("--type", default="aumu")
    p_sau.add_argument("--subtype", default=None)
    p_sau.add_argument("--mfg", default=None)
    p_sau.add_argument("--config", default=None, help="Optional synth JSON config (e.g. examples/config_vital_template.json)")
    p_sau.add_argument("--name", default=None)
    p_sau.add_argument("--out-dir", default="captures/synth_au")
    p_sau.add_argument("--n-frames", type=int, default=5)
    p_sau.add_argument("--n-harmonics", type=int, default=64)
    p_sau.add_argument("--sr", type=int, default=SR_DEFAULT)
    p_sau.set_defaults(func=cmd_profile_synth_au)

    p_demo = sub.add_parser("demo", help="Run built-in clean-room synthetic Amp + Overdrive capture & verification demo")
    p_demo.add_argument("--out-dir", default=None, help="Optional directory to write exported Rust weights & .nam")
    p_demo.set_defaults(func=cmd_demo)

    p_dfx = sub.add_parser("demo-fx", help="Run built-in synthetic Spring Reverb, BBD Delay, Harmonic Tremolo, Envelope Filter & Compressor demos")
    p_dfx.set_defaults(func=cmd_demo_fx)

    p_dsyn = sub.add_parser("demo-synth", help="Run built-in clean-room Wavetable/VA + Stereo Unison + 2-Op FM synth capture demos")
    p_dsyn.add_argument("--out-dir", default=None, help="Optional directory to write exported Pure-Rust synth weights")
    p_dsyn.set_defaults(func=cmd_demo_synth)

    p_dsfx = sub.add_parser(
        "demo-studio-fx",
        help="Run built-in v2.1 clean-room Chorus/Flanger, Phaser, Modulated FDN Reverb, Program Dynamics, Tape & Fuzz demos",
    )
    p_dsfx.add_argument("--out-dir", default=None, help="Optional directory to write exported Pure-Rust v2.1 studio FX weights")
    p_dsfx.set_defaults(func=cmd_demo_studio_fx)

    p_direv = sub.add_parser(
        "demo-interactive-reverb",
        help="Run built-in interactive Send/Return/Dry/Decay/Dampen/Pre-Delay reverb sweep + manifest export",
    )
    p_direv.add_argument("--name", default="Cleanroom Plate Reverb")
    p_direv.add_argument("--out-dir", default="captures/demo_interactive_reverb")
    p_direv.add_argument("--sweep-steps", type=int, default=9)
    p_direv.add_argument("--scaffold-dir", default=None, help="Optional directory to immediately scaffold a VST3/CLAP crate")
    p_direv.add_argument("--theme", default="vintage-rack", choices=list(AVAILABLE_THEMES))
    p_direv.add_argument("--crate-name", default=None)
    p_direv.add_argument("--dsp-crate-path", default=None)
    p_direv.add_argument("--sr", type=int, default=SR_DEFAULT)
    p_direv.set_defaults(func=cmd_demo_interactive_reverb)

    p_scaf = sub.add_parser(
        "scaffold-plugin",
        help="Generate a compilable cross-platform VST3 + CLAP plugin with custom themeable UI from capture_manifest.json",
    )
    p_scaf.add_argument("--manifest", required=True, help="Path to capture_manifest.json")
    p_scaf.add_argument("--out-dir", required=True, help="Output directory for generated Cargo plugin crate")
    p_scaf.add_argument("--theme", default="vintage-rack", choices=list(AVAILABLE_THEMES))
    p_scaf.add_argument("--crate-name", default=None, help="Optional Cargo package/bundle name override")
    p_scaf.add_argument("--dsp-crate-path", default=None, help="Optional relative path to dsp-core-rust")
    p_scaf.set_defaults(func=cmd_scaffold_plugin)

    p_auto = sub.add_parser(
        "auto-profile",
        help="Zero-config automatic device classification, active knob/switch discovery, multi-step sweep & manifest export",
    )
    p_auto.add_argument("--path", default=None, help="Path to .clap bundle or shared library")
    p_auto.add_argument("--vst3-path", default=None, help="Path to .vst3 bundle (requires optional `pedalboard` extra)")
    p_auto.add_argument("--plugin-id", default=None, help="CLAP plugin ID (searches standard CLAP paths if --path omitted)")
    p_auto.add_argument("--plugin-index", type=int, default=0)
    p_auto.add_argument("--au-type", default="aufx", help="macOS AudioUnit type (aufx / aumu / aumf) if profiling an AU")
    p_auto.add_argument("--au-subtype", default=None, help="macOS AudioUnit 4-char SubType")
    p_auto.add_argument("--au-mfg", default=None, help="macOS AudioUnit 4-char Manufacturer")
    p_auto.add_argument("--engine", default=None, help="Optional engine override (skip auto-classification)")
    p_auto.add_argument("--name", default=None, help="Display name for the captured plugin")
    p_auto.add_argument("--set-param", action="append", default=[], help="Optional PID=VALUE or 'Param Name=VALUE' pairs before capture")
    p_auto.add_argument(
        "--quality",
        default="standard",
        choices=list(QUALITY_PRESETS.keys()),
        help="Capture resolution preset: fast (5 steps/3 brackets), standard (9/5), ultra (21/9 + coupled 5x5x5 3D TMB)",
    )
    p_auto.add_argument("--sweep-steps", type=int, default=None, help="Override knots per swept knob LUT (e.g. 5, 9, 21)")
    p_auto.add_argument("--gain-brackets", type=int, default=None, help="Override nonlinear Gain/Drive brackets (e.g. 3, 5, 9)")
    p_auto.add_argument(
        "--coupled-tonestack",
        action="store_true",
        help="Capture full coupled N x N x N 3D (Bass x Mid x Treble) passive tone-stack cube on amps",
    )
    p_auto.add_argument("--tonestack-grid", type=int, default=None, help="3D tone-stack grid points per axis (default 3 or 5 in ultra)")
    p_auto.add_argument("--max-controls", type=int, default=8, help="Maximum active controls to sweep & expose (default 8)")
    p_auto.add_argument("--out-dir", default="captures/auto_profile")
    p_auto.add_argument("--scaffold-dir", default=None, help="Optional directory to immediately scaffold a VST3/CLAP crate")
    p_auto.add_argument("--theme", default="vintage-rack", choices=list(AVAILABLE_THEMES))
    p_auto.add_argument("--crate-name", default=None)
    p_auto.add_argument("--dsp-crate-path", default=None)
    p_auto.add_argument("--sr", type=int, default=SR_DEFAULT)
    p_auto.set_defaults(func=cmd_auto_profile)

    p_lvst = sub.add_parser("list-vst3s", help="List installed VST3 plugins across standard OS paths")
    p_lvst.add_argument("--dir", default=None, help="Optional extra directory to scan")
    p_lvst.set_defaults(func=cmd_list_vst3s)

    p_dauto = sub.add_parser(
        "demo-auto-profile",
        help="Run zero-config auto-profile demo across built-in Tube Amp, Overdrive Pedal, Delay, Reverb & Synth",
    )
    p_dauto.add_argument("--target", default="all", choices=["all", "amp", "pedal", "delay", "reverb", "synth"])
    p_dauto.add_argument("--out-dir", default="captures/demo_auto_profile")
    p_dauto.add_argument("--scaffold-dir", default=None, help="Optional root dir to scaffold VST3/CLAP plugins for each target")
    p_dauto.add_argument("--quality", default="standard", choices=list(QUALITY_PRESETS.keys()))
    p_dauto.add_argument("--sweep-steps", type=int, default=None)
    p_dauto.add_argument("--gain-brackets", type=int, default=None)
    p_dauto.add_argument("--coupled-tonestack", action="store_true")
    p_dauto.add_argument("--tonestack-grid", type=int, default=None)
    p_dauto.add_argument("--sr", type=int, default=SR_DEFAULT)
    p_dauto.set_defaults(func=cmd_demo_auto_profile)

    p_psfx = sub.add_parser(
        "profile-studio-fx-au",
        help="Profile an installed macOS aufx AudioUnit with one of the v2.1 Studio FX engines",
    )
    p_psfx.add_argument("--type", default="aufx")
    p_psfx.add_argument("--subtype", required=True)
    p_psfx.add_argument("--mfg", required=True)
    p_psfx.add_argument(
        "--fx-type",
        required=True,
        choices=["chorus_flanger", "phaser", "fdn_reverb", "program_dynamics", "tape_machine", "fuzz_rectifier", "rotary_speaker"],
    )
    p_psfx.add_argument("--name", default=None, help="Optional display label for scorecard output")
    p_psfx.add_argument("--set-param", action="append", default=[], help="Optional PID=VALUE or 'Param Name=VALUE' pairs before capture")
    p_psfx.add_argument(
        "--sweep",
        action="append",
        default=[],
        help="Interactive knob sweep: 'id=SourceParam:role[:Label[:unit[:min..max]]]' (repeatable)",
    )
    p_psfx.add_argument("--sweep-steps", type=int, default=9, help="Number of knots per swept knob LUT (default 9)")
    p_psfx.add_argument("--onset", type=int, default=0)
    p_psfx.add_argument("--auto-onset", action="store_true")
    p_psfx.add_argument("--out-dir", default="captures/studio_fx_au")
    p_psfx.add_argument("--sr", type=int, default=SR_DEFAULT)
    p_psfx.set_defaults(func=cmd_profile_studio_fx_au)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
