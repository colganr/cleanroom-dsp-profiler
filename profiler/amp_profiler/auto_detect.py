"""
Automatic Black-Box Device Classifier & Acoustic Control Discovery (`v2.5`).

Understands WHAT type of audio device is being captured (tube amplifier, overdrive pedal,
reverb, delay, chorus/flanger, phaser, tremolo, compressor, envelope filter, tape machine,
fuzz/octave, or polyphonic synthesizer) and WHICH knobs/switches are acoustically active
and what each one physically does -- purely through clean-room black-box audio/MIDI probes
and host parameter metadata.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any
import numpy as np

from .backends.base import MidiEvent, ParamInfo, TargetBackend
from .studio_fx_profiler import SR_DEFAULT, _one_pole_split, _schroeder_t60

# Parameters that control host/UI/mode state rather than playable tone/FX knobs
_SKIP_PARAM_TOKENS: tuple[str, ...] = (
    "bypass",
    "enable",
    "active",
    "power",
    "mute",
    "solo",
    "midi",
    "channel",
    "polyphon",
    "voice limit",
    "oversampl",
    "quality",
    "ui ",
    "gui",
    "zoom",
    "scale",
    "theme",
    "preset",
    "program",
    "bank",
    "tuning",
    "mpe",
    "pitch bend range",
    "pitchbend",
    "fx type",
    "algorithm",
    "topology",
    "filter on",
    "mode select",
    "routing",
    "slot ",
    "macro",
    "tuner",
    "tempo",
    "bpm",
    "amp_model",
    "cab_model",
    "cab_and_mic",
    "cabinet",
    "speaker",
    "control_",
    "boost_type",
    "amp_mod",
    "input_routing",
    "machine",
    "tape_type",
    "path_select",
    "emphasis_eq",
)


@dataclass
class DeviceDetectionResult:
    """Result of black-box acoustic + metadata device classification."""

    engine: str
    device_family: str
    confidence: float
    onset_samples: int
    acoustic_evidence: dict[str, Any] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DiscoveredControl:
    """An acoustically verified interactive knob or switch on the target plugin."""

    pid: int
    source_name: str
    control_id: str
    label: str
    control_kind: str  # "knob" or "toggle"
    role: str
    unit: str
    display_min: float
    display_max: float
    source_min: float
    source_max: float
    default_norm: float
    target_field: str | None = None
    acoustic_impact: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clean_label_and_id(raw_name: str) -> tuple[str, str]:
    s = raw_name.strip()
    # Strip prefixes like `early_level: Wet Level` or `A Osc 1: Shape`
    if ":" in s:
        s = s.split(":", 1)[1].strip() or s
    label = s[:28].strip()
    cid = "".join(ch.lower() if ch.isalnum() else "_" for ch in label)
    while "__" in cid:
        cid = cid.replace("__", "_")
    cid = cid.strip("_") or "param"
    return label, cid


def _infer_unit(name_l: str, role: str, lo: float, hi: float) -> str:
    if role == "pre_switch" or (abs(hi - lo - 1.0) < 1e-4 and ("switch" in name_l or "boost" in name_l)):
        return ""
    if "hz" in name_l or "freq" in name_l or "cutoff" in name_l or "damp" in name_l or "high cut" in name_l or "low cut" in name_l:
        return "Hz"
    if "ms" in name_l or "predelay" in name_l or "pre-delay" in name_l or "pre delay" in name_l or ("delay" in name_l and hi >= 10.0) or "attack" in name_l or "release" in name_l:
        return "ms" if hi >= 5.0 else "s"
    if "db" in name_l or "thresh" in name_l or "makeup" in name_l or "headroom" in name_l:
        return "dB"
    if "ratio" in name_l and "saturat" not in name_l:
        return ":1"
    if "decay" in name_l and hi <= 30.0:
        return "s"
    if "rate" in name_l or "speed" in name_l:
        return "Hz" if hi <= 25.0 else "%"
    if "cent" in name_l or "detune" in name_l:
        return "ct"
    return "%"


def _spectral_centroid_hz(sig: np.ndarray, sr: int) -> float:
    x = np.asarray(sig, dtype=np.float64)
    n = min(len(x), 4096)
    if n < 64:
        return 1000.0
    mag = np.abs(np.fft.rfft(x[:n] * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
    s = float(np.sum(mag)) + 1e-18
    return float(np.sum(freqs * mag) / s)


def _measure_sine_thd_pct(sig: np.ndarray, f0_hz: float, sr: int) -> float:
    x = np.asarray(sig, dtype=np.float64)
    n = min(len(x), 8192)
    if n < 512:
        return 0.0
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(x[:n] * win)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))

    def band_e(f_hz: float) -> float:
        idx = int(np.argmin(np.abs(freqs - f_hz)))
        lo = max(1, idx - 2)
        hi = min(len(spec), idx + 3)
        return float(np.sum(spec[lo:hi]))

    e1 = band_e(f0_hz) + 1e-18
    eh = sum(band_e(k * f0_hz) for k in (2, 3, 4, 5, 6) if k * f0_hz < sr * 0.45)
    return float(math.sqrt(eh / e1) * 100.0)


def detect_device_type(
    backend: TargetBackend,
    metadata: dict[str, Any] | None = None,
    sr: int = SR_DEFAULT,
) -> DeviceDetectionResult:
    """
    Classifies any black-box audio plugin or synthetic backend into its clean-room DSP engine
    using acoustic probes (MIDI, stereo impulse/tail/echo sparsity, small-vs-large THD & compression,
    spectral centroid shift, dual-tone AM/FM modulation) fused with host metadata.
    """
    meta = metadata or {}
    features = [str(f).lower() for f in (meta.get("features") or [])]
    plugin_name_l = str(meta.get("name") or "").lower()
    params = backend.list_parameters()
    param_names_l = " ".join(p.name.lower() for p in params)
    audio_in_ports = int(meta.get("audio_in_ports", 0 if (backend.supports_midi and not hasattr(backend, "onset_latency")) else 1))

    reasons: list[str] = []
    evidence: dict[str, Any] = {
        "supports_midi": bool(backend.supports_midi),
        "parameter_count": len(params),
    }

    # -------------------------------------------------------------------------
    # Probe 0: MIDI Instrument / Synthesizer Check
    # -------------------------------------------------------------------------
    is_synth = False
    if backend.supports_midi:
        backend.settle(full=True)
        ev = [MidiEvent.note_on(256, 60, 110), MidiEvent.note_off(256 + int(0.35 * sr), 60)]
        yl_m, yr_m = backend.render_midi_stereo(ev, int(0.60 * sr))
        midi_pk = max(float(np.max(np.abs(yl_m))), float(np.max(np.abs(yr_m))))
        if midi_pk <= 1e-3:
            # Wake up instruments (e.g. tonewheel organs) whose Swell/Expression pedal (CC11/CC7) defaults to 0
            ev_wake = [
                MidiEvent.cc(16, 7, 127),
                MidiEvent.cc(32, 11, 127),
                MidiEvent.note_on(256, 60, 110),
                MidiEvent.note_off(256 + int(0.35 * sr), 60),
            ]
            yl_m, yr_m = backend.render_midi_stereo(ev_wake, int(0.60 * sr))
            midi_pk = max(float(np.max(np.abs(yl_m))), float(np.max(np.abs(yr_m))))
            if midi_pk > 1e-3:
                evidence["midi_expression_wakeup"] = True
        evidence["midi_note60_peak"] = round(midi_pk, 5)
        if midi_pk > 1e-3:
            is_synth = True
            reasons.append(
                f"MIDI note C4 with zero audio input produced peak={midi_pk:.4f} (instrument/synth)"
            )

    if is_synth:
        return DeviceDetectionResult(
            engine="synth",
            device_family="Polyphonic Synthesizer / Virtual Instrument",
            confidence=0.98,
            onset_samples=0,
            acoustic_evidence=evidence,
            reasons=reasons,
        )

    # -------------------------------------------------------------------------
    # Probe 1: Stereo Impulse, Onset Latency, Tail Length & Echo Sparsity
    # -------------------------------------------------------------------------
    backend.settle(full=True)
    probed_onset, imp_pk = backend.probe_onset_latency()
    reported_pdc = int(getattr(backend, "latency_samples", 0) or 0)
    pre_compensated = int(getattr(backend, "onset_samples", 0) or 0)
    eff_expected_pdc = 0 if pre_compensated > 0 else reported_pdc
    # Guard 100%-wet delay/reverb plugins (even when reported_pdc > 0!) against mistaking pre-delay for PDC
    onset = eff_expected_pdc if (probed_onset > eff_expected_pdc + 128) else int(probed_onset)
    evidence["probed_onset_samples"] = int(probed_onset)
    evidence["reported_pdc_samples"] = reported_pdc

    pre = 256
    n_imp = pre + onset + int(sr * 1.4)
    imp = np.zeros(n_imp, dtype=np.float32)
    imp[pre] = 0.25
    backend.settle(full=True)
    yl_i, yr_i = backend.render_stereo(imp, imp)
    s0 = pre + onset
    ir_l = yl_i[s0:].astype(np.float64) / 0.25
    ir_r = yr_i[s0:].astype(np.float64) / 0.25

    e_ir = ir_l ** 2 + ir_r ** 2
    tot_e = float(np.sum(e_ir)) + 1e-18
    cum_e = np.cumsum(e_ir) / tot_e
    idx_995 = int(np.searchsorted(cum_e, 0.995))
    tail_ms = float(idx_995) * 1000.0 / float(sr)

    # Measure wet-tail (> 15 ms, excluding dry spike at t=0) separately so an 80% dry / 20% wet
    # reverb still reveals its full multi-second diffuse decay tail cleanly!
    tail_off = int(0.015 * sr)
    wet_e_arr = e_ir[tail_off:]
    wet_e_sum = float(np.sum(wet_e_arr))
    tail_energy_ratio = wet_e_sum / tot_e
    if wet_e_sum > 1e-10 and len(wet_e_arr) > 64:
        wet_cum = np.cumsum(wet_e_arr) / (wet_e_sum + 1e-18)
        wet_tail_ms = float(int(np.searchsorted(wet_cum, 0.98)) + tail_off) * 1000.0 / float(sr)
        wet_t60_s, _ = _schroeder_t60(ir_l[tail_off:], float(sr))
    else:
        wet_tail_ms = 0.0
        wet_t60_s = 0.0

    # Stereo decorrelation measured on wet tail (or full IR if short)
    if wet_e_sum > 1e-10:
        w_l, w_r = ir_l[tail_off:], ir_r[tail_off:]
        stereo_diff = float(np.linalg.norm(w_l - w_r) / (np.linalg.norm(w_l) + np.linalg.norm(w_r) + 1e-12))
    else:
        stereo_diff = float(np.linalg.norm(ir_l - ir_r) / (np.linalg.norm(ir_l) + np.linalg.norm(ir_r) + 1e-12))

    # Measure echo sparsity & temporal density in tail (> 15 ms) to separate sparse Delay vs diffuse Reverb
    tail_seg = np.abs(ir_l[tail_off:]) + np.abs(ir_r[tail_off:])
    tail_rms = math.sqrt(float(np.mean(tail_seg ** 2)) + 1e-18)
    tail_pk = float(np.max(tail_seg)) if len(tail_seg) > 0 else 0.0
    crest_tail = tail_pk / max(tail_rms, 1e-12)
    tail_density = float(np.mean(tail_seg > max(tail_pk * 0.03, 1e-7))) if len(tail_seg) > 0 and tail_pk > 1e-7 else 0.0

    # Check if there is a clear discrete echo peak >= 20 ms
    echo_period_ms = 0.0
    if tail_energy_ratio > 0.002 and len(tail_seg) > int(0.05 * sr):
        pk_idx = int(np.argmax(tail_seg))
        echo_period_ms = float(pk_idx + tail_off) * 1000.0 / float(sr)

    evidence.update(
        {
            "tail_995_ms": round(tail_ms, 1),
            "wet_tail_98_ms": round(wet_tail_ms, 1),
            "wet_t60_s": round(wet_t60_s, 3),
            "tail_energy_ratio": round(tail_energy_ratio, 5),
            "tail_crest_factor": round(crest_tail, 2),
            "tail_density": round(tail_density, 4),
            "stereo_decorrelation": round(stereo_diff, 4),
            "first_echo_peak_ms": round(echo_period_ms, 1),
        }
    )

    # -------------------------------------------------------------------------
    # Probe 2: Nonlinear THD, Broadband Compression, Gate & Spectral Shift
    # -------------------------------------------------------------------------
    n_s = int(sr * 0.45) + onset
    ts = np.arange(n_s, dtype=np.float64) / float(sr)
    s_lo = (0.015 * np.sin(2.0 * math.pi * 440.0 * ts)).astype(np.float32)
    s_hi = (0.25 * np.sin(2.0 * math.pi * 440.0 * ts)).astype(np.float32)
    s_tiny = (1.5e-4 * np.sin(2.0 * math.pi * 440.0 * ts)).astype(np.float32)

    backend.settle(full=False)
    y_lo, _ = backend.render_stereo(s_lo, s_lo)
    backend.settle(full=False)
    y_hi, _ = backend.render_stereo(s_hi, s_hi)
    backend.settle(full=False)
    y_tiny, _ = backend.render_stereo(s_tiny, s_tiny)

    sl_st = slice(onset + int(0.15 * sr), onset + int(0.40 * sr))
    rms_lo = math.sqrt(float(np.mean(y_lo[sl_st].astype(np.float64) ** 2)) + 1e-18) / 0.015
    rms_hi = math.sqrt(float(np.mean(y_hi[sl_st].astype(np.float64) ** 2)) + 1e-18) / 0.25
    rms_tiny = math.sqrt(float(np.mean(y_tiny[sl_st].astype(np.float64) ** 2)) + 1e-18) / 1.5e-4

    comp_db = float(20.0 * math.log10(max(rms_hi, 1e-12) / max(rms_lo, 1e-12)))
    thd_pct = _measure_sine_thd_pct(y_hi[sl_st], 440.0, sr)
    gate_ratio = rms_tiny / max(rms_lo, 1e-12)

    # High-frequency (8 kHz) dynamics probe catches Dolby-A / split-band HF exciters & de-essers
    # that leave 440 Hz untouched while strongly compressing >3 kHz!
    # Use 8 kHz quadrature lock-in (not broadband RMS) + full settle on long tails so residual
    # 440 Hz reverb tails never masquerade as 8 kHz compression on dark LTI plates/chambers.
    s8_lo = (0.015 * np.sin(2.0 * math.pi * 8000.0 * ts)).astype(np.float32)
    s8_hi = (0.25 * np.sin(2.0 * math.pi * 8000.0 * ts)).astype(np.float32)
    need_full_settle = max(tail_ms, wet_tail_ms) >= 140.0
    backend.settle(full=need_full_settle)
    y8_lo, _ = backend.render_stereo(s8_lo, s8_lo)
    backend.settle(full=need_full_settle)
    y8_hi, _ = backend.render_stereo(s8_hi, s8_hi)
    t_eval = ts[sl_st]
    c8 = np.cos(2.0 * math.pi * 8000.0 * t_eval)
    s8 = np.sin(2.0 * math.pi * 8000.0 * t_eval)
    y8l = y8_lo[sl_st].astype(np.float64)
    y8h = y8_hi[sl_st].astype(np.float64)
    rms8_lo = math.hypot(2.0 * float(np.mean(y8l * c8)), 2.0 * float(np.mean(y8l * s8))) / 0.015
    rms8_hi = math.hypot(2.0 * float(np.mean(y8h * c8)), 2.0 * float(np.mean(y8h * s8))) / 0.25
    comp_8k_db = float(20.0 * math.log10(max(rms8_hi, 1e-12) / max(rms8_lo, 1e-12)))

    # Broadband noise burst at low vs high level to detect envelope filter / auto-wah
    rng = np.random.default_rng(4201)
    noise_base = rng.standard_normal(int(sr * 0.35) + onset).astype(np.float32)
    noise_base /= max(float(np.max(np.abs(noise_base))), 1e-6)
    backend.settle(full=False)
    yn_lo, _ = backend.render_stereo(noise_base * 0.015, noise_base * 0.015)
    backend.settle(full=False)
    yn_hi, _ = backend.render_stereo(noise_base * 0.25, noise_base * 0.25)
    sl_n = slice(onset + int(0.10 * sr), onset + int(0.32 * sr))
    centroid_shift_hz = _spectral_centroid_hz(yn_hi[sl_n], sr) - _spectral_centroid_hz(yn_lo[sl_n], sr)

    evidence.update(
        {
            "thd_440hz_pct": round(thd_pct, 2),
            "gain_comp_db": round(comp_db, 2),
            "gain_comp_8khz_db": round(comp_8k_db, 2),
            "sub_threshold_gate_ratio": round(gate_ratio, 4),
            "centroid_shift_hz": round(centroid_shift_hz, 1),
        }
    )

    # -------------------------------------------------------------------------
    # Probe 3: Time-Varying AM / FM Modulation Probe (1.0s @ 1000 Hz)
    # -------------------------------------------------------------------------
    n_m = int(sr * 1.1) + onset
    tm = np.arange(n_m, dtype=np.float64) / float(sr)
    car = (0.12 * np.cos(2.0 * math.pi * 1000.0 * tm)).astype(np.float32)
    backend.settle(full=False)
    ym_l, _ = backend.render_stereo(car, car)
    ym_seg = ym_l[onset + int(0.15 * sr) : onset + int(1.05 * sr)].astype(np.float64)
    tm_seg = tm[: len(ym_seg)]
    z_m = ym_seg * np.exp(-1j * 2.0 * math.pi * 1000.0 * tm_seg)
    win_m = max(int(sr / 200), 32)
    z_lp = np.convolve(z_m, np.ones(win_m) / float(win_m), mode="valid")
    env_m = np.abs(z_lp)
    am_depth = float((np.percentile(env_m, 95) - np.percentile(env_m, 5)) / (np.mean(env_m) + 1e-12))
    phi_m = np.unwrap(np.angle(z_lp))
    phi_detr = phi_m - np.linspace(phi_m[0], phi_m[-1], len(phi_m))
    fm_swing_samples = float(np.ptp(phi_detr) / (2.0 * math.pi * 1000.0) * float(sr))

    evidence.update(
        {
            "am_mod_depth": round(am_depth, 4),
            "fm_delay_swing_samples": round(fm_swing_samples, 2),
        }
    )

    # -------------------------------------------------------------------------
    # Classification Decision (Acoustic Evidence First, Metadata Tiebreakers)
    # -------------------------------------------------------------------------
    non_bypass_names = " ".join(p.name.lower() for p in params if "bypass" not in p.name.lower())
    amp_eq_hits = sum(1 for k in ("bass", "middle", "mid", "treble", "presence", "master", "bright") if k in non_bypass_names)
    has_delay_cues = any(k in non_bypass_names for k in ("echo", "delay", "feedback"))
    has_amp_rig_cues = (
        "guitar amp" in features
        or "amp" in plugin_name_l
        or "guitar" in plugin_name_l
        or any(k in non_bypass_names for k in ("cab_and_mic", "amp_power", "amp_output", "cabinet", "speaker"))
    )
    is_heavy_nonlinear_rig = thd_pct >= 10.0 and comp_db <= -5.0
    is_multi_fx = "multi-effects" in features or ("delay" in features and "reverb" in features)
    # Amps / distortion rigs with a built-in room IR, spring reverb, or post-FX reverb still carry
    # strong nonlinear saturation + low/moderate wet tail energy (<30%) and must not be routed to
    # a strictly linear reverb engine.
    is_amp_with_subtle_reverb = (
        (
            has_amp_rig_cues
            or is_heavy_nonlinear_rig
            or (amp_eq_hits >= 3 and not has_delay_cues and "reverb" not in plugin_name_l and "delay" not in plugin_name_l and "echo" not in plugin_name_l)
        )
        and (tail_energy_ratio < 0.30 or (is_heavy_nonlinear_rig and tail_energy_ratio < 0.55))
        and (thd_pct >= 1.5 or abs(comp_db) >= 0.8 or "guitar amp" in features or "distortion" in features)
    )

    # 1. Long-tail Reverb vs Delay (uses wet-only tail length so high-dry reverbs still trigger!)
    eff_tail_ms = max(tail_ms, wet_tail_ms)
    if eff_tail_ms >= 140.0 and tail_energy_ratio > 0.002 and not is_amp_with_subtle_reverb:
        is_delay_hint = (
            (not is_multi_fx and "delay" in features)
            or "delay" in plugin_name_l
            or "echo" in plugin_name_l
            or ("delay" in param_names_l and "feedback" in param_names_l and "decay" not in param_names_l)
            or ("feedback" in param_names_l and "decay" not in param_names_l and "dampen" not in param_names_l)
        )
        is_reverb_hint = (
            (not is_multi_fx and "reverb" in features)
            or "reverb" in plugin_name_l
            or "plate" in plugin_name_l
            or "hall" in plugin_name_l
            or "spring" in plugin_name_l
            or ("decay" in param_names_l and ("damp" in param_names_l or "predelay" in param_names_l or "pre-delay" in param_names_l))
        )
        # Sparse high-crest echo spikes (density < 4%, crest > 11) are physically discrete delays
        # even inside multi-effects plugins that list both `delay` and `reverb` in host features.
        if tail_density < 0.04 and stereo_diff < 0.15 and crest_tail > 11.0 and echo_period_ms >= 20.0 and (
            is_delay_hint or not is_reverb_hint
        ):
            reasons.append(f"Sparse discrete echo tail ({eff_tail_ms:.0f} ms, density={tail_density:.3f}, crest={crest_tail:.1f}, echo={echo_period_ms:.0f} ms)")
            return DeviceDetectionResult("delay_bbd", "Analog BBD / Digital Delay", 0.93, onset, evidence, reasons)
        if is_delay_hint and not is_reverb_hint:
            reasons.append(f"Long sparse echo tail ({eff_tail_ms:.0f} ms, density={tail_density:.3f}, echo={echo_period_ms:.0f} ms)")
            return DeviceDetectionResult("delay_bbd", "Analog BBD / Digital Delay", 0.94, onset, evidence, reasons)
        # Residual-free LTI superposition test: separate strictly LTI physical rooms / echo chambers
        # (`stereo_conv_reverb`, 99.9%+ exact convolution) from modulated/nonlinear algorithmic reverbs (`fdn_reverb`).
        n_sup = pre + onset + int(sr * 0.85)
        t_gap = int(sr * 0.37)
        imp_double = np.zeros(n_sup, dtype=np.float32)
        imp_double[pre] = 0.25
        imp_double[pre + t_gap] = 0.25
        backend.settle(full=True)
        yd_l, yd_r = backend.render_stereo(imp_double, imp_double)
        # Subtract single-impulse tail y1[s0+t_gap:] from double-impulse y2[s0+t_gap:] and compare to y1[s0:]
        n_cmp = min(len(ir_l) - t_gap, len(yd_l) - (s0 + t_gap), int(sr * 0.45))
        sup_err_db = 0.0
        if n_cmp > 256:
            y1_l = ir_l[:n_cmp] * 0.25
            y1_r = ir_r[:n_cmp] * 0.25
            y1_tail_l = ir_l[t_gap : t_gap + n_cmp] * 0.25
            y1_tail_r = ir_r[t_gap : t_gap + n_cmp] * 0.25
            y2_diff_l = yd_l[s0 + t_gap : s0 + t_gap + n_cmp].astype(np.float64) - y1_tail_l
            y2_diff_r = yd_r[s0 + t_gap : s0 + t_gap + n_cmp].astype(np.float64) - y1_tail_r
            num_s = float(np.sum((y2_diff_l - y1_l) ** 2 + (y2_diff_r - y1_r) ** 2))
            den_s = float(np.sum(y1_l ** 2 + y1_r ** 2)) + 1e-18
            sup_err_db = 10.0 * math.log10(num_s / den_s + 1e-12)
        evidence["lti_superposition_err_db"] = round(sup_err_db, 1)

        if sup_err_db < -30.0 and thd_pct < 1.5 and abs(comp_db) < 1.0 and abs(comp_8k_db) < 1.2:
            reasons.append(
                f"Strictly LTI physical room / plate / chamber tail (superposition={sup_err_db:.1f} dB, "
                f"wet_tail={wet_tail_ms:.0f} ms, T60={wet_t60_s:.2f}s, stereo_diff={stereo_diff:.2f})"
            )
            return DeviceDetectionResult(
                "stereo_conv_reverb",
                "True-Stereo 2x2 Physical Room / Echo Chamber",
                0.96,
                onset,
                evidence,
                reasons,
            )

        reasons.append(f"Dense diffuse tail (wet_tail={wet_tail_ms:.0f} ms, T60={wet_t60_s:.2f}s, density={tail_density:.3f}, stereo_diff={stereo_diff:.2f})")
        return DeviceDetectionResult("fdn_reverb", "Stereo Algorithmic / Plate Reverb", 0.95, onset, evidence, reasons)

    # 2. Envelope Filter / Auto-Wah
    if ("wah" in plugin_name_l or "envelope" in plugin_name_l) or (
        abs(centroid_shift_hz) > 350.0 and thd_pct < 6.0 and tail_ms < 120.0
    ):
        reasons.append(f"Level-driven spectral centroid shift ({centroid_shift_hz:+.0f} Hz) with low THD ({thd_pct:.1f}%)")
        return DeviceDetectionResult("envelope_filter", "Envelope Filter / Auto-Wah", 0.88, onset, evidence, reasons)

    # 3. Time-Varying Modulation (Dual-Rotor Rotary Speaker, Tremolo, Phaser, Chorus/Flanger)
    has_rotary_cues = (
        "rotary" in plugin_name_l
        or "leslie" in plugin_name_l
        or (not is_multi_fx and "rotary speaker" in features)
        or ("horn" in non_bypass_names and ("drum" in non_bypass_names or "rotor" in non_bypass_names))
        or ("doppler" in non_bypass_names and ("horn" in non_bypass_names or "rotor" in non_bypass_names or "speaker" in non_bypass_names))
    )
    if has_rotary_cues:
        reasons.append(f"Dual-rotor rotary speaker signature (am={am_depth:.2f}, fm_swing={fm_swing_samples:.1f}s)")
        return DeviceDetectionResult("rotary_speaker", "Dual-Rotor Leslie Rotary Speaker", 0.94, onset, evidence, reasons)

    if (
        am_depth >= 0.16
        and fm_swing_samples >= 3.5
        and "chorus" not in plugin_name_l
        and "flanger" not in plugin_name_l
        and "phaser" not in plugin_name_l
        and "vibe" not in plugin_name_l
        and "tape" not in plugin_name_l
        and "tremolo" not in plugin_name_l
    ):
        # Pure acoustic dual-rotor test: probe 220 Hz (drum) + 2600 Hz (horn) for independent rotor rates
        from .rotary_profiler import _demod_band_rotor

        n_rot = int(sr * 2.4) + onset
        tr = np.arange(n_rot, dtype=np.float64) / float(sr)
        rot_car = (0.06 * (np.cos(2.0 * math.pi * 220.0 * tr) + np.cos(2.0 * math.pi * 2600.0 * tr))).astype(np.float32)
        backend.settle(full=True)
        yr_l, yr_r = backend.render_stereo(rot_car, rot_car)
        if onset > 0:
            yr_l, yr_r = yr_l[onset:], yr_r[onset:]
            tr_al = tr[: len(yr_l)]
        else:
            tr_al = tr
        d_info = _demod_band_rotor(yr_l, yr_r, tr_al, 220.0, 0.06, sr)
        h_info = _demod_band_rotor(yr_l, yr_r, tr_al, 2600.0, 0.06, sr)
        evidence["rotary_drum_rate_hz"] = round(d_info["rate_hz"], 3)
        evidence["rotary_horn_rate_hz"] = round(h_info["rate_hz"], 3)
        rate_ratio = h_info["rate_hz"] / max(d_info["rate_hz"], 0.05)
        if (
            abs(h_info["rate_hz"] - d_info["rate_hz"]) >= 0.20
            and 0.38 <= rate_ratio <= 2.60
            and h_info["am_depth"] >= 0.12
            and d_info["am_depth"] >= 0.08
        ):
            reasons.append(
                f"Dual-rotor acoustic AM+FM split (horn={h_info['rate_hz']:.2f} Hz, drum={d_info['rate_hz']:.2f} Hz)"
            )
            return DeviceDetectionResult("rotary_speaker", "Dual-Rotor Leslie Rotary Speaker", 0.93, onset, evidence, reasons)

    if "tremolo" in features or "tremolo" in plugin_name_l or (am_depth > 0.25 and fm_swing_samples < 3.0 and thd_pct < 8.0):
        reasons.append(f"Periodic AM modulation (depth={am_depth:.2f}, fm_swing={fm_swing_samples:.1f}s)")
        return DeviceDetectionResult("harmonic_trem", "Harmonic / Optical Tremolo", 0.90, onset, evidence, reasons)

    if "phaser" in features or "phaser" in plugin_name_l or "vibe" in plugin_name_l:
        reasons.append(f"Phaser/Uni-Vibe modulation signature (am={am_depth:.2f}, fm={fm_swing_samples:.1f}s)")
        return DeviceDetectionResult("phaser", "Multi-Stage Analog Phaser / Uni-Vibe", 0.92, onset, evidence, reasons)

    if (
        "chorus" in features
        or "flanger" in features
        or "chorus" in plugin_name_l
        or "flanger" in plugin_name_l
        or (fm_swing_samples >= 4.0 and thd_pct < 8.0 and "tape" not in plugin_name_l)
    ):
        reasons.append(f"Periodic delay-line FM modulation (swing={fm_swing_samples:.1f} samples)")
        return DeviceDetectionResult("chorus_flanger", "Stereo BBD Chorus / Flanger", 0.91, onset, evidence, reasons)

    # 4. Dynamics / Compressor / Limiter / Split-Band HF Exciter (Dolby-A / Air / De-Esser)
    has_comp_param_cues = (
        not has_amp_rig_cues
        and thd_pct < 5.0
        and tail_ms < 45.0
        and (
            "peak_reduction" in non_bypass_names
            or "threshold" in non_bypass_names
            or "ratio" in non_bypass_names
            or ("attack" in non_bypass_names and "release" in non_bypass_names and "gate" not in non_bypass_names)
        )
        and (comp_db < -0.5 or comp_8k_db < -1.0)
    )
    if (
        "compressor" in features
        or "limiter" in features
        or "compressor" in plugin_name_l
        or "limiter" in plugin_name_l
        or has_comp_param_cues
        or (comp_db < -2.2 and thd_pct < 3.5 and "drive" not in param_names_l and "gain" not in plugin_name_l)
        or (comp_8k_db < -3.0 and thd_pct < 3.5 and "drive" not in param_names_l)
    ):
        reasons.append(
            f"Dynamic gain reduction (440Hz={comp_db:+.2f} dB, 8kHz={comp_8k_db:+.2f} dB) with clean waveform (THD={thd_pct:.2f}%)"
        )
        return DeviceDetectionResult("program_dynamics", "Program-Dependent Studio Compressor / Limiter", 0.92, onset, evidence, reasons)

    # 4b. Clean Linear Short Stereo Slapback/Acoustic Delay vs Console / Parametric Biquad EQ
    if (
        tail_ms < 45.0
        and thd_pct < 0.6
        and abs(comp_db) < 0.8
        and abs(comp_8k_db) < 1.0
        and am_depth < 0.12
        and fm_swing_samples < 2.0
    ):
        # Short strictly-LTI mechanical / slapback delays (10..45 ms, e.g. dual acoustic tubes)
        # carry discrete delayed echoes and/or strong L/R stereo decorrelation that minimum-phase
        # biquads cannot represent; route them to exact zero-latency 2x2 StereoConvReverbEngine.
        if tail_ms >= 8.0 and tail_energy_ratio >= 0.02 and (
            stereo_diff >= 0.10 or (echo_period_ms >= 8.0 and crest_tail >= 35.0)
        ):
            reasons.append(
                f"Short LTI stereo slapback/mechanical delay (tail={tail_ms:.1f} ms, echo={echo_period_ms:.1f} ms, stereo_diff={stereo_diff:.2f})"
            )
            return DeviceDetectionResult(
                "stereo_conv_reverb",
                "True-Stereo 2x2 Short Delay / Acoustic Chamber",
                0.95,
                onset,
                evidence,
                reasons,
            )
        n_eq = min(len(ir_l), 2048)
        H_eq = np.abs(np.fft.rfft(ir_l[:n_eq], 4096))
        f_eq = np.fft.rfftfreq(4096, d=1.0 / float(sr))
        m_eq = (f_eq >= 45.0) & (f_eq <= min(16_000.0, float(sr) * 0.42))
        if np.any(m_eq):
            eq_db = 20.0 * np.log10(np.maximum(H_eq[m_eq], 1e-7))
            spec_span_db = float(np.percentile(eq_db, 95) - np.percentile(eq_db, 5))
            evidence["eq_spectral_span_db"] = round(spec_span_db, 2)
            if spec_span_db >= 1.2 or "eq" in features or "equalizer" in features or "eq" in plugin_name_l:
                reasons.append(
                    f"Clean linear EQ shaping (spectral_span={spec_span_db:.1f} dB, THD={thd_pct:.2f}%, tail={tail_ms:.1f} ms)"
                )
                return DeviceDetectionResult("console_eq", "Console / Parametric Biquad EQ", 0.93, onset, evidence, reasons)

    # 5. Nonlinear Saturation / Drive Family: Tape vs Fuzz vs Tube Amp vs Overdrive Pedal
    tape_cues = any(k in plugin_name_l or k in param_names_l for k in ("tape", "hysteresis", "wow", "flutter", "ips", "chew"))
    is_subtle_analog_color = (
        0.4 <= thd_pct < 3.0
        and abs(comp_db) < 1.5
        and tail_ms < 45.0
        and not has_amp_rig_cues
        and amp_eq_hits < 2
    )
    if tape_cues or is_subtle_analog_color:
        reasons.append(f"Magnetic tape / subtle analog saturation signature (THD={thd_pct:.1f}%, fm_swing={fm_swing_samples:.1f}s)")
        return DeviceDetectionResult("tape_machine", "Analog Magnetic Tape Machine", 0.94, onset, evidence, reasons)

    fuzz_cues = (
        "fuzz" in plugin_name_l
        or "octav" in plugin_name_l
        or (
            gate_ratio < 0.15
            and thd_pct > 5.0
            and "guitar amp" not in features
            and amp_eq_hits < 4
        )
    )
    if fuzz_cues:
        reasons.append(f"Bias-starve / gated fuzz signature (THD={thd_pct:.1f}%, gate_ratio={gate_ratio:.3f})")
        return DeviceDetectionResult("fuzz_rectifier", "Sputter Fuzz / Octave Pedal", 0.90, onset, evidence, reasons)

    # Distinguish Multi-Band Tube Amplifier (+ optional Cab IR) vs Compact Overdrive Pedal.
    # A 14 Hz DC-blocking cap in a 3-knob overdrive pedal can yield ~16 ms `tail_995_ms`, so only
    # promote unnamed nonlinear devices on cabinet tail length when `tail_ms >= 20 ms` and not a
    # compact drive/tone/level overdrive pedal.
    is_compact_od_pedal = (
        not has_amp_rig_cues
        and amp_eq_hits == 0
        and len(params) <= 4
        and ("drive" in param_names_l or "overdrive" in plugin_name_l or "distortion" in plugin_name_l)
    )
    if (
        has_amp_rig_cues
        or amp_eq_hits >= 3
        or (thd_pct > 1.5 and tail_ms >= 20.0 and not is_compact_od_pedal)
        or (thd_pct > 1.5 and len(params) >= 5 and amp_eq_hits >= 2)
    ):
        reasons.append(f"Nonlinear tube/amp response (THD={thd_pct:.1f}%, comp={comp_db:+.1f} dB, tail={tail_ms:.1f} ms, {amp_eq_hits} amp EQ/switch controls)")
        return DeviceDetectionResult("amp", "Tube Amplifier Head (Wiener-Hammerstein + KONE)", 0.92, onset, evidence, reasons)

    if thd_pct > 1.0 or comp_db < -1.0 or "distortion" in features or "overdrive" in plugin_name_l or "drive" in param_names_l:
        reasons.append(f"Compact nonlinear overdrive/distortion pedal response (THD={thd_pct:.1f}%, comp={comp_db:+.1f} dB)")
        return DeviceDetectionResult("pedal", "Overdrive / Distortion Pedal", 0.90, onset, evidence, reasons)

    # Fallback: linear/clean amp head model captures arbitrary linear EQ + gentle coloration cleanly
    reasons.append(f"Linear/clean response fallback (THD={thd_pct:.2f}%, tail={tail_ms:.1f} ms)")
    return DeviceDetectionResult("amp", "Clean Amplifier / Preamp", 0.72, onset, evidence, reasons)


def _rank_candidate_param(p: ParamInfo, engine: str) -> float:
    nl = p.name.lower()
    if any(tok in nl for tok in _SKIP_PARAM_TOKENS):
        return -100.0
    score = 1.0
    keywords_by_engine: dict[str, tuple[str, ...]] = {
        "amp": ("gain", "drive", "bass", "mid", "treble", "presence", "master", "volume", "level", "bright", "deep", "tone", "output"),
        "pedal": ("drive", "gain", "tone", "level", "volume", "output", "mix", "blend", "treble", "boost"),
        "fdn_reverb": ("send", "dwell", "return", "wet", "dry", "mix", "decay", "time", "size", "damp", "high cut", "tone", "predelay", "pre-delay", "pre delay", "mod"),
        "spring_reverb": ("send", "dwell", "return", "wet", "dry", "mix", "decay", "tone"),
        "delay_bbd": ("time", "delay", "rate", "ms", "feedback", "repeat", "regen", "tone", "hard", "damp", "mix", "echo_vol", "wet", "dry", "mod"),
        "tape_machine": ("drive", "sat", "bias", "gain", "tone", "loss", "rolloff", "head", "bump", "wow", "flutter", "speed", "output", "level", "mix"),
        "chorus_flanger": ("rate", "speed", "depth", "delay", "feedback", "tone", "mix", "wet", "dry", "width"),
        "phaser": ("rate", "speed", "depth", "feedback", "center", "freq", "mix", "wet", "dry"),
        "program_dynamics": ("thresh", "ratio", "knee", "attack", "release", "makeup", "gain", "mix", "hpf", "sidechain"),
        "fuzz_rectifier": ("fuzz", "drive", "gain", "gate", "starve", "bias", "octave", "tone", "level", "output"),
        "harmonic_trem": ("speed", "rate", "depth", "intensity", "tone", "mix", "level"),
        "envelope_filter": ("sens", "drive", "peak", "res", "q", "range", "freq", "decay", "mix"),
        "synth": (
            "cutoff", "filter", "resonan", "drive", "env", "attack", "decay", "sustain", "release",
            "shape", "morph", "frame", "wave", "unison", "detune", "spread", "fm", "volume", "gain", "level",
        ),
    }
    for kw in keywords_by_engine.get(engine, ()):
        if kw in nl:
            if engine == "synth" and kw == "shape" and ("eg" in nl or "env" in nl):
                continue
            score += 5.0
    if engine == "delay_bbd":
        if any(k in nl for k in ("pan", "splice", "sync", "note", "wet_solo", "solo", "head_sel")):
            return -100.0
    # Prefer scene A / Filter 1 / Osc 1 / Amp EG on huge multi-scene synths
    if engine == "synth":
        if any(k in nl for k in ("a osc 1", "osc 1", "a filter 1", "filter 1", "a amp eg", "amp env", "env 1")):
            score += 4.0
        if "shape" in nl and ("eg" in nl or "env" in nl):
            score -= 6.0
        if any(k in nl for k in ("/b ", ": b ", "scene b", "osc 3", "lfo 4", "lfo 5", "lfo 6", "mod ")):
            return -100.0
    return score


def _assign_role(engine: str, p: ParamInfo, is_toggle: bool, impact: dict[str, float]) -> tuple[str, str | None]:
    """Maps an acoustically verified control to its exact physical DSP role & target field."""
    nl = p.name.lower()

    if engine == "amp":
        if is_toggle:
            return "pre_switch", None
        is_nonlinear_or_tonal = (
            impact["delta_thd_pct"] > 3.0
            or abs(impact["delta_tilt_db"]) > 1.0
            or impact.get("linearity_corr", 1.0) < 0.985
        )
        # Explicit post-clipping output trim (even if a downstream brickwall limiter compresses at +24 dB)
        if nl in ("output", "out", "output_level", "output_gain", "out_level", "post_level"):
            return "output_gain", "output_gain"
        if any(k in nl for k in ("output", "out_level", "post_level")) and not is_nonlinear_or_tonal:
            return "output_gain", "output_gain"
        # Explicit preamp/overdrive gain knobs
        if any(k in nl for k in ("drive", "overdrive", "preamp")) and "output" not in nl and "post" not in nl:
            return "gain", None
        if "gain" in nl and "master" not in nl and "output" not in nl and "post" not in nl:
            return "gain", None
        if any(k in nl for k in ("presence", "depth", "resonance", "post")):
            return "post_eq", None
        if any(k in nl for k in ("bass", "mid", "treble", "tone", "contour", "bright")):
            return "pre_eq", None
        # Physics-first disambiguation for `volume` / `master` / `master_gain` / `level`:
        # On real tube amps, `volume` and `master_gain` often drive nonlinear preamp or
        # power-tube saturation (or carry bright caps) rather than acting as linear post-gain.
        if any(k in nl for k in ("master", "volume", "vol", "output", "level")):
            if is_nonlinear_or_tonal:
                return "gain", None
            return "output_gain", "output_gain"
        # Acoustic fallback for unknown knob names (e.g. "Juice", "Color", "Body")
        if impact["delta_thd_pct"] > 2.5 or impact.get("linearity_corr", 1.0) < 0.97:
            return "gain", None
        if abs(impact["delta_tilt_db"]) > 1.0:
            return "pre_eq", None
        return "output_gain", "output_gain"

    if engine == "pedal":
        if any(k in nl for k in ("drive", "gain", "dist", "overdrive", "fuzz", "sust")):
            return "drive", None
        if any(k in nl for k in ("tone", "treble", "filter", "color", "bright")):
            return "tone", None
        if any(k in nl for k in ("mix", "blend", "clean")):
            return "mix", None
        if any(k in nl for k in ("level", "volume", "output", "out")):
            return "level", None
        if impact["delta_thd_pct"] > 2.0:
            return "drive", None
        if abs(impact["delta_tilt_db"]) > 1.0:
            return "tone", None
        return "level", None

    if engine in ("fdn_reverb", "spring_reverb"):
        if any(k in nl for k in ("send", "dwell", "input")):
            return "send_gain", "send_gain"
        if any(k in nl for k in ("return", "wet")):
            return "return_gain", "wet_gain"
        if "dry" in nl:
            return "dry_gain", "dry_gain"
        if "mix" in nl or "blend" in nl:
            return "mix", None
        if any(k in nl for k in ("predelay", "pre-delay", "pre delay")):
            return "pre_delay", "pre_delay_samples"
        if any(k in nl for k in ("decay", "rt60", "time", "tail")):
            return "decay", "t60_low_s"
        if any(k in nl for k in ("damp", "high cut", "highcut", "tone", "bright", "filter", "color")):
            return "dampen", "crossover_hz"
        if "size" in nl or "room" in nl:
            return "param_fit", "room_size"
        if "diffus" in nl:
            return "param_fit", "diffusion"
        if "mod" in nl and "rate" in nl:
            return "param_fit", "mod_rate_hz"
        if "mod" in nl:
            return "param_fit", "mod_depth_samples"
        # Pure acoustic fallback
        if impact["delta_dry"] > 0.15 and impact["delta_wet"] < 0.05:
            return "dry_gain", "dry_gain"
        if impact["delta_dry"] > 0.10 and impact["delta_wet"] > 0.10:
            return "mix", None
        if impact["delta_onset"] > 20.0:
            return "pre_delay", "pre_delay_samples"
        if impact["delta_t60_ratio"] > 0.25:
            return "decay", "t60_low_s"
        if abs(impact["delta_tilt_db"]) > 1.0:
            return "dampen", "crossover_hz"
        return "return_gain", "wet_gain"

    if engine == "delay_bbd":
        if any(k in nl for k in ("time", "delay", "ms", "rate")) and "pre" not in nl and "note" not in nl and "sync" not in nl:
            return "delay_time", None
        if any(k in nl for k in ("feedback", "repeat", "regen", "fback")):
            return "feedback", None
        if any(k in nl for k in ("tone", "hard", "damp", "filter", "color", "dark", "age", "treble", "bass")):
            return "tone", None
        if "mix" in nl or "blend" in nl or "echo_vol" in nl:
            return "mix", None
        if "dry" in nl:
            return "dry_gain", None
        if ("wet" in nl or "return" in nl) or (("level" in nl or "vol" in nl) and "input" not in nl and "out" not in nl and "rev" not in nl):
            return "mix", None
        if impact["delta_onset"] > 25.0 and "input" not in nl and "out" not in nl and "vol" not in nl:
            return "delay_time", None
        if impact["delta_t60_ratio"] > 0.20:
            return "feedback", None
        return "mix", None

    if engine == "tape_machine":
        if any(k in nl for k in ("drive", "gain", "input")) and "out" not in nl:
            return "param_fit", "drive"
        if "sat" in nl:
            return "param_fit", "hysteresis_c"
        if "bias" in nl:
            return "param_fit", "hysteresis_k"
        if any(k in nl for k in ("treble", "loss", "rolloff", "high", "speed", "ips", "freq")) and "bass" not in nl:
            return "param_fit", "hf_erasure_db"
        if "bump" in nl or "head" in nl or "bass" in nl:
            return "param_fit", "head_bump_db"
        if "wow" in nl:
            return "param_fit", "wow_depth_samples"
        if "flutter" in nl:
            return "param_fit", "flutter_depth_samples"
        if any(k in nl for k in ("output", "out", "level", "vol", "makeup")):
            return "param_fit", "output_gain"
        return ("param_fit", "drive") if impact["delta_thd_pct"] > 1.5 else ("param_fit", "output_gain")

    if engine == "chorus_flanger":
        if "rate" in nl or "speed" in nl:
            return "param_fit", "lfo_rate_hz"
        if "depth" in nl or "width" in nl:
            return "param_fit", "depth_samples"
        if "feed" in nl or "regen" in nl:
            return "param_fit", "feedback"
        if "delay" in nl or "time" in nl:
            return "param_fit", "base_delay_samples"
        if "tone" in nl or "lpf" in nl or "filter" in nl:
            return "param_fit", "wet_lpf_hz"
        if "mix" in nl:
            return "mix", None
        if "dry" in nl:
            return "dry_gain", "dry_gain"
        return "return_gain", "wet_gain"

    if engine == "rotary_speaker":
        if "horn" in nl and ("rate" in nl or "speed" in nl or "fast" in nl):
            return "param_fit", "horn_rate_hz"
        if ("drum" in nl or "rotor" in nl or "bass" in nl) and ("rate" in nl or "speed" in nl):
            return "param_fit", "drum_rate_hz"
        if "cross" in nl or "xover" in nl or "split" in nl:
            return "param_fit", "crossover_hz"
        if "doppler" in nl or "depth" in nl:
            return "param_fit", "horn_doppler_samples"
        if "trem" in nl or "am" in nl:
            return "param_fit", "horn_am_depth"
        if "drive" in nl or "gain" in nl or "amp" in nl:
            return "param_fit", "preamp_drive"
        if "width" in nl or "spread" in nl or "mic" in nl:
            return "param_fit", "stereo_spread"
        if "horn" in nl:
            return "param_fit", "horn_level"
        if "drum" in nl or "bass" in nl:
            return "param_fit", "drum_level"
        return "param_fit", "output_gain"

    if engine == "phaser":
        if "rate" in nl or "speed" in nl:
            return "param_fit", "lfo_rate_hz"
        if "feed" in nl or "res" in nl:
            return "param_fit", "feedback"
        if "center" in nl or "freq" in nl or "min" in nl:
            return "param_fit", "f_min_hz"
        if "max" in nl or "range" in nl or "depth" in nl:
            return "param_fit", "f_max_hz"
        if "mix" in nl:
            return "mix", None
        return "return_gain", "wet_gain"

    if engine == "program_dynamics":
        if "thresh" in nl:
            return "param_fit", "threshold_db"
        if "ratio" in nl:
            return "param_fit", "ratio"
        if "knee" in nl:
            return "param_fit", "knee_db"
        if "attack" in nl:
            return "param_fit", "attack_ms"
        if "release" in nl:
            return "param_fit", "rel_fast_ms"
        if "makeup" in nl or "output" in nl or "gain" in nl:
            return "param_fit", "makeup_db"
        return "param_fit", "mix"

    if engine == "fuzz_rectifier":
        if any(k in nl for k in ("fuzz", "drive", "gain", "sustain")):
            return "param_fit", "drive"
        if "gate" in nl or "sputter" in nl:
            return "param_fit", "gate_threshold"
        if "starve" in nl or "bias" in nl or "sag" in nl:
            return "param_fit", "bias_shift"
        if "octav" in nl:
            return "param_fit", "octave_rect_mix"
        if "tone" in nl or "filter" in nl:
            return "param_fit", "tone_lpf_hz"
        return "param_fit", "output_gain"

    if engine == "synth":
        if any(k in nl for k in ("cutoff", "frequency", "filter freq")) and "lfo" not in nl and "key" not in nl:
            return "filter_cutoff", "filter_cutoff_hz"
        if "resonan" in nl or "emphasis" in nl:
            return "filter_resonance", "filter_resonance"
        if "keytrack" in nl or "key track" in nl:
            return "filter_keytrack", "filter_keytrack"
        if ("filter" in nl and "drive" in nl) or ("drive" in nl and "env" not in nl):
            return "filter_drive", "filter.drive"
        if (
            ("env" in nl or "eg" in nl)
            and "mode" not in nl
            and ("depth" in nl or "amount" in nl or "mod" in nl or "cutoff" in nl)
        ):
            return "filter_env_depth", "filter_env_depth_oct"
        if (
            any(k in nl for k in ("morph", "frame", "position", "wavetable", "wave", "shape"))
            and not any(bad in nl for bad in ("lfo", "eg", "env", "attack", "decay", "release", "filter", "waveshaper"))
        ):
            return "wt_frame", "osc1_frame"
        if "attack" in nl and "filter" not in nl and "shape" not in nl:
            return "amp_attack", "amp_env.attack_s"
        if "decay" in nl and "filter" not in nl and "shape" not in nl:
            return "amp_decay", "amp_env.decay_s"
        if "sustain" in nl and "filter" not in nl and "shape" not in nl:
            return "amp_sustain", "amp_env.sustain"
        if "release" in nl and "filter" not in nl and "shape" not in nl:
            return "amp_release", "amp_env.release_s"
        if "detune" in nl:
            return "unison_detune", "unison_detune_cents"
        if "spread" in nl or "width" in nl:
            return "unison_spread", "unison_stereo_spread"
        if "unison" in nl and "voice" in nl:
            return "unison_voices", "unison_voices"
        if "fm" in nl and ("depth" in nl or "amount" in nl or "index" in nl):
            return "fm_index", "fm_index"
        if any(k in nl for k in ("volume", "gain", "level", "output", "master")):
            return "master_gain", "master_gain"
        return "unmapped_synth", None

    return "param_fit", None


def discover_active_controls(
    backend: TargetBackend,
    engine: str,
    sr: int = SR_DEFAULT,
    onset: int = 0,
    max_controls: int = 8,
    min_diff_rms: float = 2e-4,
) -> list[DiscoveredControl]:
    """
    Screens plugin parameters via live black-box acoustic perturbation (`min` vs `max`),
    filtering out silent/bypassed parameters, separating toggles from continuous knobs,
    and mapping every active control to its verified physical DSP role.
    """
    all_params = backend.list_parameters()
    if not all_params:
        return []

    ranked = sorted(
        [(p, _rank_candidate_param(p, engine)) for p in all_params],
        key=lambda x: x[1],
        reverse=True,
    )
    candidates = [p for p, sc in ranked if sc > 0.0][: (32 if len(all_params) <= 32 else 24)]
    if not candidates:
        candidates = [p for p, sc in ranked if sc > -50.0][:16]

    saved = {p.pid: float(backend.get_param(p.pid)) for p in candidates}

    # Build fast diagnostic probe (~0.35s)
    if engine == "synth":
        ev = [MidiEvent.note_on(128, 60, 110), MidiEvent.note_off(128 + int(0.18 * sr), 60)]
        n_probe = int(0.38 * sr)

        def run_probe() -> tuple[np.ndarray, np.ndarray]:
            backend.settle(full=False)
            return backend.render_midi_stereo(ev, n_probe)
    else:
        n_p = 256 + onset + int(0.45 * sr)
        tp = np.arange(n_p, dtype=np.float64) / float(sr)
        probe_sig = np.zeros(n_p, dtype=np.float32)
        probe_sig[256] = 0.25  # Tap-0 impulse for dry/wet/onset
        b_s = 256 + int(0.06 * sr)
        b_e = 256 + int(0.24 * sr)
        probe_sig[b_s:b_e] = (
            0.16 * np.sin(2.0 * math.pi * 440.0 * tp[b_s:b_e])
            + 0.08 * np.sin(2.0 * math.pi * 1760.0 * tp[b_s:b_e])
            + 0.07 * np.sin(2.0 * math.pi * 5200.0 * tp[b_s:b_e])
        ).astype(np.float32)

        def run_probe() -> tuple[np.ndarray, np.ndarray]:
            backend.settle(full=True if engine in ("fdn_reverb", "spring_reverb", "delay_bbd") else False)
            return backend.render_stereo(probe_sig, probe_sig)

    discovered: list[DiscoveredControl] = []
    used_roles_single: set[str] = set()
    used_ids: set[str] = set()
    # Roles that allow multiple distinct knobs (e.g. Bass, Middle, Treble are all `pre_eq`)
    multi_roles = {"pre_eq", "post_eq", "pre_switch"}

    for p in candidates:
        v0 = saved[p.pid]
        span = p.max_value - p.min_value
        if span <= 1e-12:
            continue

        # Probe extremes (0% vs 100%) to verify acoustic activity
        backend.set_param_norm(p.pid, 0.0)
        yl_lo, yr_lo = run_probe()
        backend.set_param_norm(p.pid, 1.0)
        yl_hi, yr_hi = run_probe()

        if engine == "synth":
            # Phase-invariant envelope + spectral magnitude screening (immune to free-running oscillators!)
            w_env = max(int(0.010 * sr), 32)
            ker = np.ones(w_env, dtype=np.float64) / float(w_env)
            m_lo = 0.5 * (yl_lo.astype(np.float64) + yr_lo.astype(np.float64))
            m_hi = 0.5 * (yl_hi.astype(np.float64) + yr_hi.astype(np.float64))
            e_lo = np.sqrt(np.convolve(m_lo * m_lo, ker, mode="same") + 1e-16)
            e_hi = np.sqrt(np.convolve(m_hi * m_hi, ker, mode="same") + 1e-16)
            env_diff = float(
                np.sqrt(np.mean((e_hi - e_lo) ** 2))
                / (np.sqrt(np.mean(e_lo ** 2)) + np.sqrt(np.mean(e_hi ** 2)) + 1e-6)
            )
            n_sp = min(4096, len(m_lo) - 256)
            if n_sp >= 512:
                win_sp = np.hanning(n_sp)
                sl_sp = slice(256, 256 + n_sp)
                db_lo = 20.0 * np.log10(np.abs(np.fft.rfft(m_lo[sl_sp] * win_sp)) + 1e-5)
                db_hi = 20.0 * np.log10(np.abs(np.fft.rfft(m_hi[sl_sp] * win_sp)) + 1e-5)
                spec_diff_db = float(np.mean(np.abs(db_hi - db_lo)))
            else:
                spec_diff_db = 0.0
            diff_rms = float(env_diff + spec_diff_db * 0.02)
            if env_diff < 0.025 and spec_diff_db < 0.65:
                backend.set_param(p.pid, v0)
                continue
        else:
            diff_rms = math.sqrt(
                float(np.mean((yl_hi - yl_lo).astype(np.float64) ** 2 + (yr_hi - yr_lo).astype(np.float64) ** 2))
                + 1e-18
            )
            if diff_rms < min_diff_rms:
                backend.set_param(p.pid, v0)
                continue  # Acoustically dead / inactive in this patch -> skip!

        # Acoustically discriminate binary toggle switch vs continuous rotary knob
        # (a true binary switch produces identical audio at 0.25 vs 0.0 and 0.75 vs 1.0)
        is_toggle = False
        yl_q1 = None
        if engine != "synth" and abs(span - 1.0) < 1e-4 and p.min_value == 0.0:
            backend.set_param_norm(p.pid, 0.25)
            yl_q1, yr_q1 = run_probe()
            backend.set_param_norm(p.pid, 0.75)
            yl_q3, yr_q3 = run_probe()
            d_low = math.sqrt(
                float(np.mean((yl_q1 - yl_lo).astype(np.float64) ** 2 + (yr_q1 - yr_lo).astype(np.float64) ** 2))
                + 1e-18
            )
            d_hi = math.sqrt(
                float(np.mean((yl_q3 - yl_hi).astype(np.float64) ** 2 + (yr_q3 - yr_hi).astype(np.float64) ** 2))
                + 1e-18
            )
            if d_low < 0.03 * diff_rms and d_hi < 0.03 * diff_rms:
                is_toggle = True
        elif engine == "amp":
            # Measure non-silent 25% operating point for accurate THD comparison on audio-taper pots
            if float(np.sqrt(np.mean(yl_lo.astype(np.float64) ** 2))) < 2e-3:
                backend.set_param_norm(p.pid, 0.25)
                yl_q1, _ = run_probe()

        # Immediately restore original operating point
        backend.set_param(p.pid, v0)

        # Compute 6-axis acoustic impact signature
        s0 = 256 + onset
        if engine == "synth":
            delta_dry = 0.0
            delta_wet = abs(float(np.sqrt(np.mean(yl_hi ** 2)) - np.sqrt(np.mean(yl_lo ** 2))))
            delta_thd = 0.0
            delta_tilt = 0.0
            delta_t60 = 0.0
            delta_onset = 0.0
            linearity_corr = 1.0
        else:
            dry_lo = abs(float(yl_lo[s0])) / 0.25 if s0 < len(yl_lo) else 0.0
            dry_hi = abs(float(yl_hi[s0])) / 0.25 if s0 < len(yl_hi) else 0.0
            delta_dry = abs(dry_hi - dry_lo)
            tail_sl = slice(s0 + int(0.26 * sr), len(yl_lo))
            wet_lo = math.sqrt(float(np.mean(yl_lo[tail_sl].astype(np.float64) ** 2)) + 1e-18)
            wet_hi = math.sqrt(float(np.mean(yl_hi[tail_sl].astype(np.float64) ** 2)) + 1e-18)
            delta_wet = abs(wet_hi - wet_lo)
            b_sl = slice(s0 + int(0.08 * sr), s0 + int(0.22 * sr))
            # Compare against 25% position when 0% is muted (prevents linear `output` trim from
            # reporting false THD/tilt/linearity changes between silence and full volume!)
            yl_ref_lo = (
                yl_q1
                if (yl_q1 is not None and float(np.sqrt(np.mean(yl_lo[b_sl].astype(np.float64) ** 2))) < 2e-3)
                else yl_lo
            )
            delta_thd = abs(_measure_sine_thd_pct(yl_hi[b_sl], 440.0, sr) - _measure_sine_thd_pct(yl_ref_lo[b_sl], 440.0, sr))

            # Waveform linearity proof: a strictly linear post-clipping output trim satisfies
            # y(100%) == c * y(25%) (`linearity_corr ~ 1.000`), whereas any pre-clipping gain
            # or tone-shaping pot distorts waveform shape even when already saturated!
            v_lo = yl_ref_lo[b_sl].astype(np.float64)
            v_hi = yl_hi[b_sl].astype(np.float64)
            n_lo = float(np.linalg.norm(v_lo))
            n_hi = float(np.linalg.norm(v_hi))
            if n_lo > 1e-6 and n_hi > 1e-6:
                linearity_corr = float(np.dot(v_lo, v_hi) / (n_lo * n_hi))
            else:
                linearity_corr = 1.0

            # High/low spectral balance shift in dB (measured on non-silent reference)
            lp_lo, hp_lo = _one_pole_split(yl_ref_lo[s0:], 1500.0, float(sr))
            lp_hi, hp_hi = _one_pole_split(yl_hi[s0:], 1500.0, float(sr))
            tilt_lo = 10.0 * math.log10((float(np.sum(hp_lo ** 2)) + 1e-15) / (float(np.sum(lp_lo ** 2)) + 1e-15))
            tilt_hi = 10.0 * math.log10((float(np.sum(hp_hi ** 2)) + 1e-15) / (float(np.sum(lp_hi ** 2)) + 1e-15))
            delta_tilt = tilt_hi - tilt_lo

            t60_lo, _ = _schroeder_t60(yl_lo[s0 + 32 : s0 + int(0.30 * sr)], float(sr))
            t60_hi, _ = _schroeder_t60(yl_hi[s0 + 32 : s0 + int(0.30 * sr)], float(sr))
            delta_t60 = abs(t60_hi - t60_lo) / max(t60_lo, 0.1)

            # First wet peak shift (pre-delay / delay time)
            w_lo = np.abs(yl_lo[s0 + 1 : s0 + int(0.06 * sr)])
            w_hi = np.abs(yl_hi[s0 + 1 : s0 + int(0.06 * sr)])
            i_lo = int(np.argmax(w_lo)) if len(w_lo) else 0
            i_hi = int(np.argmax(w_hi)) if len(w_hi) else 0
            delta_onset = float(abs(i_hi - i_lo))

        impact = {
            "diff_rms": round(diff_rms, 5),
            "delta_dry": round(delta_dry, 5),
            "delta_wet": round(delta_wet, 5),
            "delta_thd_pct": round(delta_thd, 2),
            "delta_tilt_db": round(delta_tilt, 2),
            "delta_t60_ratio": round(delta_t60, 3),
            "delta_onset": round(delta_onset, 1),
            "linearity_corr": round(linearity_corr, 4),
        }

        role, target_field = _assign_role(engine, p, is_toggle, impact)
        if role == "unmapped_synth":
            continue
        dedup_key = f"{role}:{target_field}" if role == "param_fit" else role
        if role not in multi_roles and dedup_key in used_roles_single:
            # Secondary nonlinear preamp drive/volume knob on multi-gain amps (e.g. Preamp
            # Volume + Overdrive Level) feeds pre-clipping `pre_eq` rather than being dropped
            # or misrouted to post-clipping `output_gain`.
            if engine == "amp" and role == "gain":
                role, target_field = "pre_eq", None
            else:
                continue
        else:
            used_roles_single.add(dedup_key)

        label, cid = _clean_label_and_id(p.name)
        base_cid = cid
        suffix = 2
        while cid in used_ids:
            cid = f"{base_cid}_{suffix}"
            suffix += 1
        used_ids.add(cid)

        unit = _infer_unit(p.name.lower(), role, p.min_value, p.max_value)
        d_min, d_max = float(p.min_value), float(p.max_value)
        if abs(d_min) < 1e-6 and abs(d_max - 1.0) < 1e-6 and unit == "%":
            d_min, d_max = 0.0, 100.0
        def_norm = float(np.clip((v0 - p.min_value) / span, 0.0, 1.0))

        discovered.append(
            DiscoveredControl(
                pid=int(p.pid),
                source_name=p.name,
                control_id=cid,
                label=label,
                control_kind="toggle" if is_toggle else "knob",
                role=role,
                unit=unit,
                display_min=round(d_min, 4),
                display_max=round(d_max, 4),
                source_min=float(p.min_value),
                source_max=float(p.max_value),
                default_norm=round(def_norm, 5),
                target_field=target_field,
                acoustic_impact=impact,
            )
        )
        if len(discovered) >= max_controls:
            break

    # Final restore of all touched parameters
    for pid, val in saved.items():
        backend.set_param(pid, val)
    backend.settle(full=True)
    return discovered
