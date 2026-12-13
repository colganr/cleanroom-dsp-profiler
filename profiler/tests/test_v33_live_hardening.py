"""
v3.3.0 Clean-Room Hardening Verification Suite:
  1. TapeMachineEngine v3 256-tap SIMD reproduce-head / oversampling dispersion FIR
     (Rust == Python parity, Wiener-Hammerstein non-minimum-phase recovery >= 99%, codegen).
  2. ModulatedFdnReverbEngine v5 4th-order Butterworth vintage-DAC reconstruction LPF
     (`dac_lpf_hz`, Rust == Python parity, active-band stopband immunity, codegen).
  3. RotarySpeakerEngine v3 18-param wide-radius Doppler (`horn_center_samples`, 512-sample buffer).
  4. Bipolar IR common-mode thermal noise SNR auto-boost (`capture_bipolar_ir`).
  5. 100%-wet pre-delay vs. pre-compensated PDC guard & MIDI CC7/CC11 expression wake-up (`detect_device_type`).
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np

from amp_profiler.auto_detect import detect_device_type
from amp_profiler.backends.base import MidiEvent, ParamInfo, TargetBackend
from amp_profiler.export_rust import export_interactive_studio_fx_rust_weights
from amp_profiler.linear_bode import capture_bipolar_ir
from amp_profiler.manifest import build_studio_fx_manifest
from amp_profiler.rotary_profiler import eval_rotary_speaker, eval_rotary_speaker_py
from amp_profiler.studio_fx_profiler import (
    detect_fdn_vintage_dac_lpf_hz,
    eval_fdn_reverb,
    eval_fdn_reverb_py,
    eval_tape_machine,
    eval_tape_machine_py,
    fit_fdn_wet_lpf_hz,
    profile_tape_machine,
)


class _SyntheticDispersiveOversampledTapeBackend(TargetBackend):
    """Clean-room stationary Jiles-Atherton tape path followed by fractional-sinc + allpass head FIR."""

    def __init__(self, sr: int = 48_000) -> None:
        self.sr = sr
        self.p13 = np.array(
            [1.35, 0.82, 0.55, 0.08, 5.5, 60.0, 0.0, 1.0, 0.0, 6.0, 0.0, 1.05, 0.0],
            dtype=np.float32,
        )
        # Non-minimum-phase oversampling pre-lobe + NAB reproduce-head dispersion tail
        fir = np.zeros(256, dtype=np.float64)
        fir[0] = -0.34
        fir[1] = 0.92
        fir[2] = 0.29
        fir[3] = 0.06
        t = np.arange(256, dtype=np.float64)
        fir += 0.018 * np.exp(-t / 42.0) * np.sin(2.0 * math.pi * t / 28.0)
        fir[192:] *= np.hanning(128)[64:]
        self.fir = fir.astype(np.float32)

    def list_parameters(self) -> list[ParamInfo]:
        return [ParamInfo(0, "Input Drive", 0.0, 1.0, 0.5)]

    def set_param(self, pid: int, value: float) -> None:
        _ = (pid, value)

    def get_param(self, pid: int) -> float:
        _ = pid
        return 0.5

    def render_stereo(self, x_l: np.ndarray, x_r: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        xl = np.asarray(x_l, dtype=np.float32)
        xr = xl if x_r is None else np.asarray(x_r, dtype=np.float32)
        return eval_tape_machine(xl, xr, self.p13, sr=float(self.sr), head_fir_l=self.fir, head_fir_r=self.fir)

    def render_mono(self, x_in: np.ndarray) -> np.ndarray:
        yl, _ = self.render_stereo(x_in, x_in)
        return yl


class _SyntheticNoisyLinearStageBackend(TargetBackend):
    """Linear lowpass filter with -52 dBFS thermal hiss that swamps tiny 1e-4 single-shot impulses."""

    def __init__(self, sr: int = 48_000) -> None:
        self.sr = sr
        self._call = 0
        t = np.arange(128, dtype=np.float64)
        self.true_ir = (0.35 * np.exp(-t / 9.5) * np.cos(0.22 * t)).astype(np.float32)

    def list_parameters(self) -> list[ParamInfo]:
        return []

    def set_param(self, pid: int, value: float) -> None:
        _ = (pid, value)

    def get_param(self, pid: int) -> float:
        _ = pid
        return 0.0

    def render_mono(self, x_in: np.ndarray) -> np.ndarray:
        self._call += 1
        x = np.asarray(x_in, dtype=np.float64)
        y_clean = np.convolve(x, self.true_ir, mode="full")[: len(x)]
        rng = np.random.default_rng(9000 + self._call)
        hiss = rng.normal(0.0, 2.2e-3, size=len(x))
        return np.clip(y_clean + hiss, -1.0, 1.0).astype(np.float32)


class _SyntheticPreCompensatedWetReverbBackend(TargetBackend):
    """Simulates a host-PDC-compensated 100%-wet reverb with a 1600-sample acoustic pre-delay."""

    def __init__(self, sr: int = 48_000) -> None:
        self.sr = sr
        self.latency_samples = 112
        self.onset_samples = 112  # Already stripped inside render_stereo

    def list_parameters(self) -> list[ParamInfo]:
        return [ParamInfo(0, "Decay", 0.2, 8.0, 2.4)]

    def set_param(self, pid: int, value: float) -> None:
        _ = (pid, value)

    def get_param(self, pid: int) -> float:
        _ = pid
        return 2.4

    def render_stereo(self, x_l: np.ndarray, x_r: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        xl = np.asarray(x_l, dtype=np.float32)
        xr = xl if x_r is None else np.asarray(x_r, dtype=np.float32)
        p16 = np.array(
            [1600.0, 0.88, 2.4, 1.3, 2200.0, 0.70, 0.8, 5.0, 0.0, 0.65, 1.0, 100.0, 8000.0, 40.0, 1.0, 0.0],
            dtype=np.float32,
        )
        return eval_fdn_reverb(xl, xr, p16, sr=float(self.sr))

    def render_mono(self, x_in: np.ndarray) -> np.ndarray:
        yl, _ = self.render_stereo(x_in, x_in)
        return yl


class _SyntheticSwellPedalOrganBackend(TargetBackend):
    """MIDI instrument whose expression pedal (CC11) starts at 0 until awakened by CC11 > 0."""

    supports_midi = True

    def __init__(self, sr: int = 48_000) -> None:
        self.sr = sr

    def list_parameters(self) -> list[ParamInfo]:
        return [ParamInfo(0, "Drawbar 8", 0.0, 8.0, 8.0)]

    def set_param(self, pid: int, value: float) -> None:
        _ = (pid, value)

    def get_param(self, pid: int) -> float:
        _ = pid
        return 8.0

    def render_mono(self, x_in: np.ndarray) -> np.ndarray:
        return np.zeros_like(x_in, dtype=np.float32)

    def render_midi_stereo(
        self, events: list[MidiEvent], n_samples: int, bpm: float = 120.0
    ) -> tuple[np.ndarray, np.ndarray]:
        _ = bpm
        expr = 0.0
        note_on_at = None
        for ev in events:
            if (ev.status & 0xF0) == 0xB0 and ev.data1 == 11:
                expr = float(ev.data2) / 127.0
            elif (ev.status & 0xF0) == 0x90 and ev.data2 > 0:
                note_on_at = int(ev.sample_offset)
        out = np.zeros(int(n_samples), dtype=np.float32)
        if note_on_at is not None and expr > 0.05 and note_on_at < n_samples:
            t = np.arange(n_samples - note_on_at, dtype=np.float64) / float(self.sr)
            out[note_on_at:] = (0.35 * expr * np.sin(2.0 * math.pi * 261.63 * t)).astype(np.float32)
        return out, out.copy()


def test_tape_v3_rust_python_parity_and_256_tap_head_fir_recovery(tmp_path: Path) -> None:
    rng = np.random.default_rng(3301)
    xl = (0.25 * rng.standard_normal(4096)).astype(np.float32)
    xr = (0.25 * rng.standard_normal(4096)).astype(np.float32)
    be = _SyntheticDispersiveOversampledTapeBackend()

    rl, rr = eval_tape_machine(xl, xr, be.p13, sr=48_000.0, head_fir_l=be.fir, head_fir_r=be.fir)
    pl, pr = eval_tape_machine_py(xl, xr, be.p13, sr=48_000.0, head_fir_l=be.fir, head_fir_r=be.fir)
    esr_db = 10.0 * math.log10(
        (float(np.mean((rl - pl) ** 2 + (rr - pr) ** 2)) + 1e-20)
        / (float(np.mean(pl ** 2 + pr ** 2)) + 1e-20)
    )
    assert esr_db < -55.0, f"Tape v3 Rust vs Python parity drift: ESR={esr_db:.2f} dB"

    cap = profile_tape_machine(be, sr=48_000, onset=0)
    assert "head_fir_l" in cap and len(cap["head_fir_l"]) == 256
    assert cap["held_out_metrics"].corr_pct >= 99.0, f"corr={cap['held_out_metrics'].corr_pct:.2f}%"

    man = build_studio_fx_manifest("Cleanroom Studio Tape", "tape_machine", cap)
    rs_file = export_interactive_studio_fx_rust_weights(tmp_path / "tape_weights.rs", man, prefix="TAPE_TEST")
    rs_txt = rs_file.read_text(encoding="utf-8")
    assert "pub const TAPE_TEST_HEAD_FIR_L: [f32; 256]" in rs_txt
    assert "inner.head_fir_enabled = true;" in rs_txt


def test_fdn_v5_rust_python_parity_and_vintage_dac_brickwall_solver(tmp_path: Path) -> None:
    rng = np.random.default_rng(3302)
    xl = (0.20 * rng.standard_normal(6000)).astype(np.float32)
    xr = (0.20 * rng.standard_normal(6000)).astype(np.float32)
    p16 = np.array(
        [240.0, 0.85, 2.2, 1.3, 2200.0, 0.68, 0.85, 5.5, 0.0, 0.70, 1.0, 100.0, 9500.0, 35.0, 1.15, 8200.0],
        dtype=np.float32,
    )
    rl, rr = eval_fdn_reverb(xl, xr, p16, sr=48_000.0)
    pl, pr = eval_fdn_reverb_py(xl, xr, p16, sr=48_000.0)
    esr_db = 10.0 * math.log10(
        (float(np.mean((rl - pl) ** 2 + (rr - pr) ** 2)) + 1e-20)
        / (float(np.mean(pl ** 2 + pr ** 2)) + 1e-20)
    )
    assert esr_db < -50.0, f"FDN v5 Rust vs Python parity drift: ESR={esr_db:.2f} dB"

    # Verify steep Nyquist brickwall (-90 dB above 8.5 kHz) never drags wet_lpf_hz into midrange (< 2 kHz)
    imp = np.zeros(36_000, dtype=np.float32)
    imp[0] = 1.0
    p_open = p16.copy()
    p_open[12] = 20_000.0
    p_open[15] = 0.0
    ol, or_ = eval_fdn_reverb(imp, imp, p_open, sr=48_000.0)
    # Construct brickwall-filtered reference IR (flat to 7.8 kHz, -95 dB stopband above 8.6 kHz)
    N = len(ol)
    freqs = np.fft.rfftfreq(N, d=1.0 / 48_000.0)
    brick = np.where(freqs <= 8200.0, 1.0 / np.sqrt(1.0 + (freqs / 9000.0) ** 4), 1e-5)
    ref_l = np.fft.irfft(np.fft.rfft(ol.astype(np.float64)) * brick, N).astype(np.float32)
    ref_r = np.fft.irfft(np.fft.rfft(or_.astype(np.float64)) * brick, N).astype(np.float32)

    dac_hz = detect_fdn_vintage_dac_lpf_hz(ref_l, ref_r, sr=48_000.0)
    assert 6500.0 <= dac_hz <= 9600.0, f"Expected vintage DAC cliff ~8.2 kHz, got {dac_hz}"
    lpf_hz = fit_fdn_wet_lpf_hz(ref_l, ref_r, ol, or_, sr=48_000.0)
    assert lpf_hz >= 5000.0, f"Stopband cliff dragged wet_lpf_hz down to {lpf_hz} Hz!"

    cap_stub = {"sr": 48_000, "params_16": p16, "named_params": {}}
    man = build_studio_fx_manifest("Vintage Digital Hall", "fdn_reverb", cap_stub)
    rs_file = export_interactive_studio_fx_rust_weights(tmp_path / "fdn16.rs", man, prefix="FDN16")
    rs_txt = rs_file.read_text(encoding="utf-8")
    assert "from_slice_16" in rs_txt
    assert "pub const FDN16_BASE_PARAMS: [f32; 16]" in rs_txt


def test_rotary_v3_wide_doppler_18_param_parity_and_codegen(tmp_path: Path) -> None:
    t = np.arange(4096, dtype=np.float64) / 48_000.0
    x = (0.22 * (np.sin(2.0 * math.pi * 240.0 * t) + np.sin(2.0 * math.pi * 2400.0 * t))).astype(np.float32)
    p18 = np.array(
        [1.3, 100.0, 800.0, 6.2, 5.1, 128.0, 34.0, 0.38, 0.24, 9500.0, 0.85, 0.1, 0.3, 1.0, 1.0, 1.0, 4.0, 176.0],
        dtype=np.float32,
    )
    rl, rr = eval_rotary_speaker(x, x, p18, sr=48_000.0)
    pl, pr = eval_rotary_speaker_py(x, x, p18, sr=48_000.0)
    esr_db = 10.0 * math.log10(
        (float(np.mean((rl - pl) ** 2 + (rr - pr) ** 2)) + 1e-20)
        / (float(np.mean(pl ** 2 + pr ** 2)) + 1e-20)
    )
    assert esr_db < -50.0, f"Rotary v3 18-param parity drift: ESR={esr_db:.2f} dB"

    man = build_studio_fx_manifest("Wide Horn Rotary", "rotary_speaker", {"sr": 48_000, "params_18": p18})
    rs_file = export_interactive_studio_fx_rust_weights(tmp_path / "rot18.rs", man, prefix="ROT18")
    rs_txt = rs_file.read_text(encoding="utf-8")
    assert "from_slice_18" in rs_txt
    assert "pub const ROT18_BASE_PARAMS: [f32; 18]" in rs_txt


def test_bipolar_ir_common_mode_noise_snr_autoboost() -> None:
    be = _SyntheticNoisyLinearStageBackend()
    ir_est = capture_bipolar_ir(be, ir_len=128, imp_amp=1e-4)
    norm_est = float(np.linalg.norm(ir_est))
    assert norm_est < 3.0, f"Thermal noise blew up bipolar IR norm={norm_est:.2f}"
    corr = float(np.dot(ir_est, be.true_ir)) / max(
        float(np.linalg.norm(ir_est) * np.linalg.norm(be.true_ir)), 1e-12
    )
    assert corr > 0.97, f"Expected SNR-boosted bipolar IR corr > 0.97, got {corr:.4f}"


def test_auto_detect_100pct_wet_predelay_pdc_guard_and_midi_cc11_wakeup() -> None:
    rev_be = _SyntheticPreCompensatedWetReverbBackend()
    det_rev = detect_device_type(rev_be, sr=48_000)
    assert det_rev.engine in ("fdn_reverb", "stereo_conv_reverb")
    assert det_rev.onset_samples == 0, (
        f"Pre-compensated 100%-wet reverb pre-delay must not be misclassified as PDC (got {det_rev.onset_samples})"
    )

    org_be = _SyntheticSwellPedalOrganBackend()
    det_org = detect_device_type(org_be, sr=48_000)
    assert det_org.engine == "synth"
    assert det_org.acoustic_evidence.get("midi_expression_wakeup") is True
