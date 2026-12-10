"""
Cross-Platform CLAP 1.2 Headless Host Verification Suite (Windows, Linux & macOS).

Dynamically loads `libcleanroom_dsp.{dylib,so,dll}` via native OS `dlopen` / `LoadLibraryW`
using its built-in clean-room `clap_entry` export (`com.cleanroom-dsp.test-gain-fx` and
`com.cleanroom-dsp.test-synth`) to prove end-to-end parameter sweeping, stereo audio rendering,
sample-accurate MIDI polyphony, and full 5-stage synthesizer black-box profiling in CI on all 3 OSes.
"""

from __future__ import annotations

import json
import unittest
import numpy as np

from amp_profiler.backends.base import MidiEvent
from amp_profiler.backends.clap_host import ClapHostBackend, inspect_clap_bundle
from amp_profiler.cli import main as cli_main
from amp_profiler.rust_bridge import get_rust_bridge
from amp_profiler.synth_profiler import profile_synth_patch, verify_synth_capture


def _require_clap_lib():
    bridge = get_rust_bridge(allow_missing=True)
    if bridge is None or not getattr(bridge, "_has_clap_host", False):
        raise unittest.SkipTest("dsp-core-rust v2.2 CLAP host cdylib not built")
    return bridge.path


def test_clap_inspect_and_stereo_gain_fx_roundtrip():
    lib_path = _require_clap_lib()
    items = inspect_clap_bundle(lib_path)
    ids = [it["id"] for it in items]
    assert "com.cleanroom-dsp.test-gain-fx" in ids
    assert "com.cleanroom-dsp.test-synth" in ids

    with ClapHostBackend(lib_path, plugin_id="com.cleanroom-dsp.test-gain-fx", sr=48_000) as clap:
        assert not clap.supports_midi
        params = clap.list_parameters()
        assert len(params) == 1 and params[0].name == "Gain"

        clap.set_param(0, 0.35)
        assert abs(clap.get_param(0) - 0.35) < 1e-6

        t = np.arange(4096, dtype=np.float32) / 48_000.0
        xl = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        xr = (0.3 * np.cos(2.0 * np.pi * 660.0 * t)).astype(np.float32)
        yl, yr = clap.render_stereo(xl, xr)
        assert float(np.max(np.abs(yl - 0.35 * xl))) < 1e-5
        assert float(np.max(np.abs(yr - 0.35 * xr))) < 1e-5

        # True-stereo 2x2 impulse matrix probe
        mat = clap.probe_stereo_matrix(ir_len=256)
        assert abs(float(mat["h_ll"][0]) - 0.35) < 1e-4
        assert abs(float(mat["h_rr"][0]) - 0.35) < 1e-4
        assert float(np.max(np.abs(mat["h_lr"]))) < 1e-6
        assert float(np.max(np.abs(mat["h_rl"]))) < 1e-6


def test_clap_poly_synth_full_blackbox_capture_and_cli(capsys):
    lib_path = _require_clap_lib()

    # 1. Verify CLI `discover-clap --probe-midi-note 60`
    rc = cli_main(
        [
            "discover-clap",
            "--path",
            str(lib_path),
            "--plugin-id",
            "com.cleanroom-dsp.test-synth",
            "--probe-midi-note",
            "60",
        ]
    )
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["id"] == "com.cleanroom-dsp.test-synth"
    assert captured["supports_midi"] is True
    assert captured["midi_probe"]["left_peak"] > 0.05

    # 2. Full 5-stage black-box synthesizer capture over native OS CLAP dynamic loading
    with ClapHostBackend(lib_path, plugin_id="com.cleanroom-dsp.test-synth", sr=48_000) as clap:
        clap.set_tempo_bpm(128.0)
        clap.set_param(0, 0.38)  # Filter Cutoff
        clap.set_param(1, 0.30)  # Filter Resonance
        clap.settle(full=True)

        assert abs(clap.get_param(0) - 0.38) < 1e-6
        assert abs(clap.get_param(1) - 0.30) < 1e-6

        model = profile_synth_patch(
            clap,
            name="Self-Test CLAP Poly Synth",
            pid_cutoff=0,
            pid_resonance=1,
            n_frames=1,
            n_harmonics=32,
            sr=48_000,
        )
        ver = verify_synth_capture(clap, model)
        assert ver["mean_corr_pct"] > 99.0, f"CLAP poly synth held-out corr={ver['mean_corr_pct']}%"
        assert ver["mean_mr_stft_db"] < 1.5, f"CLAP poly synth MR-STFT={ver['mean_mr_stft_db']} dB"


def test_linear_phase_onset_detection_and_named_set_param_cli(tmp_path):
    """Verifies `probe_onset_latency` ignores linear-phase FIR pre-ringing and CLI accepts named `--set-param`."""
    from amp_profiler.backends.base import ParamInfo, TargetBackend

    class _LinearPhaseFirBackend(TargetBackend):
        def __init__(self, delay_samples: int = 38):
            self.delay = delay_samples
            # 65-tap windowed-sinc linear-phase FIR centered at `delay_samples` with realistic pre-ringing
            n = np.arange(-24, 25, dtype=np.float64)
            h = np.sinc(0.42 * n) * np.hanning(len(n))
            h /= np.sum(h)
            self.ir = np.zeros(delay_samples + 25, dtype=np.float64)
            self.ir[delay_samples - 24 : delay_samples + 25] = h

        def list_parameters(self) -> list[ParamInfo]:
            return []

        def set_param(self, pid: int, value: float) -> None:
            pass

        def get_param(self, pid: int) -> float:
            return 0.0

        def render_mono(self, x_in: np.ndarray) -> np.ndarray:
            return np.convolve(x_in.astype(np.float64), self.ir)[: len(x_in)].astype(np.float32)

    lp = _LinearPhaseFirBackend(delay_samples=38)
    onset, pk = lp.probe_onset_latency()
    assert onset == 38, f"Expected linear-phase group delay 38, got {onset}"
    assert pk > 3e-4

    # Verify minimum-phase speaker cabinet IR (PDC = 23, acoustic peak at 64) keeps causal onset ~23!
    class _MinPhaseCabBackend(TargetBackend):
        def __init__(self):
            self.latency_samples = 23
            ir = np.zeros(128, dtype=np.float64)
            # Slow acoustic cone rise starting at sample 23, peaking at sample 64
            t = np.arange(0, 105, dtype=np.float64)
            ir[23:] = (t / 41.0) ** 3 * np.exp(-t / 13.5)
            ir[23] = 0.004 * np.max(ir)  # small causal leading tap at PDC=23
            self.ir = ir / np.max(ir)

        def list_parameters(self) -> list[ParamInfo]:
            return [ParamInfo(pid=0, name="Level", min_value=0.0, max_value=100.0, default_value=50.0)]

        def set_param(self, pid: int, value: float) -> None:
            self._v = value

        def get_param(self, pid: int) -> float:
            return getattr(self, "_v", 50.0)

        def render_mono(self, x_in: np.ndarray) -> np.ndarray:
            return np.convolve(x_in.astype(np.float64), self.ir)[: len(x_in)].astype(np.float32)

    cab = _MinPhaseCabBackend()
    cab_onset, _ = cab.probe_onset_latency()
    assert cab_onset == 23, f"Minimum-phase cab IR must keep PDC causal onset 23, got {cab_onset}"
    assert abs(cab.set_param_norm(0, 0.75) - 75.0) < 1e-6

    # Verify CLI `profile-amp-clap` end-to-end on built-in clean-room CLAP FX
    lib_path = _require_clap_lib()
    amp_out = tmp_path / "amp_clap_fx"
    rc_amp = cli_main(
        [
            "profile-amp-clap",
            "--path",
            str(lib_path),
            "--plugin-id",
            "com.cleanroom-dsp.test-gain-fx",
            "--name",
            "Self-Test CLAP Amp",
            "--set-param",
            "Gain=0.9",
            "--auto-onset",
            "--out-dir",
            str(amp_out),
        ]
    )
    assert rc_amp == 0
    assert (amp_out / "captured_amp_weights.rs").is_file()

    # Verify CLI `profile-studio-fx-clap --name ... --set-param 'Gain=0.85'` resolves parameter names cleanly
    out_dir = tmp_path / "named_param_fx"
    rc = cli_main(
        [
            "profile-studio-fx-clap",
            "--path",
            str(lib_path),
            "--plugin-id",
            "com.cleanroom-dsp.test-gain-fx",
            "--fx-type",
            "tape_machine",
            "--name",
            "Named Param Self-Test",
            "--set-param",
            "Gain=0.85",
            "--auto-onset",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "captured_tape_machine_weights.rs").is_file()

    # Verify scorecard output is strictly Windows cp1252 console safe (zero UnicodeEncodeError).
    from amp_profiler.verify import VerificationMetrics, format_scorecard_markdown

    sample_md = format_scorecard_markdown(
        [VerificationMetrics("CP1252 Check", 0, 99.9, -28.0, -28.1, 1.0, 0.01, 0.2, 0.3)]
    )
    sample_md.encode("cp1252")
