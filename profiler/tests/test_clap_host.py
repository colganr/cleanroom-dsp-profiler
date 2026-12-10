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
