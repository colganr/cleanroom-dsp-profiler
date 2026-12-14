"""
Cross-Platform Optional C-ABI Bridge to Compiled `dsp-core-rust` (`libcleanroom_dsp`).

When `dsp-core-rust` is compiled (`cargo build --release`), this bridge runs the exact
Pure-Rust feature evaluators and renderers via `ctypes` for 50-100x faster profiling and
guaranteed bit-exact Python <-> Rust parity. Falls back cleanly to pure Python if unavailable.
"""

from __future__ import annotations

import ctypes
import os
import platform
from pathlib import Path
import numpy as np

AMP_CHANNELS = 180
PEDAL_CHANNELS = 126
PEDAL_FIR_LEN = 256
SYNTH_PARAMS_LEN = 60
SYNTH_VOICING_FIR_LEN = 64

_FP = ctypes.POINTER(ctypes.c_float)
_U32P = ctypes.POINTER(ctypes.c_uint32)
_U8P = ctypes.POINTER(ctypes.c_uint8)


def find_rust_cdylib() -> Path | None:
    """Searches `CLEANROOM_DSP_LIB` env var and standard `dsp-core-rust/target/release` locations."""
    env_p = os.environ.get("CLEANROOM_DSP_LIB", "").strip()
    if env_p and Path(env_p).is_file():
        return Path(env_p)

    sys_name = platform.system()
    if sys_name == "Darwin":
        fname = "libcleanroom_dsp.dylib"
    elif sys_name == "Windows":
        fname = "cleanroom_dsp.dll"
    else:
        fname = "libcleanroom_dsp.so"

    here = Path(__file__).resolve()
    candidates = [
        here.parents[2] / "dsp-core-rust" / "target" / "release" / fname,
        here.parents[2] / "dsp-core-rust" / "target" / "debug" / fname,
        Path.cwd() / "dsp-core-rust" / "target" / "release" / fname,
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


class RustDspBridge:
    """Wraps the compiled `cleanroom_dsp` C ABI library."""

    def __init__(self, lib_path: str | Path | None = None):
        p = Path(lib_path) if lib_path else find_rust_cdylib()
        if p is None or not p.is_file():
            raise FileNotFoundError(
                "Compiled cleanroom_dsp library not found. Build it with `cd dsp-core-rust && cargo build --release`."
            )
        self.path = p
        self.lib = ctypes.CDLL(str(p))

        self.lib.cleanroom_eval_amp_features.argtypes = [
            _FP, ctypes.c_size_t, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            _FP, _FP, _FP,
        ]
        self.lib.cleanroom_eval_amp_features.restype = ctypes.c_int

        self.lib.cleanroom_render_amp_core.argtypes = [
            _FP, ctypes.c_size_t, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            _FP, _FP,
        ]
        self.lib.cleanroom_render_amp_core.restype = ctypes.c_int

        self.lib.cleanroom_eval_pedal_features.argtypes = [
            _FP, _FP, ctypes.c_size_t, ctypes.c_int, _FP, _FP,
        ]
        self.lib.cleanroom_eval_pedal_features.restype = ctypes.c_int

        self.lib.cleanroom_render_pedal_engine.argtypes = [
            _FP, ctypes.c_size_t, ctypes.c_int, ctypes.c_float, ctypes.c_float,
            _FP, _FP, _FP, _FP,
        ]
        self.lib.cleanroom_render_pedal_engine.restype = ctypes.c_int

        self.lib.cleanroom_eval_envelope_filter.argtypes = [
            _FP, ctypes.c_size_t, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int,
            _FP, _FP,
        ]
        self.lib.cleanroom_eval_envelope_filter.restype = ctypes.c_int

        self._has_env_v2 = hasattr(self.lib, "cleanroom_eval_envelope_filter_v2")
        if self._has_env_v2:
            self.lib.cleanroom_eval_envelope_filter_v2.argtypes = [
                _FP, ctypes.c_size_t, ctypes.c_float,
                ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int,
                _FP, _FP,
            ]
            self.lib.cleanroom_eval_envelope_filter_v2.restype = ctypes.c_int

        self._has_synth_v2 = hasattr(self.lib, "cleanroom_render_synth_midi")
        if self._has_synth_v2:
            self.lib.cleanroom_eval_dadsr_curve.argtypes = [
                ctypes.c_size_t, ctypes.c_float, ctypes.c_size_t, ctypes.c_size_t, _FP, _FP,
            ]
            self.lib.cleanroom_eval_dadsr_curve.restype = ctypes.c_int

            self.lib.cleanroom_eval_zdf_filter.argtypes = [
                _FP, _FP, ctypes.c_size_t, ctypes.c_float, ctypes.c_float, _FP, _FP,
            ]
            self.lib.cleanroom_eval_zdf_filter.restype = ctypes.c_int

            self.lib.cleanroom_render_synth_midi.argtypes = [
                ctypes.c_size_t, ctypes.c_float, _FP,
                ctypes.c_size_t, ctypes.c_size_t, _FP, _FP,
                _U32P, _U8P, _U8P, _U8P, ctypes.c_size_t,
                _FP, _FP, _FP, _FP,
            ]
            self.lib.cleanroom_render_synth_midi.restype = ctypes.c_int

        self._has_studio_v21 = hasattr(self.lib, "cleanroom_eval_chorus_flanger")
        if self._has_studio_v21:
            stereo_sig = [_FP, _FP, ctypes.c_size_t, ctypes.c_float, _FP, _FP, _FP]
            for fn_name in (
                "cleanroom_eval_chorus_flanger",
                "cleanroom_eval_phaser",
                "cleanroom_eval_fdn_reverb",
                "cleanroom_eval_program_dynamics",
                "cleanroom_eval_tape_machine",
            ):
                fn = getattr(self.lib, fn_name)
                fn.argtypes = stereo_sig
                fn.restype = ctypes.c_int

            self._has_tape_v2 = hasattr(self.lib, "cleanroom_eval_tape_machine_v2")
            if self._has_tape_v2:
                self.lib.cleanroom_eval_tape_machine_v2.argtypes = stereo_sig
                self.lib.cleanroom_eval_tape_machine_v2.restype = ctypes.c_int

            self._has_tape_v3 = hasattr(self.lib, "cleanroom_eval_tape_machine_v3")
            if self._has_tape_v3:
                self.lib.cleanroom_eval_tape_machine_v3.argtypes = [
                    _FP, _FP, ctypes.c_size_t, ctypes.c_float, _FP, _FP, _FP, _FP, _FP
                ]
                self.lib.cleanroom_eval_tape_machine_v3.restype = ctypes.c_int

            self._has_fdn_v2 = hasattr(self.lib, "cleanroom_eval_fdn_reverb_v2")
            if self._has_fdn_v2:
                self.lib.cleanroom_eval_fdn_reverb_v2.argtypes = stereo_sig
                self.lib.cleanroom_eval_fdn_reverb_v2.restype = ctypes.c_int

            self._has_fdn_v3 = hasattr(self.lib, "cleanroom_eval_fdn_reverb_v3")
            if self._has_fdn_v3:
                self.lib.cleanroom_eval_fdn_reverb_v3.argtypes = stereo_sig
                self.lib.cleanroom_eval_fdn_reverb_v3.restype = ctypes.c_int

            self._has_fdn_v4 = hasattr(self.lib, "cleanroom_eval_fdn_reverb_v4")
            if self._has_fdn_v4:
                self.lib.cleanroom_eval_fdn_reverb_v4.argtypes = stereo_sig
                self.lib.cleanroom_eval_fdn_reverb_v4.restype = ctypes.c_int

            self._has_fdn_v5 = hasattr(self.lib, "cleanroom_eval_fdn_reverb_v5")
            if self._has_fdn_v5:
                self.lib.cleanroom_eval_fdn_reverb_v5.argtypes = stereo_sig
                self.lib.cleanroom_eval_fdn_reverb_v5.restype = ctypes.c_int

            self._has_prog_dyn_v2 = hasattr(self.lib, "cleanroom_eval_program_dynamics_v2")
            if self._has_prog_dyn_v2:
                self.lib.cleanroom_eval_program_dynamics_v2.argtypes = stereo_sig
                self.lib.cleanroom_eval_program_dynamics_v2.restype = ctypes.c_int

            self._has_stereo_conv = hasattr(self.lib, "cleanroom_eval_stereo_conv_reverb")
            if self._has_stereo_conv:
                self.lib.cleanroom_eval_stereo_conv_reverb.argtypes = [
                    _FP, _FP, ctypes.c_size_t, ctypes.c_float,
                    _FP, ctypes.c_size_t, ctypes.c_size_t,
                    _FP, _FP, _FP,
                ]
                self.lib.cleanroom_eval_stereo_conv_reverb.restype = ctypes.c_int

            self._has_stereo_conv_v2 = hasattr(self.lib, "cleanroom_eval_stereo_conv_reverb_v2")
            if self._has_stereo_conv_v2:
                self.lib.cleanroom_eval_stereo_conv_reverb_v2.argtypes = [
                    _FP, _FP, ctypes.c_size_t, ctypes.c_float,
                    _FP, ctypes.c_size_t, ctypes.c_size_t,
                    _FP, ctypes.c_size_t, _FP, _FP, _FP, _FP,
                ]
                self.lib.cleanroom_eval_stereo_conv_reverb_v2.restype = ctypes.c_int

            self._has_console_eq = hasattr(self.lib, "cleanroom_eval_console_eq")
            if self._has_console_eq:
                self.lib.cleanroom_eval_console_eq.argtypes = stereo_sig
                self.lib.cleanroom_eval_console_eq.restype = ctypes.c_int

            self._has_console_eq_v2 = hasattr(self.lib, "cleanroom_eval_console_eq_v2")
            if self._has_console_eq_v2:
                self.lib.cleanroom_eval_console_eq_v2.argtypes = [
                    _FP, _FP, ctypes.c_size_t, ctypes.c_float, _FP, _FP, _FP, _FP, _FP,
                ]
                self.lib.cleanroom_eval_console_eq_v2.restype = ctypes.c_int

            self._has_wavenet_amp = hasattr(self.lib, "cleanroom_eval_wavenet_amp")
            if self._has_wavenet_amp:
                self.lib.cleanroom_eval_wavenet_amp.argtypes = [
                    _FP, ctypes.c_size_t, ctypes.c_float, ctypes.c_float,
                    ctypes.c_size_t, _U32P, ctypes.c_size_t,
                    _FP, ctypes.c_size_t, _FP,
                ]
                self.lib.cleanroom_eval_wavenet_amp.restype = ctypes.c_int

            self._has_rotary_speaker = hasattr(self.lib, "cleanroom_eval_rotary_speaker")
            if self._has_rotary_speaker:
                self.lib.cleanroom_eval_rotary_speaker.argtypes = stereo_sig
                self.lib.cleanroom_eval_rotary_speaker.restype = ctypes.c_int

            self._has_rotary_cab_fir = hasattr(self.lib, "cleanroom_eval_rotary_speaker_with_cab_fir")
            if self._has_rotary_cab_fir:
                self.lib.cleanroom_eval_rotary_speaker_with_cab_fir.argtypes = [
                    _FP, _FP, ctypes.c_size_t, ctypes.c_float, _FP, _FP, _FP, _FP, _FP
                ]
                self.lib.cleanroom_eval_rotary_speaker_with_cab_fir.restype = ctypes.c_int

            self._has_rotary_v2 = hasattr(self.lib, "cleanroom_eval_rotary_speaker_v2")
            if self._has_rotary_v2:
                self.lib.cleanroom_eval_rotary_speaker_v2.argtypes = [
                    _FP, _FP, ctypes.c_size_t, ctypes.c_float, _FP, _FP, _FP, _FP, _FP
                ]
                self.lib.cleanroom_eval_rotary_speaker_v2.restype = ctypes.c_int

            self._has_rotary_v3 = hasattr(self.lib, "cleanroom_eval_rotary_speaker_v3")
            if self._has_rotary_v3:
                self.lib.cleanroom_eval_rotary_speaker_v3.argtypes = [
                    _FP, _FP, ctypes.c_size_t, ctypes.c_float, _FP, _FP, _FP, _FP, _FP
                ]
                self.lib.cleanroom_eval_rotary_speaker_v3.restype = ctypes.c_int

            self._has_tube_spine = hasattr(self.lib, "cleanroom_eval_tube_spine_preamp")
            if self._has_tube_spine:
                spine_sig = [_FP, ctypes.c_size_t, ctypes.c_float, _FP, _FP]
                self.lib.cleanroom_eval_tube_spine_preamp.argtypes = spine_sig
                self.lib.cleanroom_eval_tube_spine_preamp.restype = ctypes.c_int
                self.lib.cleanroom_eval_tube_spine_power.argtypes = spine_sig
                self.lib.cleanroom_eval_tube_spine_power.restype = ctypes.c_int

            phased_sig = [_FP, _FP, ctypes.c_size_t, ctypes.c_float, ctypes.c_float, _FP, _FP, _FP]
            for fn_name in (
                "cleanroom_eval_chorus_flanger_phased",
                "cleanroom_eval_chorus_flanger_v2_phased",
                "cleanroom_eval_phaser_phased",
            ):
                if hasattr(self.lib, fn_name):
                    fn = getattr(self.lib, fn_name)
                    fn.argtypes = phased_sig
                    fn.restype = ctypes.c_int

            self._has_chorus_v2 = hasattr(self.lib, "cleanroom_eval_chorus_flanger_v2_phased")
            if hasattr(self.lib, "cleanroom_eval_chorus_flanger_v2"):
                self.lib.cleanroom_eval_chorus_flanger_v2.argtypes = stereo_sig
                self.lib.cleanroom_eval_chorus_flanger_v2.restype = ctypes.c_int

            self.lib.cleanroom_eval_fuzz_rectifier.argtypes = [
                _FP, ctypes.c_size_t, ctypes.c_float, _FP, _FP,
            ]
            self.lib.cleanroom_eval_fuzz_rectifier.restype = ctypes.c_int

        self._has_clap_host = hasattr(self.lib, "cleanroom_clap_open")
        if self._has_clap_host:
            self.lib.cleanroom_clap_inspect_bundle.argtypes = [
                ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t,
            ]
            self.lib.cleanroom_clap_inspect_bundle.restype = ctypes.c_int

            self.lib.cleanroom_clap_open.argtypes = [
                ctypes.c_char_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_double, ctypes.c_uint32,
            ]
            self.lib.cleanroom_clap_open.restype = ctypes.c_void_p

            self.lib.cleanroom_clap_close.argtypes = [ctypes.c_void_p]
            self.lib.cleanroom_clap_close.restype = None

            self.lib.cleanroom_clap_get_info_json.argtypes = [
                ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
            ]
            self.lib.cleanroom_clap_get_info_json.restype = ctypes.c_int

            self.lib.cleanroom_clap_set_param.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32, ctypes.c_double,
            ]
            self.lib.cleanroom_clap_set_param.restype = ctypes.c_int

            self.lib.cleanroom_clap_get_param.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_double),
            ]
            self.lib.cleanroom_clap_get_param.restype = ctypes.c_int

            self.lib.cleanroom_clap_set_bpm.argtypes = [ctypes.c_void_p, ctypes.c_double]
            self.lib.cleanroom_clap_set_bpm.restype = ctypes.c_int

            self.lib.cleanroom_clap_settle.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
            ]
            self.lib.cleanroom_clap_settle.restype = ctypes.c_int

            self.lib.cleanroom_clap_render.argtypes = [
                ctypes.c_void_p, _FP, _FP, ctypes.c_size_t,
                _U32P, _U8P, _U8P, _U8P, ctypes.c_size_t,
                _FP, _FP,
            ]
            self.lib.cleanroom_clap_render.restype = ctypes.c_int

    def eval_amp_features(
        self,
        u_in: np.ndarray,
        sr: float = 48_000.0,
        cp0: float = 0.212,
        cn0: float = 0.227,
        knee: float = 2.9,
        bloom_alpha: float = 0.18,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        u = np.ascontiguousarray(u_in, dtype=np.float32)
        n = len(u)
        phi = np.zeros((n, AMP_CHANNELS), dtype=np.float32)
        sat0 = np.zeros(n, dtype=np.float32)
        shelf = np.zeros(2, dtype=np.float32)
        rc = self.lib.cleanroom_eval_amp_features(
            u.ctypes.data_as(_FP), n, float(sr),
            float(cp0), float(cn0), float(knee), float(bloom_alpha),
            phi.ctypes.data_as(_FP), sat0.ctypes.data_as(_FP), shelf.ctypes.data_as(_FP),
        )
        if rc != 0:
            raise RuntimeError(f"cleanroom_eval_amp_features failed with code {rc}")
        return phi, sat0, float(shelf[0]), float(shelf[1])

    def render_amp_core(
        self,
        u_in: np.ndarray,
        weights_180: np.ndarray,
        sr: float = 48_000.0,
        cp0: float = 0.212,
        cn0: float = 0.227,
        knee: float = 2.9,
        bloom_alpha: float = 0.18,
    ) -> np.ndarray:
        u = np.ascontiguousarray(u_in, dtype=np.float32)
        w = np.ascontiguousarray(weights_180, dtype=np.float32)
        y = np.zeros(len(u), dtype=np.float32)
        rc = self.lib.cleanroom_render_amp_core(
            u.ctypes.data_as(_FP), len(u), float(sr),
            float(cp0), float(cn0), float(knee), float(bloom_alpha),
            w.ctypes.data_as(_FP), y.ctypes.data_as(_FP),
        )
        if rc != 0:
            raise RuntimeError(f"cleanroom_render_amp_core failed with code {rc}")
        return y

    def eval_pedal_features(
        self,
        x_in: np.ndarray,
        u_pre: np.ndarray,
        subtract_dry: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        x = np.ascontiguousarray(x_in, dtype=np.float32)
        u = np.ascontiguousarray(u_pre, dtype=np.float32)
        n = min(len(x), len(u))
        psi = np.zeros((n, PEDAL_CHANNELS), dtype=np.float32)
        ub = np.zeros(n, dtype=np.float32)
        rc = self.lib.cleanroom_eval_pedal_features(
            x.ctypes.data_as(_FP), u.ctypes.data_as(_FP), n,
            1 if subtract_dry else 0,
            psi.ctypes.data_as(_FP), ub.ctypes.data_as(_FP),
        )
        if rc != 0:
            raise RuntimeError(f"cleanroom_eval_pedal_features failed with code {rc}")
        return psi, ub

    def render_pedal_engine(
        self,
        x_in: np.ndarray,
        pre_ir: np.ndarray,
        post_ir: np.ndarray,
        weights_126: np.ndarray,
        subtract_dry: bool = False,
        level_gain: float = 1.0,
        mix: float = 1.0,
    ) -> np.ndarray:
        x = np.ascontiguousarray(x_in, dtype=np.float32)
        pre = np.ascontiguousarray(pre_ir, dtype=np.float32)
        post = np.ascontiguousarray(post_ir, dtype=np.float32)
        w = np.ascontiguousarray(weights_126, dtype=np.float32)
        y = np.zeros(len(x), dtype=np.float32)
        rc = self.lib.cleanroom_render_pedal_engine(
            x.ctypes.data_as(_FP), len(x), 1 if subtract_dry else 0,
            float(level_gain), float(mix),
            pre.ctypes.data_as(_FP), post.ctypes.data_as(_FP),
            w.ctypes.data_as(_FP), y.ctypes.data_as(_FP),
        )
        if rc != 0:
            raise RuntimeError(f"cleanroom_render_pedal_engine failed with code {rc}")
        return y

    def eval_envelope_filter(
        self,
        x_in: np.ndarray,
        params_14: np.ndarray,
        sr: float = 48_000.0,
        drive_knob: float = 0.60,
        peak_q_scale: float = 1.0,
        slow_mult: float = 1.0,
        sweep_down: bool = False,
    ) -> np.ndarray:
        x = np.ascontiguousarray(x_in, dtype=np.float32)
        p = np.ascontiguousarray(params_14, dtype=np.float32)
        if len(p) != 14:
            raise ValueError(f"Expected 14 envelope filter params, got {len(p)}")
        y = np.zeros(len(x), dtype=np.float32)
        rc = self.lib.cleanroom_eval_envelope_filter(
            x.ctypes.data_as(_FP), len(x), float(sr),
            float(drive_knob), float(peak_q_scale), float(slow_mult),
            1 if sweep_down else 0,
            p.ctypes.data_as(_FP), y.ctypes.data_as(_FP),
        )
        if rc != 0:
            raise RuntimeError(f"cleanroom_eval_envelope_filter failed with code {rc}")
        return y

    def eval_envelope_filter_v2(
        self,
        x_in: np.ndarray,
        params_17: np.ndarray,
        sr: float = 48_000.0,
        drive_knob: float = 0.60,
        peak_q_scale: float = 1.0,
        slow_mult: float = 1.0,
        sweep_down: bool = False,
    ) -> np.ndarray:
        if not self._has_env_v2:
            raise AttributeError(
                "Compiled cleanroom_dsp library predates v1.2 (missing cleanroom_eval_envelope_filter_v2). "
                "Rebuild with `cd dsp-core-rust && cargo build --release`."
            )
        x = np.ascontiguousarray(x_in, dtype=np.float32)
        p = np.ascontiguousarray(params_17, dtype=np.float32)
        if len(p) != 17:
            raise ValueError(f"Expected 17 envelope filter v2 params, got {len(p)}")
        y = np.zeros(len(x), dtype=np.float32)
        rc = self.lib.cleanroom_eval_envelope_filter_v2(
            x.ctypes.data_as(_FP), len(x), float(sr),
            float(drive_knob), float(peak_q_scale), float(slow_mult),
            1 if sweep_down else 0,
            p.ctypes.data_as(_FP), y.ctypes.data_as(_FP),
        )
        if rc != 0:
            raise RuntimeError(f"cleanroom_eval_envelope_filter_v2 failed with code {rc}")
        return y

    def eval_dadsr_curve(
        self,
        n_samples: int,
        sr: float,
        note_on_idx: int,
        note_off_idx: int,
        params_9: np.ndarray,
    ) -> np.ndarray:
        if not self._has_synth_v2:
            raise AttributeError(
                "Compiled cleanroom_dsp library predates v2.0 (missing cleanroom_eval_dadsr_curve). "
                "Rebuild with `cd dsp-core-rust && cargo build --release`."
            )
        p = np.ascontiguousarray(params_9, dtype=np.float32)
        if len(p) != 9:
            raise ValueError(f"Expected 9 DADSR params, got {len(p)}")
        out = np.zeros(int(n_samples), dtype=np.float32)
        rc = self.lib.cleanroom_eval_dadsr_curve(
            int(n_samples), float(sr), int(note_on_idx), int(note_off_idx),
            p.ctypes.data_as(_FP), out.ctypes.data_as(_FP),
        )
        if rc != 0:
            raise RuntimeError(f"cleanroom_eval_dadsr_curve failed with code {rc}")
        return out

    def eval_zdf_filter(
        self,
        x_in: np.ndarray,
        fc_hz: np.ndarray,
        sr: float,
        res_01: float,
        params_6: np.ndarray,
    ) -> np.ndarray:
        if not self._has_synth_v2:
            raise AttributeError(
                "Compiled cleanroom_dsp library predates v2.0 (missing cleanroom_eval_zdf_filter). "
                "Rebuild with `cd dsp-core-rust && cargo build --release`."
            )
        x = np.ascontiguousarray(x_in, dtype=np.float32)
        fc = np.ascontiguousarray(fc_hz, dtype=np.float32)
        p = np.ascontiguousarray(params_6, dtype=np.float32)
        n = min(len(x), len(fc))
        if len(p) != 6:
            raise ValueError(f"Expected 6 ZDF filter params, got {len(p)}")
        y = np.zeros(n, dtype=np.float32)
        rc = self.lib.cleanroom_eval_zdf_filter(
            x.ctypes.data_as(_FP), fc.ctypes.data_as(_FP), n,
            float(sr), float(res_01), p.ctypes.data_as(_FP), y.ctypes.data_as(_FP),
        )
        if rc != 0:
            raise RuntimeError(f"cleanroom_eval_zdf_filter failed with code {rc}")
        return y

    def render_synth_midi(
        self,
        n_samples: int,
        sr: float,
        params_60: np.ndarray,
        events: list,
        wt_cos: np.ndarray | None = None,
        wt_sin: np.ndarray | None = None,
        voicing_fir_l: np.ndarray | None = None,
        voicing_fir_r: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self._has_synth_v2:
            raise AttributeError(
                "Compiled cleanroom_dsp library predates v2.0 (missing cleanroom_render_synth_midi). "
                "Rebuild with `cd dsp-core-rust && cargo build --release`."
            )
        p = np.ascontiguousarray(params_60, dtype=np.float32)
        if len(p) != SYNTH_PARAMS_LEN:
            raise ValueError(f"Expected {SYNTH_PARAMS_LEN} synth params, got {len(p)}")

        n_frames = 0
        n_harm = 0
        cos_ptr = _FP()
        sin_ptr = _FP()
        if wt_cos is not None and wt_sin is not None:
            c2 = np.ascontiguousarray(wt_cos, dtype=np.float32)
            s2 = np.ascontiguousarray(wt_sin, dtype=np.float32)
            if c2.ndim == 1:
                c2 = c2[None, :]
                s2 = s2[None, :]
            n_frames, n_harm = c2.shape
            cos_ptr = c2.ctypes.data_as(_FP)
            sin_ptr = s2.ctypes.data_as(_FP)

        sorted_ev = sorted(events, key=lambda e: int(e.sample_offset))
        n_ev = len(sorted_ev)
        if n_ev > 0:
            offsets = np.ascontiguousarray([int(e.sample_offset) for e in sorted_ev], dtype=np.uint32)
            statuses = np.ascontiguousarray([int(e.status) & 0xFF for e in sorted_ev], dtype=np.uint8)
            d1s = np.ascontiguousarray([int(e.data1) & 0x7F for e in sorted_ev], dtype=np.uint8)
            d2s = np.ascontiguousarray([int(e.data2) & 0x7F for e in sorted_ev], dtype=np.uint8)
            off_ptr = offsets.ctypes.data_as(_U32P)
            st_ptr = statuses.ctypes.data_as(_U8P)
            d1_ptr = d1s.ctypes.data_as(_U8P)
            d2_ptr = d2s.ctypes.data_as(_U8P)
        else:
            off_ptr = _U32P()
            st_ptr = _U8P()
            d1_ptr = _U8P()
            d2_ptr = _U8P()

        fl_ptr = _FP()
        fr_ptr = _FP()
        if voicing_fir_l is not None and voicing_fir_r is not None:
            fl_arr = np.ascontiguousarray(voicing_fir_l, dtype=np.float32)
            fr_arr = np.ascontiguousarray(voicing_fir_r, dtype=np.float32)
            if len(fl_arr) == SYNTH_VOICING_FIR_LEN and len(fr_arr) == SYNTH_VOICING_FIR_LEN:
                fl_ptr = fl_arr.ctypes.data_as(_FP)
                fr_ptr = fr_arr.ctypes.data_as(_FP)

        n = int(n_samples)
        out_l = np.zeros(n, dtype=np.float32)
        out_r = np.zeros(n, dtype=np.float32)
        rc = self.lib.cleanroom_render_synth_midi(
            n, float(sr), p.ctypes.data_as(_FP),
            n_frames, n_harm, cos_ptr, sin_ptr,
            off_ptr, st_ptr, d1_ptr, d2_ptr, n_ev,
            fl_ptr, fr_ptr,
            out_l.ctypes.data_as(_FP), out_r.ctypes.data_as(_FP),
        )
        if rc != 0:
            raise RuntimeError(f"cleanroom_render_synth_midi failed with code {rc}")
        return out_l, out_r

    def _call_stereo_v21(
        self,
        fn_name: str,
        expected_p: int,
        in_l: np.ndarray,
        in_r: np.ndarray,
        params: np.ndarray,
        sr: float = 48_000.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self._has_studio_v21:
            raise AttributeError(f"Compiled cleanroom_dsp predates v2.1 (missing {fn_name}).")
        xl = np.ascontiguousarray(in_l, dtype=np.float32)
        xr = np.ascontiguousarray(in_r, dtype=np.float32)
        p = np.ascontiguousarray(params, dtype=np.float32)
        if len(p) != expected_p:
            raise ValueError(f"{fn_name} expected {expected_p} params, got {len(p)}")
        n = min(len(xl), len(xr))
        ol = np.zeros(n, dtype=np.float32)
        or_ = np.zeros(n, dtype=np.float32)
        fn = getattr(self.lib, fn_name)
        rc = fn(
            xl.ctypes.data_as(_FP), xr.ctypes.data_as(_FP), n, float(sr),
            p.ctypes.data_as(_FP), ol.ctypes.data_as(_FP), or_.ctypes.data_as(_FP),
        )
        if rc != 0:
            raise RuntimeError(f"{fn_name} failed with code {rc}")
        return ol, or_

    def eval_chorus_flanger(
        self,
        in_l: np.ndarray,
        in_r: np.ndarray,
        params_11: np.ndarray,
        sr: float = 48_000.0,
        init_phase: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        p = np.ascontiguousarray(params_11, dtype=np.float32)
        if len(p) >= 14:
            if not getattr(self, "_has_chorus_v2", False):
                raise AttributeError("Compiled cleanroom_dsp missing cleanroom_eval_chorus_flanger_v2_phased")
            xl = np.ascontiguousarray(in_l, dtype=np.float32)
            xr = np.ascontiguousarray(in_r, dtype=np.float32)
            p14 = np.ascontiguousarray(p[:14], dtype=np.float32)
            n = min(len(xl), len(xr))
            ol = np.zeros(n, dtype=np.float32)
            or_ = np.zeros(n, dtype=np.float32)
            rc = self.lib.cleanroom_eval_chorus_flanger_v2_phased(
                xl.ctypes.data_as(_FP), xr.ctypes.data_as(_FP), n, float(sr), float(init_phase),
                p14.ctypes.data_as(_FP), ol.ctypes.data_as(_FP), or_.ctypes.data_as(_FP),
            )
            if rc != 0:
                raise RuntimeError(f"cleanroom_eval_chorus_flanger_v2_phased failed with code {rc}")
            return ol, or_
        if abs(float(init_phase)) > 1e-9 and hasattr(self.lib, "cleanroom_eval_chorus_flanger_phased"):
            xl = np.ascontiguousarray(in_l, dtype=np.float32)
            xr = np.ascontiguousarray(in_r, dtype=np.float32)
            n = min(len(xl), len(xr))
            ol = np.zeros(n, dtype=np.float32)
            or_ = np.zeros(n, dtype=np.float32)
            rc = self.lib.cleanroom_eval_chorus_flanger_phased(
                xl.ctypes.data_as(_FP), xr.ctypes.data_as(_FP), n, float(sr), float(init_phase),
                p.ctypes.data_as(_FP), ol.ctypes.data_as(_FP), or_.ctypes.data_as(_FP),
            )
            if rc != 0:
                raise RuntimeError(f"cleanroom_eval_chorus_flanger_phased failed with code {rc}")
            return ol, or_
        return self._call_stereo_v21("cleanroom_eval_chorus_flanger", 11, in_l, in_r, p, sr)

    def eval_phaser(
        self,
        in_l: np.ndarray,
        in_r: np.ndarray,
        params_11: np.ndarray,
        sr: float = 48_000.0,
        init_phase: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        if abs(float(init_phase)) > 1e-9 and hasattr(self.lib, "cleanroom_eval_phaser_phased"):
            xl = np.ascontiguousarray(in_l, dtype=np.float32)
            xr = np.ascontiguousarray(in_r, dtype=np.float32)
            p = np.ascontiguousarray(params_11, dtype=np.float32)
            n = min(len(xl), len(xr))
            ol = np.zeros(n, dtype=np.float32)
            or_ = np.zeros(n, dtype=np.float32)
            rc = self.lib.cleanroom_eval_phaser_phased(
                xl.ctypes.data_as(_FP), xr.ctypes.data_as(_FP), n, float(sr), float(init_phase),
                p.ctypes.data_as(_FP), ol.ctypes.data_as(_FP), or_.ctypes.data_as(_FP),
            )
            if rc != 0:
                raise RuntimeError(f"cleanroom_eval_phaser_phased failed with code {rc}")
            return ol, or_
        return self._call_stereo_v21("cleanroom_eval_phaser", 11, in_l, in_r, params_11, sr)

    def eval_fdn_reverb(
        self, in_l: np.ndarray, in_r: np.ndarray, params: np.ndarray, sr: float = 48_000.0
    ) -> tuple[np.ndarray, np.ndarray]:
        p = np.ascontiguousarray(params, dtype=np.float32)
        if len(p) >= 16 and getattr(self, "_has_fdn_v5", False):
            return self._call_stereo_v21("cleanroom_eval_fdn_reverb_v5", 16, in_l, in_r, p[:16], sr)
        if len(p) >= 15 and getattr(self, "_has_fdn_v4", False):
            return self._call_stereo_v21("cleanroom_eval_fdn_reverb_v4", 15, in_l, in_r, p[:15], sr)
        if len(p) >= 14 and getattr(self, "_has_fdn_v3", False):
            return self._call_stereo_v21("cleanroom_eval_fdn_reverb_v3", 14, in_l, in_r, p[:14], sr)
        if len(p) >= 12 and getattr(self, "_has_fdn_v2", False):
            return self._call_stereo_v21("cleanroom_eval_fdn_reverb_v2", 12, in_l, in_r, p[:12], sr)
        return self._call_stereo_v21("cleanroom_eval_fdn_reverb", 10, in_l, in_r, p[:10], sr)

    def eval_program_dynamics(
        self, in_l: np.ndarray, in_r: np.ndarray, params: np.ndarray, sr: float = 48_000.0
    ) -> tuple[np.ndarray, np.ndarray]:
        p = np.ascontiguousarray(params, dtype=np.float32)
        if len(p) >= 17 and getattr(self, "_has_prog_dyn_v2", False):
            return self._call_stereo_v21("cleanroom_eval_program_dynamics_v2", 17, in_l, in_r, p[:17], sr)
        return self._call_stereo_v21("cleanroom_eval_program_dynamics", 14, in_l, in_r, p[:14], sr)

    def eval_stereo_conv_reverb(
        self,
        in_l: np.ndarray,
        in_r: np.ndarray,
        basis_4d: np.ndarray,
        params_10: np.ndarray,
        sr: float = 48_000.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not getattr(self, "_has_stereo_conv", False):
            raise AttributeError("Compiled cleanroom_dsp predates v2.6 (missing cleanroom_eval_stereo_conv_reverb).")
        xl = np.ascontiguousarray(in_l, dtype=np.float32)
        xr = np.ascontiguousarray(in_r, dtype=np.float32)
        b = np.ascontiguousarray(basis_4d, dtype=np.float32)
        if b.ndim != 3 or b.shape[1] != 4:
            raise ValueError(f"Expected basis_4d shape (num_basis, 4, ir_len), got {b.shape}")
        num_basis, _, ir_len = b.shape
        p = np.ascontiguousarray(params_10, dtype=np.float32)
        if len(p) != 10:
            raise ValueError(f"Expected 10 StereoConvParams, got {len(p)}")
        n = min(len(xl), len(xr))
        ol = np.zeros(n, dtype=np.float32)
        or_ = np.zeros(n, dtype=np.float32)
        rc = self.lib.cleanroom_eval_stereo_conv_reverb(
            xl.ctypes.data_as(_FP),
            xr.ctypes.data_as(_FP),
            n,
            float(sr),
            b.ctypes.data_as(_FP),
            int(num_basis),
            int(ir_len),
            p.ctypes.data_as(_FP),
            ol.ctypes.data_as(_FP),
            or_.ctypes.data_as(_FP),
        )
        if rc != 0:
            raise RuntimeError(f"cleanroom_eval_stereo_conv_reverb failed with code {rc}")
        return ol, or_

    def eval_console_eq(
        self, in_l: np.ndarray, in_r: np.ndarray, params_26: np.ndarray, sr: float = 48_000.0
    ) -> tuple[np.ndarray, np.ndarray]:
        if not getattr(self, "_has_console_eq", False):
            raise AttributeError("Compiled cleanroom_dsp predates v3.0 (missing cleanroom_eval_console_eq).")
        return self._call_stereo_v21("cleanroom_eval_console_eq", 26, in_l, in_r, params_26, sr)

    def eval_tube_spine_preamp(
        self, u_in: np.ndarray, params_18: np.ndarray, sr: float = 48_000.0
    ) -> np.ndarray:
        if not getattr(self, "_has_tube_spine", False):
            raise AttributeError("Compiled cleanroom_dsp predates v3.0 (missing cleanroom_eval_tube_spine_preamp).")
        x = np.ascontiguousarray(u_in, dtype=np.float32)
        p = np.ascontiguousarray(params_18, dtype=np.float32)
        if len(p) != 18:
            raise ValueError(f"Expected 18 TubeSpineParams, got {len(p)}")
        y = np.zeros(len(x), dtype=np.float32)
        rc = self.lib.cleanroom_eval_tube_spine_preamp(
            x.ctypes.data_as(_FP), len(x), float(sr), p.ctypes.data_as(_FP), y.ctypes.data_as(_FP)
        )
        if rc != 0:
            raise RuntimeError(f"cleanroom_eval_tube_spine_preamp failed with code {rc}")
        return y

    def eval_tube_spine_power(
        self, y_pi: np.ndarray, params_18: np.ndarray, sr: float = 48_000.0
    ) -> np.ndarray:
        if not getattr(self, "_has_tube_spine", False):
            raise AttributeError("Compiled cleanroom_dsp predates v3.0 (missing cleanroom_eval_tube_spine_power).")
        x = np.ascontiguousarray(y_pi, dtype=np.float32)
        p = np.ascontiguousarray(params_18, dtype=np.float32)
        if len(p) != 18:
            raise ValueError(f"Expected 18 TubeSpineParams, got {len(p)}")
        y = np.zeros(len(x), dtype=np.float32)
        rc = self.lib.cleanroom_eval_tube_spine_power(
            x.ctypes.data_as(_FP), len(x), float(sr), p.ctypes.data_as(_FP), y.ctypes.data_as(_FP)
        )
        if rc != 0:
            raise RuntimeError(f"cleanroom_eval_tube_spine_power failed with code {rc}")
        return y

    def eval_tape_machine(
        self,
        in_l: np.ndarray,
        in_r: np.ndarray,
        params: np.ndarray,
        sr: float = 48_000.0,
        head_fir_l: np.ndarray | None = None,
        head_fir_r: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        p = np.ascontiguousarray(params, dtype=np.float32)
        if head_fir_l is not None and head_fir_r is not None and getattr(self, "_has_tape_v3", False):
            xl = np.ascontiguousarray(in_l, dtype=np.float32)
            xr = np.ascontiguousarray(in_r, dtype=np.float32)
            p13 = p[:13] if len(p) >= 13 else np.concatenate([p[:12], np.array([0.0], dtype=np.float32)])
            p13 = np.ascontiguousarray(p13, dtype=np.float32)
            fl = np.ascontiguousarray(head_fir_l[:256], dtype=np.float32)
            fr = np.ascontiguousarray(head_fir_r[:256], dtype=np.float32)
            if len(fl) < 256:
                fl = np.pad(fl, (0, 256 - len(fl)))
            if len(fr) < 256:
                fr = np.pad(fr, (0, 256 - len(fr)))
            n = min(len(xl), len(xr))
            ol = np.zeros(n, dtype=np.float32)
            or_ = np.zeros(n, dtype=np.float32)
            rc = self.lib.cleanroom_eval_tape_machine_v3(
                xl.ctypes.data_as(_FP),
                xr.ctypes.data_as(_FP),
                n,
                float(sr),
                p13.ctypes.data_as(_FP),
                fl.ctypes.data_as(_FP),
                fr.ctypes.data_as(_FP),
                ol.ctypes.data_as(_FP),
                or_.ctypes.data_as(_FP),
            )
            if rc != 0:
                raise RuntimeError(f"cleanroom_eval_tape_machine_v3 failed with code {rc}")
            return ol, or_
        if len(p) >= 13 and getattr(self, "_has_tape_v2", False):
            return self._call_stereo_v21("cleanroom_eval_tape_machine_v2", 13, in_l, in_r, p[:13], sr)
        return self._call_stereo_v21("cleanroom_eval_tape_machine", 12, in_l, in_r, p[:12], sr)

    def eval_rotary_speaker(
        self,
        in_l: np.ndarray,
        in_r: np.ndarray,
        params_16: np.ndarray,
        sr: float = 48_000.0,
        cab_fir_l: np.ndarray | None = None,
        cab_fir_r: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not getattr(self, "_has_rotary_speaker", False):
            raise AttributeError("Compiled cleanroom_dsp predates v3.1 (missing cleanroom_eval_rotary_speaker).")
        p = np.ascontiguousarray(params_16, dtype=np.float32)
        if len(p) >= 18 and getattr(self, "_has_rotary_v3", False):
            xl = np.ascontiguousarray(in_l, dtype=np.float32)
            xr = np.ascontiguousarray(in_r, dtype=np.float32)
            fl_ptr = _FP()
            fr_ptr = _FP()
            if cab_fir_l is not None and cab_fir_r is not None:
                fl = np.ascontiguousarray(cab_fir_l[:64], dtype=np.float32)
                fr = np.ascontiguousarray(cab_fir_r[:64], dtype=np.float32)
                if len(fl) < 64:
                    fl = np.pad(fl, (0, 64 - len(fl)))
                if len(fr) < 64:
                    fr = np.pad(fr, (0, 64 - len(fr)))
                fl_ptr = fl.ctypes.data_as(_FP)
                fr_ptr = fr.ctypes.data_as(_FP)
            n = min(len(xl), len(xr))
            ol = np.zeros(n, dtype=np.float32)
            or_ = np.zeros(n, dtype=np.float32)
            p18 = np.ascontiguousarray(p[:18], dtype=np.float32)
            rc = self.lib.cleanroom_eval_rotary_speaker_v3(
                xl.ctypes.data_as(_FP), xr.ctypes.data_as(_FP), n, float(sr),
                p18.ctypes.data_as(_FP), fl_ptr, fr_ptr,
                ol.ctypes.data_as(_FP), or_.ctypes.data_as(_FP),
            )
            if rc != 0:
                raise RuntimeError(f"cleanroom_eval_rotary_speaker_v3 failed with code {rc}")
            return ol, or_
        if len(p) >= 17 and getattr(self, "_has_rotary_v2", False):
            xl = np.ascontiguousarray(in_l, dtype=np.float32)
            xr = np.ascontiguousarray(in_r, dtype=np.float32)
            fl_ptr = _FP()
            fr_ptr = _FP()
            if cab_fir_l is not None and cab_fir_r is not None:
                fl = np.ascontiguousarray(cab_fir_l[:64], dtype=np.float32)
                fr = np.ascontiguousarray(cab_fir_r[:64], dtype=np.float32)
                if len(fl) < 64:
                    fl = np.pad(fl, (0, 64 - len(fl)))
                if len(fr) < 64:
                    fr = np.pad(fr, (0, 64 - len(fr)))
                fl_ptr = fl.ctypes.data_as(_FP)
                fr_ptr = fr.ctypes.data_as(_FP)
            n = min(len(xl), len(xr))
            ol = np.zeros(n, dtype=np.float32)
            or_ = np.zeros(n, dtype=np.float32)
            p17 = np.ascontiguousarray(p[:17], dtype=np.float32)
            rc = self.lib.cleanroom_eval_rotary_speaker_v2(
                xl.ctypes.data_as(_FP), xr.ctypes.data_as(_FP), n, float(sr),
                p17.ctypes.data_as(_FP), fl_ptr, fr_ptr,
                ol.ctypes.data_as(_FP), or_.ctypes.data_as(_FP),
            )
            if rc != 0:
                raise RuntimeError(f"cleanroom_eval_rotary_speaker_v2 failed with code {rc}")
            return ol, or_
        if cab_fir_l is not None and cab_fir_r is not None and getattr(self, "_has_rotary_cab_fir", False):
            xl = np.ascontiguousarray(in_l, dtype=np.float32)
            xr = np.ascontiguousarray(in_r, dtype=np.float32)
            fl = np.ascontiguousarray(cab_fir_l[:64], dtype=np.float32)
            fr = np.ascontiguousarray(cab_fir_r[:64], dtype=np.float32)
            if len(fl) < 64:
                fl = np.pad(fl, (0, 64 - len(fl)))
            if len(fr) < 64:
                fr = np.pad(fr, (0, 64 - len(fr)))
            n = min(len(xl), len(xr))
            ol = np.zeros(n, dtype=np.float32)
            or_ = np.zeros(n, dtype=np.float32)
            p16 = np.ascontiguousarray(p[:16], dtype=np.float32)
            rc = self.lib.cleanroom_eval_rotary_speaker_with_cab_fir(
                xl.ctypes.data_as(_FP), xr.ctypes.data_as(_FP), n, float(sr),
                p16.ctypes.data_as(_FP), fl.ctypes.data_as(_FP), fr.ctypes.data_as(_FP),
                ol.ctypes.data_as(_FP), or_.ctypes.data_as(_FP),
            )
            if rc != 0:
                raise RuntimeError(f"cleanroom_eval_rotary_speaker_with_cab_fir failed with code {rc}")
            return ol, or_
        return self._call_stereo_v21("cleanroom_eval_rotary_speaker", 16, in_l, in_r, p[:16], sr)

    def eval_fuzz_rectifier(
        self, x_in: np.ndarray, params_10: np.ndarray, sr: float = 48_000.0
    ) -> np.ndarray:
        if not self._has_studio_v21:
            raise AttributeError("Compiled cleanroom_dsp predates v2.1 (missing cleanroom_eval_fuzz_rectifier).")
        x = np.ascontiguousarray(x_in, dtype=np.float32)
        p = np.ascontiguousarray(params_10, dtype=np.float32)
        if len(p) != 10:
            raise ValueError(f"Expected 10 fuzz params, got {len(p)}")
        y = np.zeros(len(x), dtype=np.float32)
        rc = self.lib.cleanroom_eval_fuzz_rectifier(
            x.ctypes.data_as(_FP), len(x), float(sr), p.ctypes.data_as(_FP), y.ctypes.data_as(_FP)
        )
        if rc != 0:
            raise RuntimeError(f"cleanroom_eval_fuzz_rectifier failed with code {rc}")
        return y

    def eval_wavenet_amp(
        self,
        x_in: np.ndarray,
        flat_weights: np.ndarray,
        gain: float = 0.5,
        channels: int = 16,
        dilations: tuple[int, ...] | list[int] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
        sr: float = 48_000.0,
    ) -> np.ndarray:
        if not getattr(self, "_has_wavenet_amp", False):
            raise AttributeError("Compiled cleanroom_dsp predates v3.4 (missing cleanroom_eval_wavenet_amp).")
        x = np.ascontiguousarray(x_in, dtype=np.float32)
        w = np.ascontiguousarray(flat_weights, dtype=np.float32)
        d = np.ascontiguousarray(dilations, dtype=np.uint32)
        y = np.zeros(len(x), dtype=np.float32)
        rc = self.lib.cleanroom_eval_wavenet_amp(
            x.ctypes.data_as(_FP),
            len(x),
            float(sr),
            float(gain),
            int(channels),
            d.ctypes.data_as(_U32P),
            len(d),
            w.ctypes.data_as(_FP),
            len(w),
            y.ctypes.data_as(_FP),
        )
        if rc != 0:
            raise RuntimeError(f"cleanroom_eval_wavenet_amp failed with code {rc}")
        return y

    def eval_stereo_conv_reverb_v2(
        self,
        in_l: np.ndarray,
        in_r: np.ndarray,
        basis_4d: np.ndarray,
        params: np.ndarray,
        sr: float = 48_000.0,
        tier2_phase: int = 0,
        dry_fir_l: np.ndarray | None = None,
        dry_fir_r: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not getattr(self, "_has_stereo_conv_v2", False):
            raise AttributeError("Compiled cleanroom_dsp predates v3.4 (missing cleanroom_eval_stereo_conv_reverb_v2).")
        xl = np.ascontiguousarray(in_l, dtype=np.float32)
        xr = np.ascontiguousarray(in_r, dtype=np.float32)
        b = np.ascontiguousarray(basis_4d, dtype=np.float32)
        if b.ndim != 3 or b.shape[1] != 4:
            raise ValueError(f"Expected basis_4d shape (num_basis, 4, ir_len), got {b.shape}")
        num_basis, _, ir_len = b.shape
        p_in = np.ascontiguousarray(params, dtype=np.float32)
        if len(p_in) == 10:
            p11 = np.concatenate([p_in, np.array([0.0], dtype=np.float32)])
        elif len(p_in) >= 11:
            p11 = np.ascontiguousarray(p_in[:11], dtype=np.float32)
        else:
            raise ValueError(f"Expected 10 or 11 StereoConvParams, got {len(p_in)}")
        fl_ptr = _FP()
        fr_ptr = _FP()
        if dry_fir_l is not None and dry_fir_r is not None:
            fl = np.ascontiguousarray(dry_fir_l[:64], dtype=np.float32)
            fr = np.ascontiguousarray(dry_fir_r[:64], dtype=np.float32)
            if len(fl) < 64:
                fl = np.pad(fl, (0, 64 - len(fl)))
            if len(fr) < 64:
                fr = np.pad(fr, (0, 64 - len(fr)))
            fl_ptr = fl.ctypes.data_as(_FP)
            fr_ptr = fr.ctypes.data_as(_FP)
        n = min(len(xl), len(xr))
        ol = np.zeros(n, dtype=np.float32)
        or_ = np.zeros(n, dtype=np.float32)
        rc = self.lib.cleanroom_eval_stereo_conv_reverb_v2(
            xl.ctypes.data_as(_FP),
            xr.ctypes.data_as(_FP),
            n,
            float(sr),
            b.ctypes.data_as(_FP),
            int(num_basis),
            int(ir_len),
            p11.ctypes.data_as(_FP),
            int(tier2_phase),
            fl_ptr,
            fr_ptr,
            ol.ctypes.data_as(_FP),
            or_.ctypes.data_as(_FP),
        )
        if rc != 0:
            raise RuntimeError(f"cleanroom_eval_stereo_conv_reverb_v2 failed with code {rc}")
        return ol, or_

    def eval_console_eq_v2(
        self,
        in_l: np.ndarray,
        in_r: np.ndarray,
        params_26: np.ndarray,
        sr: float = 48_000.0,
        dry_fir_l: np.ndarray | None = None,
        dry_fir_r: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not getattr(self, "_has_console_eq_v2", False):
            raise AttributeError("Compiled cleanroom_dsp predates v3.4 (missing cleanroom_eval_console_eq_v2).")
        xl = np.ascontiguousarray(in_l, dtype=np.float32)
        xr = np.ascontiguousarray(in_r, dtype=np.float32)
        p26 = np.ascontiguousarray(params_26[:26], dtype=np.float32)
        fl_ptr = _FP()
        fr_ptr = _FP()
        if dry_fir_l is not None and dry_fir_r is not None:
            fl = np.ascontiguousarray(dry_fir_l[:64], dtype=np.float32)
            fr = np.ascontiguousarray(dry_fir_r[:64], dtype=np.float32)
            if len(fl) < 64:
                fl = np.pad(fl, (0, 64 - len(fl)))
            if len(fr) < 64:
                fr = np.pad(fr, (0, 64 - len(fr)))
            fl_ptr = fl.ctypes.data_as(_FP)
            fr_ptr = fr.ctypes.data_as(_FP)
        n = min(len(xl), len(xr))
        ol = np.zeros(n, dtype=np.float32)
        or_ = np.zeros(n, dtype=np.float32)
        rc = self.lib.cleanroom_eval_console_eq_v2(
            xl.ctypes.data_as(_FP),
            xr.ctypes.data_as(_FP),
            n,
            float(sr),
            p26.ctypes.data_as(_FP),
            fl_ptr,
            fr_ptr,
            ol.ctypes.data_as(_FP),
            or_.ctypes.data_as(_FP),
        )
        if rc != 0:
            raise RuntimeError(f"cleanroom_eval_console_eq_v2 failed with code {rc}")
        return ol, or_


_CACHED_BRIDGE: RustDspBridge | None = None
_BRIDGE_PROBED = False


def get_rust_bridge(allow_missing: bool = True) -> RustDspBridge | None:
    global _CACHED_BRIDGE, _BRIDGE_PROBED
    if not _BRIDGE_PROBED:
        _BRIDGE_PROBED = True
        try:
            _CACHED_BRIDGE = RustDspBridge()
        except FileNotFoundError:
            _CACHED_BRIDGE = None
    if _CACHED_BRIDGE is None and not allow_missing:
        raise FileNotFoundError("cleanroom_dsp cdylib is not built")
    return _CACHED_BRIDGE
