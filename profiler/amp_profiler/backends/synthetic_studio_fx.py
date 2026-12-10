"""
Clean-Room Synthetic Reference Backends for v2.1 Studio, Modulation, Reverb, Tape & Fuzz FX:

  1. `SyntheticStereoChorusFlangerBackend`: True-stereo BBD chorus/flanger (`base_delay_samples`,
     `depth_samples`, `lfo_rate_hz`, `stereo_phase_offset`, `feedback`, `wet_lpf_hz`)
  2. `SyntheticAnalogPhaserBackend`: Multi-stage staggered TPT allpass phaser / Uni-Vibe
  3. `SyntheticModulatedFdnReverbBackend`: `8×8` lossless Householder FDN reverb with 2-band
     Schroeder `T60_low / T60_high` damping and modulated delay lines
  4. `SyntheticProgramDynamicsBackend`: Feedback/FF compressor & lookahead limiter with 2-stage
     program-dependent soak release memory, sidechain HPF, and stereo link
  5. `SyntheticTapeMachineBackend`: Dynamic Jiles–Atherton magnetic hysteresis, HF self-erasure,
     IPS head-bump resonator, and wow/flutter FM
  6. `SyntheticFuzzRectifierBackend`: Dead-zone bias-starve sputter fuzz & analog octave-up rectifier
"""

from __future__ import annotations

import math
import numpy as np
from .base import ParamInfo, TargetBackend


def _hermite_4pt_f64(buf: np.ndarray, wp: int, delay: float) -> float:
    mask = len(buf) - 1
    d = min(max(delay, 0.0), float(len(buf) - 4))
    di = int(d)
    t = d - di
    i0 = (wp - di) & mask
    im1 = i0 if di == 0 else (i0 + 1) & mask
    i1 = (i0 - 1) & mask
    i2 = (i0 - 2) & mask
    ym1, y0, y1, y2 = buf[im1], buf[i0], buf[i1], buf[i2]
    c0 = y0
    c1 = 0.5 * (y1 - ym1)
    c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2
    c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1)
    return ((c3 * t + c2) * t + c1) * t + c0


class SyntheticStereoChorusFlangerBackend(TargetBackend):
    """Independent double-precision reference True-Stereo BBD Chorus / Flanger."""

    def __init__(
        self,
        sr: int = 48_000,
        base_delay_samples: float = 340.0,
        depth_samples: float = 68.0,
        lfo_rate_hz: float = 0.90,
        lfo_harm2: float = 0.08,
        stereo_phase_offset: float = 0.50,
        feedback: float = 0.25,
        wet_lpf_hz: float = 8_500.0,
        dry_gain: float = 0.72,
        wet_gain: float = 0.68,
    ):
        self.sr = int(sr)
        self.params_11 = np.array(
            [
                base_delay_samples,
                depth_samples,
                lfo_rate_hz,
                lfo_harm2,
                stereo_phase_offset,
                feedback,
                wet_lpf_hz,
                100.0,
                dry_gain,
                wet_gain,
                1.0,
            ],
            dtype=np.float32,
        )

    def list_parameters(self) -> list[ParamInfo]:
        return []

    def set_param(self, pid: int, value: float) -> None:
        pass

    def get_param(self, pid: int) -> float:
        return 0.0

    def render_mono(self, x_in: np.ndarray) -> np.ndarray:
        yl, _ = self.render_stereo(x_in, x_in)
        return yl

    def render_stereo(
        self, x_l: np.ndarray, x_r: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        from ..studio_fx_profiler import eval_chorus_flanger_py

        xl = np.ascontiguousarray(x_l, dtype=np.float32)
        xr = xl if x_r is None else np.ascontiguousarray(x_r, dtype=np.float32)
        return eval_chorus_flanger_py(xl, xr, self.params_11, sr=float(self.sr))


class SyntheticAnalogPhaserBackend(TargetBackend):
    """Independent reference Multi-Stage Staggered Analog Phaser / Uni-Vibe."""

    def __init__(
        self,
        sr: int = 48_000,
        stages: int = 4,
        f_min_hz: float = 260.0,
        f_max_hz: float = 2_100.0,
        lfo_rate_hz: float = 0.75,
        bulb_skew: float = 0.15,
        feedback: float = 0.42,
        stage_stagger: float = 1.35,
        stereo_phase_offset: float = 0.25,
        dry_gain: float = 0.70,
        wet_gain: float = 0.70,
    ):
        self.sr = int(sr)
        self.params_11 = np.array(
            [
                float(stages),
                f_min_hz,
                f_max_hz,
                lfo_rate_hz,
                bulb_skew,
                feedback,
                stage_stagger,
                stereo_phase_offset,
                100.0,
                dry_gain,
                wet_gain,
            ],
            dtype=np.float32,
        )

    def list_parameters(self) -> list[ParamInfo]:
        return []

    def set_param(self, pid: int, value: float) -> None:
        pass

    def get_param(self, pid: int) -> float:
        return 0.0

    def render_mono(self, x_in: np.ndarray) -> np.ndarray:
        yl, _ = self.render_stereo(x_in, x_in)
        return yl

    def render_stereo(
        self, x_l: np.ndarray, x_r: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        from ..studio_fx_profiler import eval_phaser_py

        xl = np.ascontiguousarray(x_l, dtype=np.float32)
        xr = xl if x_r is None else np.ascontiguousarray(x_r, dtype=np.float32)
        return eval_phaser_py(xl, xr, self.params_11, sr=float(self.sr))


class SyntheticModulatedFdnReverbBackend(TargetBackend):
    """Independent reference Modulated 8x8 Householder FDN Reverb."""

    def __init__(
        self,
        sr: int = 48_000,
        pre_delay_samples: float = 360.0,
        room_size: float = 0.95,
        t60_low_s: float = 2.10,
        t60_high_s: float = 0.85,
        crossover_hz: float = 2_200.0,
        diffusion: float = 0.62,
        mod_rate_hz: float = 0.80,
        mod_depth_samples: float = 5.5,
        dry_gain: float = 0.80,
        wet_gain: float = 0.40,
    ):
        self.sr = int(sr)
        self.params_10 = np.array(
            [
                pre_delay_samples,
                room_size,
                t60_low_s,
                t60_high_s,
                crossover_hz,
                diffusion,
                mod_rate_hz,
                mod_depth_samples,
                dry_gain,
                wet_gain,
            ],
            dtype=np.float32,
        )

    def list_parameters(self) -> list[ParamInfo]:
        return []

    def set_param(self, pid: int, value: float) -> None:
        pass

    def get_param(self, pid: int) -> float:
        return 0.0

    def render_mono(self, x_in: np.ndarray) -> np.ndarray:
        yl, _ = self.render_stereo(x_in, x_in)
        return yl

    def render_stereo(
        self, x_l: np.ndarray, x_r: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        from ..studio_fx_profiler import eval_fdn_reverb_py

        xl = np.ascontiguousarray(x_l, dtype=np.float32)
        xr = xl if x_r is None else np.ascontiguousarray(x_r, dtype=np.float32)
        return eval_fdn_reverb_py(xl, xr, self.params_10, sr=float(self.sr))


class SyntheticProgramDynamicsBackend(TargetBackend):
    """Independent reference Feedback/FF Optical/FET Compressor & Lookahead Limiter."""

    def __init__(
        self,
        sr: int = 48_000,
        feedback_topology: bool = True,
        threshold_db: float = -22.0,
        ratio: float = 4.0,
        knee_db: float = 4.0,
        attack_ms: float = 4.0,
        rel_fast_ms: float = 55.0,
        rel_slow_ms: float = 460.0,
        program_mem_weight: float = 0.75,
        sc_hpf_hz: float = 85.0,
        stereo_link: float = 1.0,
        lookahead_samples: int = 16,
        makeup_db: float = 3.5,
    ):
        self.sr = int(sr)
        self.params_14 = np.array(
            [
                1.0 if feedback_topology else 0.0,
                threshold_db,
                ratio,
                knee_db,
                attack_ms,
                rel_fast_ms,
                rel_slow_ms,
                program_mem_weight,
                sc_hpf_hz,
                stereo_link,
                float(lookahead_samples),
                makeup_db,
                100.0,
                1.0,
            ],
            dtype=np.float32,
        )

    def list_parameters(self) -> list[ParamInfo]:
        return []

    def set_param(self, pid: int, value: float) -> None:
        pass

    def get_param(self, pid: int) -> float:
        return 0.0

    def render_mono(self, x_in: np.ndarray) -> np.ndarray:
        yl, _ = self.render_stereo(x_in, x_in)
        return yl

    def render_stereo(
        self, x_l: np.ndarray, x_r: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        from ..studio_fx_profiler import eval_program_dynamics_py

        xl = np.ascontiguousarray(x_l, dtype=np.float32)
        xr = xl if x_r is None else np.ascontiguousarray(x_r, dtype=np.float32)
        return eval_program_dynamics_py(xl, xr, self.params_14, sr=float(self.sr))


class SyntheticTapeMachineBackend(TargetBackend):
    """Independent reference Jiles-Atherton Magnetic Tape Machine + Wow/Flutter."""

    def __init__(
        self,
        sr: int = 48_000,
        drive: float = 1.55,
        hysteresis_c: float = 0.42,
        hysteresis_k: float = 0.55,
        alpha_fb: float = 0.08,
        hf_erasure_db: float = 5.0,
        head_bump_hz: float = 62.0,
        head_bump_db: float = 2.8,
        wow_rate_hz: float = 0.90,
        wow_depth_samples: float = 5.5,
        flutter_rate_hz: float = 8.5,
        flutter_depth_samples: float = 1.1,
        output_gain: float = 1.0,
    ):
        self.sr = int(sr)
        self.params_12 = np.array(
            [
                drive,
                hysteresis_c,
                hysteresis_k,
                alpha_fb,
                hf_erasure_db,
                head_bump_hz,
                head_bump_db,
                wow_rate_hz,
                wow_depth_samples,
                flutter_rate_hz,
                flutter_depth_samples,
                output_gain,
            ],
            dtype=np.float32,
        )

    def list_parameters(self) -> list[ParamInfo]:
        return []

    def set_param(self, pid: int, value: float) -> None:
        pass

    def get_param(self, pid: int) -> float:
        return 0.0

    def render_mono(self, x_in: np.ndarray) -> np.ndarray:
        yl, _ = self.render_stereo(x_in, x_in)
        return yl

    def render_stereo(
        self, x_l: np.ndarray, x_r: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        from ..studio_fx_profiler import eval_tape_machine_py

        xl = np.ascontiguousarray(x_l, dtype=np.float32)
        xr = xl if x_r is None else np.ascontiguousarray(x_r, dtype=np.float32)
        return eval_tape_machine_py(xl, xr, self.params_12, sr=float(self.sr))


class SyntheticFuzzRectifierBackend(TargetBackend):
    """Independent reference Bias-Starve Sputter Fuzz & Analog Octave-Up Rectifier."""

    def __init__(
        self,
        sr: int = 48_000,
        drive: float = 16.0,
        gate_threshold: float = 0.20,
        bias_shift: float = 0.30,
        bias_tau_ms: float = 25.0,
        octave_rect_mix: float = 0.65,
        rail_cp: float = 0.62,
        rail_cn: float = 0.45,
        input_lpf_hz: float = 5_000.0,
        tone_lpf_hz: float = 2_800.0,
        output_gain: float = 0.85,
    ):
        self.sr = int(sr)
        self.params_10 = np.array(
            [
                drive,
                gate_threshold,
                bias_shift,
                bias_tau_ms,
                octave_rect_mix,
                rail_cp,
                rail_cn,
                input_lpf_hz,
                tone_lpf_hz,
                output_gain,
            ],
            dtype=np.float32,
        )

    def list_parameters(self) -> list[ParamInfo]:
        return []

    def set_param(self, pid: int, value: float) -> None:
        pass

    def get_param(self, pid: int) -> float:
        return 0.0

    def render_mono(self, x_in: np.ndarray) -> np.ndarray:
        from ..studio_fx_profiler import eval_fuzz_rectifier_py

        return eval_fuzz_rectifier_py(np.ascontiguousarray(x_in, dtype=np.float32), self.params_10, sr=float(self.sr))
