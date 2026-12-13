"""
Standardized `capture_manifest.json` Schema (`v1.0`) & Clean-Room Plugin Scaffolder (`v2.4`).

Bridges black-box DSP captures (`captured_*_weights.rs`) and end-user / AI-agent custom
VST3 + CLAP plugin creation:
  1. `build_studio_fx_manifest(...)` creates a deterministic, machine-readable JSON contract
     describing the engine type, latency, tail time, stereo I/O topology, base parameters,
     and every interactive user control (with measured taper LUTs or sensible physics defaults).
  2. `scaffold_plugin_project(...)` stamps out a ready-to-compile, MIT-licensed `nih-plug`
     VST3 + CLAP plugin crate with a clean themeable GPU UI (`src/ui_theme.rs` strictly
     decoupled from `src/captured_weights.rs` + `src/lib.rs`) so any user or AI coding agent
     can redesign the visual look freely while keeping every captured knob 100% functional.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any
import numpy as np

from .export_rust import export_interactive_rust_weights

MANIFEST_SCHEMA_VERSION = "1.0"

_DEFAULT_TAIL_SECONDS: dict[str, float] = {
    "fdn_reverb": 6.0,
    "stereo_conv_reverb": 4.0,
    "spring_reverb": 4.0,
    "delay_bbd": 3.5,
    "chorus_flanger": 0.25,
    "rotary_speaker": 0.10,
    "phaser": 0.15,
    "program_dynamics": 0.05,
    "console_eq": 0.02,
    "signal_chain": 4.0,
    "tape_machine": 0.05,
    "fuzz_rectifier": 0.02,
    "amp": 0.05,
    "pedal": 0.02,
    "synth": 2.5,
}


def slugify_plugin_name(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "captured_plugin"


def build_default_controls(engine: str, base_array: np.ndarray) -> list[dict[str, Any]]:
    """
    Provides physics-grounded fallback controls when a single-snapshot capture is run
    without `--sweep` flags. Marked `"calibrated": false` so AI agents know they can
    either use these live controls immediately or re-run with `--sweep` for exact measured laws.
    """
    arr = np.asarray(base_array, dtype=np.float32)
    if engine == "fdn_reverb":
        pd = float(arr[0])
        t60_lo = float(arr[2])
        t60_hi = float(arr[3])
        xover = float(arr[4])
        dry = float(arr[8])
        wet = float(arr[9])
        return [
            {
                "id": "send",
                "label": "Send",
                "role": "send_gain",
                "unit": "%",
                "display_min": 0.0,
                "display_max": 100.0,
                "default_norm": 0.65,
                "calibrated": False,
                "targets": [
                    {
                        "field": "send_gain",
                        "mode": "set",
                        "values": [0.0, 0.22, 0.50, 0.85, 1.25, 1.65],
                    }
                ],
            },
            {
                "id": "return",
                "label": "Return",
                "role": "return_gain",
                "unit": "%",
                "display_min": 0.0,
                "display_max": 100.0,
                "default_norm": 0.55,
                "calibrated": False,
                "targets": [
                    {
                        "field": "wet_gain",
                        "mode": "set",
                        "values": [
                            0.0,
                            round(max(wet, 0.15) * 0.35, 5),
                            round(max(wet, 0.15) * 0.75, 5),
                            round(max(wet, 0.15) * 1.15, 5),
                            round(max(wet, 0.15) * 1.60, 5),
                        ],
                    }
                ],
            },
            {
                "id": "dry",
                "label": "Dry",
                "role": "dry_gain",
                "unit": "%",
                "display_min": 0.0,
                "display_max": 100.0,
                "default_norm": round(float(np.clip(dry, 0.0, 1.0)), 4),
                "calibrated": False,
                "targets": [
                    {"field": "dry_gain", "mode": "set", "values": [0.0, 0.25, 0.50, 0.75, 1.0]}
                ],
            },
            {
                "id": "decay",
                "label": "Decay",
                "role": "decay",
                "unit": "s",
                "display_min": 0.2,
                "display_max": 8.0,
                "default_norm": 0.50,
                "calibrated": False,
                "targets": [
                    {
                        "field": "t60_low_s",
                        "mode": "set",
                        "values": [
                            round(max(0.20, t60_lo * 0.25), 4),
                            round(max(0.35, t60_lo * 0.60), 4),
                            round(t60_lo, 4),
                            round(min(12.0, t60_lo * 1.80), 4),
                            round(min(18.0, t60_lo * 3.00), 4),
                        ],
                    },
                    {
                        "field": "t60_high_s",
                        "mode": "set",
                        "values": [
                            round(max(0.15, t60_hi * 0.25), 4),
                            round(max(0.25, t60_hi * 0.60), 4),
                            round(t60_hi, 4),
                            round(min(10.0, t60_hi * 1.80), 4),
                            round(min(14.0, t60_hi * 3.00), 4),
                        ],
                    },
                ],
            },
            {
                "id": "dampen",
                "label": "Dampen",
                "role": "dampen",
                "unit": "Hz",
                "display_min": 500.0,
                "display_max": 8000.0,
                "default_norm": 0.50,
                "calibrated": False,
                "targets": [
                    {"field": "t60_high_s", "mode": "mul", "values": [0.35, 0.65, 1.0, 1.30, 1.65]},
                    {
                        "field": "crossover_hz",
                        "mode": "set",
                        "values": [
                            round(max(450.0, xover * 0.35), 1),
                            round(max(700.0, xover * 0.65), 1),
                            round(xover, 1),
                            round(min(6500.0, xover * 1.45), 1),
                            round(min(8000.0, xover * 2.0), 1),
                        ],
                    },
                ],
            },
            {
                "id": "pre_delay",
                "label": "Pre-Delay",
                "role": "pre_delay",
                "unit": "ms",
                "display_min": 0.0,
                "display_max": 75.0,
                "default_norm": round(float(np.clip(pd / 3600.0, 0.0, 1.0)), 4),
                "calibrated": False,
                "targets": [
                    {
                        "field": "pre_delay_samples",
                        "mode": "set",
                        "values": [0.0, 480.0, 1200.0, 2400.0, 3600.0],
                    }
                ],
            },
        ]
    if engine == "tape_machine":
        drv = float(arr[0])
        out_g = float(arr[11])
        return [
            {
                "id": "drive",
                "label": "Drive",
                "role": "param_fit",
                "unit": "%",
                "display_min": 0.0,
                "display_max": 100.0,
                "default_norm": 0.50,
                "calibrated": False,
                "targets": [
                    {
                        "field": "drive",
                        "mode": "set",
                        "values": [
                            round(max(0.2, drv * 0.35), 4),
                            round(max(0.4, drv * 0.70), 4),
                            round(drv, 4),
                            round(min(14.0, drv * 1.60), 4),
                            round(min(16.0, drv * 2.40), 4),
                        ],
                    }
                ],
            },
            {
                "id": "output",
                "label": "Output",
                "role": "param_fit",
                "unit": "%",
                "display_min": 0.0,
                "display_max": 100.0,
                "default_norm": 0.50,
                "calibrated": False,
                "targets": [
                    {
                        "field": "output_gain",
                        "mode": "set",
                        "values": [
                            0.0,
                            round(out_g * 0.50, 4),
                            round(out_g, 4),
                            round(out_g * 1.50, 4),
                            round(out_g * 2.00, 4),
                        ],
                    }
                ],
            },
        ]
    if engine == "chorus_flanger":
        return [
            {
                "id": "rate",
                "label": "Rate",
                "role": "param_fit",
                "unit": "Hz",
                "display_min": 0.1,
                "display_max": 6.0,
                "default_norm": 0.40,
                "calibrated": False,
                "targets": [{"field": "lfo_rate_hz", "mode": "set", "values": [0.1, 0.45, 1.1, 2.8, 6.0]}],
            },
            {
                "id": "depth",
                "label": "Depth",
                "role": "param_fit",
                "unit": "%",
                "display_min": 0.0,
                "display_max": 100.0,
                "default_norm": 0.50,
                "calibrated": False,
                "targets": [
                    {
                        "field": "depth_samples",
                        "mode": "set",
                        "values": [0.0, round(float(arr[1]) * 0.5, 2), round(float(arr[1]), 2), round(float(arr[1]) * 1.5, 2), round(float(arr[1]) * 2.0, 2)],
                    }
                ],
            },
            {
                "id": "mix",
                "label": "Mix",
                "role": "mix",
                "unit": "%",
                "display_min": 0.0,
                "display_max": 100.0,
                "default_norm": 0.50,
                "calibrated": False,
                "targets": [
                    {"field": "dry_gain", "mode": "set", "values": [1.0, 1.0, 0.85, 0.50, 0.0]},
                    {"field": "wet_gain", "mode": "set", "values": [0.0, 0.35, 0.70, 0.90, 1.0]},
                ],
            },
        ]
    if engine == "phaser":
        return [
            {
                "id": "rate",
                "label": "Rate",
                "role": "param_fit",
                "unit": "Hz",
                "display_min": 0.1,
                "display_max": 8.0,
                "default_norm": 0.35,
                "calibrated": False,
                "targets": [{"field": "lfo_rate_hz", "mode": "set", "values": [0.1, 0.4, 1.2, 3.5, 8.0]}],
            },
            {
                "id": "feedback",
                "label": "Feedback",
                "role": "param_fit",
                "unit": "%",
                "display_min": 0.0,
                "display_max": 90.0,
                "default_norm": 0.50,
                "calibrated": False,
                "targets": [{"field": "feedback", "mode": "set", "values": [0.0, 0.25, 0.50, 0.72, 0.88]}],
            },
            {
                "id": "mix",
                "label": "Mix",
                "role": "mix",
                "unit": "%",
                "display_min": 0.0,
                "display_max": 100.0,
                "default_norm": 0.50,
                "calibrated": False,
                "targets": [
                    {"field": "dry_gain", "mode": "set", "values": [1.0, 0.9, 0.7, 0.4, 0.0]},
                    {"field": "wet_gain", "mode": "set", "values": [0.0, 0.35, 0.7, 0.9, 1.0]},
                ],
            },
        ]
    if engine == "program_dynamics":
        return [
            {
                "id": "threshold",
                "label": "Threshold",
                "role": "param_fit",
                "unit": "dB",
                "display_min": -48.0,
                "display_max": 0.0,
                "default_norm": 0.55,
                "calibrated": False,
                "targets": [{"field": "threshold_db", "mode": "set", "values": [-48.0, -34.0, -22.0, -10.0, 0.0]}],
            },
            {
                "id": "ratio",
                "label": "Ratio",
                "role": "param_fit",
                "unit": ":1",
                "display_min": 1.0,
                "display_max": 20.0,
                "default_norm": 0.35,
                "calibrated": False,
                "targets": [{"field": "ratio", "mode": "set", "values": [1.0, 2.0, 4.0, 8.0, 20.0]}],
            },
            {
                "id": "makeup",
                "label": "Makeup",
                "role": "param_fit",
                "unit": "dB",
                "display_min": -6.0,
                "display_max": 24.0,
                "default_norm": 0.30,
                "calibrated": False,
                "targets": [{"field": "makeup_db", "mode": "set", "values": [-6.0, 0.0, 6.0, 14.0, 24.0]}],
            },
            {
                "id": "mix",
                "label": "Mix",
                "role": "mix",
                "unit": "%",
                "display_min": 0.0,
                "display_max": 100.0,
                "default_norm": 1.0,
                "calibrated": False,
                "targets": [{"field": "mix", "mode": "set", "values": [0.0, 0.25, 0.50, 0.75, 1.0]}],
            },
        ]
    if engine == "fuzz_rectifier":
        return [
            {
                "id": "fuzz",
                "label": "Fuzz",
                "role": "param_fit",
                "unit": "%",
                "display_min": 0.0,
                "display_max": 100.0,
                "default_norm": 0.65,
                "calibrated": False,
                "targets": [{"field": "drive", "mode": "set", "values": [1.5, 6.0, 16.0, 32.0, 55.0]}],
            },
            {
                "id": "gate",
                "label": "Velcro Gate",
                "role": "param_fit",
                "unit": "%",
                "display_min": 0.0,
                "display_max": 100.0,
                "default_norm": 0.35,
                "calibrated": False,
                "targets": [{"field": "gate_threshold", "mode": "set", "values": [0.0, 0.04, 0.12, 0.24, 0.40]}],
            },
            {
                "id": "octave",
                "label": "Octave",
                "role": "param_fit",
                "unit": "%",
                "display_min": 0.0,
                "display_max": 100.0,
                "default_norm": 0.50,
                "calibrated": False,
                "targets": [{"field": "octave_rect_mix", "mode": "set", "values": [0.0, 0.25, 0.50, 0.75, 1.0]}],
            },
            {
                "id": "level",
                "label": "Level",
                "role": "param_fit",
                "unit": "%",
                "display_min": 0.0,
                "display_max": 100.0,
                "default_norm": 0.50,
                "calibrated": False,
                "targets": [{"field": "output_gain", "mode": "set", "values": [0.0, 0.35, 0.80, 1.40, 2.20]}],
            },
        ]
    if engine == "rotary_speaker":
        return [
            {
                "id": "horn_rate",
                "label": "Horn Rate",
                "role": "param_fit",
                "unit": "Hz",
                "display_min": 0.4,
                "display_max": 9.0,
                "default_norm": 0.65,
                "calibrated": False,
                "targets": [{"field": "horn_rate_hz", "mode": "set", "values": [0.4, 1.2, 3.8, 6.2, 9.0]}],
            },
            {
                "id": "drum_rate",
                "label": "Drum Rate",
                "role": "param_fit",
                "unit": "Hz",
                "display_min": 0.3,
                "display_max": 8.0,
                "default_norm": 0.60,
                "calibrated": False,
                "targets": [{"field": "drum_rate_hz", "mode": "set", "values": [0.3, 0.9, 3.2, 5.4, 8.0]}],
            },
            {
                "id": "drive",
                "label": "Drive",
                "role": "param_fit",
                "unit": "%",
                "display_min": 0.0,
                "display_max": 100.0,
                "default_norm": 0.35,
                "calibrated": False,
                "targets": [{"field": "preamp_drive", "mode": "set", "values": [0.6, 1.0, 1.6, 2.8, 4.5]}],
            },
            {
                "id": "output",
                "label": "Output",
                "role": "param_fit",
                "unit": "%",
                "display_min": 0.0,
                "display_max": 100.0,
                "default_norm": 0.50,
                "calibrated": False,
                "targets": [{"field": "output_gain", "mode": "set", "values": [0.0, 0.5, 1.0, 1.5, 2.0]}],
            },
        ]
    return []


def build_studio_fx_manifest(
    plugin_name: str,
    fx_type: str,
    base_capture: dict[str, Any],
    controls: list[dict[str, Any]] | None = None,
    base_params_override: np.ndarray | None = None,
    latency_samples: int = 0,
    weights_file: str | None = None,
    weights_prefix: str = "CAPTURED_PLUGIN",
    sweep_checks: list[dict[str, Any]] | None = None,
    vendor: str = "Clean-Room DSP User",
    device_detection: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Builds a complete v1.0 `capture_manifest.json` dictionary for any `studio_fx` engine."""
    if base_params_override is not None:
        arr = np.asarray(base_params_override, dtype=np.float32)
    elif fx_type == "fdn_reverb":
        if "params_16" in base_capture and float(base_capture["params_16"][15]) > 0.0:
            arr = np.asarray(base_capture["params_16"], dtype=np.float32)
        elif "params_15" in base_capture:
            arr = np.asarray(base_capture["params_15"], dtype=np.float32)
        elif "params_14" in base_capture:
            p14 = np.asarray(base_capture["params_14"], dtype=np.float32)
            arr = np.concatenate([p14, np.array([1.0], dtype=np.float32)])
        elif "params_12" in base_capture:
            p12 = np.asarray(base_capture["params_12"], dtype=np.float32)
            arr = np.concatenate([p12, np.array([20000.0, 20.0, 1.0], dtype=np.float32)])
        else:
            p10 = np.asarray(base_capture["params_10"], dtype=np.float32)
            arr = np.concatenate([p10, np.array([1.0, 100.0, 20000.0, 20.0, 1.0], dtype=np.float32)])
    elif fx_type == "program_dynamics":
        if "params_17" in base_capture:
            arr = np.asarray(base_capture["params_17"], dtype=np.float32)
        else:
            p14 = np.asarray(base_capture["params_14"], dtype=np.float32)
            arr = np.concatenate([p14, np.array([0.0, 0.0, 0.0], dtype=np.float32)])
    elif fx_type == "tape_machine" and "params_13" in base_capture:
        arr = np.asarray(base_capture["params_13"], dtype=np.float32)
    elif fx_type == "chorus_flanger" and "params_14" in base_capture:
        arr = np.asarray(base_capture["params_14"], dtype=np.float32)
    elif fx_type == "chorus_flanger" and "params_11" in base_capture:
        p11 = np.asarray(base_capture["params_11"], dtype=np.float32)
        arr = np.concatenate([p11, np.array([0.0, 0.0, 0.0], dtype=np.float32)])
    elif fx_type == "rotary_speaker" and "params_18" in base_capture:
        p18 = np.asarray(base_capture["params_18"], dtype=np.float32)
        arr = p18 if abs(float(p18[17]) - 64.0) > 1.0 else p18[:17]
    elif fx_type == "rotary_speaker" and "params_17" in base_capture:
        arr = np.asarray(base_capture["params_17"], dtype=np.float32)
    elif fx_type == "rotary_speaker" and "params_16" in base_capture:
        p16 = np.asarray(base_capture["params_16"], dtype=np.float32)
        arr = np.concatenate([p16, np.array([0.0], dtype=np.float32)])
    else:
        arr_key = next(k for k in base_capture if k.startswith("params_"))
        arr = np.asarray(base_capture[arr_key], dtype=np.float32)

    named = dict(base_capture.get("named_params", {}))
    if fx_type == "fdn_reverb" and len(arr) >= 12:
        named["send_gain"] = round(float(arr[10]), 5)
        named["send_sat_rail"] = round(float(arr[11]), 4)
    if fx_type == "fdn_reverb" and len(arr) >= 14:
        named["wet_lpf_hz"] = round(float(arr[12]), 1)
        named["wet_hpf_hz"] = round(float(arr[13]), 1)
    if fx_type == "fdn_reverb" and len(arr) >= 15:
        named["stereo_width"] = round(float(arr[14]), 4)
    if fx_type == "fdn_reverb" and len(arr) >= 16:
        named["dac_lpf_hz"] = round(float(arr[15]), 1)
    if fx_type == "program_dynamics" and len(arr) >= 17:
        named["sc_tilt_db"] = round(float(arr[14]), 2)
        named["band_split_hz"] = round(float(arr[15]), 1)
        named["band_solo_wet"] = bool(float(arr[16]) >= 0.5)
    if fx_type == "chorus_flanger" and len(arr) >= 14:
        named["wet_hpf_hz"] = round(float(arr[11]), 1)
        named["lfo_tri_mix"] = round(float(arr[12]), 4)
        named["ensemble_width"] = round(float(arr[13]), 4)

    ctrl_list: list[dict[str, Any]] = []
    if controls:
        for c in controls:
            entry = dict(c)
            entry.setdefault("kind", "knob")
            entry.setdefault("calibrated", True)
            ctrl_list.append(entry)
    else:
        ctrl_list = build_default_controls(fx_type, arr)
        for entry in ctrl_list:
            entry.setdefault("kind", "knob")

    m = base_capture.get("held_out_metrics")
    ver_block: dict[str, Any] = {}
    if m is not None:
        ver_block = {
            "held_out_corr_pct": round(float(getattr(m, "corr_pct", 0.0)), 4),
            "esr_raw_db": round(float(getattr(m, "esr_raw_db", 0.0)), 3),
            "esr_scaled_db": round(float(getattr(m, "esr_scaled_db", 0.0)), 3),
            "rms_delta_db": round(float(getattr(m, "rms_delta_db", 0.0)), 3),
            "spec_err_db": round(float(getattr(m, "spec_err_db", 0.0)), 3),
            "mr_stft_db": round(float(getattr(m, "mr_stft_db", 0.0)), 3),
        }
    perc = base_capture.get("perceptual_metrics")
    if isinstance(perc, dict):
        ver_block["perceptual_similarity_pct"] = perc.get("perceptual_similarity_pct")
        ver_block["perceptual_metrics"] = perc
    if sweep_checks:
        ver_block["sweep_checks"] = sweep_checks

    tail_s = _DEFAULT_TAIL_SECONDS.get(fx_type, 0.25)
    if fx_type == "fdn_reverb":
        # Set generous tail time from max swept decay or base T60
        max_t60 = float(arr[2])
        for c in ctrl_list:
            for t in c.get("targets", []):
                if t.get("field") == "t60_low_s" and t.get("values"):
                    max_t60 = max(max_t60, float(max(t["values"])))
        tail_s = round(min(max(max_t60, 1.5), 15.0), 2)

    slug = slugify_plugin_name(plugin_name)
    doc: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "plugin_name": plugin_name,
        "plugin_slug": slug,
        "vendor": vendor,
        "engine": fx_type,
        "sample_rate": int(base_capture.get("sr", 48_000)),
        "latency_samples": int(max(0, latency_samples)),
        "tail_seconds": float(tail_s),
        "io_channels": {
            "in": 2,
            "out": 2,
            "supports_mono_to_stereo": True,
            "midi_in": False,
        },
        "weights_file": weights_file or f"captured_{fx_type}_weights.rs",
        "weights_prefix": weights_prefix,
        "base_params": {
            "named": named,
            "array": [round(float(v), 6) for v in arr],
            **(
                {
                    "cab_fir_l": [round(float(v), 7) for v in np.asarray(base_capture["cab_fir_l"], dtype=np.float32)],
                    "cab_fir_r": [round(float(v), 7) for v in np.asarray(base_capture["cab_fir_r"], dtype=np.float32)],
                }
                if ("cab_fir_l" in base_capture and "cab_fir_r" in base_capture)
                else {}
            ),
            **(
                {
                    "head_fir_l": [round(float(v), 7) for v in np.asarray(base_capture["head_fir_l"], dtype=np.float32)],
                    "head_fir_r": [round(float(v), 7) for v in np.asarray(base_capture["head_fir_r"], dtype=np.float32)],
                }
                if ("head_fir_l" in base_capture and "head_fir_r" in base_capture)
                else {}
            ),
        },
        "controls": ctrl_list,
        "verification": ver_block,
        "ai_agent_guide": {
            "how_to_build_custom_ui": (
                "Run `cleanroom-profiler scaffold-plugin --manifest capture_manifest.json "
                "--out-dir <my-plugin> --theme vintage-rack`, then edit ONLY `src/ui_theme.rs` "
                "to redesign the faceplate, colors, typography, meters, switches, and rotary knobs "
                "in any style without breaking DSP or parameter automation."
            ),
            "dsp_contract": (
                "Each entry in `controls[]` maps a normalized 0.0..=1.0 knob or boolean toggle onto "
                "measured DSP lookup tables exported in `src/captured_weights.rs::CapturedDspEngine`."
            ),
        },
    }
    if device_detection is not None:
        doc["device_detection"] = device_detection
    return doc


def _format_metrics_block(metrics: Any, sweep_checks: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    ver: dict[str, Any] = {}
    if metrics is not None:
        ver = {
            "held_out_corr_pct": round(float(getattr(metrics, "corr_pct", 0.0)), 4),
            "esr_raw_db": round(float(getattr(metrics, "esr_raw_db", 0.0)), 3),
            "esr_scaled_db": round(float(getattr(metrics, "esr_scaled_db", 0.0)), 3),
            "rms_delta_db": round(float(getattr(metrics, "rms_delta_db", 0.0)), 3),
            "spec_err_db": round(float(getattr(metrics, "spec_err_db", 0.0)), 3),
            "mr_stft_db": round(float(getattr(metrics, "mr_stft_db", 0.0)), 3),
        }
    if sweep_checks:
        ver["sweep_checks"] = sweep_checks
    return ver


def _default_ai_guide(engine: str) -> dict[str, str]:
    theme_hint = {
        "amp": "tweed-combo",
        "pedal": "neon-pedal",
        "synth": "neon-pedal",
        "delay_bbd": "vintage-rack",
    }.get(engine, "vintage-rack")
    return {
        "how_to_build_custom_ui": (
            f"Run `cleanroom-profiler scaffold-plugin --manifest capture_manifest.json "
            f"--out-dir <my-plugin> --theme {theme_hint}`, then edit ONLY `src/ui_theme.rs` "
            "to redesign the faceplate, colors, typography, meters, toggles, and rotary knobs "
            "in any style without breaking DSP or parameter automation."
        ),
        "dsp_contract": (
            "Each entry in `controls[]` (`kind`: 'knob' or 'toggle') drives the captured Pure-Rust "
            "tensors & LUTs inside `src/captured_weights.rs::CapturedDspEngine` with zero audio-thread allocations."
        ),
    }


def build_amp_manifest(
    plugin_name: str,
    base_pre_ir: np.ndarray,
    base_post_ir: np.ndarray,
    gain_brackets: list[float],
    weights_by_bracket: np.ndarray,
    controls: list[dict[str, Any]],
    switch_combos_db: np.ndarray | None = None,
    tonestack_3d_db: np.ndarray | None = None,
    tonestack_3d_grid: int = 0,
    tube_spine_18: np.ndarray | None = None,
    sr: int = 48_000,
    latency_samples: int = 0,
    held_out_metrics: Any = None,
    sweep_checks: list[dict[str, Any]] | None = None,
    device_detection: dict[str, Any] | None = None,
    capture_resolution: dict[str, Any] | None = None,
    vendor: str = "Clean-Room DSP User",
) -> dict[str, Any]:
    """Builds a complete v1.0 `capture_manifest.json` for a multi-knob/switch Tube Amplifier."""
    slug = slugify_plugin_name(plugin_name)
    w = np.asarray(weights_by_bracket, dtype=np.float32)
    if w.ndim == 1:
        w = w[None, :]
    bp: dict[str, Any] = {
        "base_pre_ir": [round(float(v), 7) for v in np.asarray(base_pre_ir, dtype=np.float32)],
        "base_post_ir": [round(float(v), 7) for v in np.asarray(base_post_ir, dtype=np.float32)],
        "gain_brackets": [round(float(g), 5) for g in gain_brackets],
        "weights_by_bracket": [[round(float(v), 7) for v in row] for row in w],
    }
    if tube_spine_18 is not None and len(tube_spine_18) == 18:
        bp["tube_spine_18"] = [round(float(v), 6) for v in np.asarray(tube_spine_18, dtype=np.float32)]
    if switch_combos_db is not None and len(switch_combos_db) > 0:
        bp["switch_combos_db"] = [
            [round(float(v), 5) for v in row]
            for row in np.asarray(switch_combos_db, dtype=np.float32)
        ]
    if tonestack_3d_db is not None and tonestack_3d_grid >= 2:
        flat_ts = np.asarray(tonestack_3d_db, dtype=np.float32).reshape(-1)
        bp["tonestack_3d_grid"] = int(tonestack_3d_grid)
        bp["tonestack_3d_db"] = [round(float(v), 4) for v in flat_ts]
    doc: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "plugin_name": plugin_name,
        "plugin_slug": slug,
        "vendor": vendor,
        "engine": "amp",
        "sample_rate": int(sr),
        "latency_samples": int(max(0, latency_samples)),
        "tail_seconds": float(_DEFAULT_TAIL_SECONDS["amp"]),
        "io_channels": {"in": 2, "out": 2, "supports_mono_to_stereo": True, "midi_in": False},
        "weights_file": "captured_amp_weights.rs",
        "weights_prefix": "CAPTURED_PLUGIN",
        "base_params": bp,
        "controls": controls,
        "verification": _format_metrics_block(held_out_metrics, sweep_checks),
        "ai_agent_guide": _default_ai_guide("amp"),
    }
    if device_detection is not None:
        doc["device_detection"] = device_detection
    if capture_resolution is not None:
        doc["capture_resolution"] = capture_resolution
    return doc


def build_pedal_manifest(
    plugin_name: str,
    pre_irs: np.ndarray,
    post_irs: np.ndarray,
    level_lut: np.ndarray,
    drive_brackets: list[float],
    weights_by_bracket: np.ndarray,
    controls: list[dict[str, Any]],
    subtract_dry: bool = False,
    sr: int = 48_000,
    latency_samples: int = 0,
    held_out_metrics: Any = None,
    sweep_checks: list[dict[str, Any]] | None = None,
    device_detection: dict[str, Any] | None = None,
    vendor: str = "Clean-Room DSP User",
) -> dict[str, Any]:
    """Builds a complete v1.0 `capture_manifest.json` for a multi-knob Overdrive/Distortion Pedal."""
    slug = slugify_plugin_name(plugin_name)
    w = np.asarray(weights_by_bracket, dtype=np.float32)
    if w.ndim == 1:
        w = w[None, :]
    bp: dict[str, Any] = {
        "subtract_dry": bool(subtract_dry),
        "drive_brackets": [round(float(g), 5) for g in drive_brackets],
        "level_lut": [round(float(v), 6) for v in np.asarray(level_lut, dtype=np.float32)],
        "pre_irs": [[round(float(v), 7) for v in row] for row in np.asarray(pre_irs, dtype=np.float32)],
        "post_irs": [[round(float(v), 7) for v in row] for row in np.asarray(post_irs, dtype=np.float32)],
        "weights_by_bracket": [[round(float(v), 7) for v in row] for row in w],
    }
    doc: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "plugin_name": plugin_name,
        "plugin_slug": slug,
        "vendor": vendor,
        "engine": "pedal",
        "sample_rate": int(sr),
        "latency_samples": int(max(0, latency_samples)),
        "tail_seconds": float(_DEFAULT_TAIL_SECONDS["pedal"]),
        "io_channels": {"in": 2, "out": 2, "supports_mono_to_stereo": True, "midi_in": False},
        "weights_file": "captured_pedal_weights.rs",
        "weights_prefix": "CAPTURED_PLUGIN",
        "base_params": bp,
        "controls": controls,
        "verification": _format_metrics_block(held_out_metrics, sweep_checks),
        "ai_agent_guide": _default_ai_guide("pedal"),
    }
    if device_detection is not None:
        doc["device_detection"] = device_detection
    return doc


def build_delay_manifest(
    plugin_name: str,
    delay_capture: dict[str, Any],
    controls: list[dict[str, Any]],
    sr: int = 48_000,
    latency_samples: int = 0,
    held_out_metrics: Any = None,
    sweep_checks: list[dict[str, Any]] | None = None,
    device_detection: dict[str, Any] | None = None,
    vendor: str = "Clean-Room DSP User",
) -> dict[str, Any]:
    """Builds a complete v1.0 `capture_manifest.json` for an interactive Analog BBD / Digital Delay."""
    slug = slugify_plugin_name(plugin_name)
    d_arr = np.asarray(delay_capture["delay_samples"], dtype=np.float32)
    fb_arr = np.asarray(delay_capture["fb_gain"], dtype=np.float32)
    mid_idx = len(d_arr) // 2
    bp: dict[str, Any] = {
        "loop_extra_delay": int(delay_capture.get("loop_extra_delay", 0)),
        "wet_base_fir": [round(float(v), 7) for v in np.asarray(delay_capture["wet_base_fir"], dtype=np.float32)],
        "base_delay_samples": round(float(d_arr[mid_idx]), 3),
        "base_feedback_gain": round(float(fb_arr[mid_idx]), 5),
        "base_dry_gain": round(float(delay_capture.get("base_dry_gain", 0.5)), 5),
        "base_wet_gain": round(float(delay_capture.get("base_wet_gain", 0.5)), 5),
        "bbd_sat_enabled": bool(delay_capture.get("bbd_sat_enabled", False)),
        "bbd_weights": [
            round(float(v), 7)
            for v in np.asarray(delay_capture.get("bbd_weights", np.zeros(30, dtype=np.float32)), dtype=np.float32)
        ],
    }
    doc: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "plugin_name": plugin_name,
        "plugin_slug": slug,
        "vendor": vendor,
        "engine": "delay_bbd",
        "sample_rate": int(sr),
        "latency_samples": int(max(0, latency_samples)),
        "tail_seconds": float(_DEFAULT_TAIL_SECONDS["delay_bbd"]),
        "io_channels": {"in": 2, "out": 2, "supports_mono_to_stereo": True, "midi_in": False},
        "weights_file": "captured_delay_bbd_weights.rs",
        "weights_prefix": "CAPTURED_PLUGIN",
        "base_params": bp,
        "controls": controls,
        "verification": _format_metrics_block(held_out_metrics, sweep_checks),
        "ai_agent_guide": _default_ai_guide("delay_bbd"),
    }
    if device_detection is not None:
        doc["device_detection"] = device_detection
    return doc


def build_synth_manifest(
    plugin_name: str,
    params_60: np.ndarray,
    wt_cos: np.ndarray,
    wt_sin: np.ndarray,
    controls: list[dict[str, Any]],
    sr: int = 48_000,
    latency_samples: int = 0,
    verification: dict[str, Any] | None = None,
    device_detection: dict[str, Any] | None = None,
    vendor: str = "Clean-Room DSP User",
) -> dict[str, Any]:
    """Builds a complete v1.0 `capture_manifest.json` for a polyphonic MIDI Synthesizer."""
    slug = slugify_plugin_name(plugin_name)
    p60 = np.asarray(params_60, dtype=np.float32)
    c2 = np.asarray(wt_cos, dtype=np.float32)
    s2 = np.asarray(wt_sin, dtype=np.float32)
    if c2.ndim == 1:
        c2 = c2[None, :]
        s2 = s2[None, :]
    bp: dict[str, Any] = {
        "params_60": [round(float(v), 6) for v in p60],
        "wt_frames": int(c2.shape[0]),
        "wt_harmonics": int(c2.shape[1]),
        "wt_cos": [[round(float(v), 7) for v in row] for row in c2],
        "wt_sin": [[round(float(v), 7) for v in row] for row in s2],
    }
    tail_s = round(min(max(float(p60[34]) * 2.5, 1.5), 10.0), 2)
    doc: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "plugin_name": plugin_name,
        "plugin_slug": slug,
        "vendor": vendor,
        "engine": "synth",
        "sample_rate": int(sr),
        "latency_samples": int(max(0, latency_samples)),
        "tail_seconds": float(tail_s),
        "io_channels": {"in": 0, "out": 2, "supports_mono_to_stereo": False, "midi_in": True},
        "weights_file": "captured_synth_weights.rs",
        "weights_prefix": "CAPTURED_PLUGIN",
        "base_params": bp,
        "controls": controls,
        "verification": verification or {},
        "ai_agent_guide": _default_ai_guide("synth"),
    }
    if device_detection is not None:
        doc["device_detection"] = device_detection
    return doc


def build_stereo_conv_manifest(
    plugin_name: str,
    base_capture: dict[str, Any],
    controls: list[dict[str, Any]] | None = None,
    latency_samples: int = 0,
    sweep_checks: list[dict[str, Any]] | None = None,
    device_detection: dict[str, Any] | None = None,
    vendor: str = "Clean-Room DSP User",
) -> dict[str, Any]:
    """Builds a complete v1.0 `capture_manifest.json` for a `StereoConvReverbEngine` (`2x2` SVD conv)."""
    slug = slugify_plugin_name(plugin_name)
    sr = int(base_capture.get("sr", 48_000))
    p10 = np.asarray(base_capture["params_10"], dtype=np.float32)
    b4 = np.asarray(base_capture["basis_4d"], dtype=np.float32)
    num_basis, _, ir_len = b4.shape
    scales: list[float] = []
    q_data: list[int] = []
    for k in range(num_basis):
        for ch in range(4):
            vec = b4[k, ch]
            pk = max(float(np.max(np.abs(vec))), 1e-9)
            scales.append(round(pk, 8))
            q = np.clip(np.round(vec / pk * 32767.0), -32767, 32767).astype(np.int16)
            q_data.extend(int(v) for v in q)

    ctrl_list = list(controls or [])
    if not ctrl_list:
        ctrl_list = [
            {
                "id": "dry_level",
                "label": "Dry Level",
                "kind": "knob",
                "role": "dry_gain",
                "unit": "%",
                "display_min": 0.0,
                "display_max": 100.0,
                "default_norm": float(np.clip(p10[1], 0.0, 1.0)),
                "calibrated": False,
                "targets": [{"field": "dry_gain", "mode": "set", "values": [0.0, 0.25, 0.5, 0.75, 1.0]}],
            },
            {
                "id": "wet_level",
                "label": "Wet Level",
                "kind": "knob",
                "role": "return_gain",
                "unit": "%",
                "display_min": 0.0,
                "display_max": 100.0,
                "default_norm": 0.5,
                "calibrated": False,
                "targets": [{"field": "wet_gain", "mode": "set", "values": [0.0, 0.5, 1.0, 1.5, 2.0]}],
            },
            {
                "id": "width",
                "label": "Stereo Width",
                "kind": "knob",
                "role": "stereo_width",
                "unit": "%",
                "display_min": 0.0,
                "display_max": 100.0,
                "default_norm": float(np.clip(p10[3], 0.0, 1.0)),
                "calibrated": False,
                "targets": [{"field": "stereo_width", "mode": "set", "values": [0.0, 0.25, 0.5, 0.75, 1.0]}],
            },
        ]

    doc: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "plugin_name": plugin_name,
        "plugin_slug": slug,
        "vendor": vendor,
        "engine": "stereo_conv_reverb",
        "sample_rate": sr,
        "latency_samples": int(max(0, latency_samples)),
        "tail_seconds": round(float(ir_len) / float(sr) + 0.5, 2),
        "io_channels": {"in": 2, "out": 2, "supports_mono_to_stereo": True, "midi_in": False},
        "weights_file": "captured_stereo_conv_reverb_weights.rs",
        "weights_prefix": "CAPTURED_PLUGIN",
        "base_params": {
            "array": [round(float(v), 6) for v in p10],
            "named": dict(base_capture.get("named_params", {})),
            "num_basis": int(num_basis),
            "ir_len": int(ir_len),
            "basis_scales": scales,
            "basis_i16": q_data,
        },
        "controls": ctrl_list,
        "verification": _format_metrics_block(base_capture.get("held_out_metrics"), sweep_checks),
        "ai_agent_guide": _default_ai_guide("stereo_conv_reverb"),
    }
    if device_detection is not None:
        doc["device_detection"] = device_detection
    return doc


def build_console_eq_manifest(
    plugin_name: str,
    base_capture: dict[str, Any],
    controls: list[dict[str, Any]] | None = None,
    latency_samples: int = 0,
    sweep_checks: list[dict[str, Any]] | None = None,
    device_detection: dict[str, Any] | None = None,
    vendor: str = "Clean-Room DSP User",
) -> dict[str, Any]:
    """Builds a complete v1.0 `capture_manifest.json` for `ConsoleEqEngine` (6-band RBJ biquad EQ)."""
    slug = slugify_plugin_name(plugin_name)
    sr = int(base_capture.get("sr", 48_000))
    p26 = np.asarray(base_capture["params_26"], dtype=np.float32)

    ctrl_list = list(controls or [])
    if not ctrl_list:
        # Expose gain controls for each discovered active band + broadband output trim
        for b in range(6):
            off = b * 4
            kind = int(round(float(p26[off])))
            if kind in (1, 2, 3):
                fc = float(p26[off + 1])
                gd = float(p26[off + 3])
                label_hz = f"{fc / 1000.0:.1f}k" if fc >= 1000.0 else f"{fc:.0f}Hz"
                ctrl_list.append(
                    {
                        "id": f"band_{b}_gain",
                        "label": f"Band {b + 1} ({label_hz})",
                        "kind": "knob",
                        "role": "eq_gain",
                        "unit": "dB",
                        "display_min": -18.0,
                        "display_max": 18.0,
                        "default_norm": round(float(np.clip((gd + 18.0) / 36.0, 0.0, 1.0)), 4),
                        "calibrated": False,
                        "targets": [{"field": f"band_{b}_gain_db", "mode": "set", "values": [-18.0, -9.0, 0.0, 9.0, 18.0]}],
                    }
                )
        out_db = float(p26[24])
        ctrl_list.append(
            {
                "id": "output_gain",
                "label": "Output",
                "kind": "knob",
                "role": "output_gain",
                "unit": "dB",
                "display_min": -12.0,
                "display_max": 12.0,
                "default_norm": round(float(np.clip((out_db + 12.0) / 24.0, 0.0, 1.0)), 4),
                "calibrated": False,
                "targets": [{"field": "output_gain_db", "mode": "set", "values": [-12.0, -6.0, 0.0, 6.0, 12.0]}],
            }
        )

    doc: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "plugin_name": plugin_name,
        "plugin_slug": slug,
        "vendor": vendor,
        "engine": "console_eq",
        "sample_rate": sr,
        "latency_samples": int(max(0, latency_samples)),
        "tail_seconds": float(_DEFAULT_TAIL_SECONDS["console_eq"]),
        "io_channels": {"in": 2, "out": 2, "supports_mono_to_stereo": True, "midi_in": False},
        "weights_file": "captured_console_eq_weights.rs",
        "weights_prefix": "CAPTURED_PLUGIN",
        "base_params": {
            "array": [round(float(v), 5) for v in p26],
            "named": dict(base_capture.get("named_params", {})),
        },
        "controls": ctrl_list,
        "verification": _format_metrics_block(base_capture.get("held_out_metrics"), sweep_checks),
        "ai_agent_guide": _default_ai_guide("console_eq"),
    }
    if device_detection is not None:
        doc["device_detection"] = device_detection
    return doc


def build_signal_chain_manifest(
    plugin_name: str,
    stages: list[tuple[str, dict[str, Any]]],
    reorderable: bool = True,
    order_permutations: list[list[str]] | None = None,
    include_stage_bypass: bool = True,
    sr: int = 48_000,
    verification: dict[str, Any] | None = None,
    vendor: str = "Clean-Room DSP User",
) -> dict[str, Any]:
    """
    Builds a `schema_version: "2.0"` multi-stage reorderable `signal_chain` manifest
    combining arbitrary captured single-engine stage manifests (e.g. `console_eq` +
    `program_dynamics` + `stereo_conv_reverb`) with optional live `effects_order` routing.
    """
    import itertools

    if not stages:
        raise ValueError("build_signal_chain_manifest requires at least one stage")
    slug = slugify_plugin_name(plugin_name)
    stage_ids = [slugify_plugin_name(sid) for sid, _ in stages]
    if len(set(stage_ids)) != len(stage_ids):
        raise ValueError(f"Duplicate stage IDs in signal chain: {stage_ids}")

    if order_permutations is not None:
        perms = [[slugify_plugin_name(x) for x in p] for p in order_permutations]
    elif reorderable and len(stage_ids) <= 3:
        perms = [list(p) for p in itertools.permutations(stage_ids)]
    else:
        perms = [list(stage_ids)]

    stage_entries: list[dict[str, Any]] = []
    flat_controls: list[dict[str, Any]] = []
    total_latency = 0
    max_tail = 0.0

    # Optional top-level routing order knob when multiple permutations are exposed
    if reorderable and len(perms) > 1:
        order_labels = ["-".join(p) for p in perms]
        flat_controls.append(
            {
                "id": "chain_order",
                "label": "Chain Order",
                "kind": "knob",
                "role": "chain_order",
                "unit": "",
                "display_min": 0.0,
                "display_max": float(len(perms) - 1),
                "default_norm": 0.0,
                "calibrated": True,
                "order_labels": order_labels,
                "targets": [
                    {
                        "field": "chain_order_index",
                        "mode": "set",
                        "values": [float(i) for i in range(len(perms))],
                    }
                ],
            }
        )

    for s_idx, (sid, s_doc) in enumerate(zip(stage_ids, [d for _, d in stages])):
        total_latency += int(s_doc.get("latency_samples", 0))
        max_tail = max(max_tail, float(s_doc.get("tail_seconds", 0.0)))
        bypass_ctrl_idx: int | None = None
        if include_stage_bypass:
            bypass_ctrl_idx = len(flat_controls)
            flat_controls.append(
                {
                    "id": f"{sid}_active",
                    "label": f"{sid.upper()} In",
                    "kind": "toggle",
                    "role": "stage_active",
                    "unit": "",
                    "display_min": 0.0,
                    "display_max": 1.0,
                    "default_norm": 1.0,
                    "calibrated": True,
                    "targets": [{"field": f"stage_{s_idx}_active", "mode": "set", "values": [0.0, 1.0]}],
                }
            )
        ctrl_indices: list[int] = []
        for c in s_doc.get("controls", []):
            ctrl_indices.append(len(flat_controls))
            c_copy = dict(c)
            c_copy["id"] = f"{sid}_{c['id']}"
            c_copy["label"] = f"{sid.upper()} {c['label']}"
            c_copy["stage_id"] = sid
            flat_controls.append(c_copy)

        stage_entries.append(
            {
                "stage_id": sid,
                "stage_index": s_idx,
                "engine": s_doc["engine"],
                "bypass_control_index": bypass_ctrl_idx,
                "control_indices": ctrl_indices,
                "manifest": s_doc,
            }
        )

    return {
        "schema_version": "2.0",
        "plugin_name": plugin_name,
        "plugin_slug": slug,
        "vendor": vendor,
        "engine": "signal_chain",
        "sample_rate": int(sr),
        "latency_samples": total_latency,
        "tail_seconds": round(max_tail, 2),
        "io_channels": {"in": 2, "out": 2, "supports_mono_to_stereo": True, "midi_in": False},
        "weights_file": "captured_signal_chain_weights.rs",
        "weights_prefix": "CAPTURED_PLUGIN",
        "base_params": {
            "stage_ids": stage_ids,
            "reorderable": bool(reorderable and len(perms) > 1),
            "order_permutations": perms,
        },
        "stages": stage_entries,
        "controls": flat_controls,
        "verification": verification or {},
        "ai_agent_guide": _default_ai_guide("signal_chain"),
    }


def write_capture_bundle(
    out_dir: str | Path,
    manifest: dict[str, Any],
) -> tuple[Path, Path]:
    """
    Writes both `captured_<engine>_weights.rs` (populating `lut_const` names in-place)
    and `capture_manifest.json` into `out_dir`.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    weights_name = str(manifest.get("weights_file") or f"captured_{manifest['engine']}_weights.rs")
    prefix = str(manifest.get("weights_prefix") or "CAPTURED_PLUGIN")
    rs_path = export_interactive_rust_weights(out / weights_name, manifest, prefix=prefix)
    manifest_path = out / "capture_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path, rs_path


def validate_capture_manifest(doc: dict[str, Any]) -> list[str]:
    """Validates a `capture_manifest.json` dict and returns a list of errors (empty = valid)."""
    errs: list[str] = []
    for req in ("schema_version", "plugin_name", "engine", "base_params", "controls"):
        if req not in doc:
            errs.append(f"Missing required field '{req}'")
    if errs:
        return errs
    if not isinstance(doc["controls"], list) or len(doc["controls"]) == 0:
        errs.append("'controls' must be a non-empty list")
    seen_ids: set[str] = set()
    for i, c in enumerate(doc.get("controls", [])):
        cid = str(c.get("id", "")).strip()
        if not cid:
            errs.append(f"controls[{i}] missing non-empty 'id'")
        elif cid in seen_ids:
            errs.append(f"Duplicate control id '{cid}'")
        seen_ids.add(cid)
        if not c.get("targets"):
            errs.append(f"controls[{i}] ('{cid}') has no 'targets' LUT mappings")
    return errs
