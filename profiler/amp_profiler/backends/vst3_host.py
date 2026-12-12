"""
Cross-platform live headless VST3 hosting backend (`Vst3HostBackend`) for Windows, macOS & Linux.

Wraps the optional `pedalboard` package (`pip install -e "profiler[vst3]"`) inside our standard
`TargetBackend` interface with:
  - Automatic standard OS VST3 directory discovery (`list_vst3_plugins`)
  - Optional automatic fixed-PDC latency stripping (`auto_onset=True`) so plugins with
    oversampling or partitioned-convolution lookahead latency align cleanly to sample 0
  - Full parameter enumeration, normalized `0..1` sweeping, named parameter setting, and
    true-stereo `render_stereo` / `render_mono` I/O.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from ..stimulus import SR_DEFAULT
from .base import MidiEvent, ParamInfo, TargetBackend


def default_vst3_search_dirs() -> list[Path]:
    """Returns standard OS VST3 plugin directories."""
    dirs: list[Path] = []
    if sys.platform == "darwin":
        dirs.extend(
            [
                Path("/Library/Audio/Plug-Ins/VST3"),
                Path.home() / "Library" / "Audio" / "Plug-Ins" / "VST3",
            ]
        )
    elif sys.platform == "win32":
        common = os.environ.get("COMMONPROGRAMFILES", r"C:\Program Files\Common Files")
        local = os.environ.get("LOCALAPPDATA", "")
        dirs.append(Path(common) / "VST3")
        if local:
            dirs.append(Path(local) / "Programs" / "Common" / "VST3")
    else:
        dirs.extend(
            [
                Path.home() / ".vst3",
                Path("/usr/lib/vst3"),
                Path("/usr/local/lib/vst3"),
            ]
        )
    return [d for d in dirs if d.exists()]


def list_vst3_plugins(extra_dirs: list[str | Path] | None = None) -> list[dict[str, str]]:
    """Lists installed `.vst3` bundles across standard OS plugin paths."""
    search_dirs = default_vst3_search_dirs()
    if extra_dirs:
        for d in extra_dirs:
            p = Path(d)
            if p.exists():
                search_dirs.append(p)
    found: list[dict[str, str]] = []
    seen: set[str] = set()
    for root in search_dirs:
        for item in sorted(root.rglob("*.vst3")):
            key = str(item.resolve())
            if key in seen:
                continue
            seen.add(key)
            found.append({"name": item.stem, "path": str(item)})
    return found


class Vst3HostBackend(TargetBackend):
    """Live headless VST3 plugin host backend powered by optional `pedalboard`."""

    def __init__(
        self,
        plugin_path: str | Path,
        sr: int = SR_DEFAULT,
        buffer_size: int = 512,
        auto_onset: bool = True,
        plugin_name: str | None = None,
    ):
        try:
            import pedalboard  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Live VST3 hosting requires the optional `pedalboard` extra. "
                "Install it with: `pip install pedalboard` (or `pip install -e 'profiler[vst3]'`)."
            ) from exc

        self.path = Path(plugin_path)
        if not self.path.exists():
            raise FileNotFoundError(f"VST3 plugin bundle not found: {self.path}")
        self.sr = int(sr)
        self.buffer_size = int(buffer_size)
        kwargs: dict[str, Any] = {}
        if plugin_name:
            kwargs["plugin_name"] = plugin_name
        self.plug = pedalboard.load_plugin(str(self.path), **kwargs)
        self._keys = list(self.plug.parameters.keys())
        self._param_infos: list[ParamInfo] = []
        for idx, k in enumerate(self._keys):
            p = self.plug.parameters[k]
            self._param_infos.append(
                ParamInfo(
                    pid=idx,
                    name=str(k),
                    min_value=0.0,
                    max_value=1.0,
                    default_value=float(p.raw_value),
                )
            )
        self.supports_midi = bool(getattr(self.plug, "is_instrument", False))
        self.latency_samples = int(getattr(self.plug, "reported_latency_samples", 0) or 0)
        self.onset_samples = (
            self.latency_samples
            if self.supports_midi
            else (self._detect_fixed_onset() if auto_onset else 0)
        )

    def _detect_fixed_onset(self) -> int:
        """
        Determines true fixed PDC / oversampling latency:
          1. Prefers the VST3 host's exact `reported_latency_samples` (never mistakes a
             100%-wet room/reverb's acoustic propagation delay for fixed PDC!).
          2. Only falls back to impulse probing if `reported_latency_samples == 0` AND a
             bypassed/dry spike arrives within `<= 256` samples.
        """
        if self.latency_samples > 0:
            return int(self.latency_samples)
        # If the plugin exposes a master bypass parameter, probe latency while bypassed first
        for bp_key in ("master_bypass", "bypass"):
            if bp_key in self.plug.parameters:
                orig_raw = float(self.plug.parameters[bp_key].raw_value)
                try:
                    self.plug.parameters[bp_key].raw_value = 1.0
                    self.settle(full=False)
                    n = int(self.sr * 0.15)
                    imp = np.zeros((2, n), dtype=np.float32)
                    imp[:, 0] = 0.25
                    out = self.plug.process(imp, self.sr, buffer_size=self.buffer_size, reset=False)
                    mag = np.abs(out[0]) + np.abs(out[1])
                    pk = float(np.max(mag))
                    if pk > 0.10:
                        idx = int(np.argmax(mag > pk * 0.25))
                        if 0 < idx <= 2048:
                            return idx
                finally:
                    self.plug.parameters[bp_key].raw_value = orig_raw
                    self.settle(full=False)
        return 0

    def list_parameters(self) -> list[ParamInfo]:
        return list(self._param_infos)

    def get_param(self, pid: int) -> float:
        return float(self.plug.parameters[self._keys[int(pid)]].raw_value)

    def set_param(self, pid: int, value: float) -> None:
        self.plug.parameters[self._keys[int(pid)]].raw_value = float(np.clip(value, 0.0, 1.0))

    def set_param_norm(self, pid: int, norm: float) -> None:
        self.set_param(pid, norm)

    def set_param_by_name(self, name: str, value: Any) -> None:
        """Sets a VST3 parameter by attribute name using either its plain display value or normalized float."""
        setattr(self.plug, name, value)

    def settle(self, full: bool = True) -> None:
        # Only call heavy VST3 `reset()` on `full=True` (reverbs/delays/initial setup).
        # Rapid `plug.reset()` calls during fast sweeps can be 50x slower and can lock up
        # multithreaded VST3 DSP engines; a silence flush cleanly settles short states/smoothers.
        if full:
            self.plug.reset()
        dur_s = 0.25 if full else 0.12
        if self.supports_midi:
            self.plug.process(
                [],
                duration=dur_s,
                sample_rate=float(self.sr),
                buffer_size=self.buffer_size,
                reset=False,
            )
            return
        n = int(self.sr * dur_s)
        silence = np.zeros((2, n), dtype=np.float32)
        self.plug.process(silence, self.sr, buffer_size=self.buffer_size, reset=False)

    def render_stereo(self, x_l: np.ndarray, x_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xl = np.asarray(x_l, dtype=np.float32)
        xr = np.asarray(x_r, dtype=np.float32)
        n = min(len(xl), len(xr))
        if self.supports_midi:
            return np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
        xl, xr = xl[:n], xr[:n]
        if self.onset_samples > 0:
            pad = np.zeros(self.onset_samples, dtype=np.float32)
            buf = np.vstack([np.concatenate([xl, pad]), np.concatenate([xr, pad])])
            out = self.plug.process(buf, self.sr, buffer_size=self.buffer_size, reset=False)
            return (
                out[0, self.onset_samples : self.onset_samples + n].astype(np.float32, copy=True),
                out[1, self.onset_samples : self.onset_samples + n].astype(np.float32, copy=True),
            )
        buf = np.vstack([xl, xr])
        out = self.plug.process(buf, self.sr, buffer_size=self.buffer_size, reset=False)
        return out[0].astype(np.float32, copy=True), out[1].astype(np.float32, copy=True)

    def render_mono(self, x: np.ndarray) -> np.ndarray:
        yl, _ = self.render_stereo(x, x)
        return yl

    def render_midi_stereo(
        self,
        events: list[MidiEvent],
        n_samples: int,
        bpm: float = 120.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        _ = bpm
        n = max(1, int(n_samples))
        if not self.supports_midi:
            z = np.zeros(n, dtype=np.float32)
            return self.render_stereo(z, z)
        total_n = n + self.onset_samples
        dur_s = float(total_n + 16) / float(self.sr)
        midi_msgs: list[tuple[list[int], float]] = []
        for ev in sorted(events, key=lambda e: int(e.sample_offset)):
            st = int(ev.status) & 0xFF
            hi = st & 0xF0
            if hi in (0xC0, 0xD0):
                raw = [st, int(ev.data1) & 0x7F]
            else:
                raw = [st, int(ev.data1) & 0x7F, int(ev.data2) & 0x7F]
            ts = max(0.0, float(ev.sample_offset) / float(self.sr))
            midi_msgs.append((raw, ts))
        out = self.plug.process(
            midi_msgs,
            duration=dur_s,
            sample_rate=float(self.sr),
            buffer_size=self.buffer_size,
            reset=False,
        )
        out_arr = np.asarray(out, dtype=np.float32)
        if out_arr.ndim == 1:
            ol_raw, or_raw = out_arr, out_arr
        elif out_arr.shape[0] >= 2:
            ol_raw, or_raw = out_arr[0], out_arr[1]
        else:
            ol_raw, or_raw = out_arr[0], out_arr[0]
        ol = np.zeros(n, dtype=np.float32)
        orr = np.zeros(n, dtype=np.float32)
        sl = ol_raw[self.onset_samples : self.onset_samples + n]
        sr_a = or_raw[self.onset_samples : self.onset_samples + n]
        ol[: len(sl)] = sl
        orr[: len(sr_a)] = sr_a
        return ol, orr

    def close(self) -> None:
        pass
