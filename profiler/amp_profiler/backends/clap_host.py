"""
Cross-Platform Headless CLAP 1.2 Plugin Backend (`ClapHostBackend`) for Windows, Linux & macOS.

Uses the zero-dependency Pure-Rust CLAP 1.2 host compiled into `libcleanroom_dsp` (`clap_host.rs`)
to load any standard `.clap` audio effect or MIDI synthesizer natively on Windows (`LoadLibraryW`),
Linux (`dlopen`), and macOS (`dlopen` + `.clap` bundle resolution) — giving Windows and Linux the
exact same unattended multi-knob sweeps, true-stereo routing, and sample-accurate MIDI synthesis as
macOS AudioUnit hosting.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import platform
import sys
from pathlib import Path
import numpy as np

from .base import MidiEvent, ParamInfo, TargetBackend
from ..rust_bridge import RustDspBridge, get_rust_bridge

_FP = ctypes.POINTER(ctypes.c_float)
_U32P = ctypes.POINTER(ctypes.c_uint32)
_U8P = ctypes.POINTER(ctypes.c_uint8)


def _require_clap_bridge() -> RustDspBridge:
    bridge = get_rust_bridge(allow_missing=True)
    if bridge is None or not getattr(bridge, "_has_clap_host", False):
        raise RuntimeError(
            "Cross-platform CLAP host requires compiled `dsp-core-rust` v2.2+. "
            "Build it with `cd dsp-core-rust && cargo build --release`."
        )
    return bridge


def default_clap_search_dirs() -> list[Path]:
    """Returns standard CLAP 1.2 plugin search directories for the current OS + `CLAP_PATH`."""
    dirs: list[Path] = []
    env_paths = os.environ.get("CLAP_PATH", "").strip()
    if env_paths:
        for seg in env_paths.split(os.pathsep):
            if seg.strip():
                dirs.append(Path(seg.strip()).expanduser())

    sys_name = platform.system()
    if sys_name == "Darwin":
        dirs.extend(
            [
                Path.home() / "Library" / "Audio" / "Plug-Ins" / "CLAP",
                Path("/Library/Audio/Plug-Ins/CLAP"),
            ]
        )
    elif sys_name == "Windows":
        common_pf = os.environ.get("CommonProgramFiles", r"C:\Program Files\Common Files")
        local_app = os.environ.get("LOCALAPPDATA", "")
        dirs.append(Path(common_pf) / "CLAP")
        if local_app:
            dirs.append(Path(local_app) / "Programs" / "Common" / "CLAP")
    else:
        dirs.extend(
            [
                Path.home() / ".clap",
                Path("/usr/lib/clap"),
                Path("/usr/local/lib/clap"),
            ]
        )

    out: list[Path] = []
    seen: set[str] = set()
    for d in dirs:
        key = str(d)
        if key not in seen and d.is_dir():
            seen.add(key)
            out.append(d)
    return out


@contextlib.contextmanager
def _suppress_c_stdout():
    """
    Temporarily silences C-level fd 1 (`stdout`) while loading third-party `.clap` bundles
    so stray C++ library startup banners (e.g., `JUCE v8.x`) cannot corrupt CLI JSON output.
    """
    saved_fd: int | None = None
    devnull_fd: int | None = None
    try:
        try:
            sys.stdout.flush()
        except Exception:
            pass
        saved_fd = os.dup(1)
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull_fd, 1)
    except OSError:
        if devnull_fd is not None:
            try:
                os.close(devnull_fd)
            except OSError:
                pass
        if saved_fd is not None:
            try:
                os.close(saved_fd)
            except OSError:
                pass
        saved_fd = None
        devnull_fd = None
    try:
        yield
    finally:
        if saved_fd is not None:
            try:
                os.dup2(saved_fd, 1)
            except OSError:
                pass
            try:
                os.close(saved_fd)
            except OSError:
                pass
        if devnull_fd is not None:
            try:
                os.close(devnull_fd)
            except OSError:
                pass


def inspect_clap_bundle(path: str | Path) -> list[dict]:
    """Inspects a single `.clap` bundle/file and returns its list of plugin descriptors."""
    bridge = _require_clap_bridge()
    resolved = Path(path).expanduser()
    path_b = str(resolved).encode("utf-8")
    with _suppress_c_stdout():
        need = bridge.lib.cleanroom_clap_inspect_bundle(path_b, None, 0)
        if need < 0:
            raise RuntimeError(f"Failed to inspect CLAP bundle: {path}")
        cap = max(need + 64, 4096)
        buf = ctypes.create_string_buffer(cap)
        written = bridge.lib.cleanroom_clap_inspect_bundle(path_b, buf, cap)
    if written < 0:
        raise RuntimeError(f"Failed to read CLAP descriptors from: {path}")
    raw = buf.value.decode("utf-8", errors="replace")
    items = json.loads(raw)
    for item in items:
        item["path"] = str(resolved)
    return items


def _collect_clap_bundles(extra_dirs: list[str | Path] | None = None) -> list[Path]:
    search_dirs = default_clap_search_dirs()
    for d in extra_dirs or []:
        p = Path(d).expanduser()
        if p.is_dir() and p not in search_dirs:
            search_dirs.append(p)

    bundles: list[Path] = []
    seen_paths: set[str] = set()
    for root in search_dirs:
        # Walk up to depth 2 without descending into macOS .clap bundles
        for child in sorted(root.iterdir()):
            if child.name.lower().endswith(".clap"):
                key = str(child.resolve())
                if key not in seen_paths:
                    seen_paths.add(key)
                    bundles.append(child)
            elif child.is_dir():
                for sub in sorted(child.iterdir()):
                    if sub.name.lower().endswith(".clap"):
                        key = str(sub.resolve())
                        if key not in seen_paths:
                            seen_paths.add(key)
                            bundles.append(sub)
    return bundles


def find_clap_by_id(
    plugin_id: str,
    extra_dirs: list[str | Path] | None = None,
) -> dict | None:
    """
    Locates a single CLAP plugin descriptor by ID, prioritizing filename token matches and
    returning immediately on hit to avoid loading unrelated bundles into the process.
    """
    bundles = _collect_clap_bundles(extra_dirs=extra_dirs)
    tokens = [tok for tok in plugin_id.lower().replace("-", ".").replace("_", ".").split(".") if len(tok) >= 3]

    def _score(bpath: Path) -> tuple[int, str]:
        stem = bpath.stem.lower()
        hits = sum(1 for tok in tokens if tok in stem)
        return (-hits, stem)

    for bpath in sorted(bundles, key=_score):
        try:
            for item in inspect_clap_bundle(bpath):
                if item.get("id") == plugin_id:
                    return item
        except Exception:
            continue
    return None


def list_installed_claps(extra_dirs: list[str | Path] | None = None) -> list[dict]:
    """Scans standard OS CLAP directories (and optional `extra_dirs`) and enumerates all plugins."""
    bundles = _collect_clap_bundles(extra_dirs=extra_dirs)
    plugins: list[dict] = []
    for bpath in bundles:
        try:
            plugins.extend(inspect_clap_bundle(bpath))
        except Exception:
            continue
    return plugins


class ClapHostBackend(TargetBackend):
    """
    Universal Cross-Platform Headless CLAP 1.2 Plugin Backend (Windows, Linux, macOS).

    Works identically for stereo/mono Audio FX, Multi-FX, and polyphonic MIDI Synthesizers.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        plugin_id: str | None = None,
        plugin_index: int = 0,
        sr: int = 48_000,
        block_size: int = 512,
    ):
        self._bridge = _require_clap_bridge()
        if path is None:
            if not plugin_id:
                raise ValueError("Provide `path` or `plugin_id` to ClapHostBackend.")
            matched = find_clap_by_id(plugin_id)
            if matched is None:
                raise FileNotFoundError(
                    f"CLAP plugin ID {plugin_id!r} not found in standard CLAP directories; pass `path`."
                )
            path = matched["path"]
            plugin_index = int(matched.get("index", plugin_index))
        self.path = str(Path(path).expanduser())
        self.sr = int(sr)
        self.block_size = int(block_size)
        self.bpm = 120.0
        self._handle: int | None = None

        path_b = self.path.encode("utf-8")
        pid_b = plugin_id.encode("utf-8") if plugin_id else None
        with _suppress_c_stdout():
            h = self._bridge.lib.cleanroom_clap_open(
                path_b,
                ctypes.c_uint32(int(plugin_index)),
                pid_b,
                ctypes.c_double(float(self.sr)),
                ctypes.c_uint32(self.block_size),
            )
        if not h:
            raise RuntimeError(
                f"Failed to open CLAP plugin at {self.path!r} (index={plugin_index}, id={plugin_id!r})."
            )
        self._handle = int(h)
        info = self.get_info()
        self.plugin_id: str = str(info.get("id", ""))
        self.plugin_name: str = str(info.get("name", ""))
        self.vendor: str = str(info.get("vendor", ""))
        self.version: str = str(info.get("version", ""))
        self.supports_midi: bool = bool(info.get("supports_midi", False))
        self.audio_in_ports: int = int(info.get("audio_in_ports", 0))
        self.audio_out_ports: int = int(info.get("audio_out_ports", 1))
        self.latency_samples: int = int(info.get("latency_samples", 0))

    def close(self) -> None:
        if self._handle:
            self._bridge.lib.cleanroom_clap_close(ctypes.c_void_p(self._handle))
            self._handle = None

    def __enter__(self) -> "ClapHostBackend":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _require_handle(self) -> ctypes.c_void_p:
        if not self._handle:
            raise RuntimeError("ClapHostBackend is closed.")
        return ctypes.c_void_p(self._handle)

    def get_info(self) -> dict:
        h = self._require_handle()
        need = self._bridge.lib.cleanroom_clap_get_info_json(h, None, 0)
        if need < 0:
            raise RuntimeError("cleanroom_clap_get_info_json failed.")
        cap = max(need + 256, 8192)
        buf = ctypes.create_string_buffer(cap)
        written = self._bridge.lib.cleanroom_clap_get_info_json(h, buf, cap)
        if written < 0:
            raise RuntimeError("cleanroom_clap_get_info_json buffer read failed.")
        return json.loads(buf.value.decode("utf-8", errors="replace"))

    def list_parameters(self) -> list[ParamInfo]:
        info = self.get_info()
        out: list[ParamInfo] = []
        for p in info.get("parameters", []):
            mod = str(p.get("module", "")).strip()
            raw_name = str(p.get("name", ""))
            full_name = f"{mod}: {raw_name}" if (mod and mod not in raw_name) else raw_name
            out.append(
                ParamInfo(
                    pid=int(p["pid"]),
                    name=full_name,
                    min_value=float(p["min"]),
                    max_value=float(p["max"]),
                    default_value=float(p["default"]),
                )
            )
        return out

    def set_param(self, pid: int, value: float) -> None:
        h = self._require_handle()
        rc = self._bridge.lib.cleanroom_clap_set_param(
            h, ctypes.c_uint32(int(pid)), ctypes.c_double(float(value))
        )
        if rc != 0:
            raise RuntimeError(f"cleanroom_clap_set_param failed with code {rc}")

    def get_param(self, pid: int) -> float:
        h = self._require_handle()
        out = ctypes.c_double(0.0)
        rc = self._bridge.lib.cleanroom_clap_get_param(
            h, ctypes.c_uint32(int(pid)), ctypes.byref(out)
        )
        if rc != 0:
            raise RuntimeError(f"cleanroom_clap_get_param({pid}) failed with code {rc}")
        return float(out.value)

    def set_tempo_bpm(self, bpm: float) -> None:
        self.bpm = float(bpm)
        h = self._require_handle()
        self._bridge.lib.cleanroom_clap_set_bpm(h, ctypes.c_double(self.bpm))

    def settle(self, full: bool = False) -> None:
        h = self._require_handle()
        n_blocks = 24 if full else 4
        self._bridge.lib.cleanroom_clap_settle(h, ctypes.c_uint32(n_blocks), ctypes.c_int(1))

    def render_stereo(
        self,
        x_l: np.ndarray,
        x_r: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        h = self._require_handle()
        xl = np.ascontiguousarray(x_l, dtype=np.float32)
        xr = xl if x_r is None else np.ascontiguousarray(x_r, dtype=np.float32)
        n = min(len(xl), len(xr))
        out_l = np.zeros(n, dtype=np.float32)
        out_r = np.zeros(n, dtype=np.float32)
        rc = self._bridge.lib.cleanroom_clap_render(
            h,
            xl.ctypes.data_as(_FP),
            xr.ctypes.data_as(_FP),
            n,
            _U32P(),
            _U8P(),
            _U8P(),
            _U8P(),
            0,
            out_l.ctypes.data_as(_FP),
            out_r.ctypes.data_as(_FP),
        )
        if rc != 0:
            raise RuntimeError(f"cleanroom_clap_render failed with code {rc}")
        return out_l, out_r

    def render_mono(self, x_in: np.ndarray) -> np.ndarray:
        yl, _ = self.render_stereo(x_in, x_in)
        return yl

    def render_midi_stereo(
        self,
        events: list[MidiEvent],
        n_samples: int,
        x_l: np.ndarray | None = None,
        x_r: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        h = self._require_handle()
        n = int(n_samples)
        in_l_ptr = _FP()
        in_r_ptr = _FP()
        if x_l is not None:
            xl_buf = np.ascontiguousarray(x_l, dtype=np.float32)
            if len(xl_buf) < n:
                xl_buf = np.pad(xl_buf, (0, n - len(xl_buf)))
            in_l_ptr = xl_buf.ctypes.data_as(_FP)
            xr_buf = xl_buf if x_r is None else np.ascontiguousarray(x_r, dtype=np.float32)
            if len(xr_buf) < n:
                xr_buf = np.pad(xr_buf, (0, n - len(xr_buf)))
            in_r_ptr = xr_buf.ctypes.data_as(_FP)

        n_ev = len(events)
        if n_ev > 0:
            offs = np.ascontiguousarray([int(e.sample_offset) for e in events], dtype=np.uint32)
            sts = np.ascontiguousarray([int(e.status) & 0xFF for e in events], dtype=np.uint8)
            d1s = np.ascontiguousarray([int(e.data1) & 0x7F for e in events], dtype=np.uint8)
            d2s = np.ascontiguousarray([int(e.data2) & 0x7F for e in events], dtype=np.uint8)
            off_ptr = offs.ctypes.data_as(_U32P)
            st_ptr = sts.ctypes.data_as(_U8P)
            d1_ptr = d1s.ctypes.data_as(_U8P)
            d2_ptr = d2s.ctypes.data_as(_U8P)
        else:
            off_ptr = _U32P()
            st_ptr = _U8P()
            d1_ptr = _U8P()
            d2_ptr = _U8P()

        out_l = np.zeros(n, dtype=np.float32)
        out_r = np.zeros(n, dtype=np.float32)
        rc = self._bridge.lib.cleanroom_clap_render(
            h,
            in_l_ptr,
            in_r_ptr,
            n,
            off_ptr,
            st_ptr,
            d1_ptr,
            d2_ptr,
            n_ev,
            out_l.ctypes.data_as(_FP),
            out_r.ctypes.data_as(_FP),
        )
        if rc != 0:
            raise RuntimeError(f"cleanroom_clap_render (MIDI) failed with code {rc}")
        return out_l, out_r
