"""
Headless macOS AudioUnit (`AudioToolbox` + `CFRunLoop`) Black-Box Profiling Backend.

Supports:
  - Effects (`aufx`), MIDI-controlled FX (`aumf`), and Virtual Instrument Synthesizers (`aumu`)
  - True independent stereo L/R processing (`render_stereo`)
  - Sample-accurate MIDI 1.0 injection via `MusicDeviceMIDIEvent` (`render_midi_stereo`)
  - Deterministic Host Musical Tempo callbacks (`kAudioUnitProperty_HostCallbacks`)
  - Explicit `CFRunLoopRunInMode` pumping + multi-block silent flush so JUCE/async plugins
    finish loading internal models and settling `SmoothedValue` ramps
  - Safe fast process exit hook so AudioUnits with background UI threads do not hang on exit
  - Strictly black-box audio/MIDI I/O + standard AudioUnit parameter calls only
"""

from __future__ import annotations

import atexit
import ctypes
import ctypes.util
import os
import platform
import sys
from ctypes import (
    CFUNCTYPE,
    POINTER,
    Structure,
    byref,
    c_byte,
    c_char,
    c_double,
    c_float,
    c_int32,
    c_uint32,
    c_uint64,
    c_void_p,
)
import numpy as np
from .base import MidiEvent, ParamInfo, TargetBackend


def fourcc(code: str) -> int:
    raw = code.encode("ascii")
    if len(raw) != 4:
        raise ValueError(f"FourCC must be exactly 4 ASCII characters, got: {code!r}")
    return (raw[0] << 24) | (raw[1] << 16) | (raw[2] << 8) | raw[3]


def fourcc_to_str(val: int) -> str:
    return bytes(
        [
            (val >> 24) & 0xFF,
            (val >> 16) & 0xFF,
            (val >> 8) & 0xFF,
            val & 0xFF,
        ]
    ).decode("ascii", errors="replace")


class _AudioComponentDescription(Structure):
    _fields_ = [
        ("componentType", c_uint32),
        ("componentSubType", c_uint32),
        ("componentManufacturer", c_uint32),
        ("componentFlags", c_uint32),
        ("componentFlagsMask", c_uint32),
    ]


class _AudioStreamBasicDescription(Structure):
    _fields_ = [
        ("mSampleRate", c_double),
        ("mFormatID", c_uint32),
        ("mFormatFlags", c_uint32),
        ("mBytesPerPacket", c_uint32),
        ("mFramesPerPacket", c_uint32),
        ("mBytesPerFrame", c_uint32),
        ("mChannelsPerFrame", c_uint32),
        ("mBitsPerChannel", c_uint32),
        ("mReserved", c_uint32),
    ]


class _AudioBuffer(Structure):
    _fields_ = [
        ("mNumberChannels", c_uint32),
        ("mDataByteSize", c_uint32),
        ("mData", c_void_p),
    ]


class _AudioBufferList2(Structure):
    _fields_ = [
        ("mNumberBuffers", c_uint32),
        ("mBuffers", _AudioBuffer * 2),
    ]


class _AudioTimeStamp(Structure):
    _fields_ = [
        ("mSampleTime", c_double),
        ("mHostTime", c_uint64),
        ("mRateScalar", c_double),
        ("mWordClockTime", c_uint64),
        ("mSMPTETime", c_byte * 24),
        ("mFlags", c_uint32),
        ("mReserved", c_uint32),
    ]


class _AudioUnitParameterInfo(Structure):
    _fields_ = [
        ("name", c_byte * 52),
        ("unitName", c_void_p),
        ("clumpID", c_uint32),
        ("cfNameString", c_void_p),
        ("unit", c_uint32),
        ("minValue", c_float),
        ("maxValue", c_float),
        ("defaultValue", c_float),
        ("flags", c_uint32),
    ]


class _AURenderCallbackStruct(Structure):
    _fields_ = [
        ("inputProc", c_void_p),
        ("inputProcRefCon", c_void_p),
    ]


class _AudioUnitParameterEvent(Structure):
    """Immediate parameter event struct for `AudioUnitScheduleParameters` (required by `clap-wrapper` AUs)."""

    _fields_ = [
        ("scope", c_uint32),
        ("element", c_uint32),
        ("parameter", c_uint32),
        ("eventType", c_uint32),  # 1 = kParameterEvent_Immediate
        ("bufferOffset", c_uint32),
        ("value", c_float),
        ("pad2", c_uint32),
        ("pad3", c_uint32),
    ]


_RENDER_CB = CFUNCTYPE(
    c_int32,
    c_void_p,
    POINTER(c_uint32),
    POINTER(_AudioTimeStamp),
    c_uint32,
    c_uint32,
    POINTER(_AudioBufferList2),
)

_HOST_BEAT_AND_TEMPO_CB = CFUNCTYPE(
    c_int32,
    c_void_p,
    POINTER(c_double),
    POINTER(c_double),
)

_HOST_MUSICAL_TIME_CB = CFUNCTYPE(
    c_int32,
    c_void_p,
    POINTER(c_uint32),
    POINTER(c_float),
    POINTER(c_uint32),
    POINTER(c_double),
)

_HOST_TRANSPORT_CB = CFUNCTYPE(
    c_int32,
    c_void_p,
    POINTER(ctypes.c_bool),
    POINTER(ctypes.c_bool),
    POINTER(c_double),
    POINTER(ctypes.c_bool),
    POINTER(c_double),
    POINTER(c_double),
)


class _HostCallbackInfo(Structure):
    _fields_ = [
        ("hostUserData", c_void_p),
        ("beatAndTempoProc", c_void_p),
        ("musicalTimeLocationProc", c_void_p),
        ("transportStateProc", c_void_p),
        ("transportStateProc2", c_void_p),
    ]


def list_installed_aus(comp_type: str | None = None) -> list[dict[str, str]]:
    """
    Enumerates locally installed macOS AudioUnits via `AudioComponentFindNext`.

    Pass `comp_type="aumu"` for synths/instruments, `"aumf"` for MIDI FX, `"aufx"` for audio FX,
    or `None` to list all three categories.
    """
    if platform.system() != "Darwin":
        raise RuntimeError("list_installed_aus() requires macOS (Darwin).")

    at = ctypes.cdll.LoadLibrary(ctypes.util.find_library("AudioToolbox"))
    cf = ctypes.cdll.LoadLibrary(ctypes.util.find_library("CoreFoundation"))

    at.AudioComponentFindNext.argtypes = [c_void_p, POINTER(_AudioComponentDescription)]
    at.AudioComponentFindNext.restype = c_void_p
    at.AudioComponentGetDescription.argtypes = [c_void_p, POINTER(_AudioComponentDescription)]
    at.AudioComponentGetDescription.restype = c_int32
    at.AudioComponentCopyName.argtypes = [c_void_p, POINTER(c_void_p)]
    at.AudioComponentCopyName.restype = c_int32

    cf.CFStringGetCString.argtypes = [c_void_p, POINTER(c_char), c_int32, c_uint32]
    cf.CFStringGetCString.restype = ctypes.c_bool
    cf.CFRelease.argtypes = [c_void_p]

    types = [comp_type] if comp_type else ["aumu", "aumf", "aufx"]
    results: list[dict[str, str]] = []
    buf = (c_char * 512)()
    kCFStringEncodingUTF8 = 0x08000100

    for t in types:
        query = _AudioComponentDescription(fourcc(t), 0, 0, 0, 0)
        comp = at.AudioComponentFindNext(None, byref(query))
        while comp:
            desc = _AudioComponentDescription()
            if at.AudioComponentGetDescription(comp, byref(desc)) == 0:
                name_ref = c_void_p()
                name_str = ""
                if at.AudioComponentCopyName(comp, byref(name_ref)) == 0 and name_ref.value:
                    if cf.CFStringGetCString(name_ref, buf, 512, kCFStringEncodingUTF8):
                        name_str = bytes(buf).split(b"\x00", 1)[0].decode("utf-8", errors="replace")
                    cf.CFRelease(name_ref)
                results.append(
                    {
                        "name": name_str,
                        "type": fourcc_to_str(desc.componentType),
                        "subtype": fourcc_to_str(desc.componentSubType),
                        "manufacturer": fourcc_to_str(desc.componentManufacturer),
                    }
                )
            comp = at.AudioComponentFindNext(comp, byref(query))
    return results


class MacOSAudioUnitBackend(TargetBackend):
    """Hosts any locally installed macOS AudioUnit (`aufx`, `aumf`, `aumu`) headlessly for profiling."""

    def __init__(
        self,
        comp_type: str,
        comp_subtype: str,
        comp_mfg: str,
        sr: int = 48_000,
        block_size: int = 512,
        bpm: float = 120.0,
        safe_fast_exit: bool = True,
    ):
        if platform.system() != "Darwin":
            raise RuntimeError(
                "MacOSAudioUnitBackend requires macOS (Darwin). "
                "On Windows/Linux, use WavPairBackend (`profile-wav-pair`) or offline MIDI/WAV capture."
            )

        self.comp_type = str(comp_type)
        self.comp_subtype = str(comp_subtype)
        self.comp_mfg = str(comp_mfg)
        self.is_instrument = self.comp_type == "aumu"
        self.supports_midi = self.comp_type in ("aumu", "aumf")
        self.sr = int(sr)
        self.block_size = int(block_size)
        self.bpm = float(bpm)
        self.sample_time = 0.0
        self._pending_param_events: list[tuple[int, float]] = []
        self._scheduled_buf = None

        self._at = ctypes.cdll.LoadLibrary(ctypes.util.find_library("AudioToolbox"))
        self._cf = ctypes.cdll.LoadLibrary(ctypes.util.find_library("CoreFoundation"))
        self._cf.CFRunLoopRunInMode.argtypes = [c_void_p, c_double, ctypes.c_bool]
        self._kCFRunLoopDefaultMode = c_void_p.in_dll(self._cf, "kCFRunLoopDefaultMode")

        at = self._at
        at.AudioComponentFindNext.argtypes = [c_void_p, POINTER(_AudioComponentDescription)]
        at.AudioComponentFindNext.restype = c_void_p
        at.AudioComponentInstanceNew.argtypes = [c_void_p, POINTER(c_void_p)]
        at.AudioUnitSetProperty.argtypes = [c_void_p, c_uint32, c_uint32, c_uint32, c_void_p, c_uint32]
        at.AudioUnitGetPropertyInfo.argtypes = [
            c_void_p, c_uint32, c_uint32, c_uint32, POINTER(c_uint32), POINTER(c_byte)
        ]
        at.AudioUnitGetProperty.argtypes = [
            c_void_p, c_uint32, c_uint32, c_uint32, c_void_p, POINTER(c_uint32)
        ]
        at.AudioUnitInitialize.argtypes = [c_void_p]
        at.AudioUnitSetParameter.argtypes = [c_void_p, c_uint32, c_uint32, c_uint32, c_float, c_uint32]
        at.AudioUnitScheduleParameters.argtypes = [
            c_void_p, POINTER(_AudioUnitParameterEvent), c_uint32
        ]
        at.AudioUnitScheduleParameters.restype = c_int32
        at.AudioUnitGetParameter.argtypes = [c_void_p, c_uint32, c_uint32, c_uint32, POINTER(c_float)]
        at.AudioUnitReset.argtypes = [c_void_p, c_uint32, c_uint32]
        at.AudioUnitRender.argtypes = [
            c_void_p, POINTER(c_uint32), POINTER(_AudioTimeStamp), c_uint32, c_uint32, POINTER(_AudioBufferList2)
        ]
        at.MusicDeviceMIDIEvent.argtypes = [c_void_p, c_uint32, c_uint32, c_uint32, c_uint32]
        at.MusicDeviceMIDIEvent.restype = c_int32

        desc = _AudioComponentDescription(
            fourcc(comp_type), fourcc(comp_subtype), fourcc(comp_mfg), 0, 0
        )
        comp = at.AudioComponentFindNext(None, byref(desc))
        if not comp:
            raise RuntimeError(f"AudioUnit not found: {comp_type}/{comp_subtype}/{comp_mfg}")

        self.inst = c_void_p()
        err = at.AudioComponentInstanceNew(comp, byref(self.inst))
        if err != 0:
            raise RuntimeError(f"AudioComponentInstanceNew failed (OSStatus {err})")

        if safe_fast_exit:
            def _fast_exit():
                try:
                    sys.stdout.flush()
                    sys.stderr.flush()
                except Exception:
                    pass
                os._exit(0)
            atexit.register(_fast_exit)

        asbd = _AudioStreamBasicDescription(
            float(self.sr),
            fourcc("lpcm"),
            0x29,  # kAudioFormatFlagsNativeFloatPacked | kAudioFormatFlagIsNonInterleaved
            4, 1, 4, 2, 32, 0,
        )
        # Instruments (`aumu`) have output scope (2) only; FX (`aufx`/`aumf`) have both input (1) and output (2)
        scopes = (2,) if self.is_instrument else (1, 2)
        for scope in scopes:
            at.AudioUnitSetProperty(self.inst, 8, scope, 0, byref(asbd), ctypes.sizeof(asbd))

        max_frames = c_uint32(self.block_size)
        at.AudioUnitSetProperty(self.inst, 14, 0, 0, byref(max_frames), 4)

        self._in_l = (c_float * self.block_size)()
        self._in_r = (c_float * self.block_size)()
        self._out_l = (c_float * self.block_size)()
        self._out_r = (c_float * self.block_size)()

        if not self.is_instrument:
            def _input_cb(_refcon, _flags, _ts, _bus, nframes, io_data):
                abl = io_data.contents
                ctypes.memmove(abl.mBuffers[0].mData, self._in_l, nframes * 4)
                if abl.mNumberBuffers > 1:
                    ctypes.memmove(abl.mBuffers[1].mData, self._in_r, nframes * 4)
                return 0

            self._cb_func = _RENDER_CB(_input_cb)
            cb_struct = _AURenderCallbackStruct(ctypes.cast(self._cb_func, c_void_p), None)
            at.AudioUnitSetProperty(self.inst, 23, 1, 0, byref(cb_struct), ctypes.sizeof(cb_struct))
        else:
            self._cb_func = None

        # Register deterministic HostCallbackInfo (kAudioUnitProperty_HostCallbacks = 27)
        def _beat_and_tempo(_ud, out_beat, out_tempo):
            if out_tempo:
                out_tempo[0] = float(self.bpm)
            if out_beat:
                out_beat[0] = (self.sample_time / float(self.sr)) * (float(self.bpm) / 60.0)
            return 0

        def _musical_time(_ud, out_delta, out_sig_num, out_sig_den, out_downbeat):
            if out_delta:
                out_delta[0] = 0
            if out_sig_num:
                out_sig_num[0] = 4.0
            if out_sig_den:
                out_sig_den[0] = 4
            if out_downbeat:
                beat = (self.sample_time / float(self.sr)) * (float(self.bpm) / 60.0)
                out_downbeat[0] = float(int(beat // 4.0) * 4.0)
            return 0

        def _transport_state(_ud, out_playing, out_changed, out_sample, out_cycling, out_cyc_s, out_cyc_e):
            if out_playing:
                out_playing[0] = True
            if out_changed:
                out_changed[0] = False
            if out_sample:
                out_sample[0] = float(self.sample_time)
            if out_cycling:
                out_cycling[0] = False
            if out_cyc_s:
                out_cyc_s[0] = 0.0
            if out_cyc_e:
                out_cyc_e[0] = 0.0
            return 0

        self._host_beat_cb = _HOST_BEAT_AND_TEMPO_CB(_beat_and_tempo)
        self._host_mt_cb = _HOST_MUSICAL_TIME_CB(_musical_time)
        self._host_tr_cb = _HOST_TRANSPORT_CB(_transport_state)
        host_info = _HostCallbackInfo(
            None,
            ctypes.cast(self._host_beat_cb, c_void_p),
            ctypes.cast(self._host_mt_cb, c_void_p),
            ctypes.cast(self._host_tr_cb, c_void_p),
            None,
        )
        at.AudioUnitSetProperty(self.inst, 27, 0, 0, byref(host_info), ctypes.sizeof(host_info))

        err = at.AudioUnitInitialize(self.inst)
        if err != 0:
            raise RuntimeError(f"AudioUnitInitialize failed (OSStatus {err})")

    def list_parameters(self) -> list[ParamInfo]:
        size = c_uint32(0)
        writable = c_byte(0)
        err = self._at.AudioUnitGetPropertyInfo(self.inst, 3, 0, 0, byref(size), byref(writable))
        if err != 0 or size.value == 0:
            return []
        count = size.value // 4
        pids = (c_uint32 * count)()
        self._at.AudioUnitGetProperty(self.inst, 3, 0, 0, byref(pids), byref(size))

        params: list[ParamInfo] = []
        for pid in pids:
            info = _AudioUnitParameterInfo()
            inf_sz = c_uint32(ctypes.sizeof(info))
            if self._at.AudioUnitGetProperty(self.inst, 4, 0, pid, byref(info), byref(inf_sz)) == 0:
                name = bytes(info.name).split(b"\x00", 1)[0].decode("utf-8", errors="replace")
                params.append(
                    ParamInfo(
                        pid=int(pid),
                        name=name,
                        min_value=float(info.minValue),
                        max_value=float(info.maxValue),
                        default_value=float(info.defaultValue),
                    )
                )
        return params

    def set_param(self, pid: int, value: float) -> None:
        p_int = int(pid)
        v_flt = float(value)
        self._at.AudioUnitSetParameter(self.inst, c_uint32(p_int), 0, 0, c_float(v_flt), 0)
        self._pending_param_events.append((p_int, v_flt))

    def get_param(self, pid: int) -> float:
        val = c_float(0.0)
        self._at.AudioUnitGetParameter(self.inst, c_uint32(pid), 0, 0, byref(val))
        return float(val.value)

    def get_param_display_string(self, pid: int, value: float) -> str:
        """Queries `kAudioUnitProperty_ParameterStringFromValue` safely via explicit pointer."""

        class _AUParamStringFromValue(Structure):
            _fields_ = [
                ("inParamID", c_uint32),
                ("inValue", POINTER(c_float)),
                ("outName", c_void_p),
            ]

        fv = c_float(float(value))
        req = _AUParamStringFromValue(c_uint32(int(pid)), ctypes.pointer(fv), None)
        sz = c_uint32(ctypes.sizeof(req))
        if self._at.AudioUnitGetProperty(self.inst, 33, 0, 0, byref(req), byref(sz)) != 0 or not req.outName:
            return f"{value:.4g}"
        buf = ctypes.create_string_buffer(256)
        ok = self._cf.CFStringGetCString(c_void_p(req.outName), buf, 256, 0x08000100)
        self._cf.CFRelease(c_void_p(req.outName))
        return buf.value.decode("utf-8", errors="replace") if ok else f"{value:.4g}"

    def wait_converged(
        self,
        probe_buf: np.ndarray | None = None,
        max_tries: int = 25,
        min_norm: float = 1e-5,
        tol: float = 1e-3,
        pump_s: float = 0.05,
    ) -> bool:
        """
        Pumps `CFRunLoopRunInMode` between non-silent probes until consecutive renders converge.
        Prevents false convergence on zeroed output frames during async sample-bank reloads.
        """
        if probe_buf is None:
            probe = np.zeros(512, dtype=np.float32)
            probe[0] = np.float32(0.25)
        else:
            probe = np.ascontiguousarray(probe_buf, dtype=np.float32)

        prev: np.ndarray | None = None
        for _ in range(max(int(max_tries), 2)):
            self._cf.CFRunLoopRunInMode(self._kCFRunLoopDefaultMode, float(pump_s), False)
            self.settle(full=False)
            yl, yr = self.render_stereo(probe, probe)
            cur = np.concatenate([yl.astype(np.float64), yr.astype(np.float64)])
            cur_norm = float(np.linalg.norm(cur))
            if cur_norm < float(min_norm):
                prev = None
                continue
            if prev is not None:
                rel_diff = float(np.linalg.norm(cur - prev)) / (cur_norm + 1e-12)
                if rel_diff <= float(tol):
                    return True
            prev = cur
        return False

    def send_midi_event(self, status: int, data1: int, data2: int, offset_frame: int = 0) -> None:
        if not self.supports_midi:
            raise RuntimeError(f"AudioUnit type {self.comp_type!r} does not accept MIDI events.")
        self._at.MusicDeviceMIDIEvent(
            self.inst,
            c_uint32(status & 0xFF),
            c_uint32(data1 & 0x7F),
            c_uint32(data2 & 0x7F),
            c_uint32(max(0, int(offset_frame))),
        )

    def _render_block(self, nframes: int | None = None) -> None:
        if self._pending_param_events:
            k = len(self._pending_param_events)
            arr_t = _AudioUnitParameterEvent * k
            self._scheduled_buf = arr_t(
                *[
                    _AudioUnitParameterEvent(0, 0, p_id, 1, 0, p_val, 0, 0)
                    for p_id, p_val in self._pending_param_events
                ]
            )
            self._pending_param_events.clear()
            self._at.AudioUnitScheduleParameters(self.inst, self._scheduled_buf, c_uint32(k))
        nf = int(self.block_size if nframes is None else nframes)
        flags = c_uint32(0)
        ts = _AudioTimeStamp()
        ts.mSampleTime = self.sample_time
        ts.mFlags = 1
        abl = _AudioBufferList2()
        abl.mNumberBuffers = 2
        abl.mBuffers[0].mNumberChannels = 1
        abl.mBuffers[0].mDataByteSize = nf * 4
        abl.mBuffers[0].mData = ctypes.cast(self._out_l, c_void_p)
        abl.mBuffers[1].mNumberChannels = 1
        abl.mBuffers[1].mDataByteSize = nf * 4
        abl.mBuffers[1].mData = ctypes.cast(self._out_r, c_void_p)
        self._at.AudioUnitRender(self.inst, byref(flags), byref(ts), 0, nf, byref(abl))
        self.sample_time += nf

    def settle(self, full: bool = False) -> None:
        """
        Pumps CFRunLoop and renders silent blocks so async model loaders, synth voice tails,
        and parameter smoothers finish before capture.
        """
        if self.supports_midi:
            for ch in range(16):
                self._at.MusicDeviceMIDIEvent(self.inst, 0xB0 | ch, 123, 0, 0)  # All Notes Off
                self._at.MusicDeviceMIDIEvent(self.inst, 0xB0 | ch, 120, 0, 0)  # All Sound Off

        ctypes.memset(self._in_l, 0, self.block_size * 4)
        ctypes.memset(self._in_r, 0, self.block_size * 4)
        passes = 10 if full else 2
        blocks = 28 if full else 6
        for _ in range(passes):
            self._cf.CFRunLoopRunInMode(self._kCFRunLoopDefaultMode, 0.048, False)
            for _ in range(blocks):
                self._render_block()
        self._at.AudioUnitReset(self.inst, 0, 0)
        for _ in range(6):
            self._render_block()

    def render_stereo(
        self,
        x_l: np.ndarray,
        x_r: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        xl = np.ascontiguousarray(x_l, dtype=np.float32)
        xr = xl if x_r is None else np.ascontiguousarray(x_r, dtype=np.float32)
        n = min(len(xl), len(xr))
        out_l = np.zeros(n, dtype=np.float32)
        out_r = np.zeros(n, dtype=np.float32)
        bs = self.block_size
        pos = 0
        while pos < n:
            take = min(bs, n - pos)
            if not self.is_instrument:
                ctypes.memmove(self._in_l, xl[pos : pos + take].ctypes.data, take * 4)
                ctypes.memmove(self._in_r, xr[pos : pos + take].ctypes.data, take * 4)
                if take < bs:
                    ctypes.memset(ctypes.addressof(self._in_l) + take * 4, 0, (bs - take) * 4)
                    ctypes.memset(ctypes.addressof(self._in_r) + take * 4, 0, (bs - take) * 4)
            self._render_block(bs)
            out_l[pos : pos + take] = np.frombuffer(self._out_l, dtype=np.float32, count=take)
            out_r[pos : pos + take] = np.frombuffer(self._out_r, dtype=np.float32, count=take)
            pos += take
        return out_l, out_r

    def render_mono(self, x_in: np.ndarray) -> np.ndarray:
        yl, _ = self.render_stereo(x_in, x_in)
        return yl

    @property
    def latency_samples(self) -> int:
        """Exact host-reported algorithmic latency in samples (`kAudioUnitProperty_Latency`)."""
        lat_s = c_double(0.0)
        sz = c_uint32(ctypes.sizeof(lat_s))
        st = self._at.AudioUnitGetProperty(self.inst, 12, 0, 0, byref(lat_s), byref(sz))
        return int(round(lat_s.value * float(self.sr))) if st == 0 else 0

    @property
    def tail_time_s(self) -> float:
        """Exact host-reported decay tail time in seconds (`kAudioUnitProperty_TailTime`)."""
        tail_s = c_double(0.0)
        sz = c_uint32(ctypes.sizeof(tail_s))
        st = self._at.AudioUnitGetProperty(self.inst, 21, 0, 0, byref(tail_s), byref(sz))
        return float(tail_s.value) if st == 0 else 0.0

    def render_midi_stereo(
        self,
        events: list[MidiEvent],
        n_samples: int,
        x_l: np.ndarray | None = None,
        x_r: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self.supports_midi:
            raise RuntimeError(
                f"AudioUnit type {self.comp_type!r} does not support MIDI; instantiate with 'aumu' or 'aumf'."
            )
        n = int(n_samples)
        out_l = np.zeros(n, dtype=np.float32)
        out_r = np.zeros(n, dtype=np.float32)
        xl = None if x_l is None else np.ascontiguousarray(x_l, dtype=np.float32)
        xr = xl if x_r is None else np.ascontiguousarray(x_r, dtype=np.float32)

        sorted_ev = sorted(events, key=lambda e: e.sample_offset)
        ev_idx = 0
        n_ev = len(sorted_ev)
        bs = self.block_size
        pos = 0

        while pos < n:
            take = min(bs, n - pos)
            block_end = pos + take
            if not self.is_instrument:
                if xl is not None and pos < len(xl):
                    avail = min(take, len(xl) - pos)
                    ctypes.memmove(self._in_l, xl[pos : pos + avail].ctypes.data, avail * 4)
                    if avail < bs:
                        ctypes.memset(ctypes.addressof(self._in_l) + avail * 4, 0, (bs - avail) * 4)
                else:
                    ctypes.memset(self._in_l, 0, bs * 4)
                if xr is not None and pos < len(xr):
                    avail = min(take, len(xr) - pos)
                    ctypes.memmove(self._in_r, xr[pos : pos + avail].ctypes.data, avail * 4)
                    if avail < bs:
                        ctypes.memset(ctypes.addressof(self._in_r) + avail * 4, 0, (bs - avail) * 4)
                else:
                    ctypes.memset(self._in_r, 0, bs * 4)

            while ev_idx < n_ev and sorted_ev[ev_idx].sample_offset < block_end:
                ev = sorted_ev[ev_idx]
                in_block_off = max(0, min(take - 1, ev.sample_offset - pos))
                self.send_midi_event(ev.status, ev.data1, ev.data2, offset_frame=in_block_off)
                ev_idx += 1

            self._render_block(bs)
            out_l[pos : pos + take] = np.frombuffer(self._out_l, dtype=np.float32, count=take)
            out_r[pos : pos + take] = np.frombuffer(self._out_r, dtype=np.float32, count=take)
            pos += take
        return out_l, out_r
