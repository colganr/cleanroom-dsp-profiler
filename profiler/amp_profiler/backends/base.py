"""Pluggable TargetBackend abstract base class for live plugins, offline WAV pairs, MIDI synths, and hardware."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class ParamInfo:
    pid: int
    name: str
    min_value: float
    max_value: float
    default_value: float


@dataclass(frozen=True)
class MidiEvent:
    """Sample-accurate MIDI 1.0 channel message scheduled relative to render start."""

    sample_offset: int
    status: int
    data1: int
    data2: int

    @classmethod
    def note_on(cls, sample_offset: int, note: int, velocity: int = 100, channel: int = 0) -> "MidiEvent":
        return cls(
            sample_offset=max(0, int(sample_offset)),
            status=0x90 | (int(channel) & 0x0F),
            data1=int(note) & 0x7F,
            data2=max(1, min(127, int(velocity))),
        )

    @classmethod
    def note_off(cls, sample_offset: int, note: int, velocity: int = 0, channel: int = 0) -> "MidiEvent":
        return cls(
            sample_offset=max(0, int(sample_offset)),
            status=0x80 | (int(channel) & 0x0F),
            data1=int(note) & 0x7F,
            data2=int(velocity) & 0x7F,
        )

    @classmethod
    def cc(cls, sample_offset: int, controller: int, value: int, channel: int = 0) -> "MidiEvent":
        return cls(
            sample_offset=max(0, int(sample_offset)),
            status=0xB0 | (int(channel) & 0x0F),
            data1=int(controller) & 0x7F,
            data2=max(0, min(127, int(value))),
        )

    @classmethod
    def pitch_bend(cls, sample_offset: int, value_14bit: int = 8192, channel: int = 0) -> "MidiEvent":
        v = max(0, min(16383, int(value_14bit)))
        return cls(
            sample_offset=max(0, int(sample_offset)),
            status=0xE0 | (int(channel) & 0x0F),
            data1=v & 0x7F,
            data2=(v >> 7) & 0x7F,
        )

    @classmethod
    def all_notes_off(cls, sample_offset: int = 0, channel: int = 0) -> "MidiEvent":
        return cls.cc(sample_offset, 123, 0, channel=channel)


class TargetBackend(ABC):
    """Abstract interface for any black-box audio or MIDI target (AU, VST3, CLAP, WAV pair, hardware)."""

    sr: int = 48_000
    bpm: float = 120.0
    supports_midi: bool = False

    @abstractmethod
    def list_parameters(self) -> list[ParamInfo]:
        """Returns all host-exposed parameters."""

    @abstractmethod
    def set_param(self, pid: int, value: float) -> None:
        """Sets parameter `pid` to `value`."""

    @abstractmethod
    def get_param(self, pid: int) -> float:
        """Reads current value of parameter `pid`."""

    def set_param_norm(self, pid: int, norm_0_1: float) -> float:
        """
        Sets parameter `pid` using a normalized `[0.0, 1.0]` knob position, automatically
        mapping onto the parameter's plain `[min_value, max_value]` range (essential for
        CLAP/AU plugins with physical plain ranges such as `[0..100]` or `[0.1..10.0]`).
        Returns the plain value written.
        """
        t = float(min(max(norm_0_1, 0.0), 1.0))
        info = next((p for p in self.list_parameters() if p.pid == pid), None)
        if info is None or info.max_value <= info.min_value:
            self.set_param(pid, t)
            return t
        plain = float(info.min_value + t * (info.max_value - info.min_value))
        self.set_param(pid, plain)
        return plain

    def set_tempo_bpm(self, bpm: float) -> None:
        """Sets deterministic host transport tempo for tempo-synced LFOs, delays, and arpeggiators."""
        self.bpm = float(max(20.0, min(300.0, bpm)))

    def settle(self, full: bool = False) -> None:
        """Flushes internal state and allows async background loaders/smoothers to settle."""

    def set_params_ordered(
        self,
        param_updates: dict[int, float],
        discrete_pids: set[int] | tuple[int, ...] | list[int] | None = None,
        settle_between: bool = True,
        normalized: bool = False,
    ) -> None:
        """
        Commits discrete selector / model / microphone parameters BEFORE continuous distance /
        trim / gain parameters, with an explicit settle barrier between phases.

        Prevents sample-based plugins whose discrete selectors reload internal impulse banks
        asynchronously from overwriting sibling continuous knobs with per-model defaults.
        """
        disc_set = set(int(p) for p in (discrete_pids or ()))
        setter = self.set_param_norm if normalized else self.set_param
        disc_items = [(int(pid), float(val)) for pid, val in param_updates.items() if int(pid) in disc_set]
        cont_items = [(int(pid), float(val)) for pid, val in param_updates.items() if int(pid) not in disc_set]

        if disc_items:
            for pid, val in disc_items:
                setter(pid, val)
            if settle_between:
                self.settle(full=True)
        for pid, val in cont_items:
            setter(pid, val)

    def wait_converged(
        self,
        probe_buf: np.ndarray | None = None,
        max_tries: int = 25,
        min_norm: float = 1e-5,
        tol: float = 1e-3,
        pump_s: float = 0.05,
    ) -> bool:
        """
        Blocks until consecutive probe renders stabilize AND carry non-silent energy (`norm >= min_norm`).

        Explicitly rejects consecutive zero/silent frames emitted while an async plugin is
        reloading sample/IR banks, eliminating silent race-condition captures.
        """
        _ = pump_s
        if probe_buf is None:
            probe = np.zeros(512, dtype=np.float32)
            probe[0] = np.float32(0.25)
        else:
            probe = np.ascontiguousarray(probe_buf, dtype=np.float32)

        prev: np.ndarray | None = None
        for _ in range(max(int(max_tries), 2)):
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

    @abstractmethod
    def render_mono(self, x_in: np.ndarray) -> np.ndarray:
        """Processes a mono float32 array and returns the mono float32 output of equal length."""

    def render_stereo(
        self,
        x_l: np.ndarray,
        x_r: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Processes independent stereo `(x_l, x_r)` float32 buffers and returns `(y_l, y_r)`.

        Mono-only subclasses inherit a safe dual-mono fallback; stereo-capable backends
        (macOS AudioUnit, stereo WAV pairs, synthetic stereo FX/synths) override this directly.
        """
        xl = np.ascontiguousarray(x_l, dtype=np.float32)
        yl = self.render_mono(xl)
        if x_r is None:
            return yl, yl.copy()
        xr = np.ascontiguousarray(x_r, dtype=np.float32)
        if np.array_equal(xl, xr):
            return yl, yl.copy()
        yr = self.render_mono(xr)
        return yl, yr

    def render_midi_stereo(
        self,
        events: list[MidiEvent],
        n_samples: int,
        x_l: np.ndarray | None = None,
        x_r: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Renders `n_samples` of stereo audio while injecting sample-accurate `MidiEvent`s.

        Optional `(x_l, x_r)` supports MIDI-controlled FX (`aumf`) or synth audio inputs.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support MIDI instrument/effect rendering."
        )

    def probe_onset_latency(self, impulse_amp: float = 1e-3) -> tuple[int, float]:
        """
        Measures exact causal sample onset latency and peak value using a bipolar symmetric
        small-signal impulse (`0.5 * (y_+ - y_-)`).

        Bipolar subtraction cancels asymmetric tube/diode DC bias settle transients, and
        detecting the first sample exceeding `0.1%` of peak prevents low-pass filters (tone
        stacks, cab IRs) from shifting the apparent onset by 1-3 samples past tap 0.
        """
        pre_pad = 100
        imp_pos = np.zeros(2048, dtype=np.float32)
        imp_neg = np.zeros(2048, dtype=np.float32)
        imp_pos[pre_pad] = impulse_amp
        imp_neg[pre_pad] = -impulse_amp

        self.settle(full=True)
        y_pos = self.render_mono(imp_pos)
        self.settle(full=False)
        y_neg = self.render_mono(imp_neg)

        y_bi = 0.5 * (y_pos.astype(np.float64) - y_neg.astype(np.float64))
        tail = y_bi[pre_pad:]
        pk_idx = int(np.argmax(np.abs(tail)))
        pk = float(abs(tail[pk_idx]))
        if pk < 1e-12:
            return 0, 0.0
        causal_onset = int(np.argmax(np.abs(tail) > pk * 1e-3))
        peak_val = float(tail[pk_idx])
        # Linear-phase FIRs and oversamplers exhibit low-amplitude symmetric pre-ringing well
        # before the main impulse center (`pk_idx`). Distinguish true linear-phase pre-ringing
        # from a minimum-phase speaker cabinet IR (whose peak can sit 20-60 samples past PDC!):
        #   - If the host reports non-zero PDC latency, only snap to `pk_idx` when `pk_idx`
        #     actually matches reported PDC (±4 samples).
        #   - Otherwise require oscillating pre-ringing (>= 3 sign flips) and low pre-lobe energy.
        if pk_idx - causal_onset >= 5 and float(abs(tail[causal_onset])) < 0.02 * pk:
            pre_win = tail[causal_onset : max(causal_onset + 1, pk_idx - 3)]
            total_e = float(np.sum(tail * tail)) + 1e-18
            pre_e = float(np.sum(pre_win * pre_win))
            reported_lat = int(getattr(self, "latency_samples", 0) or 0)
            sign_flips = int(np.sum(np.diff(np.signbit(pre_win)))) if len(pre_win) >= 4 else 0
            pdc_matches = (reported_lat > 0 and abs(pk_idx - reported_lat) <= 4)
            sym_pre_ring = (reported_lat == 0 and sign_flips >= 3)
            if pre_e < 0.08 * total_e and (pdc_matches or sym_pre_ring):
                return pk_idx, peak_val
        return causal_onset, peak_val

    def probe_stereo_matrix(
        self,
        impulse_amp: float = 1e-3,
        ir_len: int = 1024,
        onset: int = 0,
    ) -> dict[str, np.ndarray | float | bool]:
        """
        Captures the exact 2x2 linear stereo transfer matrix `(h_ll, h_lr, h_rl, h_rr)` via
        settled bipolar impulses injected independently on Left and Right channels.
        """
        pre_pad = 128
        total = pre_pad + onset + ir_len + 128
        zeros = np.zeros(total, dtype=np.float32)
        imp_p = np.zeros(total, dtype=np.float32)
        imp_n = np.zeros(total, dtype=np.float32)
        imp_p[pre_pad] = impulse_amp
        imp_n[pre_pad] = -impulse_amp
        s0 = pre_pad + onset
        s1 = s0 + ir_len

        # Left-only excitation -> (h_ll, h_rl)
        self.settle(full=False)
        yll_p, yrl_p = self.render_stereo(imp_p, zeros)
        self.settle(full=False)
        yll_n, yrl_n = self.render_stereo(imp_n, zeros)
        h_ll = (0.5 * (yll_p.astype(np.float64) - yll_n.astype(np.float64)) / impulse_amp)[s0:s1].astype(np.float32)
        h_rl = (0.5 * (yrl_p.astype(np.float64) - yrl_n.astype(np.float64)) / impulse_amp)[s0:s1].astype(np.float32)

        # Right-only excitation -> (h_lr, h_rr)
        self.settle(full=False)
        ylr_p, yrr_p = self.render_stereo(zeros, imp_p)
        self.settle(full=False)
        ylr_n, yrr_n = self.render_stereo(zeros, imp_n)
        h_lr = (0.5 * (ylr_p.astype(np.float64) - ylr_n.astype(np.float64)) / impulse_amp)[s0:s1].astype(np.float32)
        h_rr = (0.5 * (yrr_p.astype(np.float64) - yrr_n.astype(np.float64)) / impulse_amp)[s0:s1].astype(np.float32)

        direct_rms = math.sqrt(0.5 * (float(np.mean(h_ll.astype(np.float64) ** 2)) + float(np.mean(h_rr.astype(np.float64) ** 2))) + 1e-18)
        cross_rms = math.sqrt(0.5 * (float(np.mean(h_lr.astype(np.float64) ** 2)) + float(np.mean(h_rl.astype(np.float64) ** 2))) + 1e-18)
        cross_talk_db = 20.0 * math.log10(cross_rms / direct_rms)

        return {
            "h_ll": h_ll,
            "h_lr": h_lr,
            "h_rl": h_rl,
            "h_rr": h_rr,
            "cross_talk_db": round(cross_talk_db, 2),
            "is_stereo_coupled": bool(cross_talk_db > -50.0),
        }
