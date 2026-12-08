"""
Scalable 2D/3D Speaker Cabinet IR Grid Capturer, Time-of-Flight (ToF) Phase Audit & `i16 + f32` Quantizer.

Captures `1024`-tap `48 kHz` impulse responses across spatial `(Position x Distance)` or
`(Axis x Distance x Angle)` knots, audits/optionally aligns acoustic Time-of-Flight (ToF)
arrival spread so bilinear/trilinear spatial interpolation never introduces comb filtering,
and quantizes into little-endian `i16` + per-IR `f32` peak scales (`-96.3 dB` noise floor).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
from .backends.base import TargetBackend


def quantize_cab_grid(irs: np.ndarray) -> tuple[bytes, np.ndarray]:
    """
    Quantizes an array of IRs `(N_irs, ir_len)` into little-endian `i16` bytes + `f32` scales.
    """
    arr = np.asarray(irs, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (N_irs, ir_len), got shape {arr.shape}")

    n_irs, ir_len = arr.shape
    scales = np.zeros(n_irs, dtype=np.float32)
    q_all = np.zeros((n_irs, ir_len), dtype="<i2")

    for i in range(n_irs):
        pk = float(np.max(np.abs(arr[i])))
        if pk < 1e-9:
            scales[i] = 0.0
            continue
        scales[i] = pk
        scaled = np.clip(np.round((arr[i] / pk) * 32767.0), -32767.0, 32767.0)
        q_all[i] = scaled.astype("<i2")

    return q_all.tobytes(), scales


def dequantize_cab_grid(grid_bytes: bytes, scales: np.ndarray, ir_len: int = 1024) -> np.ndarray:
    """Inverse of `quantize_cab_grid` for verification & null-testing."""
    n_irs = len(scales)
    q = np.frombuffer(grid_bytes, dtype="<i2").reshape(n_irs, ir_len).astype(np.float32)
    return q * (scales[:, None] / np.float32(32767.0))


def _estimate_ir_fractional_lag(ref_ir: np.ndarray, cand_ir: np.ndarray, max_lag: int = 96) -> float:
    """
    Estimates sub-sample arrival delay of `cand_ir` relative to `ref_ir` (positive means
    `cand_ir` arrives later) via FFT cross-correlation + 3-point parabolic peak refinement.
    """
    r = np.asarray(ref_ir, dtype=np.float64)
    c = np.asarray(cand_ir, dtype=np.float64)
    n = min(len(r), len(c))
    if n < 16 or np.linalg.norm(r[:n]) < 1e-12 or np.linalg.norm(c[:n]) < 1e-12:
        return 0.0
    nfft = 1 << (2 * n - 1).bit_length()
    xcorr = np.fft.irfft(np.fft.rfft(c[:n], n=nfft) * np.conj(np.fft.rfft(r[:n], n=nfft)), n=nfft)
    lim = min(max_lag, n // 2 - 1)
    # Build lag window [-lim .. +lim]
    lags = np.arange(-lim, lim + 1)
    vals = np.array([xcorr[lag % nfft] for lag in lags], dtype=np.float64)
    pk_i = int(np.argmax(np.abs(vals)))
    lag_int = float(lags[pk_i])
    if 0 < pk_i < len(vals) - 1:
        y0, y1, y2 = abs(vals[pk_i - 1]), abs(vals[pk_i]), abs(vals[pk_i + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
            return lag_int + delta
    return lag_int


def _fractional_shift_ir(ir: np.ndarray, shift_samples: float) -> np.ndarray:
    """Applies a smooth FFT fractional time shift (`shift_samples < 0` advances IR earlier)."""
    x = np.asarray(ir, dtype=np.float64)
    n = len(x)
    if abs(shift_samples) < 1e-6:
        return x.astype(np.float32)
    nfft = 1 << (n * 2 - 1).bit_length()
    X = np.fft.rfft(x, n=nfft)
    freqs = np.fft.rfftfreq(nfft)
    phase = np.exp(-2j * np.pi * freqs * shift_samples)
    y = np.fft.irfft(X * phase, n=nfft)[:n]
    return y.astype(np.float32)


def audit_cab_grid_tof(
    irs: np.ndarray,
    num_cabs: int = 1,
    num_mics: int = 1,
    n_pos: int = 1,
    n_dist: int = 1,
    n_angle: int = 1,
    comb_threshold_samples: float = 1.5,
) -> dict:
    """
    Audits spatial Time-of-Flight (ToF) arrival lag across `(Position x Distance x Angle)`
    knots for every `(cab, mic)` pair.

    When adjacent spatial knots differ by more than `comb_threshold_samples` (commonly
    `1.5` samples @ `48 kHz`), linear IR interpolation mixes delayed copies and causes severe
    high-frequency comb filtering (`> 6 dB` notches). Run `align_cab_grid_tof()` to phase-align
    knots before quantization when `comb_risk` is `True`.
    """
    arr = np.asarray(irs, dtype=np.float32)
    expected = num_cabs * num_mics * n_pos * n_dist * n_angle
    if arr.shape[0] != expected:
        raise ValueError(f"Expected {expected} IRs for grid layout, got {arr.shape[0]}")

    knots_per_mic = n_pos * n_dist * n_angle
    tof_delays = np.zeros(expected, dtype=np.float32)
    per_mic_spread: list[dict] = []
    warnings: list[str] = []
    max_spread = 0.0

    for cab in range(num_cabs):
        for mic in range(num_mics):
            base_idx = (cab * num_mics + mic) * knots_per_mic
            ref_ir = arr[base_idx]
            lags = []
            for k in range(knots_per_mic):
                lag = 0.0 if k == 0 else _estimate_ir_fractional_lag(ref_ir, arr[base_idx + k])
                tof_delays[base_idx + k] = float(lag)
                lags.append(lag)
            spread = float(max(lags) - min(lags)) if lags else 0.0
            max_spread = max(max_spread, spread)
            risk = spread > comb_threshold_samples
            per_mic_spread.append({
                "cab": cab,
                "mic": mic,
                "min_lag_samples": round(float(min(lags)), 3),
                "max_lag_samples": round(float(max(lags)), 3),
                "spread_samples": round(spread, 3),
                "comb_risk": risk,
            })
            if risk:
                warnings.append(
                    f"cab={cab} mic={mic}: spatial ToF spread is {spread:.2f} samples "
                    f"(>{comb_threshold_samples:.1f}); enable align_tof=True to prevent interpolation comb filtering."
                )

    return {
        "max_tof_spread_samples": round(max_spread, 3),
        "comb_risk": max_spread > comb_threshold_samples,
        "tof_delays_samples": tof_delays,
        "per_mic_spread": per_mic_spread,
        "warnings": warnings,
    }


def align_cab_grid_tof(
    irs: np.ndarray,
    num_cabs: int = 1,
    num_mics: int = 1,
    n_pos: int = 1,
    n_dist: int = 1,
    n_angle: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Phase-aligns every spatial knot of a cabinet IR grid to its `(pos=0, dist=0, angle=0)`
    anchor via fractional FFT time-shifting, returning `(aligned_irs, tof_delays_samples)`.

    Eliminates comb filtering during bilinear/trilinear IR blending while preserving exact
    per-knot arrival delays in `tof_delays_samples` for optional post-mix distance delay.
    """
    audit = audit_cab_grid_tof(
        irs,
        num_cabs=num_cabs,
        num_mics=num_mics,
        n_pos=n_pos,
        n_dist=n_dist,
        n_angle=n_angle,
    )
    delays = audit["tof_delays_samples"]
    arr = np.asarray(irs, dtype=np.float32)
    aligned = np.empty_like(arr)
    for i in range(len(arr)):
        aligned[i] = _fractional_shift_ir(arr[i], -float(delays[i]))
    return aligned, delays


def capture_cab_grid(
    backend: TargetBackend,
    pid_cab: int | None,
    pid_mic: int | None,
    pid_pos: int | None,
    pid_dist: int | None,
    pid_angle: int | None = None,
    cab_values: list[float] | None = None,
    mic_values: list[float] | None = None,
    pos_knots: list[float] | None = None,
    dist_knots: list[float] | None = None,
    angle_knots: list[float] | None = None,
    onset: int = 0,
    ir_len: int = 1024,
    imp_amp: float = 0.5,
    audit_tof: bool = True,
    align_tof: bool = False,
) -> tuple[bytes, np.ndarray, dict]:
    """Captures all spatial cabinet IR knots sequentially on `backend` with optional ToF audit/alignment."""
    cabs = cab_values or [0.0]
    mics = mic_values or [0.0]
    poss = pos_knots or [0.0, 0.5, 1.0]
    dists = dist_knots or [0.0, 1.0]
    angs = angle_knots or [0.0]

    imp = np.zeros(256 + onset + ir_len + 128, dtype=np.float32)
    imp[128] = imp_amp

    irs = []
    for c_val in cabs:
        if pid_cab is not None:
            backend.set_param(pid_cab, float(c_val))
        for m_val in mics:
            if pid_mic is not None:
                backend.set_param(pid_mic, float(m_val))
            for p_val in poss:
                if pid_pos is not None:
                    backend.set_param(pid_pos, float(p_val))
                for d_val in dists:
                    if pid_dist is not None:
                        backend.set_param(pid_dist, float(d_val))
                    for a_val in angs:
                        if pid_angle is not None:
                            backend.set_param(pid_angle, float(a_val))
                        backend.settle(full=False)
                        y = backend.render_mono(imp)
                        start = 128 + onset
                        ir = (y[start : start + ir_len].astype(np.float64) / imp_amp).astype(np.float32)
                        irs.append(ir)

    ir_mat = np.stack(irs, axis=0)
    tof_report = None
    tof_delays = None
    if audit_tof or align_tof:
        tof_report = audit_cab_grid_tof(
            ir_mat,
            num_cabs=len(cabs),
            num_mics=len(mics),
            n_pos=len(poss),
            n_dist=len(dists),
            n_angle=len(angs),
        )
        if align_tof:
            ir_mat, tof_delays = align_cab_grid_tof(
                ir_mat,
                num_cabs=len(cabs),
                num_mics=len(mics),
                n_pos=len(poss),
                n_dist=len(dists),
                n_angle=len(angs),
            )

    grid_bytes, scales = quantize_cab_grid(ir_mat)
    meta = {
        "num_cabs": len(cabs),
        "num_mics": len(mics),
        "n_pos": len(poss),
        "n_dist": len(dists),
        "n_angle": len(angs),
        "ir_len": ir_len,
        "total_irs": len(irs),
        "sample_rate": backend.sr,
        "tof_aligned": bool(align_tof),
    }
    if tof_report is not None:
        meta["tof_audit"] = {
            "max_tof_spread_samples": tof_report["max_tof_spread_samples"],
            "comb_risk": tof_report["comb_risk"],
            "warnings": tof_report["warnings"],
        }
    if tof_delays is not None:
        meta["tof_delays_samples"] = [round(float(v), 4) for v in tof_delays]
    return grid_bytes, scales, meta


def save_cab_grid_artifacts(
    out_dir: str | Path,
    prefix: str,
    grid_bytes: bytes,
    scales: np.ndarray,
    meta: dict,
) -> tuple[Path, Path]:
    """Writes `<prefix>_cab_grid.bin` and `<prefix>_cab_scales.rs`."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    bin_path = d / f"{prefix}_cab_grid.bin"
    rs_path = d / f"{prefix}_cab_scales.rs"

    bin_path.write_bytes(grid_bytes)

    lines = [
        f"// Auto-generated by cleanroom-dsp-profiler ({meta['total_irs']} quantized i16 IRs @ {meta['sample_rate']} Hz)",
        f"pub const CAB_NUM_CABS: usize = {meta['num_cabs']};",
        f"pub const CAB_NUM_MICS: usize = {meta['num_mics']};",
        f"pub const CAB_N_POS: usize = {meta['n_pos']};",
        f"pub const CAB_N_DIST: usize = {meta['n_dist']};",
        f"pub const CAB_N_ANGLE: usize = {meta['n_angle']};",
        f"pub const CAB_GRID_SCALES: [f32; {len(scales)}] = [",
    ]
    for i in range(0, len(scales), 8):
        chunk = ", ".join(f"{float(v):.8e}_f32" for v in scales[i : i + 8])
        lines.append(f"    {chunk},")
    lines.append("];\n")
    rs_path.write_text("\n".join(lines), encoding="utf-8")
    return bin_path, rs_path
