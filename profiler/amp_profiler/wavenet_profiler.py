"""
Clean-Room FiLM-Gain-Conditioned Dilated WaveNet Amplifier Profiler (`CleanroomWaveNetAmp`, `v3.4`).

Complements the analytical 180-channel KONE + `TubeSpine` core for extreme multi-stage cascaded
high-gain amplifiers and heavy tube-rectifier / cathode-bias sag topologies:

- Feeds clean raw DI `x_norm = clamp(x / u_scale, -16, 16)` together with dual-time-constant
  envelope states (`15 ms` cathode-bias + `120 ms` B+ sag) into a gated dilated WaveNet
  (`tanh(z_f) * sigmoid(z_g)`) with quadratic FiLM gain conditioning `[g, g^2]`.
- Standard configuration: `C=16, L=10, dilations=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512]`
  (`42.6 ms` / `2,047`-sample receptive field at `48 kHz`), matching `wavenet_amp.rs` bit-tight.
- Ships with BOTH a zero-dependency **Pure-NumPy BLAS vectorized backprop + AdamW trainer**
  (runs out of the box on macOS/Linux/Windows CI with only `numpy`) AND an automatic **PyTorch
  MPS/CUDA/CPU fast path** when `torch` is installed.
"""

from __future__ import annotations

import math
import struct
from typing import Any, Sequence

import numpy as np

from .backends.base import TargetBackend
from .rust_bridge import get_rust_bridge
from .stimulus import SR_DEFAULT, generate_procedural_guitar_di
from .verify import VerificationMetrics, compute_null_metrics


WN_KERNEL_SIZE = 3
WN_STANDARD_CHANNELS = 16
WN_STANDARD_DILATIONS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
WN_LITE_CHANNELS = 8
WN_LITE_DILATIONS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
CRWN2_MAGIC = b"CRWN2\x00\x00\x00"


def wavenet_flat_weight_count(channels: int, num_layers: int) -> int:
    """Exact flat `f32` parameter count matching `wavenet_amp.rs::wavenet_flat_weight_count`."""
    c = int(channels)
    c2 = 2 * c
    per_layer = c2 * c * WN_KERNEL_SIZE + c2 + c2 * 2 + c * c + c + c
    return 2 + c * 3 + c + int(num_layers) * per_layer + 1


def _fast_tanh_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -4.90, 4.90)
    x2 = xc * xc
    num = xc * (135_135.0 + x2 * (17_325.0 + x2 * (378.0 + x2)))
    den = 135_135.0 + x2 * (62_370.0 + x2 * (3_150.0 + 28.0 * x2))
    return np.clip(num / den, -1.0, 1.0)


def _fast_sigmoid_np(x: np.ndarray) -> np.ndarray:
    return np.clip(0.5 + 0.5 * _fast_tanh_np(0.5 * x), 0.0, 1.0)


def compute_sag_envelopes(x_norm: np.ndarray, sr: float = float(SR_DEFAULT)) -> tuple[np.ndarray, np.ndarray]:
    """Computes `15 ms` cathode-bias and `120 ms` B+ sag envelopes matching `wavenet_amp.rs`."""
    sr_s = max(float(sr), 8_000.0)
    a_cath = 1.0 - math.exp(-1.0 / (0.015 * sr_s))
    a_sag = 1.0 - math.exp(-1.0 / (0.120 * sr_s))
    ax = np.abs(np.asarray(x_norm, dtype=np.float64))
    n = len(ax)
    ec = np.empty(n, dtype=np.float64)
    es = np.empty(n, dtype=np.float64)
    c_val = 0.0
    s_val = 0.0
    for i in range(n):
        v = float(ax[i])
        c_val += a_cath * (v - c_val)
        s_val += a_sag * (v - s_val)
        ec[i] = c_val / (1.0 + c_val)
        es[i] = s_val / (1.0 + s_val)
    return ec.astype(np.float32), es.astype(np.float32)


def _unpack_flat_weights(
    flat_weights: np.ndarray,
    channels: int,
    num_layers: int,
) -> dict[str, Any]:
    w = np.asarray(flat_weights, dtype=np.float32).ravel()
    expected = wavenet_flat_weight_count(channels, num_layers)
    if len(w) < expected:
        raise ValueError(f"WaveNet flat weights too short: got {len(w)}, need {expected}")
    c = int(channels)
    c2 = 2 * c
    off = 0
    u_scale = max(abs(float(w[off])), 1e-6)
    y_scale = float(w[off + 1])
    off += 2

    in_w = w[off : off + c * 3].reshape(c, 3).copy()
    off += c * 3
    in_b = w[off : off + c].copy()
    off += c

    layers: list[dict[str, np.ndarray]] = []
    for _ in range(num_layers):
        raw_conv = w[off : off + c2 * c * 3].reshape(c2, c, 3)
        off += c2 * c * 3
        conv_b = w[off : off + c2].copy()
        off += c2
        cond_w = w[off : off + c2 * 2].reshape(c2, 2).copy()
        off += c2 * 2
        res_w = w[off : off + c * c].reshape(c, c).copy()
        off += c * c
        res_b = w[off : off + c].copy()
        off += c
        skip_w = w[off : off + c].copy()
        off += c
        layers.append(
            {
                "conv_w0": raw_conv[:, :, 0].copy(),
                "conv_w1": raw_conv[:, :, 1].copy(),
                "conv_w2": raw_conv[:, :, 2].copy(),
                "conv_b": conv_b,
                "cond_w0": cond_w[:, 0].copy(),
                "cond_w1": cond_w[:, 1].copy(),
                "res_w": res_w,
                "res_b": res_b,
                "skip_w": skip_w,
            }
        )
    out_bias = float(w[off])
    return {
        "u_scale": u_scale,
        "y_scale": y_scale,
        "in_w": in_w,
        "in_b": in_b,
        "layers": layers,
        "out_bias": out_bias,
    }


def _pack_flat_weights(params: dict[str, Any]) -> np.ndarray:
    parts: list[np.ndarray] = [
        np.array([params["u_scale"], params["y_scale"]], dtype=np.float32),
        np.asarray(params["in_w"], dtype=np.float32).ravel(),
        np.asarray(params["in_b"], dtype=np.float32).ravel(),
    ]
    for lw in params["layers"]:
        raw_conv = np.stack([lw["conv_w0"], lw["conv_w1"], lw["conv_w2"]], axis=2).astype(np.float32)
        cond_w = np.stack([lw["cond_w0"], lw["cond_w1"]], axis=1).astype(np.float32)
        parts.extend(
            [
                raw_conv.ravel(),
                np.asarray(lw["conv_b"], dtype=np.float32).ravel(),
                cond_w.ravel(),
                np.asarray(lw["res_w"], dtype=np.float32).ravel(),
                np.asarray(lw["res_b"], dtype=np.float32).ravel(),
                np.asarray(lw["skip_w"], dtype=np.float32).ravel(),
            ]
        )
    parts.append(np.array([params["out_bias"]], dtype=np.float32))
    return np.concatenate(parts).astype(np.float32)


def pack_crwn2_bytes(
    flat_weights: np.ndarray,
    channels: int,
    dilations: Sequence[int],
) -> bytes:
    """Packs flat WaveNet weights into the compact `CRWN2` binary format matching `wavenet_amp.rs`."""
    dils = [int(d) for d in dilations]
    w = np.ascontiguousarray(flat_weights, dtype="<f4")
    header = struct.pack("<8sIII", CRWN2_MAGIC, int(channels), len(dils), WN_KERNEL_SIZE)
    dil_bytes = struct.pack(f"<{len(dils)}I", *dils)
    return header + dil_bytes + w.tobytes()


def unpack_crwn2_bytes(blob: bytes) -> tuple[int, tuple[int, ...], np.ndarray]:
    """Unpacks a `CRWN2` binary blob into `(channels, dilations, flat_weights)`."""
    if len(blob) < 20 or blob[:8] != CRWN2_MAGIC:
        raise ValueError("Invalid CRWN2 binary magic header")
    _, channels, n_layers, k = struct.unpack_from("<8sIII", blob, 0)
    if k != WN_KERNEL_SIZE:
        raise ValueError(f"Unsupported CRWN2 kernel size: {k}")
    off = 20
    dils = struct.unpack_from(f"<{n_layers}I", blob, off)
    off += 4 * n_layers
    n_floats = wavenet_flat_weight_count(channels, n_layers)
    w = np.frombuffer(blob, dtype="<f4", count=n_floats, offset=off).astype(np.float32, copy=True)
    return int(channels), tuple(int(d) for d in dils), w


def _causal_shift(mat: np.ndarray, shift: int) -> np.ndarray:
    """Shifts `(C, T)` causally right by `shift` samples with zero left-padding."""
    if shift <= 0:
        return mat
    out = np.zeros_like(mat)
    if shift < mat.shape[1]:
        out[:, shift:] = mat[:, :-shift]
    return out


def eval_wavenet_amp_py(
    x_in: np.ndarray,
    flat_weights: np.ndarray,
    gain: float = 0.5,
    channels: int = WN_STANDARD_CHANNELS,
    dilations: Sequence[int] = WN_STANDARD_DILATIONS,
    sr: float = float(SR_DEFAULT),
) -> np.ndarray:
    """Pure-NumPy vectorized reference evaluator matching `CleanroomWaveNetAmp` (`wavenet_amp.rs`)."""
    x = np.asarray(x_in, dtype=np.float32).ravel()
    n = len(x)
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    dils = [int(d) for d in dilations]
    p = _unpack_flat_weights(flat_weights, channels, len(dils))
    c = int(channels)
    un = np.clip(x / np.float32(p["u_scale"]), -16.0, 16.0).astype(np.float32)
    gc, gs = compute_sag_envelopes(un, sr=sr)
    x_feat = np.vstack([un, gc, gs]).astype(np.float32)  # (3, T)

    h = p["in_w"] @ x_feat + p["in_b"][:, None]  # (C, T)
    g1 = float(min(max(gain, 0.0), 1.0))
    g2 = g1 * g1
    skip_sum = np.full(n, p["out_bias"], dtype=np.float32)

    for li, d in enumerate(dils):
        lw = p["layers"][li]
        h0 = _causal_shift(h, 2 * d)
        h1 = _causal_shift(h, d)
        h2 = h
        cond = lw["conv_b"] + lw["cond_w0"] * g1 + lw["cond_w1"] * g2
        z = lw["conv_w0"] @ h0 + lw["conv_w1"] @ h1 + lw["conv_w2"] @ h2 + cond[:, None]
        act = _fast_tanh_np(z[:c]) * _fast_sigmoid_np(z[c:])
        skip_sum += (lw["skip_w"][None, :] @ act)[0]
        h = h + lw["res_w"] @ act + lw["res_b"][:, None]

    return (skip_sum * np.float32(p["y_scale"])).astype(np.float32)


def eval_wavenet_amp(
    x_in: np.ndarray,
    flat_weights: np.ndarray,
    gain: float = 0.5,
    channels: int = WN_STANDARD_CHANNELS,
    dilations: Sequence[int] = WN_STANDARD_DILATIONS,
    sr: float = float(SR_DEFAULT),
) -> np.ndarray:
    """Evaluates `CleanroomWaveNetAmp` via compiled Rust C ABI when available, else pure-NumPy."""
    bridge = get_rust_bridge(allow_missing=True)
    if bridge is not None and getattr(bridge, "_has_wavenet_amp", False):
        return bridge.eval_wavenet_amp(
            x_in,
            flat_weights,
            gain=gain,
            channels=channels,
            dilations=list(dilations),
            sr=sr,
        )
    return eval_wavenet_amp_py(
        x_in,
        flat_weights,
        gain=gain,
        channels=channels,
        dilations=dilations,
        sr=sr,
    )


def _train_wavenet_numpy(
    x_feats: list[np.ndarray],
    y_norms: list[np.ndarray],
    gains: list[float],
    u_scale: float,
    y_scale: float,
    channels: int,
    dilations: list[int],
    epochs: int,
    lr: float,
    warmup: int,
    seed: int,
) -> tuple[np.ndarray, float]:
    """Zero-dependency Pure-NumPy BLAS vectorized backprop + AdamW + cosine LR trainer."""
    rng = np.random.default_rng(seed)
    c = int(channels)
    c2 = 2 * c
    n_layers = len(dilations)

    # Xavier/Glorot-scaled deterministic initialization
    s_in = 1.0 / math.sqrt(3.0)
    s_conv = 1.0 / math.sqrt(c * 3.0)
    s_res = 0.25 / math.sqrt(c)
    s_skip = 0.5 / math.sqrt(c * max(n_layers, 1))

    params: list[np.ndarray] = [
        (rng.standard_normal((c, 3)) * s_in).astype(np.float32),  # 0: in_w
        np.zeros(c, dtype=np.float32),  # 1: in_b
    ]
    for _ in range(n_layers):
        params.extend(
            [
                (rng.standard_normal((c2, c)) * s_conv).astype(np.float32),  # conv_w0
                (rng.standard_normal((c2, c)) * s_conv).astype(np.float32),  # conv_w1
                (rng.standard_normal((c2, c)) * s_conv).astype(np.float32),  # conv_w2
                np.zeros(c2, dtype=np.float32),  # conv_b
                (rng.standard_normal(c2) * 0.05).astype(np.float32),  # cond_w0
                (rng.standard_normal(c2) * 0.05).astype(np.float32),  # cond_w1
                (rng.standard_normal((c, c)) * s_res).astype(np.float32),  # res_w
                np.zeros(c, dtype=np.float32),  # res_b
                (rng.standard_normal(c) * s_skip).astype(np.float32),  # skip_w
            ]
        )
    params.append(np.zeros(1, dtype=np.float32))  # out_bias

    # AdamW moments
    m_buf = [np.zeros_like(p) for p in params]
    v_buf = [np.zeros_like(p) for p in params]
    beta1, beta2, eps, wd = 0.9, 0.999, 1e-8, 1e-4

    n_tracks = len(x_feats)
    best_loss = float("inf")
    best_params = [p.copy() for p in params]
    pre_alpha = 0.85

    for ep in range(1, max(int(epochs), 1) + 1):
        grads = [np.zeros_like(p) for p in params]
        ep_loss = 0.0

        for tr_i in range(n_tracks):
            xf = x_feats[tr_i]
            yt = y_norms[tr_i]
            g1 = float(gains[tr_i])
            g2 = g1 * g1
            n_t = len(yt)
            w0 = min(max(int(warmup), 0), max(n_t - 64, 0))

            # Forward pass with activation cache
            in_w, in_b = params[0], params[1]
            h = in_w @ xf + in_b[:, None]
            skip_sum = np.full(n_t, float(params[-1][0]), dtype=np.float32)
            cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

            for li in range(n_layers):
                base = 2 + li * 9
                cw0, cw1, cw2, cb, kw0, kw1, rw, rb, sw = params[base : base + 9]
                d = dilations[li]
                h0 = _causal_shift(h, 2 * d)
                h1 = _causal_shift(h, d)
                h2 = h
                cond = cb + kw0 * g1 + kw1 * g2
                z = cw0 @ h0 + cw1 @ h1 + cw2 @ h2 + cond[:, None]
                t_act = np.tanh(np.clip(z[:c], -12.0, 12.0))
                s_act = 1.0 / (1.0 + np.exp(-np.clip(z[c:], -15.0, 15.0)))
                act = (t_act * s_act).astype(np.float32)
                skip_sum += (sw[None, :] @ act)[0]
                cache.append((h0, h1, h2, t_act, s_act, act))
                h = h + rw @ act + rb[:, None]

            # Loss: ESR + 0.5 * Pre-emphasized ESR over [w0:]
            err = skip_sum - yt
            err_v = err[w0:]
            yt_v = yt[w0:]
            denom = float(np.mean(yt_v * yt_v)) + 1e-6
            esr = float(np.mean(err_v * err_v)) / denom

            # First-order high-frequency pre-emphasis residual `(e[t] - 0.85 * e[t-1])` + DC penalty
            e_pe = err_v[1:] - pre_alpha * err_v[:-1]
            y_pe = yt_v[1:] - pre_alpha * yt_v[:-1]
            denom_pe = float(np.mean(y_pe * y_pe)) + 1e-6
            esr_pe = float(np.mean(e_pe * e_pe)) / denom_pe
            mean_e = float(np.mean(err_v))
            dc_loss = (mean_e * mean_e) / denom

            loss = esr + 0.5 * esr_pe + 0.25 * dc_loss
            ep_loss += loss / n_tracks

            # Analytic gradient dL / d(skip_sum)
            d_out = np.zeros(n_t, dtype=np.float32)
            inv_n_tr = 1.0 / n_tracks
            d_out[w0:] += (2.0 * inv_n_tr / (len(err_v) * denom)) * err_v
            d_out[w0:] += np.float32(0.25 * 2.0 * inv_n_tr * mean_e / (len(err_v) * denom))
            scale_pe = 0.5 * (2.0 * inv_n_tr / (len(e_pe) * denom_pe))
            d_pe = (scale_pe * e_pe).astype(np.float32)
            d_out[w0 + 1 :] += d_pe
            d_out[w0:-1] -= pre_alpha * d_pe

            grads[-1][0] += float(np.sum(d_out))
            d_h = np.zeros((c, n_t), dtype=np.float32)

            # Backward pass through dilated layers
            for li in range(n_layers - 1, -1, -1):
                base = 2 + li * 9
                cw0, cw1, cw2, _cb, _kw0, _kw1, rw, _rb, sw = params[base : base + 9]
                h0, h1, h2, t_act, s_act, act = cache[li]
                d = dilations[li]

                grads[base + 8] += act @ d_out  # d_skip_w
                grads[base + 6] += d_h @ act.T  # d_res_w
                grads[base + 7] += np.sum(d_h, axis=1)  # d_res_b

                d_act = sw[:, None] * d_out[None, :] + rw.T @ d_h
                d_zf = d_act * s_act * (1.0 - t_act * t_act)
                d_zg = d_act * t_act * s_act * (1.0 - s_act)
                d_z = np.concatenate([d_zf, d_zg], axis=0).astype(np.float32)

                grads[base + 0] += d_z @ h0.T
                grads[base + 1] += d_z @ h1.T
                grads[base + 2] += d_z @ h2.T
                sum_dz = np.sum(d_z, axis=1)
                grads[base + 3] += sum_dz
                grads[base + 4] += sum_dz * g1
                grads[base + 5] += sum_dz * g2

                d_h_prev = d_h + cw2.T @ d_z
                if d < n_t:
                    tmp1 = cw1.T @ d_z
                    d_h_prev[:, :-d] += tmp1[:, d:]
                if 2 * d < n_t:
                    tmp0 = cw0.T @ d_z
                    d_h_prev[:, : -2 * d] += tmp0[:, 2 * d :]
                d_h = d_h_prev

            grads[0] += d_h @ xf.T
            grads[1] += np.sum(d_h, axis=1)

        if ep_loss < best_loss:
            best_loss = ep_loss
            best_params = [p.copy() for p in params]

        # Global gradient norm clip (prevents rare high-gain spike divergence)
        gnorm = math.sqrt(sum(float(np.sum(g * g)) for g in grads) + 1e-12)
        if gnorm > 5.0:
            scale = 5.0 / gnorm
            for g in grads:
                g *= scale

        # Cosine learning-rate decay + AdamW update
        cos_t = 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / max(int(epochs), 1)))
        lr_cur = lr * (0.05 + 0.95 * cos_t)
        bc1 = 1.0 - beta1**ep
        bc2 = 1.0 - beta2**ep
        for i in range(len(params)):
            g = grads[i]
            m_buf[i] = beta1 * m_buf[i] + (1.0 - beta1) * g
            v_buf[i] = beta2 * v_buf[i] + (1.0 - beta2) * (g * g)
            m_hat = m_buf[i] / bc1
            v_hat = v_buf[i] / bc2
            if params[i].ndim >= 2:
                params[i] *= 1.0 - lr_cur * wd
            params[i] -= (lr_cur * m_hat / (np.sqrt(v_hat) + eps)).astype(np.float32)

    # Pack best parameters into flat CRWN2 layout
    layer_dicts: list[dict[str, np.ndarray]] = []
    for li in range(n_layers):
        base = 2 + li * 9
        cw0, cw1, cw2, cb, kw0, kw1, rw, rb, sw = best_params[base : base + 9]
        layer_dicts.append(
            {
                "conv_w0": cw0,
                "conv_w1": cw1,
                "conv_w2": cw2,
                "conv_b": cb,
                "cond_w0": kw0,
                "cond_w1": kw1,
                "res_w": rw,
                "res_b": rb,
                "skip_w": sw,
            }
        )
    flat = _pack_flat_weights(
        {
            "u_scale": float(u_scale),
            "y_scale": float(y_scale),
            "in_w": best_params[0],
            "in_b": best_params[1],
            "layers": layer_dicts,
            "out_bias": float(best_params[-1][0]),
        }
    )
    return flat, float(best_loss)


def _train_wavenet_torch(
    x_feats: list[np.ndarray],
    y_norms: list[np.ndarray],
    gains: list[float],
    u_scale: float,
    y_scale: float,
    channels: int,
    dilations: list[int],
    epochs: int,
    lr: float,
    warmup: int,
    seed: int,
) -> tuple[np.ndarray, float]:
    """Optional PyTorch MPS/CUDA/CPU accelerated trainer emitting exact flat `CRWN2` weights."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(int(seed))
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    c = int(channels)
    n_layers = len(dilations)

    class _FilmWaveNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_proj = nn.Conv1d(3, c, kernel_size=1)
            self.convs = nn.ModuleList(
                [nn.Conv1d(c, 2 * c, kernel_size=3, dilation=d) for d in dilations]
            )
            self.conds = nn.ModuleList([nn.Linear(2, 2 * c, bias=False) for _ in dilations])
            self.res = nn.ModuleList([nn.Conv1d(c, c, kernel_size=1) for _ in dilations])
            self.skips = nn.ModuleList([nn.Conv1d(c, 1, kernel_size=1, bias=False) for _ in dilations])
            self.out_bias = nn.Parameter(torch.zeros(1))

        def forward(self, x_b3t: torch.Tensor, g_b2: torch.Tensor) -> torch.Tensor:
            h = self.in_proj(x_b3t)
            skip_sum = self.out_bias.view(1, 1, 1).expand(h.shape[0], 1, h.shape[2]).clone()
            for li, d in enumerate(dilations):
                hp = F.pad(h, (2 * d, 0))
                z = self.convs[li](hp) + self.conds[li](g_b2).unsqueeze(-1)
                act = torch.tanh(z[:, :c, :]) * torch.sigmoid(z[:, c:, :])
                skip_sum = skip_sum + self.skips[li](act)
                h = h + self.res[li](act)
            return skip_sum.squeeze(1)

    model = _FilmWaveNet().to(device)
    x_t = torch.from_numpy(np.stack(x_feats, axis=0)).to(device)  # (B, 3, T)
    y_t = torch.from_numpy(np.stack(y_norms, axis=0)).to(device)  # (B, T)
    g_arr = np.array([[g, g * g] for g in gains], dtype=np.float32)
    g_t = torch.from_numpy(g_arr).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(epochs), 1), eta_min=lr * 0.05)

    n_t = y_t.shape[1]
    w0 = min(max(int(warmup), 0), max(n_t - 64, 0))
    best_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for _ in range(max(int(epochs), 1)):
        opt.zero_grad(set_to_none=True)
        pred = model(x_t, g_t)
        err = pred[:, w0:] - y_t[:, w0:]
        yt_v = y_t[:, w0:]
        esr = torch.mean(err * err) / (torch.mean(yt_v * yt_v) + 1e-6)
        e_pe = err[:, 1:] - 0.85 * err[:, :-1]
        y_pe = yt_v[:, 1:] - 0.85 * yt_v[:, :-1]
        esr_pe = torch.mean(e_pe * e_pe) / (torch.mean(y_pe * y_pe) + 1e-6)
        dc_loss = torch.mean(torch.mean(err, dim=1) ** 2) / (torch.mean(yt_v * yt_v) + 1e-6)
        loss = esr + 0.5 * esr_pe + 0.25 * dc_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        lv = float(loss.item())
        if lv < best_loss:
            best_loss = lv
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.cpu()
    if device.type == "mps":
        del x_t, y_t, g_t, opt, sched
        torch.mps.empty_cache()
    layer_dicts: list[dict[str, np.ndarray]] = []
    for li in range(n_layers):
        cw = model.convs[li].weight.detach().numpy()  # (2C, C, 3)
        cb = model.convs[li].bias.detach().numpy()
        kw = model.conds[li].weight.detach().numpy()  # (2C, 2)
        rw = model.res[li].weight.detach().numpy().reshape(c, c)
        rb = model.res[li].bias.detach().numpy()
        sw = model.skips[li].weight.detach().numpy().reshape(c)
        layer_dicts.append(
            {
                "conv_w0": cw[:, :, 0],
                "conv_w1": cw[:, :, 1],
                "conv_w2": cw[:, :, 2],
                "conv_b": cb,
                "cond_w0": kw[:, 0],
                "cond_w1": kw[:, 1],
                "res_w": rw,
                "res_b": rb,
                "skip_w": sw,
            }
        )
    flat = _pack_flat_weights(
        {
            "u_scale": float(u_scale),
            "y_scale": float(y_scale),
            "in_w": model.in_proj.weight.detach().numpy().reshape(c, 3),
            "in_b": model.in_proj.bias.detach().numpy(),
            "layers": layer_dicts,
            "out_bias": float(model.out_bias.detach().numpy()[0]),
        }
    )
    return flat, float(best_loss)


def train_wavenet_amp(
    x_list: Sequence[np.ndarray],
    y_list: Sequence[np.ndarray],
    gains: Sequence[float],
    channels: int = WN_STANDARD_CHANNELS,
    dilations: Sequence[int] = WN_STANDARD_DILATIONS,
    epochs: int = 240,
    lr: float = 8e-3,
    sr: float = float(SR_DEFAULT),
    backend: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """
    Trains a `CleanroomWaveNetAmp` (`CRWN2`) model over one or more `(x, y, gain)` capture tracks.

    - `backend="auto"` uses PyTorch (MPS/CUDA/CPU) if installed, else the zero-dependency
      Pure-NumPy BLAS vectorized backprop + AdamW trainer.
    - Returns `{flat_weights, crwn2_bytes, channels, dilations, receptive_field_samples,
      train_loss, backend_used}`.
    """
    if not (len(x_list) == len(y_list) == len(gains)) or len(x_list) == 0:
        raise ValueError("x_list, y_list, and gains must be non-empty sequences of equal length.")
    dils = [int(d) for d in dilations]
    rf = 1 + sum(2 * d for d in dils)

    xs = [np.asarray(x, dtype=np.float32).ravel() for x in x_list]
    ys = [np.asarray(y, dtype=np.float32).ravel() for y in y_list]
    n_min = min(min(len(x), len(y)) for x, y in zip(xs, ys))
    xs = [x[:n_min] for x in xs]
    ys = [y[:n_min] for y in ys]

    u_scale = max(float(np.std(np.concatenate(xs))), 1e-4)
    y_scale = max(float(np.std(np.concatenate(ys))), 1e-4)

    x_feats: list[np.ndarray] = []
    y_norms: list[np.ndarray] = []
    for x, y in zip(xs, ys):
        un = np.clip(x / np.float32(u_scale), -16.0, 16.0).astype(np.float32)
        gc, gs = compute_sag_envelopes(un, sr=sr)
        x_feats.append(np.vstack([un, gc, gs]).astype(np.float32))
        y_norms.append((y / np.float32(y_scale)).astype(np.float32))

    use_torch = False
    if backend == "torch":
        use_torch = True
    elif backend == "auto":
        try:
            import torch  # noqa: F401

            use_torch = True
        except ImportError:
            use_torch = False

    warmup = min(rf, max(n_min // 8, 64))
    g_list = [float(min(max(g, 0.0), 1.0)) for g in gains]
    if use_torch:
        flat, best_loss = _train_wavenet_torch(
            x_feats, y_norms, g_list, u_scale, y_scale, channels, dils, epochs, lr, warmup, seed
        )
        backend_used = "torch"
    else:
        flat, best_loss = _train_wavenet_numpy(
            x_feats, y_norms, g_list, u_scale, y_scale, channels, dils, epochs, lr, warmup, seed
        )
        backend_used = "numpy"

    return {
        "flat_weights": flat,
        "crwn2_bytes": pack_crwn2_bytes(flat, channels, dils),
        "channels": int(channels),
        "dilations": tuple(dils),
        "receptive_field_samples": int(rf),
        "train_loss": round(best_loss, 6),
        "backend_used": backend_used,
    }


def profile_wavenet_amp(
    backend: TargetBackend,
    sr: int = SR_DEFAULT,
    onset: int = 0,
    gain_pid: int | None = None,
    gain_grid: Sequence[float] = (0.15, 0.50, 0.85, 1.00),
    held_out_gain: float = 0.68,
    channels: int = WN_STANDARD_CHANNELS,
    dilations: Sequence[int] = WN_STANDARD_DILATIONS,
    train_duration_s: float = 1.2,
    eval_duration_s: float = 1.5,
    epochs: int = 220,
    lr: float = 8e-3,
    trainer_backend: str = "auto",
) -> dict[str, Any]:
    """
    End-to-end black-box FiLM-Gain Dilated WaveNet amplifier profiler.

    Captures clean raw guitar DI across continuous gain knots (zero training/eval leakage),
    trains `CleanroomWaveNetAmp`, and evaluates on strictly held-out unseen DI at an unseen
    interpolated gain setting (`held_out_gain`).
    """
    di_train = generate_procedural_guitar_di(duration_s=train_duration_s, sr=sr, peak=0.25, seed=4041)
    di_eval = generate_procedural_guitar_di(duration_s=eval_duration_s, sr=sr, peak=0.25, seed=9097)

    pad = np.zeros(max(int(onset), 0), dtype=np.float32)
    x_tr_padded = np.concatenate([di_train, pad])
    x_ev_padded = np.concatenate([di_eval, pad])

    gains = list(gain_grid) if gain_pid is not None else [0.5]
    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    for g in gains:
        if gain_pid is not None:
            backend.set_param_norm(gain_pid, g)
        backend.settle(full=True)
        y_raw = backend.render_mono(x_tr_padded)
        y_crop = y_raw[onset : onset + len(di_train)]
        x_list.append(di_train)
        y_list.append(y_crop)

    trained = train_wavenet_amp(
        x_list,
        y_list,
        gains,
        channels=channels,
        dilations=dilations,
        epochs=epochs,
        lr=lr,
        sr=float(sr),
        backend=trainer_backend,
    )

    # Strictly held-out evaluation on unseen DI at unseen interpolated gain
    eval_g = float(held_out_gain) if gain_pid is not None else 0.5
    if gain_pid is not None:
        backend.set_param_norm(gain_pid, eval_g)
    backend.settle(full=True)
    ref_raw = backend.render_mono(x_ev_padded)
    ref_ev = ref_raw[onset : onset + len(di_eval)]
    est_ev = eval_wavenet_amp(
        di_eval,
        trained["flat_weights"],
        gain=eval_g,
        channels=channels,
        dilations=dilations,
        sr=float(sr),
    )

    rf = int(trained["receptive_field_samples"])
    trim = min(rf, len(ref_ev) // 4)
    metrics: VerificationMetrics = compute_null_metrics(
        ref_ev[trim:],
        est_ev[trim:],
        sr=sr,
        label=f"WaveNet Amp (C={channels}, L={len(dilations)}, g={eval_g:.2f})",
    )
    trained["sr"] = int(sr)
    trained["held_out_gain"] = eval_g
    trained["held_out_metrics"] = metrics
    return trained


def train_residual_wavenet_amp(
    x_list: Sequence[np.ndarray],
    y_physical_list: Sequence[np.ndarray],
    y_target_list: Sequence[np.ndarray],
    gains: Sequence[float],
    *,
    channels: int = 12,
    dilations: Sequence[int] = WN_STANDARD_DILATIONS,
    epochs: int = 160,
    lr: float = 6e-3,
    sr: float = float(SR_DEFAULT),
    backend: str = "auto",
) -> dict[str, Any]:
    """
    Physical-First + Compact Residual FiLM-Gain WaveNet trainer (`v3.5`).

    Trains a compact `CleanroomWaveNetAmp` strictly on the unmodeled residual
    `r_i = y_target_i - y_physical_i` conditioned on raw DI + continuous drive/gain `g_i`.
    Preserves 100% of interactive physical front-panel controls while closing multi-stage
    blocking/sag errors on heavily overdriven circuits.
    """
    res_targets = [
        (np.asarray(yt, dtype=np.float32) - np.asarray(yp, dtype=np.float32)).astype(np.float32)
        for yt, yp in zip(y_target_list, y_physical_list)
    ]
    trained = train_wavenet_amp(
        x_list,
        res_targets,
        gains,
        channels=channels,
        dilations=dilations,
        epochs=epochs,
        lr=lr,
        sr=sr,
        backend=backend,
    )
    trained["residual_mode"] = True
    return trained


def eval_residual_wavenet_amp(
    x_in: np.ndarray,
    y_physical: np.ndarray,
    flat_weights: np.ndarray,
    *,
    gain: float = 0.5,
    residual_mix: float = 1.0,
    channels: int = 12,
    dilations: Sequence[int] = WN_STANDARD_DILATIONS,
    sr: float = float(SR_DEFAULT),
) -> np.ndarray:
    """Evaluates `y_physical + residual_mix * wavenet(x_in, gain)` matching `wavenet_amp.rs`."""
    res = eval_wavenet_amp(
        x_in,
        flat_weights,
        gain=gain,
        channels=channels,
        dilations=dilations,
        sr=sr,
    )
    return (np.asarray(y_physical, dtype=np.float32) + np.float32(residual_mix) * res).astype(np.float32)
