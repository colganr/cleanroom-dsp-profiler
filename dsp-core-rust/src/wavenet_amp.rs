//! Clean-Room Pure-Rust Zero-Allocation FiLM-Gain-Conditioned Dilated WaveNet (`CleanroomWaveNetAmp`, `v3.4`).
//!
//! Designed as an optional high-capacity nonlinear amplifier backend alongside the analytical
//! 180-channel KONE + `TubeSpine` core for extreme multi-stage cascaded high-gain amplifiers and
//! heavy tube-rectifier / cathode-bias sag circuits:
//!
//! - **Raw-DI conditioning (`u_norm = clamp(x / u_scale, -16, 16)`)** prevents the multi-decade
//!   input-scale collapse seen when conditioning a WaveNet behind a strongly gain-varying `H_pre`.
//! - **Dual-time-constant envelope memory** (`15 ms` cathode-bias + `120 ms` B+ power-supply sag,
//!   compressed via `e / (1 + e)`) fed alongside raw DI at the `3 -> C` input projection.
//! - **Continuous quadratic FiLM gain conditioning** (`cond_w0 * g + cond_w1 * g^2`) injected into
//!   every gated dilated convolution layer (`fast_tanh(z_f) * fast_sigmoid(z_g)`).
//! - **Full `42.6 ms` (`2,047`-sample @ `48 kHz`) receptive field** in the standard `C=16, L=10`
//!   (`dilations = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]`) configuration, with arbitrary
//!   configurable `(channels, layers, dilations)` (e.g. lightweight `C=8, L=8`).
//! - **Zero-allocation, zero-`libm` real-time inference** with transposed contiguous tap planes
//!   (`conv_w0`, `conv_w1`, `conv_w2`) accelerated via `simd_ops::dot_f32` (`AVX2+FMA`/`SSE2`/`NEON`)
//!   and `#[inline(never)]` `DenormalGuard`.

use crate::simd_ops::{dot_f32, fast_exp, fast_sigmoid, fast_tanh, DenormalGuard};

pub const WN_KERNEL_SIZE: usize = 3;
pub const WN_STANDARD_CHANNELS: usize = 16;
pub const WN_STANDARD_LAYERS: usize = 10;
pub const WN_STANDARD_DILATIONS: [usize; WN_STANDARD_LAYERS] =
    [1, 2, 4, 8, 16, 32, 64, 128, 256, 512];
pub const CRWN2_MAGIC: &[u8; 8] = b"CRWN2\0\0\0";

/// Total flat `f32` parameter count for one `WaveNetAmpModel` of shape `(channels, layers)`.
///
/// Layout:
/// - `[0..2]`: `u_scale`, `y_scale`
/// - `in_w[C * 3]`, `in_b[C]`
/// - For each layer `0..layers`:
///   - `raw_conv[2C * C * 3]` in `[out_ch, in_ch, k]` order (repacked to contiguous tap planes on load)
///   - `conv_b[2C]`
///   - `cond_w[2C * 2]` in `[out_ch, 2]` (`[g, g^2]`) order
///   - `res_w[C * C]`, `res_b[C]`
///   - `skip_w[C]`
/// - `out_bias[1]`
pub fn wavenet_flat_weight_count(channels: usize, layers: usize) -> usize {
    let c = channels;
    let c2 = 2 * c;
    let per_layer = c2 * c * WN_KERNEL_SIZE + c2 + c2 * 2 + c * c + c + c;
    2 + c * 3 + c + layers * per_layer + 1
}

/// Pre-transposed weights for a single gated dilated WaveNet layer.
#[derive(Clone, Debug)]
pub struct WaveNetLayerWeights {
    /// Contiguous `[2C * C]` planes for causal taps `k=0` (`t - 2d`), `k=1` (`t - d`), `k=2` (`t`).
    pub conv_w0: Vec<f32>,
    pub conv_w1: Vec<f32>,
    pub conv_w2: Vec<f32>,
    pub conv_b: Vec<f32>,  // [2C]
    pub cond_w0: Vec<f32>, // [2C] linear FiLM gain term
    pub cond_w1: Vec<f32>, // [2C] quadratic FiLM gain^2 term
    pub res_w: Vec<f32>,   // [C * C]
    pub res_b: Vec<f32>,   // [C]
    pub skip_w: Vec<f32>,  // [C]
}

/// Complete immutable model weights for a FiLM-Gain-Conditioned Dilated WaveNet amplifier.
#[derive(Clone, Debug)]
pub struct WaveNetAmpModel {
    pub channels: usize,
    pub layers: usize,
    pub dilations: Vec<usize>,
    pub u_scale: f32,
    pub y_scale: f32,
    pub in_w: Vec<f32>, // [C * 3]
    pub in_b: Vec<f32>, // [C]
    pub layer_weights: Vec<WaveNetLayerWeights>,
    pub out_bias: f32,
}

impl WaveNetAmpModel {
    /// Reconstructs a `WaveNetAmpModel` from a flat `f32` weight slice matching
    /// [`wavenet_flat_weight_count`].
    pub fn from_flat_weights(
        channels: usize,
        dilations: &[usize],
        flat: &[f32],
    ) -> Result<Self, String> {
        if channels == 0 || channels > 64 {
            return Err(format!("Unsupported WaveNet channel count: {channels}"));
        }
        let layers = dilations.len();
        if layers == 0 || layers > 24 {
            return Err(format!("Unsupported WaveNet layer count: {layers}"));
        }
        let expected = wavenet_flat_weight_count(channels, layers);
        if flat.len() < expected {
            return Err(format!(
                "WaveNet flat weights too short: got {}, need {expected}",
                flat.len()
            ));
        }
        let c = channels;
        let c2 = 2 * c;
        let mut off = 0usize;
        let u_scale = flat[off].abs().max(1e-6);
        let y_scale = flat[off + 1];
        off += 2;

        let in_w = flat[off..off + c * 3].to_vec();
        off += c * 3;
        let in_b = flat[off..off + c].to_vec();
        off += c;

        let mut layer_weights = Vec::with_capacity(layers);
        for _ in 0..layers {
            let raw_len = c2 * c * WN_KERNEL_SIZE;
            let raw_conv = &flat[off..off + raw_len];
            off += raw_len;

            // Repack `[o=0..2C, i=0..C, k=0..3]` into 3 contiguous `[2C * C]` planes for SIMD `dot_f32`
            let mut conv_w0 = vec![0.0_f32; c2 * c];
            let mut conv_w1 = vec![0.0_f32; c2 * c];
            let mut conv_w2 = vec![0.0_f32; c2 * c];
            for o in 0..c2 {
                for ic in 0..c {
                    let base = (o * c + ic) * 3;
                    conv_w0[o * c + ic] = raw_conv[base];
                    conv_w1[o * c + ic] = raw_conv[base + 1];
                    conv_w2[o * c + ic] = raw_conv[base + 2];
                }
            }

            let conv_b = flat[off..off + c2].to_vec();
            off += c2;

            let raw_cond = &flat[off..off + c2 * 2];
            off += c2 * 2;
            let mut cond_w0 = vec![0.0_f32; c2];
            let mut cond_w1 = vec![0.0_f32; c2];
            for o in 0..c2 {
                cond_w0[o] = raw_cond[o * 2];
                cond_w1[o] = raw_cond[o * 2 + 1];
            }

            let res_w = flat[off..off + c * c].to_vec();
            off += c * c;
            let res_b = flat[off..off + c].to_vec();
            off += c;
            let skip_w = flat[off..off + c].to_vec();
            off += c;

            layer_weights.push(WaveNetLayerWeights {
                conv_w0,
                conv_w1,
                conv_w2,
                conv_b,
                cond_w0,
                cond_w1,
                res_w,
                res_b,
                skip_w,
            });
        }
        let out_bias = flat[off];

        Ok(Self {
            channels: c,
            layers,
            dilations: dilations.to_vec(),
            u_scale,
            y_scale,
            in_w,
            in_b,
            layer_weights,
            out_bias,
        })
    }

    /// Packs this model back into flat `f32` weights matching [`wavenet_flat_weight_count`].
    pub fn to_flat_weights(&self) -> Vec<f32> {
        let c = self.channels;
        let c2 = 2 * c;
        let mut out = Vec::with_capacity(wavenet_flat_weight_count(c, self.layers));
        out.push(self.u_scale);
        out.push(self.y_scale);
        out.extend_from_slice(&self.in_w);
        out.extend_from_slice(&self.in_b);
        for lw in &self.layer_weights {
            for o in 0..c2 {
                for ic in 0..c {
                    let idx = o * c + ic;
                    out.push(lw.conv_w0[idx]);
                    out.push(lw.conv_w1[idx]);
                    out.push(lw.conv_w2[idx]);
                }
            }
            out.extend_from_slice(&lw.conv_b);
            for o in 0..c2 {
                out.push(lw.cond_w0[o]);
                out.push(lw.cond_w1[o]);
            }
            out.extend_from_slice(&lw.res_w);
            out.extend_from_slice(&lw.res_b);
            out.extend_from_slice(&lw.skip_w);
        }
        out.push(self.out_bias);
        out
    }

    /// Serializes a compact binary `CRWN2` blob (little-endian header + `f32` weights).
    pub fn to_crwn2_bytes(&self) -> Vec<u8> {
        let flat = self.to_flat_weights();
        let mut buf = Vec::with_capacity(20 + self.layers * 4 + flat.len() * 4);
        buf.extend_from_slice(CRWN2_MAGIC);
        buf.extend_from_slice(&(self.channels as u32).to_le_bytes());
        buf.extend_from_slice(&(self.layers as u32).to_le_bytes());
        buf.extend_from_slice(&(WN_KERNEL_SIZE as u32).to_le_bytes());
        for &d in &self.dilations {
            buf.extend_from_slice(&(d as u32).to_le_bytes());
        }
        for &v in &flat {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf
    }

    /// Deserializes a `CRWN2` binary blob created by [`Self::to_crwn2_bytes`] or Python export.
    pub fn from_crwn2_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 20 || &bytes[0..8] != CRWN2_MAGIC {
            return Err("Invalid CRWN2 WaveNet header magic".to_string());
        }
        let read_u32 = |off: &mut usize| -> Result<u32, String> {
            if *off + 4 > bytes.len() {
                return Err("Unexpected EOF in CRWN2 header".to_string());
            }
            let v = u32::from_le_bytes([
                bytes[*off],
                bytes[*off + 1],
                bytes[*off + 2],
                bytes[*off + 3],
            ]);
            *off += 4;
            Ok(v)
        };
        let mut off = 8usize;
        let channels = read_u32(&mut off)? as usize;
        let layers = read_u32(&mut off)? as usize;
        let k = read_u32(&mut off)? as usize;
        if k != WN_KERNEL_SIZE {
            return Err(format!("Unsupported CRWN2 kernel size: {k}"));
        }
        let mut dilations = Vec::with_capacity(layers);
        for _ in 0..layers {
            dilations.push(read_u32(&mut off)? as usize);
        }
        let n_floats = wavenet_flat_weight_count(channels, layers);
        if off + n_floats * 4 > bytes.len() {
            return Err("Unexpected EOF in CRWN2 weight payload".to_string());
        }
        let mut flat = Vec::with_capacity(n_floats);
        for _ in 0..n_floats {
            let v =
                f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
            off += 4;
            flat.push(v);
        }
        Self::from_flat_weights(channels, &dilations, &flat)
    }

    /// Returns receptive field length in samples (`1 + sum(2 * d_i)`).
    pub fn receptive_field_samples(&self) -> usize {
        1 + self.dilations.iter().map(|&d| 2 * d).sum::<usize>()
    }
}

/// Real-time zero-allocation runtime engine for [`WaveNetAmpModel`].
pub struct CleanroomWaveNetAmp {
    pub sr: f32,
    pub model: WaveNetAmpModel,
    ring_len: usize,
    ring_mask: usize,
    /// Flat per-layer ring buffers: `[layer * ring_len * C + slot * C + ch]`.
    rings: Vec<f32>,
    pos: usize,
    a_cath: f32,
    a_sag: f32,
    env_cath: f32,
    env_sag: f32,
    // Pre-allocated scratch buffers (zero heap allocation in process_sample / process_block)
    h_buf: Vec<f32>,
    act_buf: Vec<f32>,
    next_h_buf: Vec<f32>,
}

impl CleanroomWaveNetAmp {
    pub fn new(sr: f32, model: WaveNetAmpModel) -> Self {
        let max_d = model.dilations.iter().copied().max().unwrap_or(1).max(1);
        let ring_len = (2 * max_d + 2).next_power_of_two().max(8);
        let c = model.channels;
        let l = model.layers;
        let mut eng = Self {
            sr,
            model,
            ring_len,
            ring_mask: ring_len - 1,
            rings: vec![0.0_f32; l * ring_len * c],
            pos: 0,
            a_cath: 0.0,
            a_sag: 0.0,
            env_cath: 0.0,
            env_sag: 0.0,
            h_buf: vec![0.0_f32; c],
            act_buf: vec![0.0_f32; c],
            next_h_buf: vec![0.0_f32; c],
        };
        eng.set_sample_rate(sr);
        eng
    }

    pub fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(8_000.0);
        self.a_cath = 1.0_f32 - fast_exp(-1.0_f32 / (0.015_f32 * self.sr));
        self.a_sag = 1.0_f32 - fast_exp(-1.0_f32 / (0.120_f32 * self.sr));
    }

    pub fn reset(&mut self) {
        self.rings.fill(0.0);
        self.pos = 0;
        self.env_cath = 0.0;
        self.env_sag = 0.0;
        self.h_buf.fill(0.0);
        self.act_buf.fill(0.0);
        self.next_h_buf.fill(0.0);
    }

    /// Processes a single raw-DI sample `x_in` at continuous FiLM gain `gain in [0.0, 1.0]`.
    #[inline]
    pub fn process_sample(&mut self, x_in: f32, gain: f32) -> f32 {
        let c = self.model.channels;
        let un = (x_in / self.model.u_scale).clamp(-16.0_f32, 16.0_f32);
        let au = un.abs();
        self.env_cath += self.a_cath * (au - self.env_cath);
        self.env_sag += self.a_sag * (au - self.env_sag);
        let gc = self.env_cath / (1.0_f32 + self.env_cath);
        let gs = self.env_sag / (1.0_f32 + self.env_sag);

        for ch in 0..c {
            let off = ch * 3;
            self.h_buf[ch] = self.model.in_b[ch]
                + self.model.in_w[off] * un
                + self.model.in_w[off + 1] * gc
                + self.model.in_w[off + 2] * gs;
        }

        let g1 = gain.clamp(0.0_f32, 1.0_f32);
        let g2 = g1 * g1;
        let mut skip_sum = self.model.out_bias;
        let cur = self.pos;
        let layer_stride = self.ring_len * c;

        for li in 0..self.model.layers {
            let lw = &self.model.layer_weights[li];
            let d = self.model.dilations[li];
            let l_off = li * layer_stride;

            // Write current layer input into ring at `cur`
            let cur_off = l_off + cur * c;
            self.rings[cur_off..cur_off + c].copy_from_slice(&self.h_buf);

            let idx0 = cur.wrapping_sub(2 * d) & self.ring_mask;
            let idx1 = cur.wrapping_sub(d) & self.ring_mask;
            let h0 = &self.rings[l_off + idx0 * c..l_off + (idx0 + 1) * c];
            let h1 = &self.rings[l_off + idx1 * c..l_off + (idx1 + 1) * c];
            let h2 = &self.h_buf[..c];

            for ch in 0..c {
                let off_f = ch * c;
                let off_g = (ch + c) * c;
                let zf = lw.conv_b[ch]
                    + lw.cond_w0[ch] * g1
                    + lw.cond_w1[ch] * g2
                    + dot_f32(&lw.conv_w0[off_f..off_f + c], h0)
                    + dot_f32(&lw.conv_w1[off_f..off_f + c], h1)
                    + dot_f32(&lw.conv_w2[off_f..off_f + c], h2);
                let zg = lw.conv_b[ch + c]
                    + lw.cond_w0[ch + c] * g1
                    + lw.cond_w1[ch + c] * g2
                    + dot_f32(&lw.conv_w0[off_g..off_g + c], h0)
                    + dot_f32(&lw.conv_w1[off_g..off_g + c], h1)
                    + dot_f32(&lw.conv_w2[off_g..off_g + c], h2);
                let act = fast_tanh(zf) * fast_sigmoid(zg);
                self.act_buf[ch] = act;
                skip_sum += lw.skip_w[ch] * act;
            }

            for ch in 0..c {
                let r_off = ch * c;
                self.next_h_buf[ch] = self.h_buf[ch]
                    + lw.res_b[ch]
                    + dot_f32(&lw.res_w[r_off..r_off + c], &self.act_buf);
            }
            self.h_buf.copy_from_slice(&self.next_h_buf);
        }

        self.pos = (cur + 1) & self.ring_mask;
        skip_sum * self.model.y_scale
    }

    pub fn process_block(&mut self, x_in: &[f32], gain: f32, y_out: &mut [f32]) {
        let _guard = DenormalGuard::new();
        let n = x_in.len().min(y_out.len());
        for i in 0..n {
            y_out[i] = self.process_sample(x_in[i], gain);
        }
    }

    /// Physical-First + Residual FiLM-Gain WaveNet Mode (`v3.5`):
    /// adds the learned blocking/sag residual on top of a parametric physical tube model
    /// (`y_out = y_physical + residual_scale * wavenet(x_in, gain)`), preserving 100% of
    /// interactive front-panel physical controls while closing high-gain phase/sag residuals.
    #[inline]
    pub fn process_sample_residual(
        &mut self,
        x_in: f32,
        y_physical: f32,
        gain: f32,
        residual_mix: f32,
    ) -> f32 {
        y_physical + residual_mix * self.process_sample(x_in, gain)
    }

    pub fn process_block_residual(
        &mut self,
        x_in: &[f32],
        y_physical: &[f32],
        gain: f32,
        residual_mix: f32,
        y_out: &mut [f32],
    ) {
        let _guard = DenormalGuard::new();
        let n = x_in.len().min(y_physical.len()).min(y_out.len());
        for i in 0..n {
            y_out[i] = self.process_sample_residual(x_in[i], y_physical[i], gain, residual_mix);
        }
    }
}
