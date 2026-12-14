//! Zero-Allocation, Zero-`libm` Stereo 6-Band Console / Parametric Biquad EQ (`ConsoleEqEngine`).
//!
//! Models vintage stepped inductor consoles (e.g. classic British 80-series), modern continuous
//! parametric channel strips (88-series), and mastering EQs using Direct Form II Transposed
//! Audio EQ Cookbook (RBJ) biquads with coefficient caching and optional 1st-order ADAA
//! output transformer saturation:
//!
//! - Up to `CONSOLE_EQ_MAX_BANDS = 6` bands, each parameterized by `(kind, freq_hz, q, gain_db)`:
//!   - `0` = Off / Bypass
//!   - `1` = Low Shelf
//!   - `2` = Peaking Bell
//!   - `3` = High Shelf
//!   - `4` = 2-Pole High-Pass Filter (HPF)
//!   - `5` = 2-Pole Low-Pass Filter (LPF)
//! - Flat parameter layout (`CONSOLE_EQ_PARAMS_LEN = 26`):
//!   `[b0_kind, b0_freq, b0_q, b0_gain, ..., b5_kind, b5_freq, b5_q, b5_gain, output_gain_db, sat_rail]`

use crate::simd_ops::{
    adaa_soft_sat_sample, dot_f32, eval_tapered_knob, fast_cos_2pi, fast_exp, fast_sin_2pi,
    DenormalGuard,
};

pub const CONSOLE_EQ_MAX_BANDS: usize = 6;
pub const CONSOLE_EQ_PARAMS_LEN: usize = CONSOLE_EQ_MAX_BANDS * 4 + 2; // 26
pub const CONSOLE_EQ_DRY_FIR_LEN: usize = 64;

/// Re-exported zero-`libm` nonlinear knob taper helper: `sign(u) * |u|^taper_exp * max_db`.
#[inline(always)]
pub fn eval_console_eq_taper_db(norm_u: f32, max_db: f32, taper_exp: f32) -> f32 {
    eval_tapered_knob(norm_u, max_db, taper_exp)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EqBandParams {
    pub kind: u8,     // 0=off, 1=low_shelf, 2=bell, 3=high_shelf, 4=hpf, 5=lpf
    pub freq_hz: f32, // 20.0 .. 20_000.0
    pub q: f32,       // 0.2 .. 18.0
    pub gain_db: f32, // -24.0 .. +24.0
}

impl Default for EqBandParams {
    fn default() -> Self {
        Self {
            kind: 0,
            freq_hz: 1_000.0,
            q: 0.707,
            gain_db: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConsoleEqParams {
    pub bands: [EqBandParams; CONSOLE_EQ_MAX_BANDS],
    pub output_gain_db: f32, // [24]: -24.0 .. +24.0
    pub sat_rail: f32,       // [25]: >= 20.0 = clean linear, < 20.0 = ADAA transformer sat
}

impl Default for ConsoleEqParams {
    fn default() -> Self {
        Self {
            bands: [EqBandParams::default(); CONSOLE_EQ_MAX_BANDS],
            output_gain_db: 0.0,
            sat_rail: 100.0,
        }
    }
}

impl ConsoleEqParams {
    pub fn from_slice_26(p: &[f32]) -> Self {
        if p.len() < CONSOLE_EQ_PARAMS_LEN {
            return Self::default();
        }
        let mut bands = [EqBandParams::default(); CONSOLE_EQ_MAX_BANDS];
        for (b, slot) in bands.iter_mut().enumerate() {
            let off = b * 4;
            slot.kind = (p[off].round().clamp(0.0, 5.0)) as u8;
            slot.freq_hz = p[off + 1];
            slot.q = p[off + 2];
            slot.gain_db = p[off + 3];
        }
        Self {
            bands,
            output_gain_db: p[24],
            sat_rail: p[25],
        }
    }
}

#[derive(Clone, Copy, Default)]
struct BiquadCoeffs {
    active: bool,
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
}

impl BiquadCoeffs {
    #[inline]
    fn identity() -> Self {
        Self {
            active: false,
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
        }
    }

    #[inline]
    fn from_band(b: EqBandParams, sr: f32) -> Self {
        if b.kind == 0 {
            return Self::identity();
        }
        // Skip near-0 dB shelf/bell bands cleanly
        if (b.kind == 1 || b.kind == 2 || b.kind == 3) && b.gain_db.abs() < 1e-4 {
            return Self::identity();
        }
        let sr_safe = sr.max(8_000.0);
        let fc = b.freq_hz.clamp(18.0, sr_safe * 0.46);
        let q = b.q.clamp(0.18, 24.0);
        let g_db = b.gain_db.clamp(-24.0, 24.0);
        let norm_f = fc / sr_safe; // w0 / (2*pi)
        let sin_w = fast_sin_2pi(norm_f);
        let cos_w = fast_cos_2pi(norm_f);
        let alpha = sin_w / (2.0 * q);
        const LN10_OVER_40: f32 = std::f32::consts::LN_10 / 40.0_f32;
        let a_amp = fast_exp(g_db * LN10_OVER_40); // 10^(gain_db / 40)

        let (b0, b1, b2, a0, a1, a2) = match b.kind {
            1 => {
                // Low Shelf
                let sqrt_a = a_amp.sqrt();
                let beta = 2.0 * sqrt_a * alpha;
                let ap1 = a_amp + 1.0;
                let am1 = a_amp - 1.0;
                (
                    a_amp * (ap1 - am1 * cos_w + beta),
                    2.0 * a_amp * (am1 - ap1 * cos_w),
                    a_amp * (ap1 - am1 * cos_w - beta),
                    ap1 + am1 * cos_w + beta,
                    -2.0 * (am1 + ap1 * cos_w),
                    ap1 + am1 * cos_w - beta,
                )
            }
            2 => {
                // Peaking Bell
                let inv_a = 1.0 / a_amp.max(1e-6);
                (
                    1.0 + alpha * a_amp,
                    -2.0 * cos_w,
                    1.0 - alpha * a_amp,
                    1.0 + alpha * inv_a,
                    -2.0 * cos_w,
                    1.0 - alpha * inv_a,
                )
            }
            3 => {
                // High Shelf
                let sqrt_a = a_amp.sqrt();
                let beta = 2.0 * sqrt_a * alpha;
                let ap1 = a_amp + 1.0;
                let am1 = a_amp - 1.0;
                (
                    a_amp * (ap1 + am1 * cos_w + beta),
                    -2.0 * a_amp * (am1 + ap1 * cos_w),
                    a_amp * (ap1 + am1 * cos_w - beta),
                    ap1 - am1 * cos_w + beta,
                    2.0 * (am1 - ap1 * cos_w),
                    ap1 - am1 * cos_w - beta,
                )
            }
            4 => {
                // 2-Pole HPF
                let one_p = 1.0 + cos_w;
                (
                    0.5 * one_p,
                    -one_p,
                    0.5 * one_p,
                    1.0 + alpha,
                    -2.0 * cos_w,
                    1.0 - alpha,
                )
            }
            5 => {
                // 2-Pole LPF
                let one_m = 1.0 - cos_w;
                (
                    0.5 * one_m,
                    one_m,
                    0.5 * one_m,
                    1.0 + alpha,
                    -2.0 * cos_w,
                    1.0 - alpha,
                )
            }
            _ => return Self::identity(),
        };

        let inv_a0 = 1.0 / a0.max(1e-9);
        Self {
            active: true,
            b0: b0 * inv_a0,
            b1: b1 * inv_a0,
            b2: b2 * inv_a0,
            a1: a1 * inv_a0,
            a2: a2 * inv_a0,
        }
    }
}

#[derive(Clone, Copy)]
pub struct ConsoleEqEngine {
    pub sr: f32,
    pub params: ConsoleEqParams,
    pub dry_fir_enabled: bool,
    pub dry_fir_l: [f32; CONSOLE_EQ_DRY_FIR_LEN],
    pub dry_fir_r: [f32; CONSOLE_EQ_DRY_FIR_LEN],
    cached_params: ConsoleEqParams,
    cached_sr: f32,
    coeffs: [BiquadCoeffs; CONSOLE_EQ_MAX_BANDS],
    out_gain_lin: f32,
    z1_l: [f32; CONSOLE_EQ_MAX_BANDS],
    z2_l: [f32; CONSOLE_EQ_MAX_BANDS],
    z1_r: [f32; CONSOLE_EQ_MAX_BANDS],
    z2_r: [f32; CONSOLE_EQ_MAX_BANDS],
    dry_hist_l: [f32; CONSOLE_EQ_DRY_FIR_LEN * 2],
    dry_hist_r: [f32; CONSOLE_EQ_DRY_FIR_LEN * 2],
    dry_hist_wp: usize,
    adaa_l: f32,
    adaa_r: f32,
}

impl ConsoleEqEngine {
    pub fn new(sr: f32) -> Self {
        let mut fir_id = [0.0_f32; CONSOLE_EQ_DRY_FIR_LEN];
        fir_id[0] = 1.0;
        let mut eng = Self {
            sr,
            params: ConsoleEqParams::default(),
            dry_fir_enabled: false,
            dry_fir_l: fir_id,
            dry_fir_r: fir_id,
            cached_params: ConsoleEqParams::default(),
            cached_sr: 0.0,
            coeffs: [BiquadCoeffs::identity(); CONSOLE_EQ_MAX_BANDS],
            out_gain_lin: 1.0,
            z1_l: [0.0; CONSOLE_EQ_MAX_BANDS],
            z2_l: [0.0; CONSOLE_EQ_MAX_BANDS],
            z1_r: [0.0; CONSOLE_EQ_MAX_BANDS],
            z2_r: [0.0; CONSOLE_EQ_MAX_BANDS],
            dry_hist_l: [0.0; CONSOLE_EQ_DRY_FIR_LEN * 2],
            dry_hist_r: [0.0; CONSOLE_EQ_DRY_FIR_LEN * 2],
            dry_hist_wp: 0,
            adaa_l: 0.0,
            adaa_r: 0.0,
        };
        eng.sync_coeffs();
        eng
    }

    pub fn reset(&mut self) {
        self.z1_l = [0.0; CONSOLE_EQ_MAX_BANDS];
        self.z2_l = [0.0; CONSOLE_EQ_MAX_BANDS];
        self.z1_r = [0.0; CONSOLE_EQ_MAX_BANDS];
        self.z2_r = [0.0; CONSOLE_EQ_MAX_BANDS];
        self.dry_hist_l = [0.0; CONSOLE_EQ_DRY_FIR_LEN * 2];
        self.dry_hist_r = [0.0; CONSOLE_EQ_DRY_FIR_LEN * 2];
        self.dry_hist_wp = 0;
        self.adaa_l = 0.0;
        self.adaa_r = 0.0;
    }

    #[inline]
    fn sync_coeffs(&mut self) {
        if self.params == self.cached_params && (self.sr - self.cached_sr).abs() < 1e-3 {
            return;
        }
        const LN10_OVER_20: f32 = std::f32::consts::LN_10 / 20.0_f32;
        for b in 0..CONSOLE_EQ_MAX_BANDS {
            self.coeffs[b] = BiquadCoeffs::from_band(self.params.bands[b], self.sr);
        }
        self.out_gain_lin = fast_exp(self.params.output_gain_db.clamp(-24.0, 24.0) * LN10_OVER_20);
        self.cached_params = self.params;
        self.cached_sr = self.sr;
    }

    #[inline(always)]
    pub fn process_sample(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        self.sync_coeffs();
        let (mut xl, mut xr) = if self.dry_fir_enabled {
            self.dry_hist_wp =
                (self.dry_hist_wp + CONSOLE_EQ_DRY_FIR_LEN - 1) & (CONSOLE_EQ_DRY_FIR_LEN - 1);
            self.dry_hist_l[self.dry_hist_wp] = in_l;
            self.dry_hist_l[self.dry_hist_wp + CONSOLE_EQ_DRY_FIR_LEN] = in_l;
            self.dry_hist_r[self.dry_hist_wp] = in_r;
            self.dry_hist_r[self.dry_hist_wp + CONSOLE_EQ_DRY_FIR_LEN] = in_r;
            (
                dot_f32(
                    &self.dry_hist_l[self.dry_hist_wp..self.dry_hist_wp + CONSOLE_EQ_DRY_FIR_LEN],
                    &self.dry_fir_l,
                ),
                dot_f32(
                    &self.dry_hist_r[self.dry_hist_wp..self.dry_hist_wp + CONSOLE_EQ_DRY_FIR_LEN],
                    &self.dry_fir_r,
                ),
            )
        } else {
            (in_l, in_r)
        };

        for b in 0..CONSOLE_EQ_MAX_BANDS {
            let c = self.coeffs[b];
            if !c.active {
                continue;
            }
            let yl = c.b0 * xl + self.z1_l[b];
            self.z1_l[b] = c.b1 * xl - c.a1 * yl + self.z2_l[b];
            self.z2_l[b] = c.b2 * xl - c.a2 * yl;
            xl = yl;

            let yr = c.b0 * xr + self.z1_r[b];
            self.z1_r[b] = c.b1 * xr - c.a1 * yr + self.z2_r[b];
            self.z2_r[b] = c.b2 * xr - c.a2 * yr;
            xr = yr;
        }

        xl *= self.out_gain_lin;
        xr *= self.out_gain_lin;

        let rail = self.params.sat_rail;
        if rail < 20.0 && rail > 1e-4 {
            xl = adaa_soft_sat_sample(xl, &mut self.adaa_l, rail, rail);
            xr = adaa_soft_sat_sample(xr, &mut self.adaa_r, rail, rail);
        }
        (xl, xr)
    }

    pub fn process_block(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        let _guard = DenormalGuard::new();
        self.sync_coeffs();
        let n = in_l.len().min(in_r.len()).min(out_l.len()).min(out_r.len());
        for i in 0..n {
            let (l, r) = self.process_sample(in_l[i], in_r[i]);
            out_l[i] = l;
            out_r[i] = r;
        }
    }
}
