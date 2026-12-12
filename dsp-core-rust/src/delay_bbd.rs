//! Hybrid Parametric + Zero-Slope + NE570 Compander Analog BBD & Studio Digital Delay Engine (`DelayBbdEngine`).
//!
//! Captures both clean digital delays (with echo hardness/tone loop filters) and dark analog
//! Bucket-Brigade Device (BBD) delays using:
//! - Branchless 4-point Hermite fractional delay line (`read_hermite_4pt`, pre-allocated in `new()`).
//! - Optional **C^1-continuous dual-tap crossfade** on live delay-time changes (eliminates clicks
//!   and zipper noise during DAW automation while staying bit-exact when delay time is stationary).
//! - Exact **Extra Loop Delay Offset** (`loop_extra_delay`, e.g., 24-33 samples between R1 & R2).
//! - `128`-tap SIMD-accelerated Base Wet / Anti-Alias Reconstruction FIR (`wet_base_fir`).
//! - `128`-tap SIMD-accelerated Feedback / Hardness / Clock-Aperture Loop FIR (`loop_fir`).
//! - Optional **NE570 `2:1` Compressor -> 1st-Order ADAA BBD Bucket Rail -> `1:2` Expander**
//!   loop-stable compander (`bbd_compander_enabled`, `v1.2+`) AND/OR **30-Channel Zero-Slope
//!   BBD Bucket-Rail Saturation Core** (`bbd_sat_enabled`).

use crate::amp_core::soft_sat_sample;
use crate::simd_ops::{adaa_soft_sat_sample, dot_f32, fast_exp, fast_powf_pos, read_hermite_4pt};
use std::f32::consts::PI;

pub const DELAY_FIR_LEN: usize = 128;
pub const BBD_SAT_BRANCHES: usize = 6;
pub const BBD_SAT_CHANNELS: usize = 30; // 6 branches x 5 dilations [0, 1, 2, 4, 8]
const BBD_RING_LEN: usize = 16;

const BBD_BRANCH_RATIOS: [(f32, f32); BBD_SAT_BRANCHES] = [
    (0.55, 0.55),
    (0.85, 0.85),
    (1.35, 1.35),
    (0.75, 1.25),
    (2.20, 2.20),
    (4.00, 4.00),
];

/// Loop-stable unity-steady-state NE570-style BBD compander + 1st-order ADAA bucket-rail parameters.
#[derive(Clone, Copy, Debug)]
pub struct BbdCompanderParams {
    pub v_ref: f32,     // Unity-gain reference envelope (compressor & expander match here)
    pub env_floor: f32, // Envelope floor preventing division-by-zero on silence
    pub comp_pow: f32,  // 0.5 = classic 2:1 compressor
    pub exp_pow: f32,   // 0.5 = classic 1:2 expander
    pub rail_cp: f32,   // Positive BBD bucket rail for 1st-order ADAA saturator
    pub rail_cn: f32,   // Negative BBD bucket rail for 1st-order ADAA saturator
    pub atk_ms: f32,    // Detector attack time (ms)
    pub rel_ms: f32,    // Detector release time (ms)
}

impl Default for BbdCompanderParams {
    fn default() -> Self {
        Self {
            v_ref: 0.25,
            env_floor: 1.0e-4,
            comp_pow: 0.50,
            exp_pow: 0.50,
            rail_cp: 0.32,
            rail_cn: 0.30,
            atk_ms: 4.0,
            rel_ms: 45.0,
        }
    }
}

/// Zero-allocation Analog BBD & Digital Delay Engine.
pub struct DelayBbdEngine {
    pub active: bool,
    pub sr: f32,
    pub delay_samples: f32,
    pub loop_extra_delay: usize,
    pub feedback_gain: f32,
    pub dry_gain: f32,
    pub wet_gain: f32,

    /// Optional C^1-continuous dual-tap crossfade on live `delay_samples` updates (`v1.2+`).
    pub delay_xfade_enabled: bool,
    pub delay_xfade_len: usize,

    /// Optional NE570 2:1 compressor -> 1st-order ADAA BBD rail -> 1:2 expander (`v1.2+`).
    pub bbd_compander_enabled: bool,
    pub bbd_compander: BbdCompanderParams,

    /// Optional 30-channel zero-slope polynomial/soft-sat BBD residual core.
    pub bbd_sat_enabled: bool,
    pub bbd_cp0: f32,
    pub bbd_cn0: f32,
    pub bbd_knee: f32,
    pub bbd_weights: [f32; BBD_SAT_CHANNELS],

    pub wet_base_fir: [f32; DELAY_FIR_LEN],
    pub loop_fir: [f32; DELAY_FIR_LEN],

    buf: Vec<f32>,
    buf_mask: usize,
    write_pos: usize,

    wet_hist: [f32; DELAY_FIR_LEN * 2],
    wet_wp: usize,
    loop_hist: [f32; DELAY_FIR_LEN * 2],
    loop_wp: usize,

    sat_ring: [[f32; BBD_RING_LEN]; BBD_SAT_BRANCHES],
    sat_wp: usize,
    prev_fb: f32,

    // NE570 compander & ADAA state
    env_comp: f32,
    env_exp: f32,
    adaa_prev: f32,
    c_comp_sr: f32,
    c_comp_atk: f32,
    c_comp_rel: f32,
    a_comp_atk: f32,
    a_comp_rel: f32,

    // Dual-tap C^1 crossfade state
    cur_delay: f32,
    old_delay: f32,
    xfade_pos: usize,
    xfade_total: usize,
}

impl DelayBbdEngine {
    /// Pre-allocates a power-of-two delay buffer holding at least `max_delay_ms` at `sr`.
    pub fn new(sr: f32, max_delay_ms: f32) -> Self {
        let min_samples = ((sr * max_delay_ms / 1000.0).ceil() as usize).max(2048);
        let cap = min_samples.next_power_of_two();
        let init_delay = (0.25 * sr).min((cap - 64) as f32);

        let mut wet_base_fir = [0.0_f32; DELAY_FIR_LEN];
        wet_base_fir[0] = 1.0;
        let mut loop_fir = [0.0_f32; DELAY_FIR_LEN];
        loop_fir[0] = 1.0;

        let mut eng = Self {
            active: true,
            sr,
            delay_samples: init_delay,
            loop_extra_delay: 0,
            feedback_gain: 0.35,
            dry_gain: 1.0,
            wet_gain: 0.5,
            delay_xfade_enabled: false,
            delay_xfade_len: 64,
            bbd_compander_enabled: false,
            bbd_compander: BbdCompanderParams::default(),
            bbd_sat_enabled: false,
            bbd_cp0: 0.268,
            bbd_cn0: 0.268,
            bbd_knee: 2.2,
            bbd_weights: [0.0; BBD_SAT_CHANNELS],
            wet_base_fir,
            loop_fir,
            buf: vec![0.0_f32; cap],
            buf_mask: cap - 1,
            write_pos: 0,
            wet_hist: [0.0; DELAY_FIR_LEN * 2],
            wet_wp: 0,
            loop_hist: [0.0; DELAY_FIR_LEN * 2],
            loop_wp: 0,
            sat_ring: [[0.0; BBD_RING_LEN]; BBD_SAT_BRANCHES],
            sat_wp: 0,
            prev_fb: 0.0,
            env_comp: 0.0,
            env_exp: 0.0,
            adaa_prev: 0.0,
            c_comp_sr: -1.0,
            c_comp_atk: -1.0,
            c_comp_rel: -1.0,
            a_comp_atk: 0.0,
            a_comp_rel: 0.0,
            cur_delay: init_delay,
            old_delay: init_delay,
            xfade_pos: 0,
            xfade_total: 0,
        };
        eng.sync_compander_coeffs();
        eng
    }

    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write_pos = 0;
        self.wet_hist = [0.0; DELAY_FIR_LEN * 2];
        self.wet_wp = 0;
        self.loop_hist = [0.0; DELAY_FIR_LEN * 2];
        self.loop_wp = 0;
        self.sat_ring = [[0.0; BBD_RING_LEN]; BBD_SAT_BRANCHES];
        self.sat_wp = 0;
        self.prev_fb = 0.0;
        self.env_comp = 0.0;
        self.env_exp = 0.0;
        self.adaa_prev = 0.0;
        self.cur_delay = self.delay_samples;
        self.old_delay = self.delay_samples;
        self.xfade_pos = 0;
        self.xfade_total = 0;
    }

    #[inline(always)]
    fn sync_compander_coeffs(&mut self) {
        let sr = self.sr.max(8_000.0);
        let p = &self.bbd_compander;
        if self.c_comp_sr == sr && self.c_comp_atk == p.atk_ms && self.c_comp_rel == p.rel_ms {
            return;
        }
        self.c_comp_sr = sr;
        self.c_comp_atk = p.atk_ms;
        self.c_comp_rel = p.rel_ms;
        self.a_comp_atk = 1.0 - fast_exp(-1.0 / ((p.atk_ms.max(0.2) * 0.001) * sr));
        self.a_comp_rel = 1.0 - fast_exp(-1.0 / ((p.rel_ms.max(1.0) * 0.001) * sr));
    }

    #[inline(always)]
    fn read_tap_smooth(&mut self, offset: f32) -> f32 {
        let max_d = (self.buf.len() - 4) as f32;
        if !self.delay_xfade_enabled {
            let d = (self.delay_samples + offset).clamp(1.0, max_d);
            return read_hermite_4pt(&self.buf, self.write_pos, d);
        }
        if self.xfade_total > 0 && self.xfade_pos < self.xfade_total {
            let t = (self.xfade_pos as f32) / (self.xfade_total as f32);
            let w_new = 0.5_f32 - 0.5_f32 * (PI * t).cos();
            let d_old = (self.old_delay + offset).clamp(1.0, max_d);
            let d_new = (self.cur_delay + offset).clamp(1.0, max_d);
            let s_old = read_hermite_4pt(&self.buf, self.write_pos, d_old);
            let s_new = read_hermite_4pt(&self.buf, self.write_pos, d_new);
            (1.0 - w_new) * s_old + w_new * s_new
        } else {
            let d = (self.cur_delay + offset).clamp(1.0, max_d);
            read_hermite_4pt(&self.buf, self.write_pos, d)
        }
    }

    #[inline(always)]
    fn apply_bbd_compander(&mut self, u: f32) -> f32 {
        if !self.bbd_compander_enabled {
            return u;
        }
        self.sync_compander_coeffs();
        let p = self.bbd_compander;
        let floor = p.env_floor.max(1e-6);
        let v_ref = p.v_ref.max(floor);

        let rect_c = u.abs();
        let ac = if rect_c > self.env_comp {
            self.a_comp_atk
        } else {
            self.a_comp_rel
        };
        self.env_comp += ac * (rect_c - self.env_comp);
        let g_comp = fast_powf_pos(v_ref / self.env_comp.max(floor), p.comp_pow);
        let u_comp = u * g_comp;

        let u_sat = adaa_soft_sat_sample(u_comp, &mut self.adaa_prev, p.rail_cp, p.rail_cn);

        let rect_e = u_sat.abs();
        let ae = if rect_e > self.env_exp {
            self.a_comp_atk
        } else {
            self.a_comp_rel
        };
        self.env_exp += ae * (rect_e - self.env_exp);
        let g_exp = fast_powf_pos(self.env_exp.max(floor) / v_ref, p.exp_pow);
        (u_sat * g_exp).clamp(-4.0, 4.0)
    }

    #[inline(always)]
    fn apply_bbd_sat(&mut self, u: f32) -> f32 {
        if !self.bbd_sat_enabled {
            return u;
        }
        let inv_k = 1.0_f32 / self.bbd_knee;
        let sat0 = soft_sat_sample(u, self.bbd_cp0, self.bbd_cn0, self.bbd_knee, inv_k);
        let wp = self.sat_wp;
        let i0 = wp;
        let i1 = (wp + BBD_RING_LEN - 1) & (BBD_RING_LEN - 1);
        let i2 = (wp + BBD_RING_LEN - 2) & (BBD_RING_LEN - 1);
        let i4 = (wp + BBD_RING_LEN - 4) & (BBD_RING_LEN - 1);
        let i8 = (wp + BBD_RING_LEN - 8) & (BBD_RING_LEN - 1);

        let mut res = 0.0_f32;
        for (b, &(a, c)) in BBD_BRANCH_RATIOS.iter().enumerate() {
            let rb =
                soft_sat_sample(u, self.bbd_cp0 * a, self.bbd_cn0 * c, self.bbd_knee, inv_k) - sat0;
            self.sat_ring[b][wp] = rb;
            let base = b * 5;
            res += self.bbd_weights[base] * self.sat_ring[b][i0]
                + self.bbd_weights[base + 1] * self.sat_ring[b][i1]
                + self.bbd_weights[base + 2] * self.sat_ring[b][i2]
                + self.bbd_weights[base + 3] * self.sat_ring[b][i4]
                + self.bbd_weights[base + 4] * self.sat_ring[b][i8];
        }
        self.sat_wp = (wp + 1) & (BBD_RING_LEN - 1);
        sat0 + res
    }

    /// Processes a single mono sample with zero heap allocations.
    #[inline(always)]
    pub fn process_sample(&mut self, x_in: f32) -> f32 {
        if !self.active {
            return x_in;
        }

        // Trigger C^1 crossfade if delay_samples moved while xfade mode is active
        if self.delay_xfade_enabled {
            if self.xfade_total == 0 && (self.delay_samples - self.cur_delay).abs() > 1e-3 {
                self.old_delay = self.cur_delay;
                self.cur_delay = self.delay_samples;
                self.xfade_pos = 0;
                self.xfade_total = self.delay_xfade_len.max(8);
            }
        } else {
            self.cur_delay = self.delay_samples;
            self.old_delay = self.delay_samples;
            self.xfade_total = 0;
        }

        // Write input + previous feedback through optional NE570 compander/ADAA & 30-ch BBD sat
        let u_loop = x_in + self.prev_fb;
        let u_comp = self.apply_bbd_compander(u_loop);
        let drive_in = self.apply_bbd_sat(u_comp);
        let wp = self.write_pos;
        self.buf[wp] = drive_in;

        // Read primary echo tap (R1) + optional extra-offset feedback tap (R2+)
        // Subtract 1 sample from `loop_extra_delay` to account for the 1-sample `prev_fb` causal latch.
        let tap_r1 = self.read_tap_smooth(0.0);
        let tap_fb = if self.loop_extra_delay <= 1 {
            tap_r1
        } else {
            self.read_tap_smooth((self.loop_extra_delay - 1) as f32)
        };
        self.write_pos = (wp + 1) & self.buf_mask;

        if self.xfade_total > 0 {
            self.xfade_pos += 1;
            if self.xfade_pos >= self.xfade_total {
                self.xfade_total = 0;
                self.xfade_pos = 0;
                self.old_delay = self.cur_delay;
            }
        }

        // 1. Base wet reconstruction filter (SIMD)
        let ww = (self.wet_wp + DELAY_FIR_LEN - 1) & (DELAY_FIR_LEN - 1);
        self.wet_wp = ww;
        self.wet_hist[ww] = tap_r1;
        self.wet_hist[ww + DELAY_FIR_LEN] = tap_r1;
        let wet_out = dot_f32(&self.wet_hist[ww..ww + DELAY_FIR_LEN], &self.wet_base_fir);

        // 2. Echo hardness / BBD clock-aperture feedback filter (SIMD)
        let lw = (self.loop_wp + DELAY_FIR_LEN - 1) & (DELAY_FIR_LEN - 1);
        self.loop_wp = lw;
        self.loop_hist[lw] = tap_fb;
        self.loop_hist[lw + DELAY_FIR_LEN] = tap_fb;
        let fb_filt = dot_f32(&self.loop_hist[lw..lw + DELAY_FIR_LEN], &self.loop_fir);
        self.prev_fb = (fb_filt * self.feedback_gain).clamp(-4.0, 4.0);

        self.dry_gain * x_in + self.wet_gain * wet_out
    }
}
