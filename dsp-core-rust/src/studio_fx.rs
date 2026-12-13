//! Clean-Room Pure-Rust Studio, Modulation, Algorithmic Reverb, Tape & Fuzz Engines (`v2.1`).
//!
//! All six engines are 100% zero-allocation and zero-`libm` inside `process_sample()` /
//! `process_block()` and expose bit-exact C ABI evaluators for 50–100× faster black-box profiling:
//!
//! 1. [`ChorusFlangerEngine`]: True-stereo multi-voice (`1..=4`) BBD/tape chorus, ensemble &
//!    bipolar-feedback flanger with 2nd-harmonic LFO skew, BBD dark LPF, and 1st-order ADAA rail.
//! 2. [`PhaserEngine`]: True-stereo `2..=12`-stage staggered TPT allpass analog phaser & asymmetric
//!    Uni-Vibe (`stage_stagger`, `bulb_skew`, bipolar feedback, internal OTA `fast_tanh`).
//! 3. [`ModulatedFdnReverbEngine`]: True-stereo algorithmic reverb with pre-delay, 4-stage stereo
//!    allpass diffusion, `8×8` lossless Householder FDN, exact Schroeder 2-band `T60_low / T60_high`
//!    damping shelves, and quadrature LFO tail modulation.
//! 4. [`ProgramDynamicsEngine`]: Feed-forward OR classic feedback (1176/LA-2A/Vari-Mu) stereo
//!    compressor & true-peak lookahead limiter with 2-stage program-dependent release soak memory,
//!    sidechain HPF, continuous stereo link, parallel mix, and ADAA transformer saturation.
//! 5. [`TapeMachineEngine`]: Dynamic Jiles–Atherton magnetic hysteresis core, complementary
//!    high-frequency self-erasure saturation, IPS head-bump ZDF resonator, and wow/flutter FM.
//! 6. [`FuzzRectifierEngine`]: Bias-starve sputter/gating germanium/silicon fuzz (`g'(0) = 0`
//!    dead-zone gate), analog octave-up full-wave rectifier blend, pickup LPF, and asymmetric ADAA.

use crate::simd_ops::{
    adaa_soft_sat_sample, adaa_tanh_sample, dot_f32, fast_exp, fast_log2_pos, fast_powf_pos,
    fast_sin_2pi, fast_tan_svf, fast_tanh, read_hermite_4pt, DenormalGuard,
};
use std::f32::consts::PI;

// ============================================================================
// 1. BBD / Tape Chorus, Ensemble & Flanger (`ChorusFlangerEngine`)
// ============================================================================

const CHORUS_BUF_LEN: usize = 4096;
pub const MAX_CHORUS_VOICES: usize = 4;
pub const CHORUS_PARAMS_LEN: usize = 11;
pub const CHORUS_PARAMS_V2_LEN: usize = 14;

#[derive(Clone, Copy, Debug)]
pub struct ChorusFlangerParams {
    pub base_delay_samples: f32,  // [0]: 4.0 .. 2400.0
    pub depth_samples: f32,       // [1]: 0.0 .. 600.0
    pub lfo_rate_hz: f32,         // [2]: 0.02 .. 15.0
    pub lfo_harm2: f32,           // [3]: -0.40 .. +0.40 (LFO waveform asymmetry/saw skew)
    pub stereo_phase_offset: f32, // [4]: 0.0 .. 1.0 (0.5 = 180 deg Boss CE-1/Juno stereo)
    pub feedback: f32,            // [5]: -0.95 .. +0.95
    pub wet_lpf_hz: f32,          // [6]: 500.0 .. 22000.0
    pub sat_rail: f32,            // [7]: >= 20.0 = linear, < 20.0 = 1st-order ADAA BBD rail
    pub dry_gain: f32,            // [8]: 0.0 .. 2.5
    pub wet_gain: f32,            // [9]: -2.5 .. +2.5
    pub voices: usize,            // [10]: 1 ..= 4
    pub wet_hpf_hz: f32,          // [11]: <= 15.0 = bypass, > 15.0 = 2-pole Butterworth TPT SVF HPF
    pub lfo_tri_mix: f32,         // [12]: 0.0 = sine (+ harm2), 1.0 = symmetric analog triangle LFO
    pub ensemble_width: f32, // [13]: 0.0 = v1 dual-line; != 0.0 = full-cycle stereo-panned ensemble (sign = LRC vs LCR, |w| = M/S width)
}

impl Default for ChorusFlangerParams {
    fn default() -> Self {
        Self {
            base_delay_samples: 360.0,
            depth_samples: 72.0,
            lfo_rate_hz: 0.85,
            lfo_harm2: 0.0,
            stereo_phase_offset: 0.5,
            feedback: 0.0,
            wet_lpf_hz: 9_500.0,
            sat_rail: 100.0,
            dry_gain: 0.75,
            wet_gain: 0.65,
            voices: 1,
            wet_hpf_hz: 0.0,
            lfo_tri_mix: 0.0,
            ensemble_width: 0.0,
        }
    }
}

impl ChorusFlangerParams {
    pub fn from_slice_11(p: &[f32]) -> Self {
        if p.len() < CHORUS_PARAMS_LEN {
            return Self::default();
        }
        Self {
            base_delay_samples: p[0],
            depth_samples: p[1],
            lfo_rate_hz: p[2],
            lfo_harm2: p[3],
            stereo_phase_offset: p[4],
            feedback: p[5],
            wet_lpf_hz: p[6],
            sat_rail: p[7],
            dry_gain: p[8],
            wet_gain: p[9],
            voices: (p[10].round().clamp(1.0, MAX_CHORUS_VOICES as f32)) as usize,
            wet_hpf_hz: 0.0,
            lfo_tri_mix: 0.0,
            ensemble_width: 0.0,
        }
    }

    pub fn from_slice_14(p: &[f32]) -> Self {
        if p.len() < CHORUS_PARAMS_V2_LEN {
            return Self::from_slice_11(p);
        }
        let mut out = Self::from_slice_11(p);
        out.wet_hpf_hz = p[11];
        out.lfo_tri_mix = p[12];
        out.ensemble_width = p[13];
        out
    }
}

#[inline(always)]
fn chorus_ensemble_pan_gains(nv: usize, v: usize, positive_lrc: bool) -> (f32, f32) {
    const SQRT_HALF: f32 = std::f32::consts::FRAC_1_SQRT_2;
    const COS_30: f32 = 0.866_025_4_f32;
    match nv {
        2 => {
            if v == 0 {
                (1.0, 0.0)
            } else {
                (0.0, 1.0)
            }
        }
        3 => {
            if positive_lrc {
                match v {
                    0 => (1.0, 0.0),
                    1 => (0.0, 1.0),
                    _ => (SQRT_HALF, SQRT_HALF),
                }
            } else {
                match v {
                    0 => (1.0, 0.0),
                    1 => (SQRT_HALF, SQRT_HALF),
                    _ => (0.0, 1.0),
                }
            }
        }
        _ => {
            if positive_lrc {
                match v {
                    0 => (1.0, 0.0),
                    1 => (0.0, 1.0),
                    2 => (COS_30, 0.5),
                    _ => (0.5, COS_30),
                }
            } else {
                match v {
                    0 => (1.0, 0.0),
                    1 => (COS_30, 0.5),
                    2 => (0.5, COS_30),
                    _ => (0.0, 1.0),
                }
            }
        }
    }
}

pub struct ChorusFlangerEngine {
    pub sr: f32,
    pub params: ChorusFlangerParams,
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    wp: usize,
    lfo_phase: f32,
    fb_l: f32,
    fb_r: f32,
    lp_l: f32,
    lp_r: f32,
    hp_ic1_l: f32,
    hp_ic2_l: f32,
    hp_ic1_r: f32,
    hp_ic2_r: f32,
    lp2_ic1_l: f32,
    lp2_ic2_l: f32,
    lp2_ic1_r: f32,
    lp2_ic2_r: f32,
    adaa_l: f32,
    adaa_r: f32,
}

impl ChorusFlangerEngine {
    pub fn new(sr: f32) -> Self {
        Self {
            sr,
            params: ChorusFlangerParams::default(),
            buf_l: vec![0.0_f32; CHORUS_BUF_LEN],
            buf_r: vec![0.0_f32; CHORUS_BUF_LEN],
            wp: 0,
            lfo_phase: 0.0,
            fb_l: 0.0,
            fb_r: 0.0,
            lp_l: 0.0,
            lp_r: 0.0,
            hp_ic1_l: 0.0,
            hp_ic2_l: 0.0,
            hp_ic1_r: 0.0,
            hp_ic2_r: 0.0,
            lp2_ic1_l: 0.0,
            lp2_ic2_l: 0.0,
            lp2_ic1_r: 0.0,
            lp2_ic2_r: 0.0,
            adaa_l: 0.0,
            adaa_r: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.wp = 0;
        self.lfo_phase = 0.0;
        self.fb_l = 0.0;
        self.fb_r = 0.0;
        self.lp_l = 0.0;
        self.lp_r = 0.0;
        self.hp_ic1_l = 0.0;
        self.hp_ic2_l = 0.0;
        self.hp_ic1_r = 0.0;
        self.hp_ic2_r = 0.0;
        self.lp2_ic1_l = 0.0;
        self.lp2_ic2_l = 0.0;
        self.lp2_ic1_r = 0.0;
        self.lp2_ic2_r = 0.0;
        self.adaa_l = 0.0;
        self.adaa_r = 0.0;
    }

    #[inline(always)]
    pub fn set_lfo_phase(&mut self, phase_01: f32) {
        self.lfo_phase = phase_01 - phase_01.floor();
    }

    #[inline(always)]
    fn eval_lfo_mod(phase: f32, h2: f32, tri_mix: f32) -> f32 {
        let sin_w = fast_sin_2pi(phase) + h2 * fast_sin_2pi(2.0 * phase);
        if tri_mix <= 1.0e-5 {
            return sin_w;
        }
        let pw = phase - phase.floor();
        let tri = if pw < 0.5_f32 {
            4.0_f32 * pw - 1.0_f32
        } else {
            3.0_f32 - 4.0_f32 * pw
        };
        (1.0_f32 - tri_mix) * sin_w + tri_mix * tri
    }

    #[inline(always)]
    pub fn process_sample(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let sr_safe = self.sr.max(8_000.0);
        let p = self.params;
        let fb = p.feedback.clamp(-0.96, 0.96);
        let nv = p.voices.clamp(1, MAX_CHORUS_VOICES);
        let inv_nv = 1.0_f32 / (nv as f32);
        let use_ensemble = nv >= 2 && p.ensemble_width.abs() > 1.0e-4;
        let tri_mix = p.lfo_tri_mix.clamp(0.0, 1.0);

        let (mut write_l, mut write_r) = if use_ensemble {
            let m_in = 0.5_f32 * (in_l + in_r) + fb * (0.5_f32 * (self.fb_l + self.fb_r));
            (m_in, m_in)
        } else {
            (in_l + fb * self.fb_l, in_r + fb * self.fb_r)
        };
        if p.sat_rail < 20.0 && p.sat_rail > 1e-4 {
            write_l = adaa_soft_sat_sample(write_l, &mut self.adaa_l, p.sat_rail, p.sat_rail);
            write_r = adaa_soft_sat_sample(write_r, &mut self.adaa_r, p.sat_rail, p.sat_rail);
        }

        self.wp = (self.wp + 1) & (CHORUS_BUF_LEN - 1);
        self.buf_l[self.wp] = write_l;
        self.buf_r[self.wp] = write_r;

        let base_d = p.base_delay_samples.clamp(1.0, (CHORUS_BUF_LEN - 8) as f32);
        let depth_d = p.depth_samples.clamp(0.0, (CHORUS_BUF_LEN / 2) as f32);
        let h2 = p.lfo_harm2.clamp(-0.5, 0.5);

        let mut wet_l = 0.0_f32;
        let mut wet_r = 0.0_f32;
        if use_ensemble {
            let pos_lrc = p.ensemble_width > 0.0;
            for v in 0..nv {
                let ph_v = self.lfo_phase + (v as f32) * inv_nv;
                let mod_v = Self::eval_lfo_mod(ph_v, h2, tri_mix);
                let d_v = (base_d + depth_d * mod_v).clamp(1.0, (CHORUS_BUF_LEN - 6) as f32);
                let tap = read_hermite_4pt(&self.buf_l, self.wp, d_v);
                let (gl, gr) = chorus_ensemble_pan_gains(nv, v, pos_lrc);
                wet_l += gl * tap;
                wet_r += gr * tap;
            }
        } else {
            for v in 0..nv {
                let v_off = (v as f32) * (0.5_f32 * inv_nv);
                let ph_l = self.lfo_phase + v_off;
                let ph_r = ph_l + p.stereo_phase_offset;
                let mod_l = Self::eval_lfo_mod(ph_l, h2, tri_mix);
                let mod_r = Self::eval_lfo_mod(ph_r, h2, tri_mix);
                let d_l = (base_d + depth_d * mod_l).clamp(1.0, (CHORUS_BUF_LEN - 6) as f32);
                let d_r = (base_d + depth_d * mod_r).clamp(1.0, (CHORUS_BUF_LEN - 6) as f32);
                wet_l += read_hermite_4pt(&self.buf_l, self.wp, d_l);
                wet_r += read_hermite_4pt(&self.buf_r, self.wp, d_r);
            }
        }
        wet_l *= inv_nv;
        wet_r *= inv_nv;

        // Optional 2-pole Butterworth TPT SVF wet high-pass filter (EQ Low Cut)
        const K_BW: f32 = std::f32::consts::SQRT_2;
        if p.wet_hpf_hz > 15.0 {
            let fc_hp = p.wet_hpf_hz.clamp(15.0, 2_500.0);
            let g_hp = fast_tan_svf(PI * fc_hp / sr_safe);
            let a1 = 1.0_f32 / (1.0_f32 + g_hp * (g_hp + K_BW));
            let a2 = g_hp * a1;
            let a3 = g_hp * a2;

            let v3_l = wet_l - self.hp_ic2_l;
            let v1_l = a1 * self.hp_ic1_l + a2 * v3_l;
            let v2_l = self.hp_ic2_l + a2 * self.hp_ic1_l + a3 * v3_l;
            self.hp_ic1_l = 2.0_f32 * v1_l - self.hp_ic1_l;
            self.hp_ic2_l = 2.0_f32 * v2_l - self.hp_ic2_l;
            wet_l = wet_l - K_BW * v1_l - v2_l;

            let v3_r = wet_r - self.hp_ic2_r;
            let v1_r = a1 * self.hp_ic1_r + a2 * v3_r;
            let v2_r = self.hp_ic2_r + a2 * self.hp_ic1_r + a3 * v3_r;
            self.hp_ic1_r = 2.0_f32 * v1_r - self.hp_ic1_r;
            self.hp_ic2_r = 2.0_f32 * v2_r - self.hp_ic2_r;
            wet_r = wet_r - K_BW * v1_r - v2_r;
        }

        // Wet low-pass filter (2-pole TPT SVF in ensemble studio mode; 1-pole BBD anti-alias in v1 mode)
        if p.wet_lpf_hz < sr_safe * 0.44 {
            if use_ensemble {
                let fc_lp = p.wet_lpf_hz.clamp(150.0, sr_safe * 0.44);
                let g_lp = fast_tan_svf(PI * fc_lp / sr_safe);
                let a1 = 1.0_f32 / (1.0_f32 + g_lp * (g_lp + K_BW));
                let a2 = g_lp * a1;
                let a3 = g_lp * a2;

                let v3_l = wet_l - self.lp2_ic2_l;
                let v1_l = a1 * self.lp2_ic1_l + a2 * v3_l;
                let v2_l = self.lp2_ic2_l + a2 * self.lp2_ic1_l + a3 * v3_l;
                self.lp2_ic1_l = 2.0_f32 * v1_l - self.lp2_ic1_l;
                self.lp2_ic2_l = 2.0_f32 * v2_l - self.lp2_ic2_l;
                wet_l = v2_l;

                let v3_r = wet_r - self.lp2_ic2_r;
                let v1_r = a1 * self.lp2_ic1_r + a2 * v3_r;
                let v2_r = self.lp2_ic2_r + a2 * self.lp2_ic1_r + a3 * v3_r;
                self.lp2_ic1_r = 2.0_f32 * v1_r - self.lp2_ic1_r;
                self.lp2_ic2_r = 2.0_f32 * v2_r - self.lp2_ic2_r;
                wet_r = v2_r;
            } else {
                let a_lp = fast_exp(-2.0 * PI * p.wet_lpf_hz.max(120.0) / sr_safe);
                self.lp_l = a_lp * self.lp_l + (1.0 - a_lp) * wet_l;
                self.lp_r = a_lp * self.lp_r + (1.0 - a_lp) * wet_r;
                wet_l = self.lp_l;
                wet_r = self.lp_r;
            }
        }

        if use_ensemble {
            let width = p.ensemble_width.abs().clamp(0.0, 2.0);
            let mid = 0.5_f32 * (wet_l + wet_r);
            let side = 0.5_f32 * (wet_l - wet_r) * width;
            wet_l = mid + side;
            wet_r = mid - side;
        }

        self.fb_l = wet_l;
        self.fb_r = wet_r;

        self.lfo_phase += p.lfo_rate_hz.max(0.0) / sr_safe;
        if self.lfo_phase >= 1.0 {
            self.lfo_phase -= self.lfo_phase.floor();
        }

        (
            p.dry_gain * in_l + p.wet_gain * wet_l,
            p.dry_gain * in_r + p.wet_gain * wet_r,
        )
    }

    pub fn process_block(
        &mut self,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        let _guard = DenormalGuard::new();
        let n = in_l.len().min(in_r.len()).min(out_l.len()).min(out_r.len());
        for i in 0..n {
            let (l, r) = self.process_sample(in_l[i], in_r[i]);
            out_l[i] = l;
            out_r[i] = r;
        }
    }
}

// ============================================================================
// 2. Multi-Stage Staggered Analog Phaser & Uni-Vibe (`PhaserEngine`)
// ============================================================================

pub const MAX_PHASER_STAGES: usize = 12;
pub const PHASER_PARAMS_LEN: usize = 11;

#[derive(Clone, Copy, Debug)]
pub struct PhaserParams {
    pub stages: usize,            // [0]: 2, 4, 6, 8, 10, 12
    pub f_min_hz: f32,            // [1]: 30.0 .. 3000.0
    pub f_max_hz: f32,            // [2]: 150.0 .. 14000.0
    pub lfo_rate_hz: f32,         // [3]: 0.02 .. 15.0
    pub bulb_skew: f32,           // [4]: -0.60 .. +0.60 (Uni-Vibe incandescent lamp throb skew)
    pub feedback: f32,            // [5]: -0.94 .. +0.94
    pub stage_stagger: f32,       // [6]: 1.0 = symmetric Phase 90; 1.4..2.0 = staggered Uni-Vibe
    pub stereo_phase_offset: f32, // [7]: 0.0 .. 1.0
    pub stage_sat_rail: f32,      // [8]: >= 20.0 = linear, < 20.0 = OTA stage saturation
    pub dry_gain: f32,            // [9]
    pub wet_gain: f32,            // [10]
}

impl Default for PhaserParams {
    fn default() -> Self {
        Self {
            stages: 4,
            f_min_hz: 240.0,
            f_max_hz: 2_200.0,
            lfo_rate_hz: 0.65,
            bulb_skew: 0.0,
            feedback: 0.45,
            stage_stagger: 1.0,
            stereo_phase_offset: 0.25,
            stage_sat_rail: 100.0,
            dry_gain: 0.70,
            wet_gain: 0.70,
        }
    }
}

impl PhaserParams {
    pub fn from_slice_11(p: &[f32]) -> Self {
        if p.len() < PHASER_PARAMS_LEN {
            return Self::default();
        }
        let st = ((p[0].round() as usize).clamp(2, MAX_PHASER_STAGES) / 2) * 2;
        Self {
            stages: st.max(2),
            f_min_hz: p[1],
            f_max_hz: p[2],
            lfo_rate_hz: p[3],
            bulb_skew: p[4],
            feedback: p[5],
            stage_stagger: p[6],
            stereo_phase_offset: p[7],
            stage_sat_rail: p[8],
            dry_gain: p[9],
            wet_gain: p[10],
        }
    }
}

#[derive(Clone, Copy)]
pub struct PhaserEngine {
    pub sr: f32,
    pub params: PhaserParams,
    ap_l: [f32; MAX_PHASER_STAGES],
    ap_r: [f32; MAX_PHASER_STAGES],
    fb_l: f32,
    fb_r: f32,
    lfo_phase: f32,
}

impl PhaserEngine {
    pub fn new(sr: f32) -> Self {
        Self {
            sr,
            params: PhaserParams::default(),
            ap_l: [0.0; MAX_PHASER_STAGES],
            ap_r: [0.0; MAX_PHASER_STAGES],
            fb_l: 0.0,
            fb_r: 0.0,
            lfo_phase: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.ap_l = [0.0; MAX_PHASER_STAGES];
        self.ap_r = [0.0; MAX_PHASER_STAGES];
        self.fb_l = 0.0;
        self.fb_r = 0.0;
        self.lfo_phase = 0.0;
    }

    #[inline(always)]
    pub fn set_lfo_phase(&mut self, phase_01: f32) {
        self.lfo_phase = phase_01 - phase_01.floor();
    }

    #[inline(always)]
    fn lfo_01(phase: f32, skew: f32) -> f32 {
        let u = 0.5_f32 + 0.5_f32 * fast_sin_2pi(phase);
        if skew.abs() < 1e-4 {
            u
        } else {
            let exp_p = fast_exp(skew.clamp(-1.5, 1.5));
            fast_powf_pos(u.clamp(1e-5, 1.0), exp_p)
        }
    }

    #[inline(always)]
    fn run_cascade(
        x_in: f32,
        fc_center: f32,
        n_stages: usize,
        stagger: f32,
        rail: f32,
        sr: f32,
        states: &mut [f32; MAX_PHASER_STAGES],
    ) -> f32 {
        let mid = 0.5_f32 * ((n_stages - 1) as f32);
        let use_sat = rail < 20.0 && rail > 1e-4;
        let mut v = x_in;
        for (k, st) in states.iter_mut().enumerate().take(n_stages) {
            let ratio = if (stagger - 1.0).abs() < 1e-4 {
                1.0_f32
            } else {
                fast_powf_pos(stagger.clamp(0.5, 2.5), (k as f32) - mid)
            };
            let fk = (fc_center * ratio).clamp(20.0, sr * 0.43);
            let g = fast_tan_svf(PI * fk / sr);
            // TPT 1st-order allpass: H(s) = (s - w0) / (s + w0) => zero-delay stable update
            let g1 = g / (1.0_f32 + g);
            let lp = (v - *st) * g1 + *st;
            *st = 2.0_f32 * lp - *st;
            let ap = 2.0_f32 * lp - v;
            v = if use_sat {
                rail * fast_tanh(ap / rail)
            } else {
                ap
            };
        }
        v
    }

    #[inline(always)]
    pub fn process_sample(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let sr_safe = self.sr.max(8_000.0);
        let p = self.params;
        let n_st = p.stages.clamp(2, MAX_PHASER_STAGES);
        let f_lo = p.f_min_hz.clamp(20.0, sr_safe * 0.40);
        let f_hi = p.f_max_hz.clamp(f_lo, sr_safe * 0.43);
        let span_ratio = (f_hi / f_lo).max(1.0);
        let fb = p.feedback.clamp(-0.94, 0.94);

        let m_l = Self::lfo_01(self.lfo_phase, p.bulb_skew);
        let m_r = Self::lfo_01(self.lfo_phase + p.stereo_phase_offset, p.bulb_skew);
        let fc_l = f_lo * fast_powf_pos(span_ratio, m_l);
        let fc_r = f_lo * fast_powf_pos(span_ratio, m_r);

        let u_l = in_l + fb * fast_tanh(self.fb_l);
        let u_r = in_r + fb * fast_tanh(self.fb_r);
        let y_l = Self::run_cascade(
            u_l,
            fc_l,
            n_st,
            p.stage_stagger,
            p.stage_sat_rail,
            sr_safe,
            &mut self.ap_l,
        );
        let y_r = Self::run_cascade(
            u_r,
            fc_r,
            n_st,
            p.stage_stagger,
            p.stage_sat_rail,
            sr_safe,
            &mut self.ap_r,
        );
        self.fb_l = y_l;
        self.fb_r = y_r;

        self.lfo_phase += p.lfo_rate_hz.max(0.0) / sr_safe;
        if self.lfo_phase >= 1.0 {
            self.lfo_phase -= self.lfo_phase.floor();
        }

        (
            p.dry_gain * in_l + p.wet_gain * y_l,
            p.dry_gain * in_r + p.wet_gain * y_r,
        )
    }
}

// ============================================================================
// 3. Algorithmic Modulated 8x8 Householder FDN Reverb (`ModulatedFdnReverbEngine`)
// ============================================================================

const FDN_LINES: usize = 8;
const FDN_BUF_LEN: usize = 4096;
const FDN_PRE_BUF_LEN: usize = 8192;
const FDN_BASE_DELAYS: [f32; FDN_LINES] = [
    1117.0, 1361.0, 1607.0, 1879.0, 2143.0, 2411.0, 2699.0, 2999.0,
];
const DIFF_LEN_L: [usize; 2] = [149, 307];
const DIFF_LEN_R: [usize; 2] = [211, 419];
pub const FDN_PARAMS_LEN: usize = 10;
pub const FDN_PARAMS_V2_LEN: usize = 12;
pub const FDN_PARAMS_V3_LEN: usize = 14;
pub const FDN_PARAMS_V4_LEN: usize = 15;
pub const FDN_PARAMS_V5_LEN: usize = 16;

#[derive(Clone, Copy, Debug)]
pub struct FdnReverbParams {
    pub pre_delay_samples: f32, // [0]: 0.0 .. 7800.0
    pub room_size: f32,         // [1]: 0.25 .. 1.30
    pub t60_low_s: f32,         // [2]: 0.15 .. 30.0
    pub t60_high_s: f32,        // [3]: 0.10 .. 20.0
    pub crossover_hz: f32,      // [4]: 400.0 .. 8000.0
    pub diffusion: f32,         // [5]: 0.0 .. 0.80
    pub mod_rate_hz: f32,       // [6]: 0.0 .. 5.0
    pub mod_depth_samples: f32, // [7]: 0.0 .. 32.0
    pub dry_gain: f32,          // [8]: direct dry pass-through level
    pub wet_gain: f32,          // [9]: post-tank Return level
    pub send_gain: f32,         // [10]: pre-tank Send level (pulling to 0 lets tails ring out!)
    pub send_sat_rail: f32,     // [11]: >= 20.0 = linear send, < 20.0 = 1st-order ADAA tank drive
    pub wet_lpf_hz: f32,        // [12]: >= 19_000.0 = bypass, else 2-pole wet return high-cut LPF
    pub wet_hpf_hz: f32,        // [13]: <= 25.0 = bypass, else 1-pole wet return low-cut HPF
    pub stereo_width: f32,      // [14]: 0.0 = mono, 1.0 = natural stereo, 2.0 = wide M/S
    pub dac_lpf_hz: f32, // [15]: <= 0.0 = bypass, else 4th-order Butterworth vintage-DAC brickwall LPF
}

impl Default for FdnReverbParams {
    fn default() -> Self {
        Self {
            pre_delay_samples: 480.0,
            room_size: 1.0,
            t60_low_s: 2.2,
            t60_high_s: 0.95,
            crossover_hz: 2_200.0,
            diffusion: 0.62,
            mod_rate_hz: 0.75,
            mod_depth_samples: 6.0,
            dry_gain: 0.85,
            wet_gain: 0.35,
            send_gain: 1.0,
            send_sat_rail: 100.0,
            wet_lpf_hz: 20_000.0,
            wet_hpf_hz: 20.0,
            stereo_width: 1.0,
            dac_lpf_hz: 0.0,
        }
    }
}

impl FdnReverbParams {
    pub fn from_slice_10(p: &[f32]) -> Self {
        if p.len() < FDN_PARAMS_LEN {
            return Self::default();
        }
        Self {
            pre_delay_samples: p[0],
            room_size: p[1],
            t60_low_s: p[2],
            t60_high_s: p[3],
            crossover_hz: p[4],
            diffusion: p[5],
            mod_rate_hz: p[6],
            mod_depth_samples: p[7],
            dry_gain: p[8],
            wet_gain: p[9],
            send_gain: 1.0,
            send_sat_rail: 100.0,
            wet_lpf_hz: 20_000.0,
            wet_hpf_hz: 20.0,
            stereo_width: 1.0,
            dac_lpf_hz: 0.0,
        }
    }

    pub fn from_slice_12(p: &[f32]) -> Self {
        if p.len() < FDN_PARAMS_V2_LEN {
            return Self::from_slice_10(p);
        }
        Self {
            pre_delay_samples: p[0],
            room_size: p[1],
            t60_low_s: p[2],
            t60_high_s: p[3],
            crossover_hz: p[4],
            diffusion: p[5],
            mod_rate_hz: p[6],
            mod_depth_samples: p[7],
            dry_gain: p[8],
            wet_gain: p[9],
            send_gain: p[10],
            send_sat_rail: p[11],
            wet_lpf_hz: 20_000.0,
            wet_hpf_hz: 20.0,
            stereo_width: 1.0,
            dac_lpf_hz: 0.0,
        }
    }

    pub fn from_slice_14(p: &[f32]) -> Self {
        if p.len() < FDN_PARAMS_V3_LEN {
            return Self::from_slice_12(p);
        }
        Self {
            pre_delay_samples: p[0],
            room_size: p[1],
            t60_low_s: p[2],
            t60_high_s: p[3],
            crossover_hz: p[4],
            diffusion: p[5],
            mod_rate_hz: p[6],
            mod_depth_samples: p[7],
            dry_gain: p[8],
            wet_gain: p[9],
            send_gain: p[10],
            send_sat_rail: p[11],
            wet_lpf_hz: p[12],
            wet_hpf_hz: p[13],
            stereo_width: 1.0,
            dac_lpf_hz: 0.0,
        }
    }

    pub fn from_slice_15(p: &[f32]) -> Self {
        if p.len() < FDN_PARAMS_V4_LEN {
            return Self::from_slice_14(p);
        }
        Self {
            pre_delay_samples: p[0],
            room_size: p[1],
            t60_low_s: p[2],
            t60_high_s: p[3],
            crossover_hz: p[4],
            diffusion: p[5],
            mod_rate_hz: p[6],
            mod_depth_samples: p[7],
            dry_gain: p[8],
            wet_gain: p[9],
            send_gain: p[10],
            send_sat_rail: p[11],
            wet_lpf_hz: p[12],
            wet_hpf_hz: p[13],
            stereo_width: p[14],
            dac_lpf_hz: if p.len() >= FDN_PARAMS_V5_LEN {
                p[15]
            } else {
                0.0
            },
        }
    }

    pub fn from_slice_16(p: &[f32]) -> Self {
        Self::from_slice_15(p)
    }
}

pub struct ModulatedFdnReverbEngine {
    pub sr: f32,
    pub params: FdnReverbParams,
    pre_l: Vec<f32>,
    pre_r: Vec<f32>,
    pre_wp: usize,
    diff_l0: Vec<f32>,
    diff_l1: Vec<f32>,
    diff_r0: Vec<f32>,
    diff_r1: Vec<f32>,
    diff_idx: [usize; 4],
    fdn_bufs: Vec<f32>, // Flat [FDN_LINES * FDN_BUF_LEN]
    fdn_wp: usize,
    damp_lp: [f32; FDN_LINES],
    mod_phase: f32,
    send_adaa_prev_l: f32,
    send_adaa_prev_r: f32,
    wet_lp1_l: f32,
    wet_lp2_l: f32,
    wet_lp1_r: f32,
    wet_lp2_r: f32,
    wet_hp_x_l: f32,
    wet_hp_y_l: f32,
    wet_hp_x_r: f32,
    wet_hp_y_r: f32,
    dac_ic: [f32; 8],
}

impl ModulatedFdnReverbEngine {
    pub fn new(sr: f32) -> Self {
        Self {
            sr,
            params: FdnReverbParams::default(),
            pre_l: vec![0.0; FDN_PRE_BUF_LEN],
            pre_r: vec![0.0; FDN_PRE_BUF_LEN],
            pre_wp: 0,
            diff_l0: vec![0.0; DIFF_LEN_L[0]],
            diff_l1: vec![0.0; DIFF_LEN_L[1]],
            diff_r0: vec![0.0; DIFF_LEN_R[0]],
            diff_r1: vec![0.0; DIFF_LEN_R[1]],
            diff_idx: [0; 4],
            fdn_bufs: vec![0.0; FDN_LINES * FDN_BUF_LEN],
            fdn_wp: 0,
            damp_lp: [0.0; FDN_LINES],
            mod_phase: 0.0,
            send_adaa_prev_l: 0.0,
            send_adaa_prev_r: 0.0,
            wet_lp1_l: 0.0,
            wet_lp2_l: 0.0,
            wet_lp1_r: 0.0,
            wet_lp2_r: 0.0,
            wet_hp_x_l: 0.0,
            wet_hp_y_l: 0.0,
            wet_hp_x_r: 0.0,
            wet_hp_y_r: 0.0,
            dac_ic: [0.0; 8],
        }
    }

    pub fn reset(&mut self) {
        self.pre_l.fill(0.0);
        self.pre_r.fill(0.0);
        self.pre_wp = 0;
        self.diff_l0.fill(0.0);
        self.diff_l1.fill(0.0);
        self.diff_r0.fill(0.0);
        self.diff_r1.fill(0.0);
        self.diff_idx = [0; 4];
        self.fdn_bufs.fill(0.0);
        self.fdn_wp = 0;
        self.damp_lp = [0.0; FDN_LINES];
        self.mod_phase = 0.0;
        self.send_adaa_prev_l = 0.0;
        self.send_adaa_prev_r = 0.0;
        self.wet_lp1_l = 0.0;
        self.wet_lp2_l = 0.0;
        self.wet_lp1_r = 0.0;
        self.wet_lp2_r = 0.0;
        self.wet_hp_x_l = 0.0;
        self.wet_hp_y_l = 0.0;
        self.wet_hp_x_r = 0.0;
        self.wet_hp_y_r = 0.0;
        self.dac_ic = [0.0; 8];
    }

    #[inline(always)]
    fn step_schroeder_ap(x: f32, g: f32, buf: &mut [f32], idx: &mut usize) -> f32 {
        let d = buf[*idx];
        let v = x + g * d;
        buf[*idx] = v;
        *idx += 1;
        if *idx >= buf.len() {
            *idx = 0;
        }
        d - g * v
    }

    #[inline(always)]
    pub fn process_sample(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let sr_safe = self.sr.max(8_000.0);
        let p = self.params;

        // 1. Pre-tank Send drive (+ optional 1st-order ADAA send saturation) -> Pre-delay
        let mut send_l = in_l * p.send_gain;
        let mut send_r = in_r * p.send_gain;
        if p.send_sat_rail > 1.0e-4 && p.send_sat_rail < 20.0 {
            let r = p.send_sat_rail;
            let inv_r = 1.0 / r;
            send_l = r * adaa_tanh_sample(send_l * inv_r, &mut self.send_adaa_prev_l);
            send_r = r * adaa_tanh_sample(send_r * inv_r, &mut self.send_adaa_prev_r);
        }
        self.pre_wp = (self.pre_wp + 1) & (FDN_PRE_BUF_LEN - 1);
        self.pre_l[self.pre_wp] = send_l;
        self.pre_r[self.pre_wp] = send_r;
        let pd = p.pre_delay_samples.clamp(0.0, (FDN_PRE_BUF_LEN - 8) as f32);
        let pl = read_hermite_4pt(&self.pre_l, self.pre_wp, pd);
        let pr = read_hermite_4pt(&self.pre_r, self.pre_wp, pd);

        // 2. 4-stage stereo allpass input diffusion
        let diff_g = p.diffusion.clamp(0.0, 0.82);
        let dl0 = Self::step_schroeder_ap(pl, diff_g, &mut self.diff_l0, &mut self.diff_idx[0]);
        let dl = Self::step_schroeder_ap(dl0, diff_g, &mut self.diff_l1, &mut self.diff_idx[1]);
        let dr0 = Self::step_schroeder_ap(pr, diff_g, &mut self.diff_r0, &mut self.diff_idx[2]);
        let dr = Self::step_schroeder_ap(dr0, diff_g, &mut self.diff_r1, &mut self.diff_idx[3]);

        // 3. Read 8 modulated FDN lines + exact Schroeder 2-band T60 damping
        let size = p.room_size.clamp(0.20, 1.32);
        let t60_lo = p.t60_low_s.max(0.08);
        let t60_hi = p.t60_high_s.max(0.05);
        let a_xover = fast_exp(-2.0 * PI * p.crossover_hz.clamp(250.0, sr_safe * 0.42) / sr_safe);
        let mod_d = p.mod_depth_samples.clamp(0.0, 40.0);
        const LN_1E_MINUS_3: f32 = -6.907_755_4_f32;

        let mut taps = [0.0_f32; FDN_LINES];
        for i in 0..FDN_LINES {
            let base_len = FDN_BASE_DELAYS[i] * size;
            let lfo_i = fast_sin_2pi(self.mod_phase + (i as f32) * (1.0_f32 / (FDN_LINES as f32)));
            let d_samp = (base_len + mod_d * lfo_i).clamp(4.0, (FDN_BUF_LEN - 8) as f32);
            let off = i * FDN_BUF_LEN;
            let raw = read_hermite_4pt(&self.fdn_bufs[off..off + FDN_BUF_LEN], self.fdn_wp, d_samp);

            let lp = a_xover * self.damp_lp[i] + (1.0 - a_xover) * raw;
            self.damp_lp[i] = lp;
            let hp = raw - lp;
            let g_lo = fast_exp(LN_1E_MINUS_3 * base_len / (t60_lo * sr_safe));
            let g_hi = fast_exp(LN_1E_MINUS_3 * base_len / (t60_hi * sr_safe));
            taps[i] = g_lo * lp + g_hi * hp;
        }

        // 4. Lossless 8x8 Householder mixing matrix: M * x = x - (2/8) * sum(x)
        let sum_all: f32 = taps.iter().sum();
        let hh_term = 0.25_f32 * sum_all;
        self.fdn_wp = (self.fdn_wp + 1) & (FDN_BUF_LEN - 1);
        for (i, &tap_v) in taps.iter().enumerate() {
            let inj = if i % 2 == 0 { dl } else { dr } * 0.353_553_38_f32;
            let sign_inj = if (i & 2) == 0 { 1.0_f32 } else { -1.0_f32 };
            let next_v = (tap_v - hh_term) + sign_inj * inj;
            self.fdn_bufs[i * FDN_BUF_LEN + self.fdn_wp] = next_v;
        }

        self.mod_phase += p.mod_rate_hz.max(0.0) / sr_safe;
        if self.mod_phase >= 1.0 {
            self.mod_phase -= self.mod_phase.floor();
        }

        // Orthogonal stereo decorrelated tap sum
        let mut wet_l = (taps[0] - taps[2] + taps[4] - taps[6]) * 0.5_f32;
        let mut wet_r = (taps[1] - taps[3] + taps[5] - taps[7]) * 0.5_f32;

        // 5. Optional zero-libm wet-path 2-pole High-Cut LPF & 1-pole Low-Cut HPF
        if p.wet_lpf_hz < 19_000.0_f32 {
            let fc_lp = p.wet_lpf_hz.clamp(200.0_f32, sr_safe * 0.44_f32);
            let a_lp = fast_exp(-2.0_f32 * PI * fc_lp / sr_safe);
            let b_lp = 1.0_f32 - a_lp;
            self.wet_lp1_l = a_lp * self.wet_lp1_l + b_lp * wet_l;
            self.wet_lp2_l = a_lp * self.wet_lp2_l + b_lp * self.wet_lp1_l;
            wet_l = self.wet_lp2_l;
            self.wet_lp1_r = a_lp * self.wet_lp1_r + b_lp * wet_r;
            self.wet_lp2_r = a_lp * self.wet_lp2_r + b_lp * self.wet_lp1_r;
            wet_r = self.wet_lp2_r;
        }
        if p.wet_hpf_hz > 25.0_f32 {
            let fc_hp = p.wet_hpf_hz.clamp(25.0_f32, 2_000.0_f32);
            let a_hp = fast_exp(-2.0_f32 * PI * fc_hp / sr_safe);
            let y_hl = a_hp * (self.wet_hp_y_l + wet_l - self.wet_hp_x_l);
            self.wet_hp_x_l = wet_l;
            self.wet_hp_y_l = y_hl;
            wet_l = y_hl;
            let y_hr = a_hp * (self.wet_hp_y_r + wet_r - self.wet_hp_x_r);
            self.wet_hp_x_r = wet_r;
            self.wet_hp_y_r = y_hr;
            wet_r = y_hr;
        }
        // Optional 4th-order Butterworth Cytomic ZDF SVF vintage-DAC brickwall LPF (24 dB/oct)
        if p.dac_lpf_hz > 250.0_f32 && p.dac_lpf_hz < sr_safe * 0.46_f32 {
            const K1: f32 = 1.847_759_1_f32;
            const K2: f32 = 0.765_366_85_f32;
            let g = fast_tan_svf(PI * p.dac_lpf_hz.clamp(250.0_f32, sr_safe * 0.46_f32) / sr_safe);
            let a1_1 = 1.0_f32 / (1.0_f32 + g * (g + K1));
            let a2_1 = g * a1_1;
            let a3_1 = g * a2_1;
            let a1_2 = 1.0_f32 / (1.0_f32 + g * (g + K2));
            let a2_2 = g * a1_2;
            let a3_2 = g * a2_2;

            let v3_1l = wet_l - self.dac_ic[1];
            let v1_1l = a1_1 * self.dac_ic[0] + a2_1 * v3_1l;
            let v2_1l = self.dac_ic[1] + a2_1 * self.dac_ic[0] + a3_1 * v3_1l;
            self.dac_ic[0] = 2.0 * v1_1l - self.dac_ic[0];
            self.dac_ic[1] = 2.0 * v2_1l - self.dac_ic[1];
            let v3_2l = v2_1l - self.dac_ic[3];
            let v1_2l = a1_2 * self.dac_ic[2] + a2_2 * v3_2l;
            let v2_2l = self.dac_ic[3] + a2_2 * self.dac_ic[2] + a3_2 * v3_2l;
            self.dac_ic[2] = 2.0 * v1_2l - self.dac_ic[2];
            self.dac_ic[3] = 2.0 * v2_2l - self.dac_ic[3];
            wet_l = v2_2l;

            let v3_1r = wet_r - self.dac_ic[5];
            let v1_1r = a1_1 * self.dac_ic[4] + a2_1 * v3_1r;
            let v2_1r = self.dac_ic[5] + a2_1 * self.dac_ic[4] + a3_1 * v3_1r;
            self.dac_ic[4] = 2.0 * v1_1r - self.dac_ic[4];
            self.dac_ic[5] = 2.0 * v2_1r - self.dac_ic[5];
            let v3_2r = v2_1r - self.dac_ic[7];
            let v1_2r = a1_2 * self.dac_ic[6] + a2_2 * v3_2r;
            let v2_2r = self.dac_ic[7] + a2_2 * self.dac_ic[6] + a3_2 * v3_2r;
            self.dac_ic[6] = 2.0 * v1_2r - self.dac_ic[6];
            self.dac_ic[7] = 2.0 * v2_2r - self.dac_ic[7];
            wet_r = v2_2r;
        }

        // 6. Optional Mid/Side stereo width (`0.0 = mono`, `1.0 = natural`, `2.0 = wide`)
        let width = p.stereo_width.clamp(0.0, 2.0);
        if (width - 1.0_f32).abs() > 1e-5 {
            let mid = 0.5_f32 * (wet_l + wet_r);
            let side = 0.5_f32 * (wet_l - wet_r) * width;
            wet_l = mid + side;
            wet_r = mid - side;
        }

        (
            p.dry_gain * in_l + p.wet_gain * wet_l,
            p.dry_gain * in_r + p.wet_gain * wet_r,
        )
    }
}

// ============================================================================
// 4. Feedback/FF Optical/FET Compressor & Lookahead Limiter (`ProgramDynamicsEngine`)
// ============================================================================

const MAX_LOOKAHEAD: usize = 256;
pub const PROG_DYN_PARAMS_LEN: usize = 14;
pub const PROG_DYN_PARAMS_V2_LEN: usize = 17;

#[derive(Clone, Copy, Debug)]
pub struct ProgramDynamicsParams {
    pub feedback_topology: bool, // [0]: false = Feed-Forward, true = Feedback (1176/LA-2A)
    pub threshold_db: f32,       // [1]: -60 .. 0
    pub ratio: f32,              // [2]: 1.0 .. 100.0
    pub knee_db: f32,            // [3]: 0.0 .. 24.0
    pub attack_ms: f32,          // [4]: 0.02 .. 250.0
    pub rel_fast_ms: f32,        // [5]: 5.0 .. 1200.0
    pub rel_slow_ms: f32,        // [6]: 50.0 .. 5000.0
    pub program_mem_weight: f32, // [7]: 0.0 .. 1.0 (T4B/dual-cap soak release memory)
    pub sc_hpf_hz: f32,          // [8]: 0.0 .. 400.0
    pub stereo_link: f32,        // [9]: 0.0 .. 1.0
    pub lookahead_samples: usize, // [10]: 0 .. 250
    pub makeup_db: f32,          // [11]: -24 .. +36
    pub out_sat_rail: f32,       // [12]: >= 20.0 = linear, < 20.0 = ADAA transformer sat
    pub mix: f32,                // [13]: 0.0 .. 1.0
    pub sc_tilt_db: f32,         // [14]: -24 .. +24 dB sidechain 1 kHz tilt shelf (0 = flat)
    pub band_split_hz: f32,      // [15]: <= 20.0 = broadband, else 2-pole HF split-band comp
    pub band_solo_wet: bool, // [16]: true = Dolby-A/Air wet HF return; false = fullband + comp HF
}

impl Default for ProgramDynamicsParams {
    fn default() -> Self {
        Self {
            feedback_topology: false,
            threshold_db: -18.0,
            ratio: 4.0,
            knee_db: 6.0,
            attack_ms: 5.0,
            rel_fast_ms: 70.0,
            rel_slow_ms: 480.0,
            program_mem_weight: 0.45,
            sc_hpf_hz: 60.0,
            stereo_link: 1.0,
            lookahead_samples: 0,
            makeup_db: 3.0,
            out_sat_rail: 100.0,
            mix: 1.0,
            sc_tilt_db: 0.0,
            band_split_hz: 0.0,
            band_solo_wet: false,
        }
    }
}

impl ProgramDynamicsParams {
    pub fn from_slice_14(p: &[f32]) -> Self {
        if p.len() < PROG_DYN_PARAMS_LEN {
            return Self::default();
        }
        Self {
            feedback_topology: p[0] >= 0.5,
            threshold_db: p[1],
            ratio: p[2],
            knee_db: p[3],
            attack_ms: p[4],
            rel_fast_ms: p[5],
            rel_slow_ms: p[6],
            program_mem_weight: p[7],
            sc_hpf_hz: p[8],
            stereo_link: p[9],
            lookahead_samples: (p[10].round().clamp(0.0, (MAX_LOOKAHEAD - 2) as f32)) as usize,
            makeup_db: p[11],
            out_sat_rail: p[12],
            mix: p[13],
            sc_tilt_db: 0.0,
            band_split_hz: 0.0,
            band_solo_wet: false,
        }
    }

    pub fn from_slice_17(p: &[f32]) -> Self {
        if p.len() < PROG_DYN_PARAMS_V2_LEN {
            return Self::from_slice_14(p);
        }
        Self {
            feedback_topology: p[0] >= 0.5,
            threshold_db: p[1],
            ratio: p[2],
            knee_db: p[3],
            attack_ms: p[4],
            rel_fast_ms: p[5],
            rel_slow_ms: p[6],
            program_mem_weight: p[7],
            sc_hpf_hz: p[8],
            stereo_link: p[9],
            lookahead_samples: (p[10].round().clamp(0.0, (MAX_LOOKAHEAD - 2) as f32)) as usize,
            makeup_db: p[11],
            out_sat_rail: p[12],
            mix: p[13],
            sc_tilt_db: p[14],
            band_split_hz: p[15],
            band_solo_wet: p[16] >= 0.5,
        }
    }
}

#[derive(Clone, Copy)]
pub struct ProgramDynamicsEngine {
    pub sr: f32,
    pub params: ProgramDynamicsParams,
    la_l: [f32; MAX_LOOKAHEAD],
    la_r: [f32; MAX_LOOKAHEAD],
    la_wp: usize,
    sc_x1_l: f32,
    sc_y1_l: f32,
    sc_x1_r: f32,
    sc_y1_r: f32,
    sc_tilt_lp_l: f32,
    sc_tilt_lp_r: f32,
    bs_hp1_x_l: f32,
    bs_hp1_y_l: f32,
    bs_hp2_x_l: f32,
    bs_hp2_y_l: f32,
    bs_hp1_x_r: f32,
    bs_hp1_y_r: f32,
    bs_hp2_x_r: f32,
    bs_hp2_y_r: f32,
    gr_db_l: f32,
    gr_db_r: f32,
    soak_mem_l: f32,
    soak_mem_r: f32,
    prev_wet_l: f32,
    prev_wet_r: f32,
    adaa_l: f32,
    adaa_r: f32,
}

impl ProgramDynamicsEngine {
    pub fn new(sr: f32) -> Self {
        Self {
            sr,
            params: ProgramDynamicsParams::default(),
            la_l: [0.0; MAX_LOOKAHEAD],
            la_r: [0.0; MAX_LOOKAHEAD],
            la_wp: 0,
            sc_x1_l: 0.0,
            sc_y1_l: 0.0,
            sc_x1_r: 0.0,
            sc_y1_r: 0.0,
            sc_tilt_lp_l: 0.0,
            sc_tilt_lp_r: 0.0,
            bs_hp1_x_l: 0.0,
            bs_hp1_y_l: 0.0,
            bs_hp2_x_l: 0.0,
            bs_hp2_y_l: 0.0,
            bs_hp1_x_r: 0.0,
            bs_hp1_y_r: 0.0,
            bs_hp2_x_r: 0.0,
            bs_hp2_y_r: 0.0,
            gr_db_l: 0.0,
            gr_db_r: 0.0,
            soak_mem_l: 0.0,
            soak_mem_r: 0.0,
            prev_wet_l: 0.0,
            prev_wet_r: 0.0,
            adaa_l: 0.0,
            adaa_r: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.la_l = [0.0; MAX_LOOKAHEAD];
        self.la_r = [0.0; MAX_LOOKAHEAD];
        self.la_wp = 0;
        self.sc_x1_l = 0.0;
        self.sc_y1_l = 0.0;
        self.sc_x1_r = 0.0;
        self.sc_y1_r = 0.0;
        self.sc_tilt_lp_l = 0.0;
        self.sc_tilt_lp_r = 0.0;
        self.bs_hp1_x_l = 0.0;
        self.bs_hp1_y_l = 0.0;
        self.bs_hp2_x_l = 0.0;
        self.bs_hp2_y_l = 0.0;
        self.bs_hp1_x_r = 0.0;
        self.bs_hp1_y_r = 0.0;
        self.bs_hp2_x_r = 0.0;
        self.bs_hp2_y_r = 0.0;
        self.gr_db_l = 0.0;
        self.gr_db_r = 0.0;
        self.soak_mem_l = 0.0;
        self.soak_mem_r = 0.0;
        self.prev_wet_l = 0.0;
        self.prev_wet_r = 0.0;
        self.adaa_l = 0.0;
        self.adaa_r = 0.0;
    }

    #[inline(always)]
    fn static_gr_db(level_db: f32, thresh_db: f32, ratio: f32, knee_db: f32) -> f32 {
        let r = ratio.max(1.0);
        let k = knee_db.max(0.0);
        let over = level_db - thresh_db;
        let slope = 1.0_f32 / r - 1.0_f32;
        if k <= 1e-4 {
            if over <= 0.0 {
                0.0
            } else {
                slope * over
            }
        } else if 2.0 * over <= -k {
            0.0
        } else if 2.0 * over >= k {
            slope * over
        } else {
            let x = over + 0.5 * k;
            slope * (x * x) / (2.0 * k)
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn step_feedback_gr(
        db_in: f32,
        gr_prev: f32,
        soak_mem: &mut f32,
        thresh_db: f32,
        ratio: f32,
        knee_db: f32,
        a_atk: f32,
        a_soak: f32,
        fast_ms: f32,
        slow_ms: f32,
        mem_w: f32,
        sr_safe: f32,
    ) -> f32 {
        let g_ol = (ratio.max(1.0) - 1.0_f32).max(0.0);
        let k = knee_db.max(0.0);
        let u = db_in + gr_prev - thresh_db;
        let (f0, g_loc) = if k <= 1e-4 {
            if u <= 0.0 {
                (0.0_f32, 0.0_f32)
            } else {
                (-g_ol * u, g_ol)
            }
        } else if 2.0 * u <= -k {
            (0.0_f32, 0.0_f32)
        } else if 2.0 * u >= k {
            (-g_ol * u, g_ol)
        } else {
            let x = u + 0.5 * k;
            (-g_ol * (x * x) / (2.0 * k), g_ol * x / k)
        };
        let soak_drv = ((-gr_prev) / 18.0_f32).clamp(0.0, 1.0);
        *soak_mem = a_soak * (*soak_mem) + (1.0 - a_soak) * soak_drv;
        let alpha = if f0 < gr_prev {
            a_atk
        } else {
            let rel_ms = fast_ms + (slow_ms - fast_ms) * (mem_w * (*soak_mem)).clamp(0.0, 1.0);
            fast_exp(-1.0 / ((rel_ms * 0.001) * sr_safe))
        };
        let beta = 1.0_f32 - alpha;
        let next = (alpha * gr_prev + beta * (f0 + g_loc * gr_prev)) / (1.0_f32 + beta * g_loc);
        next.min(0.0_f32)
    }

    #[inline(always)]
    pub fn process_sample(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let sr_safe = self.sr.max(8_000.0);
        let p = self.params;
        const DB_PER_LOG2: f32 = 20.0_f32 * std::f32::consts::LOG10_2;
        const LN10_OVER_20: f32 = std::f32::consts::LN_10 / 20.0_f32;

        // 1. Lookahead buffer write & delayed audio read
        self.la_wp = (self.la_wp + 1) & (MAX_LOOKAHEAD - 1);
        self.la_l[self.la_wp] = in_l;
        self.la_r[self.la_wp] = in_r;
        let la_rp = self
            .la_wp
            .wrapping_sub(p.lookahead_samples.min(MAX_LOOKAHEAD - 2))
            & (MAX_LOOKAHEAD - 1);
        let sig_l = self.la_l[la_rp];
        let sig_r = self.la_r[la_rp];

        // 1b. Optional 2-pole HF band split (Dolby-A / Air exciter or HF dynamic limiter)
        let use_split = p.band_split_hz > 20.0_f32;
        let (comp_in_l, comp_in_r, pass_low_l, pass_low_r, ff_tap_l, ff_tap_r) = if use_split {
            let fc_bs = p.band_split_hz.clamp(80.0_f32, sr_safe * 0.42_f32);
            let a_bs = fast_exp(-2.0_f32 * PI * fc_bs / sr_safe);
            // Cascaded 2-pole zero-libm HPF on delayed audio path
            let y1_l = a_bs * (self.bs_hp1_y_l + sig_l - self.bs_hp1_x_l);
            self.bs_hp1_x_l = sig_l;
            self.bs_hp1_y_l = y1_l;
            let hi_l = a_bs * (self.bs_hp2_y_l + y1_l - self.bs_hp2_x_l);
            self.bs_hp2_x_l = y1_l;
            self.bs_hp2_y_l = hi_l;

            let y1_r = a_bs * (self.bs_hp1_y_r + sig_r - self.bs_hp1_x_r);
            self.bs_hp1_x_r = sig_r;
            self.bs_hp1_y_r = y1_r;
            let hi_r = a_bs * (self.bs_hp2_y_r + y1_r - self.bs_hp2_x_r);
            self.bs_hp2_x_r = y1_r;
            self.bs_hp2_y_r = hi_r;

            (hi_l, hi_r, sig_l - hi_l, sig_r - hi_r, hi_l, hi_r)
        } else {
            (sig_l, sig_r, 0.0_f32, 0.0_f32, in_l, in_r)
        };

        // 2. Sidechain tap (Feed-Forward taps pre-lookahead input; Feedback taps post-lookahead audio
        //    and applies exact closed-loop implicit feedback GR in step 3 without any 2:1 ratio ceiling)
        let (mut sc_l, mut sc_r) = if p.feedback_topology {
            (comp_in_l, comp_in_r)
        } else {
            (ff_tap_l, ff_tap_r)
        };

        if p.sc_hpf_hz > 1.0 {
            let a_hp = fast_exp(-2.0 * PI * p.sc_hpf_hz.min(1000.0) / sr_safe);
            let yl = a_hp * (self.sc_y1_l + sc_l - self.sc_x1_l);
            self.sc_x1_l = sc_l;
            self.sc_y1_l = yl;
            let yr = a_hp * (self.sc_y1_r + sc_r - self.sc_x1_r);
            self.sc_x1_r = sc_r;
            self.sc_y1_r = yr;
            sc_l = yl;
            sc_r = yr;
        }

        // Optional 1 kHz pivoted sidechain tilt shelf (`sc_tilt_db > 0` boosts HF sensitivity)
        if p.sc_tilt_db.abs() > 0.05_f32 {
            let tilt = p.sc_tilt_db.clamp(-24.0_f32, 24.0_f32);
            let a_t = fast_exp(-2.0_f32 * PI * 1_000.0_f32 / sr_safe);
            self.sc_tilt_lp_l = a_t * self.sc_tilt_lp_l + (1.0_f32 - a_t) * sc_l;
            self.sc_tilt_lp_r = a_t * self.sc_tilt_lp_r + (1.0_f32 - a_t) * sc_r;
            let g_hi = fast_exp(0.5_f32 * tilt * LN10_OVER_20);
            let g_lo = fast_exp(-0.5_f32 * tilt * LN10_OVER_20);
            sc_l = g_lo * self.sc_tilt_lp_l + g_hi * (sc_l - self.sc_tilt_lp_l);
            sc_r = g_lo * self.sc_tilt_lp_r + g_hi * (sc_r - self.sc_tilt_lp_r);
        }

        let det_in_l = sc_l.abs();
        let det_in_r = sc_r.abs();

        let linked = det_in_l.max(det_in_r);
        let link = p.stereo_link.clamp(0.0, 1.0);
        let eff_l = (1.0 - link) * det_in_l + link * linked;
        let eff_r = (1.0 - link) * det_in_r + link * linked;

        let db_l = DB_PER_LOG2 * fast_log2_pos(eff_l.max(1e-7));
        let db_r = DB_PER_LOG2 * fast_log2_pos(eff_r.max(1e-7));

        // 3. Attack & 2-stage program-dependent release soak memory (~350 ms memory time constant)
        let a_atk = fast_exp(-1.0 / ((p.attack_ms.max(0.02) * 0.001) * sr_safe));
        let a_soak = fast_exp(-1.0 / (0.350 * sr_safe));
        let fast_ms = p.rel_fast_ms.max(1.0);
        let slow_ms = p.rel_slow_ms.max(fast_ms);
        let mem_w = p.program_mem_weight.clamp(0.0, 1.0);

        if p.feedback_topology {
            self.gr_db_l = Self::step_feedback_gr(
                db_l,
                self.gr_db_l,
                &mut self.soak_mem_l,
                p.threshold_db,
                p.ratio,
                p.knee_db,
                a_atk,
                a_soak,
                fast_ms,
                slow_ms,
                mem_w,
                sr_safe,
            );
            self.gr_db_r = Self::step_feedback_gr(
                db_r,
                self.gr_db_r,
                &mut self.soak_mem_r,
                p.threshold_db,
                p.ratio,
                p.knee_db,
                a_atk,
                a_soak,
                fast_ms,
                slow_ms,
                mem_w,
                sr_safe,
            );
        } else {
            let tgt_l = Self::static_gr_db(db_l, p.threshold_db, p.ratio, p.knee_db);
            let tgt_r = Self::static_gr_db(db_r, p.threshold_db, p.ratio, p.knee_db);

            let soak_drv_l = ((-tgt_l) / 18.0_f32).clamp(0.0, 1.0);
            self.soak_mem_l = a_soak * self.soak_mem_l + (1.0 - a_soak) * soak_drv_l;
            let coeff_l = if tgt_l < self.gr_db_l {
                a_atk
            } else {
                let rel_ms =
                    fast_ms + (slow_ms - fast_ms) * (mem_w * self.soak_mem_l).clamp(0.0, 1.0);
                fast_exp(-1.0 / ((rel_ms * 0.001) * sr_safe))
            };
            self.gr_db_l = coeff_l * self.gr_db_l + (1.0 - coeff_l) * tgt_l;

            let soak_drv_r = ((-tgt_r) / 18.0_f32).clamp(0.0, 1.0);
            self.soak_mem_r = a_soak * self.soak_mem_r + (1.0 - a_soak) * soak_drv_r;
            let coeff_r = if tgt_r < self.gr_db_r {
                a_atk
            } else {
                let rel_ms =
                    fast_ms + (slow_ms - fast_ms) * (mem_w * self.soak_mem_r).clamp(0.0, 1.0);
                fast_exp(-1.0 / ((rel_ms * 0.001) * sr_safe))
            };
            self.gr_db_r = coeff_r * self.gr_db_r + (1.0 - coeff_r) * tgt_r;
        }

        // 4. Gain application + optional ADAA output transformer saturation + parallel mix
        let gain_l = fast_exp((self.gr_db_l + p.makeup_db) * LN10_OVER_20);
        let gain_r = fast_exp((self.gr_db_r + p.makeup_db) * LN10_OVER_20);
        let comp_out_l = comp_in_l * gain_l;
        let comp_out_r = comp_in_r * gain_r;
        // Feedback tap sees pre-makeup VCA/FET output so makeup_db doesn't self-oscillate feedback loop
        self.prev_wet_l = comp_in_l * fast_exp(self.gr_db_l * LN10_OVER_20);
        self.prev_wet_r = comp_in_r * fast_exp(self.gr_db_r * LN10_OVER_20);

        let (raw_wet_l, raw_wet_r) = if use_split && !p.band_solo_wet {
            (pass_low_l + comp_out_l, pass_low_r + comp_out_r)
        } else {
            (comp_out_l, comp_out_r)
        };

        let (wet_l, wet_r) = if p.out_sat_rail < 20.0 && p.out_sat_rail > 1e-4 {
            (
                adaa_soft_sat_sample(raw_wet_l, &mut self.adaa_l, p.out_sat_rail, p.out_sat_rail),
                adaa_soft_sat_sample(raw_wet_r, &mut self.adaa_r, p.out_sat_rail, p.out_sat_rail),
            )
        } else {
            (raw_wet_l, raw_wet_r)
        };

        let m = p.mix.clamp(0.0, 1.0);
        ((1.0 - m) * sig_l + m * wet_l, (1.0 - m) * sig_r + m * wet_r)
    }
}

// ============================================================================
// 5. Analog Magnetic Tape Machine (`TapeMachineEngine`: Jiles-Atherton + Wow/Flutter)
// ============================================================================

const TAPE_BUF_LEN: usize = 2048;
pub const TAPE_PARAMS_LEN: usize = 12;
pub const TAPE_PARAMS_V2_LEN: usize = 13;
pub const TAPE_HEAD_FIR_LEN: usize = 256;

#[derive(Clone, Copy, Debug)]
pub struct TapeMachineParams {
    pub drive: f32,                 // [0]: 0.2 .. 8.0
    pub hysteresis_c: f32, // [1]: 0.05 .. 1.0 (1.0 = reversible tanh, <1.0 = coercivity loop)
    pub hysteresis_k: f32, // [2]: 0.10 .. 2.5 (pinning coercivity width)
    pub alpha_fb: f32,     // [3]: 0.0 .. 0.35 (inter-domain mean-field coupling)
    pub hf_erasure_db: f32, // [4]: 0.0 .. 14.0 (bias-dependent HF self-erasure compression)
    pub head_bump_hz: f32, // [5]: 35.0 .. 140.0 (IPS contour resonance Hz)
    pub head_bump_db: f32, // [6]: 0.0 .. 8.0
    pub wow_rate_hz: f32,  // [7]: 0.1 .. 4.0
    pub wow_depth_samples: f32, // [8]: 0.0 .. 80.0
    pub flutter_rate_hz: f32, // [9]: 4.0 .. 25.0
    pub flutter_depth_samples: f32, // [10]: 0.0 .. 16.0
    pub output_gain: f32,  // [11]: 0.1 .. 4.0
    pub dc_hpf_hz: f32, // [12]: 0.0 (off) or 10..120 Hz (4th-order Butterworth reproduce-head HPF)
}

impl Default for TapeMachineParams {
    fn default() -> Self {
        Self {
            drive: 1.35,
            hysteresis_c: 0.45,
            hysteresis_k: 0.55,
            alpha_fb: 0.08,
            hf_erasure_db: 4.5,
            head_bump_hz: 62.0,
            head_bump_db: 2.5,
            wow_rate_hz: 0.85,
            wow_depth_samples: 6.0,
            flutter_rate_hz: 8.5,
            flutter_depth_samples: 1.2,
            output_gain: 1.0,
            dc_hpf_hz: 0.0,
        }
    }
}

impl TapeMachineParams {
    pub fn from_slice_12(p: &[f32]) -> Self {
        if p.len() < TAPE_PARAMS_LEN {
            return Self::default();
        }
        Self {
            drive: p[0],
            hysteresis_c: p[1],
            hysteresis_k: p[2],
            alpha_fb: p[3],
            hf_erasure_db: p[4],
            head_bump_hz: p[5],
            head_bump_db: p[6],
            wow_rate_hz: p[7],
            wow_depth_samples: p[8],
            flutter_rate_hz: p[9],
            flutter_depth_samples: p[10],
            output_gain: p[11],
            dc_hpf_hz: if p.len() >= TAPE_PARAMS_V2_LEN {
                p[12]
            } else {
                0.0
            },
        }
    }

    pub fn from_slice_13(p: &[f32]) -> Self {
        Self::from_slice_12(p)
    }
}

#[derive(Clone, Copy, Default)]
struct TapeChanState {
    pre_lp: f32,
    de_lp: f32,
    h_prev: f32,
    m_prev: f32,
    hb_ic1: f32,
    hb_ic2: f32,
    hp1_ic1: f32,
    hp1_ic2: f32,
    hp2_ic1: f32,
    hp2_ic2: f32,
}

pub struct TapeMachineEngine {
    pub sr: f32,
    pub params: TapeMachineParams,
    pub head_fir_enabled: bool,
    pub head_fir_l: [f32; TAPE_HEAD_FIR_LEN],
    pub head_fir_r: [f32; TAPE_HEAD_FIR_LEN],
    ch_l: TapeChanState,
    ch_r: TapeChanState,
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    wp: usize,
    wow_phase: f32,
    flut_phase: f32,
    fir_hist_l: [f32; TAPE_HEAD_FIR_LEN * 2],
    fir_hist_r: [f32; TAPE_HEAD_FIR_LEN * 2],
    fir_pos: usize,
}

impl TapeMachineEngine {
    pub fn new(sr: f32) -> Self {
        let mut head_fir_l = [0.0; TAPE_HEAD_FIR_LEN];
        let mut head_fir_r = [0.0; TAPE_HEAD_FIR_LEN];
        head_fir_l[0] = 1.0;
        head_fir_r[0] = 1.0;
        Self {
            sr,
            params: TapeMachineParams::default(),
            head_fir_enabled: false,
            head_fir_l,
            head_fir_r,
            ch_l: TapeChanState::default(),
            ch_r: TapeChanState::default(),
            buf_l: vec![0.0; TAPE_BUF_LEN],
            buf_r: vec![0.0; TAPE_BUF_LEN],
            wp: 0,
            wow_phase: 0.0,
            flut_phase: 0.0,
            fir_hist_l: [0.0; TAPE_HEAD_FIR_LEN * 2],
            fir_hist_r: [0.0; TAPE_HEAD_FIR_LEN * 2],
            fir_pos: 0,
        }
    }

    pub fn reset(&mut self) {
        self.ch_l = TapeChanState::default();
        self.ch_r = TapeChanState::default();
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.wp = 0;
        self.wow_phase = 0.0;
        self.flut_phase = 0.0;
        self.fir_hist_l = [0.0; TAPE_HEAD_FIR_LEN * 2];
        self.fir_hist_r = [0.0; TAPE_HEAD_FIR_LEN * 2];
        self.fir_pos = 0;
    }

    #[inline(always)]
    fn jiles_atherton_step(h: f32, c: f32, k: f32, alpha: f32, st: &mut TapeChanState) -> f32 {
        let dh = h - st.h_prev;
        st.h_prev = h;
        if dh.abs() < 1e-8 {
            return st.m_prev;
        }
        let dir = if dh >= 0.0 { 1.0_f32 } else { -1.0_f32 };
        let c_cl = c.clamp(0.02, 1.0);
        let inv_k = 1.0_f32 / k.max(0.08);
        let al = alpha.clamp(0.0, 0.40);

        let dm_dh = |h_val: f32, m_val: f32| -> f32 {
            let he = h_val + al * m_val;
            let th = fast_tanh(he);
            let sech2 = (1.0_f32 - th * th).max(0.0);
            let irrev = ((th - m_val) * dir).max(0.0) * inv_k;
            (1.0_f32 - c_cl) * irrev + c_cl * sech2
        };

        // 2-stage Heun / RK2 integration (unconditionally stable & bounded in [-1, +1])
        let s1 = dm_dh(h - dh, st.m_prev);
        let m_mid = (st.m_prev + 0.5_f32 * dh * s1).clamp(-1.05, 1.05);
        let s2 = dm_dh(h - 0.5_f32 * dh, m_mid);
        let m_next = (st.m_prev + dh * s2).clamp(-1.0, 1.0);
        st.m_prev = m_next;
        m_next
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn process_chan(
        x: f32,
        p: &TapeMachineParams,
        a_hf: f32,
        hf_boost: f32,
        g_hb: f32,
        hb_gain: f32,
        g_hp: f32,
        use_hp: bool,
        st: &mut TapeChanState,
    ) -> f32 {
        // 1. Complementary HF self-erasure pre-emphasis (> 2.4 kHz enters tape core hotter)
        st.pre_lp = a_hf * st.pre_lp + (1.0 - a_hf) * x;
        let x_hi = x - st.pre_lp;
        let x_pre = st.pre_lp + hf_boost * x_hi;

        // 2. Dynamic Jiles-Atherton magnetic hysteresis normalized to small-signal unity gain
        let drv = p.drive.max(0.10);
        let m =
            Self::jiles_atherton_step(x_pre * drv, p.hysteresis_c, p.hysteresis_k, p.alpha_fb, st);
        let y_mag = m / drv;

        // 3. Exact complementary HF de-emphasis (100% flat at small signal, smooth HF compression when driven!)
        st.de_lp = a_hf * st.de_lp + (1.0 - a_hf) * y_mag;
        let y_hi = y_mag - st.de_lp;
        let y_de = st.de_lp + (y_hi / hf_boost.max(1.0));

        // 4. IPS Head-Bump resonant ZDF bell (Q = 1.6)
        let mut y_out = if hb_gain > 1e-4 {
            let k_q = 1.0_f32 / 1.6_f32;
            let a1 = 1.0_f32 / (1.0_f32 + g_hb * (g_hb + k_q));
            let a2 = g_hb * a1;
            let a3 = g_hb * a2;
            let v3 = y_de - st.hb_ic2;
            let v1 = a1 * st.hb_ic1 + a2 * v3;
            let v2 = st.hb_ic2 + a2 * st.hb_ic1 + a3 * v3;
            st.hb_ic1 = 2.0 * v1 - st.hb_ic1;
            st.hb_ic2 = 2.0 * v2 - st.hb_ic2;
            // Normalized bandpass peak = k_q * v1 has unity gain at resonance
            (y_de + hb_gain * (k_q * v1)) * p.output_gain
        } else {
            y_de * p.output_gain
        };

        // 5. Optional 4th-order Butterworth AC-coupling reproduce-head HPF (2 cascaded Cytomic ZDF SVFs)
        if use_hp {
            const K1: f32 = 1.847_759_1_f32; // 1 / Q1 (Q1 = 0.5411961)
            const K2: f32 = 0.765_366_85_f32; // 1 / Q2 (Q2 = 1.3065630)
            let a1_1 = 1.0_f32 / (1.0_f32 + g_hp * (g_hp + K1));
            let a2_1 = g_hp * a1_1;
            let a3_1 = g_hp * a2_1;
            let v3_1 = y_out - st.hp1_ic2;
            let v1_1 = a1_1 * st.hp1_ic1 + a2_1 * v3_1;
            let v2_1 = st.hp1_ic2 + a2_1 * st.hp1_ic1 + a3_1 * v3_1;
            st.hp1_ic1 = 2.0 * v1_1 - st.hp1_ic1;
            st.hp1_ic2 = 2.0 * v2_1 - st.hp1_ic2;
            let hp1 = y_out - K1 * v1_1 - v2_1;

            let a1_2 = 1.0_f32 / (1.0_f32 + g_hp * (g_hp + K2));
            let a2_2 = g_hp * a1_2;
            let a3_2 = g_hp * a2_2;
            let v3_2 = hp1 - st.hp2_ic2;
            let v1_2 = a1_2 * st.hp2_ic1 + a2_2 * v3_2;
            let v2_2 = st.hp2_ic2 + a2_2 * st.hp2_ic1 + a3_2 * v3_2;
            st.hp2_ic1 = 2.0 * v1_2 - st.hp2_ic1;
            st.hp2_ic2 = 2.0 * v2_2 - st.hp2_ic2;
            y_out = hp1 - K2 * v1_2 - v2_2;
        }
        y_out
    }

    #[inline(always)]
    pub fn process_sample(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let sr_safe = self.sr.max(8_000.0);
        let p = self.params;
        const LN10_OVER_20: f32 = std::f32::consts::LN_10 / 20.0_f32;

        let a_hf = fast_exp(-2.0 * PI * 2_400.0 / sr_safe);
        let hf_boost = fast_exp(p.hf_erasure_db.clamp(0.0, 18.0) * LN10_OVER_20);
        let g_hb = fast_tan_svf(PI * p.head_bump_hz.clamp(25.0, 300.0) / sr_safe);
        let hb_gain = fast_exp(p.head_bump_db.clamp(0.0, 12.0) * LN10_OVER_20) - 1.0_f32;
        let use_hp = p.dc_hpf_hz > 0.5;
        let g_hp = if use_hp {
            fast_tan_svf(PI * p.dc_hpf_hz.clamp(5.0, 200.0) / sr_safe)
        } else {
            0.0
        };

        let tl = Self::process_chan(
            in_l,
            &p,
            a_hf,
            hf_boost,
            g_hb,
            hb_gain,
            g_hp,
            use_hp,
            &mut self.ch_l,
        );
        let tr = Self::process_chan(
            in_r,
            &p,
            a_hf,
            hf_boost,
            g_hb,
            hb_gain,
            g_hp,
            use_hp,
            &mut self.ch_r,
        );

        // Transport Wow + Flutter fractional Hermite delay
        self.wp = (self.wp + 1) & (TAPE_BUF_LEN - 1);
        self.buf_l[self.wp] = tl;
        self.buf_r[self.wp] = tr;

        let w_d = p.wow_depth_samples.clamp(0.0, 200.0);
        let f_d = p.flutter_depth_samples.clamp(0.0, 40.0);
        let (mut out_l, mut out_r) = if w_d <= 1e-4 && f_d <= 1e-4 {
            (tl, tr)
        } else {
            let center = w_d + f_d + 2.0_f32;
            let mod_off = w_d * fast_sin_2pi(self.wow_phase) + f_d * fast_sin_2pi(self.flut_phase);
            let d_samp = (center + mod_off).clamp(1.0, (TAPE_BUF_LEN - 8) as f32);

            self.wow_phase += p.wow_rate_hz.max(0.0) / sr_safe;
            if self.wow_phase >= 1.0 {
                self.wow_phase -= self.wow_phase.floor();
            }
            self.flut_phase += p.flutter_rate_hz.max(0.0) / sr_safe;
            if self.flut_phase >= 1.0 {
                self.flut_phase -= self.flut_phase.floor();
            }

            (
                read_hermite_4pt(&self.buf_l, self.wp, d_samp),
                read_hermite_4pt(&self.buf_r, self.wp, d_samp),
            )
        };

        if self.head_fir_enabled {
            self.fir_pos = if self.fir_pos == 0 {
                TAPE_HEAD_FIR_LEN - 1
            } else {
                self.fir_pos - 1
            };
            let p0 = self.fir_pos;
            self.fir_hist_l[p0] = out_l;
            self.fir_hist_l[p0 + TAPE_HEAD_FIR_LEN] = out_l;
            self.fir_hist_r[p0] = out_r;
            self.fir_hist_r[p0 + TAPE_HEAD_FIR_LEN] = out_r;
            out_l = dot_f32(
                &self.head_fir_l,
                &self.fir_hist_l[p0..p0 + TAPE_HEAD_FIR_LEN],
            );
            out_r = dot_f32(
                &self.head_fir_r,
                &self.fir_hist_r[p0..p0 + TAPE_HEAD_FIR_LEN],
            );
        }

        (out_l, out_r)
    }
}

// ============================================================================
// 6. Bias-Starve Sputter Fuzz & Analog Octave-Up Rectifier (`FuzzRectifierEngine`)
// ============================================================================

pub const FUZZ_PARAMS_LEN: usize = 10;

#[derive(Clone, Copy, Debug)]
pub struct FuzzRectifierParams {
    pub drive: f32,           // [0]: 1.0 .. 80.0
    pub gate_threshold: f32,  // [1]: 0.0 .. 1.5 (dead-zone Velcro sputter gate threshold)
    pub bias_shift: f32,      // [2]: -1.5 .. +1.5 (dynamic transistor collector bias starve)
    pub bias_tau_ms: f32,     // [3]: 2.0 .. 250.0
    pub octave_rect_mix: f32, // [4]: 0.0 .. 1.0 (0 = standard fuzz, 1.0 = full Octavia rectifier)
    pub rail_cp: f32,         // [5]: 0.1 .. 2.0
    pub rail_cn: f32,         // [6]: 0.1 .. 2.0
    pub input_lpf_hz: f32,    // [7]: 400.0 .. 20000.0 (guitar pickup impedance roll-off)
    pub tone_lpf_hz: f32,     // [8]: 400.0 .. 18000.0 (post-fuzz tone control)
    pub output_gain: f32,     // [9]: 0.05 .. 4.0
}

impl Default for FuzzRectifierParams {
    fn default() -> Self {
        Self {
            drive: 18.0,
            gate_threshold: 0.18,
            bias_shift: 0.35,
            bias_tau_ms: 28.0,
            octave_rect_mix: 0.0,
            rail_cp: 0.65,
            rail_cn: 0.48,
            input_lpf_hz: 4_800.0,
            tone_lpf_hz: 2_600.0,
            output_gain: 0.85,
        }
    }
}

impl FuzzRectifierParams {
    pub fn from_slice_10(p: &[f32]) -> Self {
        if p.len() < FUZZ_PARAMS_LEN {
            return Self::default();
        }
        Self {
            drive: p[0],
            gate_threshold: p[1],
            bias_shift: p[2],
            bias_tau_ms: p[3],
            octave_rect_mix: p[4],
            rail_cp: p[5],
            rail_cn: p[6],
            input_lpf_hz: p[7],
            tone_lpf_hz: p[8],
            output_gain: p[9],
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct FuzzRectifierEngine {
    pub sr: f32,
    pub params: FuzzRectifierParams,
    in_lp: f32,
    bias_env: f32,
    dc_x1: f32,
    dc_y1: f32,
    adaa_prev: f32,
    post_lp: f32,
}

impl FuzzRectifierEngine {
    pub fn new(sr: f32) -> Self {
        Self {
            sr,
            params: FuzzRectifierParams::default(),
            ..Self::default()
        }
    }

    pub fn reset(&mut self) {
        self.in_lp = 0.0;
        self.bias_env = 0.0;
        self.dc_x1 = 0.0;
        self.dc_y1 = 0.0;
        self.adaa_prev = 0.0;
        self.post_lp = 0.0;
    }

    #[inline(always)]
    pub fn process_sample(&mut self, x_in: f32) -> f32 {
        let sr_safe = self.sr.max(8_000.0);
        let p = self.params;

        // 1. Guitar pickup impedance loading LPF
        let a_in = fast_exp(-2.0 * PI * p.input_lpf_hz.clamp(250.0, sr_safe * 0.44) / sr_safe);
        self.in_lp = a_in * self.in_lp + (1.0 - a_in) * x_in;

        // 2. High-gain fuzz drive + smooth zero-slope dead-zone sputter gate: g(u) = u - thr * tanh(u / thr)
        let u = self.in_lp * p.drive.max(0.2);
        let gate = p.gate_threshold.max(0.0);
        let u_gated = if gate > 1e-4 {
            u - gate * fast_tanh(u / gate)
        } else {
            u
        };

        // 3. Dynamic bias-starve envelope shift
        let a_bias = fast_exp(-1.0 / ((p.bias_tau_ms.max(1.0) * 0.001) * sr_safe));
        self.bias_env = a_bias * self.bias_env + (1.0 - a_bias) * u_gated.abs().min(4.0);
        let u_biased = u_gated + p.bias_shift * self.bias_env;

        // 4. Optional analog octave-up transformer/diode full-wave rectifier + 25 Hz DC blocker
        let oct = p.octave_rect_mix.clamp(0.0, 1.0);
        let rect = (u_biased * u_biased + 1.0e-5_f32).sqrt() - 3.162_277_6e-3_f32;
        let u_mixed = (1.0 - oct) * u_biased + oct * rect;

        let a_dc = fast_exp(-2.0 * PI * 25.0 / sr_safe);
        let u_ac = a_dc * (self.dc_y1 + u_mixed - self.dc_x1);
        self.dc_x1 = u_mixed;
        self.dc_y1 = u_ac;

        // 5. Asymmetric 1st-order ADAA transistor saturation + post-fuzz tone LPF
        let y_clip = adaa_soft_sat_sample(
            u_ac,
            &mut self.adaa_prev,
            p.rail_cp.max(0.05),
            p.rail_cn.max(0.05),
        );
        let a_post = fast_exp(-2.0 * PI * p.tone_lpf_hz.clamp(250.0, sr_safe * 0.44) / sr_safe);
        self.post_lp = a_post * self.post_lp + (1.0 - a_post) * y_clip;
        self.post_lp * p.output_gain
    }
}
