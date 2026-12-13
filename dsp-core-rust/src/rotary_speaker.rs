//! Zero-Allocation, Zero-`libm` Dual-Rotor Leslie Rotary Speaker Engine (`RotarySpeakerEngine`).
//!
//! Models a classic dual-rotor rotating speaker cabinet (e.g. 122 / 147 architecture):
//! - Input tube preamp drive with optional 1st-order ADAA soft saturation
//! - 2nd-order Linkwitz-Riley (critically damped Cytomic TPT SVF, `Q = 0.5`) crossover
//!   splitting the signal cleanly into independent **Treble Horn** and **Bass Drum** rotors
//!   with exact flat allpass magnitude summation (`|LP - HP| == 1`)
//! - Independent Horn & Drum rotation rates (`horn_rate_hz`, `drum_rate_hz`), quadrature/angled
//!   stereo microphone spacing (`stereo_spread` in cycles), fractional Hermite **Doppler pitch/delay FM**,
//!   directional cabinet baffle **AM**, and rear-facing off-axis **HF air-absorption LPF modulation**
//!
//! Flat parameter layout (`ROTARY_PARAMS_LEN = 16`):
//! - `[0]`  `preamp_drive` (`0.2 .. 8.0`, default `1.0`)
//! - `[1]`  `preamp_sat_rail` (`0.1 .. 100.0`, `>= 20.0` = clean linear, `< 20.0` = ADAA tube warmth)
//! - `[2]`  `crossover_hz` (`250.0 .. 2500.0`, default `800.0`)
//! - `[3]`  `horn_rate_hz` (`0.05 .. 12.0`, default `6.2`)
//! - `[4]`  `drum_rate_hz` (`0.05 .. 10.0`, default `5.4`)
//! - `[5]`  `horn_doppler_samples` (`0.0 .. 120.0`, default `22.0`)
//! - `[6]`  `drum_doppler_samples` (`0.0 .. 80.0`, default `10.0`)
//! - `[7]`  `horn_am_depth` (`0.0 .. 0.95`, default `0.55`)
//! - `[8]`  `drum_am_depth` (`0.0 .. 0.95`, default `0.35`)
//! - `[9]`  `horn_lpf_mod_hz` (`500.0 .. 18000.0`, default `2400.0`)
//! - `[10]` `stereo_spread` (`0.0 .. 0.5`, mic phase offset in cycles; `0.25` = 90 deg, `0.5` = 180 deg)
//! - `[11]` `horn_phase0` (`0.0 .. 1.0`, initial horn phase in cycles)
//! - `[12]` `drum_phase0` (`0.0 .. 1.0`, initial drum phase in cycles)
//! - `[13]` `horn_level` (`0.0 .. 2.5`, default `1.0`)
//! - `[14]` `drum_level` (`0.0 .. 2.5`, default `1.0`)
//! - `[15]` `output_gain` (`0.0 .. 4.0`, default `1.0`)

use crate::simd_ops::{
    adaa_soft_sat_sample, dot_f32, fast_cos_2pi, fast_exp, fast_tan_svf, read_hermite_4pt,
    DenormalGuard,
};

pub const ROTARY_PARAMS_LEN: usize = 16;
pub const ROTARY_PARAMS_V2_LEN: usize = 17;
pub const ROTARY_PARAMS_V3_LEN: usize = 18;
pub const ROTARY_CAB_FIR_LEN: usize = 64;
const ROTARY_BUF_LEN: usize = 512;
const ROTARY_BUF_MASK: usize = ROTARY_BUF_LEN - 1;
pub const ROTARY_CENTER_DELAY: f32 = 64.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RotarySpeakerParams {
    pub preamp_drive: f32,
    pub preamp_sat_rail: f32,
    pub crossover_hz: f32,
    pub horn_rate_hz: f32,
    pub drum_rate_hz: f32,
    pub horn_doppler_samples: f32,
    pub drum_doppler_samples: f32,
    pub horn_am_depth: f32,
    pub drum_am_depth: f32,
    pub horn_lpf_mod_hz: f32,
    pub stereo_spread: f32,
    pub horn_phase0: f32,
    pub drum_phase0: f32,
    pub horn_level: f32,
    pub drum_level: f32,
    pub output_gain: f32,
    pub drum_delay_offset: f32, // [16]: offset relative to horn_center_samples (0.0 = time-aligned)
    pub horn_center_samples: f32, // [17]: acoustic horn center delay in samples (default 64.0)
}

impl Default for RotarySpeakerParams {
    fn default() -> Self {
        Self {
            preamp_drive: 1.0,
            preamp_sat_rail: 100.0,
            crossover_hz: 800.0,
            horn_rate_hz: 6.2,
            drum_rate_hz: 5.4,
            horn_doppler_samples: 22.0,
            drum_doppler_samples: 10.0,
            horn_am_depth: 0.55,
            drum_am_depth: 0.35,
            horn_lpf_mod_hz: 2400.0,
            stereo_spread: 0.25,
            horn_phase0: 0.0,
            drum_phase0: 0.0,
            horn_level: 1.0,
            drum_level: 1.0,
            output_gain: 1.0,
            drum_delay_offset: 0.0,
            horn_center_samples: ROTARY_CENTER_DELAY,
        }
    }
}

impl RotarySpeakerParams {
    pub fn from_slice_16(p: &[f32]) -> Self {
        if p.len() < ROTARY_PARAMS_LEN {
            return Self::default();
        }
        Self {
            preamp_drive: p[0],
            preamp_sat_rail: p[1],
            crossover_hz: p[2],
            horn_rate_hz: p[3],
            drum_rate_hz: p[4],
            horn_doppler_samples: p[5],
            drum_doppler_samples: p[6],
            horn_am_depth: p[7],
            drum_am_depth: p[8],
            horn_lpf_mod_hz: p[9],
            stereo_spread: p[10],
            horn_phase0: p[11],
            drum_phase0: p[12],
            horn_level: p[13],
            drum_level: p[14],
            output_gain: p[15],
            drum_delay_offset: 0.0,
            horn_center_samples: ROTARY_CENTER_DELAY,
        }
    }

    pub fn from_slice_17(p: &[f32]) -> Self {
        if p.len() < ROTARY_PARAMS_V2_LEN {
            return Self::from_slice_16(p);
        }
        let mut out = Self::from_slice_16(p);
        out.drum_delay_offset = p[16];
        out
    }

    pub fn from_slice_18(p: &[f32]) -> Self {
        if p.len() < ROTARY_PARAMS_V3_LEN {
            return Self::from_slice_17(p);
        }
        let mut out = Self::from_slice_17(p);
        if p[17] > 1.0 {
            out.horn_center_samples = p[17];
        }
        out
    }
}

pub struct RotarySpeakerEngine {
    pub sr: f32,
    pub params: RotarySpeakerParams,
    // Preamp ADAA state (mono-summed cabinet input, authentic to physical single-input Leslie)
    adaa_prev: f32,
    // 2nd-order Linkwitz-Riley TPT SVF crossover state (Q = 0.5 -> k = 2.0)
    xover_ic1: f32,
    xover_ic2: f32,
    // Horn and Drum circular delay lines for Doppler pitch/delay FM
    horn_buf: [f32; ROTARY_BUF_LEN],
    drum_buf: [f32; ROTARY_BUF_LEN],
    wp: usize,
    // Rear-facing off-axis 1-pole HF darkening LPF states (Left & Right mics)
    horn_lp_l: f32,
    horn_lp_r: f32,
    // Optional 64-tap zero-allocation SIMD wood-cabinet & stereo microphone coloration FIR
    pub cab_fir_enabled: bool,
    pub cab_fir_l: [f32; ROTARY_CAB_FIR_LEN],
    pub cab_fir_r: [f32; ROTARY_CAB_FIR_LEN],
    cab_hist_l: [f32; ROTARY_CAB_FIR_LEN * 2],
    cab_hist_r: [f32; ROTARY_CAB_FIR_LEN * 2],
    cab_wp: usize,
    // Free-running rotor phases in [0, 1)
    horn_phase: f32,
    drum_phase: f32,
    phase_initialized: bool,
    // Cached zero-libm filter coefficients
    cached_xover_hz: f32,
    xo_a1: f32,
    xo_a2: f32,
    xo_a3: f32,
    cached_lpf_hz: f32,
    a_horn_lpf: f32,
}

impl RotarySpeakerEngine {
    pub fn new(sr: f32) -> Self {
        let mut id_fir = [0.0_f32; ROTARY_CAB_FIR_LEN];
        id_fir[0] = 1.0;
        let mut eng = Self {
            sr: sr.max(8_000.0),
            params: RotarySpeakerParams::default(),
            adaa_prev: 0.0,
            xover_ic1: 0.0,
            xover_ic2: 0.0,
            horn_buf: [0.0; ROTARY_BUF_LEN],
            drum_buf: [0.0; ROTARY_BUF_LEN],
            wp: 0,
            horn_lp_l: 0.0,
            horn_lp_r: 0.0,
            cab_fir_enabled: false,
            cab_fir_l: id_fir,
            cab_fir_r: id_fir,
            cab_hist_l: [0.0; ROTARY_CAB_FIR_LEN * 2],
            cab_hist_r: [0.0; ROTARY_CAB_FIR_LEN * 2],
            cab_wp: 0,
            horn_phase: 0.0,
            drum_phase: 0.0,
            phase_initialized: false,
            cached_xover_hz: -1.0,
            xo_a1: 0.0,
            xo_a2: 0.0,
            xo_a3: 0.0,
            cached_lpf_hz: -1.0,
            a_horn_lpf: 0.0,
        };
        eng.update_coeffs();
        eng
    }

    pub fn reset(&mut self) {
        self.adaa_prev = 0.0;
        self.xover_ic1 = 0.0;
        self.xover_ic2 = 0.0;
        self.horn_buf.fill(0.0);
        self.drum_buf.fill(0.0);
        self.wp = 0;
        self.horn_lp_l = 0.0;
        self.horn_lp_r = 0.0;
        self.cab_hist_l = [0.0; ROTARY_CAB_FIR_LEN * 2];
        self.cab_hist_r = [0.0; ROTARY_CAB_FIR_LEN * 2];
        self.cab_wp = 0;
        self.horn_phase = wrap_unit_phase(self.params.horn_phase0);
        self.drum_phase = wrap_unit_phase(self.params.drum_phase0);
        self.phase_initialized = true;
    }

    #[inline]
    fn update_coeffs(&mut self) {
        let sr = self.sr.max(8_000.0);
        let xo_hz = self
            .params
            .crossover_hz
            .clamp(200.0, (sr * 0.35).min(4_000.0));
        if (xo_hz - self.cached_xover_hz).abs() > 1e-3 {
            let g = fast_tan_svf(std::f32::consts::PI * xo_hz / sr);
            // Q = 0.5 => k = 2.0 (exact 2nd-order Linkwitz-Riley crossover)
            let k = 2.0_f32;
            let a1 = 1.0 / (1.0 + g * (g + k));
            let a2 = g * a1;
            let a3 = g * a2;
            self.xo_a1 = a1;
            self.xo_a2 = a2;
            self.xo_a3 = a3;
            self.cached_xover_hz = xo_hz;
        }
        let lpf_hz = self
            .params
            .horn_lpf_mod_hz
            .clamp(350.0, (sr * 0.45).min(20_000.0));
        if (lpf_hz - self.cached_lpf_hz).abs() > 1e-2 {
            self.a_horn_lpf = fast_exp(-2.0 * std::f32::consts::PI * lpf_hz / sr);
            self.cached_lpf_hz = lpf_hz;
        }
    }

    #[inline]
    pub fn process_sample(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        self.update_coeffs();
        if !self.phase_initialized {
            self.horn_phase = wrap_unit_phase(self.params.horn_phase0);
            self.drum_phase = wrap_unit_phase(self.params.drum_phase0);
            self.phase_initialized = true;
        }

        let sr = self.sr.max(8_000.0);
        // 1. Single-cabinet preamp drive + optional 1st-order ADAA tube saturation
        let x_mono = 0.5 * (in_l + in_r);
        let drv = self.params.preamp_drive.clamp(0.1, 12.0);
        let rail = self.params.preamp_sat_rail.clamp(0.05, 100.0);
        let u = x_mono * drv;
        let pre = if rail < 20.0 {
            let y_sat = adaa_soft_sat_sample(u, &mut self.adaa_prev, rail, rail);
            y_sat / drv
        } else {
            self.adaa_prev = u;
            x_mono
        };

        // 2. 2nd-order Linkwitz-Riley crossover (LP = Bass Drum, HP = Treble Horn)
        let v3 = pre - self.xover_ic2;
        let v1 = self.xo_a1 * self.xover_ic1 + self.xo_a2 * v3;
        let v2 = self.xover_ic2 + self.xo_a2 * self.xover_ic1 + self.xo_a3 * v3;
        self.xover_ic1 = 2.0 * v1 - self.xover_ic1;
        self.xover_ic2 = 2.0 * v2 - self.xover_ic2;
        let drum_in = v2;
        let horn_in = pre - 2.0 * v1 - v2;

        // 3. Push Horn and Drum samples into Doppler delay lines
        self.wp = (self.wp + 1) & ROTARY_BUF_MASK;
        self.horn_buf[self.wp] = horn_in;
        self.drum_buf[self.wp] = drum_in;

        let h_center = if self.params.horn_center_samples > 1.0 {
            self.params.horn_center_samples.clamp(16.0, 320.0)
        } else {
            ROTARY_CENTER_DELAY
        };
        let d_center = (h_center + self.params.drum_delay_offset).clamp(1.0, 384.0);
        let h_dop = self.params.horn_doppler_samples.clamp(0.0, 160.0);
        let d_dop = self.params.drum_doppler_samples.clamp(0.0, 120.0);

        let spread = wrap_unit_phase(self.params.stereo_spread);
        let ph_h_l = self.horn_phase;
        let ph_h_r = wrap_unit_phase(ph_h_l + spread);
        let ph_d_l = self.drum_phase;
        let ph_d_r = wrap_unit_phase(ph_d_l + spread);

        let cos_hl = fast_cos_2pi(ph_h_l);
        let cos_hr = fast_cos_2pi(ph_h_r);
        let cos_dl = fast_cos_2pi(ph_d_l);
        let cos_dr = fast_cos_2pi(ph_d_r);

        // Doppler delay is shortest when rotor points directly at microphone (`cos = +1`)
        let d_hl = (h_center - h_dop * cos_hl).clamp(1.0, (ROTARY_BUF_LEN - 8) as f32);
        let d_hr = (h_center - h_dop * cos_hr).clamp(1.0, (ROTARY_BUF_LEN - 8) as f32);
        let d_dl = (d_center - d_dop * cos_dl).clamp(1.0, (ROTARY_BUF_LEN - 8) as f32);
        let d_dr = (d_center - d_dop * cos_dr).clamp(1.0, (ROTARY_BUF_LEN - 8) as f32);

        let horn_raw_l = read_hermite_4pt(&self.horn_buf, self.wp, d_hl);
        let horn_raw_r = read_hermite_4pt(&self.horn_buf, self.wp, d_hr);
        let drum_raw_l = read_hermite_4pt(&self.drum_buf, self.wp, d_dl);
        let drum_raw_r = read_hermite_4pt(&self.drum_buf, self.wp, d_dr);

        // 4. Rear-facing off-axis horn baffle HF darkening (smooth LPF crossfade as horn faces away)
        let a_lp = self.a_horn_lpf;
        let b_lp = 1.0 - a_lp;
        self.horn_lp_l = a_lp * self.horn_lp_l + b_lp * horn_raw_l;
        self.horn_lp_r = a_lp * self.horn_lp_r + b_lp * horn_raw_r;
        let use_lpf_mod = self.params.horn_lpf_mod_hz < 17_500.0;
        let (horn_eq_l, horn_eq_r) = if use_lpf_mod {
            let dark_l = 0.5 * (1.0 - cos_hl);
            let dark_r = 0.5 * (1.0 - cos_hr);
            (
                horn_raw_l + dark_l * (self.horn_lp_l - horn_raw_l),
                horn_raw_r + dark_r * (self.horn_lp_r - horn_raw_r),
            )
        } else {
            (horn_raw_l, horn_raw_r)
        };

        // 5. Directional cabinet baffle AM modulation + phase-coherent LR2 sum (`horn - drum`)
        let h_am = self.params.horn_am_depth.clamp(0.0, 2.0);
        let d_am = self.params.drum_am_depth.clamp(0.0, 2.0);
        let g_hl = if h_am <= 0.95 {
            (1.0 + h_am * cos_hl).max(0.05)
        } else {
            1.0 + h_am * cos_hl
        };
        let g_hr = if h_am <= 0.95 {
            (1.0 + h_am * cos_hr).max(0.05)
        } else {
            1.0 + h_am * cos_hr
        };
        let g_dl = if d_am <= 0.95 {
            (1.0 + d_am * cos_dl).max(0.05)
        } else {
            1.0 + d_am * cos_dl
        };
        let g_dr = if d_am <= 0.95 {
            (1.0 + d_am * cos_dr).max(0.05)
        } else {
            1.0 + d_am * cos_dr
        };

        let h_lvl = self.params.horn_level.clamp(-4.0, 4.0);
        let d_lvl = self.params.drum_level.clamp(-4.0, 4.0);
        let out_g = self.params.output_gain.clamp(0.0, 8.0);

        let raw_l = (horn_eq_l * g_hl * h_lvl - drum_raw_l * g_dl * d_lvl) * out_g;
        let raw_r = (horn_eq_r * g_hr * h_lvl - drum_raw_r * g_dr * d_lvl) * out_g;

        let (out_l, out_r) = if self.cab_fir_enabled {
            let cw = (self.cab_wp + ROTARY_CAB_FIR_LEN - 1) & (ROTARY_CAB_FIR_LEN - 1);
            self.cab_wp = cw;
            self.cab_hist_l[cw] = raw_l;
            self.cab_hist_l[cw + ROTARY_CAB_FIR_LEN] = raw_l;
            self.cab_hist_r[cw] = raw_r;
            self.cab_hist_r[cw + ROTARY_CAB_FIR_LEN] = raw_r;
            (
                dot_f32(
                    &self.cab_hist_l[cw..cw + ROTARY_CAB_FIR_LEN],
                    &self.cab_fir_l,
                ),
                dot_f32(
                    &self.cab_hist_r[cw..cw + ROTARY_CAB_FIR_LEN],
                    &self.cab_fir_r,
                ),
            )
        } else {
            (raw_l, raw_r)
        };

        // 6. Advance independent Horn & Drum rotor phases
        let h_rate = self.params.horn_rate_hz.clamp(0.0, 20.0);
        let d_rate = self.params.drum_rate_hz.clamp(0.0, 20.0);
        self.horn_phase = wrap_unit_phase(self.horn_phase + h_rate / sr);
        self.drum_phase = wrap_unit_phase(self.drum_phase + d_rate / sr);

        (out_l, out_r)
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
            let (yl, yr) = self.process_sample(in_l[i], in_r[i]);
            out_l[i] = yl;
            out_r[i] = yr;
        }
    }
}

#[inline]
fn wrap_unit_phase(p: f32) -> f32 {
    let f = p - p.floor();
    if f >= 1.0 {
        0.0
    } else if f < 0.0 {
        f + 1.0
    } else {
        f
    }
}
