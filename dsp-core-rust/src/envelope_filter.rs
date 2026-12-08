//! Dynamic 2-State CdS Vactrol + Nonlinear OTA ZDF TPT Envelope Filter (`EnvelopeFilterEngine`)
//! and Soft-Knee Feed-Forward Dynamics Compressor (`StudioCompressorEngine`).
//!
//! Both engines are 100% zero-allocation and zero-`libm` inside `process_sample()` (hoisted
//! cached filter coefficients + `fast_exp` / `fast_powf_pos` / `fast_log2_pos` / `fast_tan_svf` /
//! `fast_tanh`) and map directly onto `profiler/amp_profiler/time_mod_fx.py`.

use crate::simd_ops::{fast_exp, fast_log2_pos, fast_powf_pos, fast_tan_svf, fast_tanh};
use std::f32::consts::PI;

/// Calibrated physical parameters for a Vactrol + 2-Pole State-Variable Envelope Filter.
///
/// Supports both classic 14-parameter linear-SVF/1-state models (`tau_dark_mem_s <= 0.0` and
/// `ota_rail >= 25.0`) and `v1.2+` 17-parameter 2-state CdS photocell light-history memory +
/// internal OTA nonlinear ZDF TPT SVF models.
#[derive(Clone, Copy, Debug)]
pub struct EnvelopeFilterParams {
    pub f_hp_sc: f32,        // Sidechain high-pass cutoff (Hz)
    pub f_lp_sc: f32,        // Sidechain low-pass cutoff (Hz)
    pub sens_0: f32,         // Base detector sensitivity gain
    pub sens_exp: f32,       // Gain-knob sensitivity exponent
    pub tau_atk_s: f32,      // Rectifier attack time constant (seconds)
    pub tau_rel_s: f32,      // Fast rectifier release time constant (seconds)
    pub tau_opt_s: f32,      // Optical vactrol lag time constant (seconds)
    pub cv_pow: f32,         // Control-voltage nonlinearity exponent
    pub f_min_hz: f32,       // Resting filter cutoff (Hz)
    pub f_max_hz: f32,       // Maximum swept cutoff (Hz)
    pub q_base: f32,         // Resting SVF resonance Q
    pub q_cv: f32,           // Dynamic Q shift vs control voltage
    pub gain_base: f32,      // Output trim
    pub bp_mix: f32,         // 0.0 = pure LP, 1.0 = pure BP
    pub sweep_down: bool,    // Down-sweep inversion flag
    pub tau_dark_mem_s: f32, // CdS photocell dark-history memory lag (s); <= 0 disables 2-state mode
    pub tau_rel_slow_s: f32, // Bright-history slow release ceiling (s) when tau_dark_mem_s > 0
    pub ota_rail: f32,       // Internal OTA feedback saturation rail; >= 25.0 = linear SVF
}

impl Default for EnvelopeFilterParams {
    fn default() -> Self {
        Self {
            f_hp_sc: 65.0,
            f_lp_sc: 450.0,
            sens_0: 22.0,
            sens_exp: 2.8,
            tau_atk_s: 0.008,
            tau_rel_s: 0.240,
            tau_opt_s: 0.014,
            cv_pow: 2.2,
            f_min_hz: 210.0,
            f_max_hz: 1650.0,
            q_base: 4.5,
            q_cv: 0.5,
            gain_base: 1.0,
            bp_mix: 0.25,
            sweep_down: false,
            tau_dark_mem_s: 0.0,
            tau_rel_slow_s: 0.240,
            ota_rail: 100.0,
        }
    }
}

/// Zero-allocation, zero-`libm` 2-State CdS Vactrol + OTA Nonlinear TPT/ZDF Envelope Filter.
#[derive(Clone, Copy)]
pub struct EnvelopeFilterEngine {
    pub active: bool,
    pub sr: f32,
    pub drive_knob: f32, // 0.0 .. 1.0
    pub peak_q_scale: f32,
    pub slow_mult: f32, // 1.0 = Fast response, > 1.0 = Slow optical response
    pub params: EnvelopeFilterParams,

    sc_hp_x1: f32,
    sc_hp_y1: f32,
    sc_lp_y1: f32,
    env_rect: f32,
    env_dark_mem: f32,
    env_opt: f32,
    ic1eq: f32,
    ic2eq: f32,

    // Cached hoisted coefficients (eliminates per-sample exp/powf calls)
    c_sr: f32,
    c_f_hp: f32,
    c_f_lp: f32,
    c_tau_atk: f32,
    c_tau_rel: f32,
    c_tau_opt: f32,
    c_tau_mem: f32,
    c_slow: f32,
    c_drive: f32,
    c_sens_0: f32,
    c_sens_exp: f32,
    a_hp: f32,
    a_lp: f32,
    a_atk: f32,
    a_rel: f32,
    a_opt: f32,
    a_mem: f32,
    sens_eff: f32,
}

impl Default for EnvelopeFilterEngine {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl EnvelopeFilterEngine {
    pub fn new(sr: f32) -> Self {
        let mut eng = Self {
            active: true,
            sr,
            drive_knob: 0.60,
            peak_q_scale: 1.0,
            slow_mult: 1.0,
            params: EnvelopeFilterParams::default(),
            sc_hp_x1: 0.0,
            sc_hp_y1: 0.0,
            sc_lp_y1: 0.0,
            env_rect: 0.0,
            env_dark_mem: 0.0,
            env_opt: 0.0,
            ic1eq: 0.0,
            ic2eq: 0.0,
            c_sr: -1.0,
            c_f_hp: -1.0,
            c_f_lp: -1.0,
            c_tau_atk: -1.0,
            c_tau_rel: -1.0,
            c_tau_opt: -1.0,
            c_tau_mem: -1.0,
            c_slow: -1.0,
            c_drive: -1.0,
            c_sens_0: -1.0,
            c_sens_exp: -1.0,
            a_hp: 0.0,
            a_lp: 0.0,
            a_atk: 0.0,
            a_rel: 0.0,
            a_opt: 0.0,
            a_mem: 0.0,
            sens_eff: 1.0,
        };
        eng.sync_coeffs();
        eng
    }

    pub fn reset(&mut self) {
        self.sc_hp_x1 = 0.0;
        self.sc_hp_y1 = 0.0;
        self.sc_lp_y1 = 0.0;
        self.env_rect = 0.0;
        self.env_dark_mem = 0.0;
        self.env_opt = 0.0;
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
    }

    /// Recomputes hoisted filter/envelope coefficients only when parameters or sample rate change.
    #[inline(always)]
    fn sync_coeffs(&mut self) {
        let sr = self.sr.max(8_000.0);
        let p = &self.params;
        let slow = self.slow_mult.max(0.25);
        let drv = self.drive_knob.clamp(0.0, 1.0);
        if self.c_sr == sr
            && self.c_f_hp == p.f_hp_sc
            && self.c_f_lp == p.f_lp_sc
            && self.c_tau_atk == p.tau_atk_s
            && self.c_tau_rel == p.tau_rel_s
            && self.c_tau_opt == p.tau_opt_s
            && self.c_tau_mem == p.tau_dark_mem_s
            && self.c_slow == slow
            && self.c_drive == drv
            && self.c_sens_0 == p.sens_0
            && self.c_sens_exp == p.sens_exp
        {
            return;
        }
        self.c_sr = sr;
        self.c_f_hp = p.f_hp_sc;
        self.c_f_lp = p.f_lp_sc;
        self.c_tau_atk = p.tau_atk_s;
        self.c_tau_rel = p.tau_rel_s;
        self.c_tau_opt = p.tau_opt_s;
        self.c_tau_mem = p.tau_dark_mem_s;
        self.c_slow = slow;
        self.c_drive = drv;
        self.c_sens_0 = p.sens_0;
        self.c_sens_exp = p.sens_exp;

        self.a_hp = fast_exp(-2.0 * PI * p.f_hp_sc / sr);
        self.a_lp = fast_exp(-2.0 * PI * p.f_lp_sc / sr);
        self.a_atk = fast_exp(-1.0 / (p.tau_atk_s.max(1e-4) * slow * sr));
        self.a_rel = fast_exp(-1.0 / (p.tau_rel_s.max(1e-3) * slow * sr));
        self.a_opt = fast_exp(-1.0 / (p.tau_opt_s.max(1e-4) * slow * sr));
        self.a_mem = if p.tau_dark_mem_s > 0.0 {
            fast_exp(-1.0 / (p.tau_dark_mem_s.max(1e-3) * slow * sr))
        } else {
            0.0
        };
        self.sens_eff = p.sens_0 * fast_powf_pos(0.15 + 0.85 * drv, p.sens_exp);
    }

    /// Processes one sample through the sidechain CdS vactrol detector and OTA nonlinear TPT SVF.
    #[inline(always)]
    pub fn process_sample(&mut self, x_in: f32) -> f32 {
        if !self.active {
            return x_in;
        }
        self.sync_coeffs();
        let sr = self.c_sr;
        let p = &self.params;

        // 1. Sidechain band-pass shaping
        let sc_hp = self.a_hp * (self.sc_hp_y1 + x_in - self.sc_hp_x1);
        self.sc_hp_x1 = x_in;
        self.sc_hp_y1 = sc_hp;
        self.sc_lp_y1 = self.a_lp * self.sc_lp_y1 + (1.0 - self.a_lp) * sc_hp;

        // 2. Attack / Release rectifier + optional 2-State CdS Photocell Dark-History Memory
        let rect = self.sc_lp_y1.abs();
        let coeff = if rect > self.env_rect {
            self.a_atk
        } else if p.tau_dark_mem_s > 0.0 {
            // Bright photocell history slows recovery tail (authentic CdS memory lag)
            let mem_drive = (rect * self.sens_eff).min(1.5);
            self.env_dark_mem = self.a_mem * self.env_dark_mem + (1.0 - self.a_mem) * mem_drive;
            let m01 = self.env_dark_mem.clamp(0.0, 1.0);
            let tau_eff = (p.tau_rel_s + (p.tau_rel_slow_s - p.tau_rel_s) * m01).max(1e-3);
            fast_exp(-1.0 / (tau_eff * self.c_slow * sr))
        } else {
            self.a_rel
        };
        if p.tau_dark_mem_s > 0.0 && rect > self.env_rect {
            let mem_drive = (rect * self.sens_eff).min(1.5);
            self.env_dark_mem = self.a_mem * self.env_dark_mem + (1.0 - self.a_mem) * mem_drive;
        }
        self.env_rect = coeff * self.env_rect + (1.0 - coeff) * rect;
        self.env_opt = self.a_opt * self.env_opt + (1.0 - self.a_opt) * self.env_rect;

        // 3. Control-voltage compression into [0, 1] sweep range
        let raw_cv = (self.env_opt * self.sens_eff).clamp(0.0, 10.0);
        let cv = fast_powf_pos(raw_cv / (1.0 + raw_cv), p.cv_pow.max(0.25));
        let sweep = if p.sweep_down { 1.0 - cv } else { cv };

        let fc = (p.f_min_hz + (p.f_max_hz - p.f_min_hz) * sweep).clamp(40.0, sr * 0.42);
        let q = ((p.q_base + p.q_cv * cv) * self.peak_q_scale).clamp(0.6, 28.0);

        // 4. Unconditionally stable Cytomic TPT/ZDF 2-pole SVF with optional internal OTA rail
        let g = fast_tan_svf(PI * fc / sr);
        let k = 1.0 / q;
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;

        let ic1_nl = if p.ota_rail < 25.0 && p.ota_rail > 1e-4 {
            p.ota_rail * fast_tanh(self.ic1eq / p.ota_rail)
        } else {
            self.ic1eq
        };
        let v3 = x_in - self.ic2eq;
        let v1 = a1 * ic1_nl + a2 * v3;
        let v2 = self.ic2eq + a2 * ic1_nl + a3 * v3;
        self.ic1eq = 2.0 * v1 - ic1_nl;
        self.ic2eq = 2.0 * v2 - self.ic2eq;

        let lp = v2;
        let bp = v1;
        let mix_bp = p.bp_mix.clamp(0.0, 1.0);
        ((1.0 - mix_bp) * lp + mix_bp * bp) * p.gain_base
    }
}

/// Zero-allocation, zero-`libm` Soft-Knee Feed-Forward Studio Dynamics Compressor.
#[derive(Clone, Copy, Debug)]
pub struct StudioCompressorEngine {
    pub active: bool,
    pub sr: f32,
    pub threshold_db: f32,
    pub ratio: f32,
    pub knee_db: f32,
    pub attack_ms: f32,
    pub release_ms: f32,
    pub makeup_db: f32,
    pub mix: f32,

    gr_db_state: f32,
    c_sr: f32,
    c_atk_ms: f32,
    c_rel_ms: f32,
    a_atk: f32,
    a_rel: f32,
}

impl Default for StudioCompressorEngine {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl StudioCompressorEngine {
    pub fn new(sr: f32) -> Self {
        let mut eng = Self {
            active: true,
            sr,
            threshold_db: -18.0,
            ratio: 4.0,
            knee_db: 6.0,
            attack_ms: 10.0,
            release_ms: 120.0,
            makeup_db: 0.0,
            mix: 1.0,
            gr_db_state: 0.0,
            c_sr: -1.0,
            c_atk_ms: -1.0,
            c_rel_ms: -1.0,
            a_atk: 0.0,
            a_rel: 0.0,
        };
        eng.sync_coeffs();
        eng
    }

    pub fn reset(&mut self) {
        self.gr_db_state = 0.0;
    }

    #[inline(always)]
    fn sync_coeffs(&mut self) {
        let sr = self.sr.max(8_000.0);
        if self.c_sr == sr && self.c_atk_ms == self.attack_ms && self.c_rel_ms == self.release_ms {
            return;
        }
        self.c_sr = sr;
        self.c_atk_ms = self.attack_ms;
        self.c_rel_ms = self.release_ms;
        self.a_atk = fast_exp(-1.0 / ((self.attack_ms.max(0.1) * 0.001) * sr));
        self.a_rel = fast_exp(-1.0 / ((self.release_ms.max(1.0) * 0.001) * sr));
    }

    /// Computes static soft-knee gain reduction (in dB, `<= 0.0`) for input level `level_db`.
    #[inline(always)]
    pub fn static_gain_reduction_db(&self, level_db: f32) -> f32 {
        let ratio = self.ratio.max(1.0);
        let knee = self.knee_db.max(0.0);
        let over = level_db - self.threshold_db;
        let slope = 1.0 / ratio - 1.0;

        if knee <= 1e-4 {
            if over <= 0.0 {
                0.0
            } else {
                slope * over
            }
        } else if 2.0 * over <= -knee {
            0.0
        } else if 2.0 * over >= knee {
            slope * over
        } else {
            let x = over + 0.5 * knee;
            slope * (x * x) / (2.0 * knee)
        }
    }

    /// Processes a single mono sample with hoisted attack/release coefficients and zero `libm`.
    #[inline(always)]
    pub fn process_sample(&mut self, x_in: f32) -> f32 {
        if !self.active {
            return x_in;
        }
        self.sync_coeffs();
        // 20 * log10(x) == (20 * log10(2)) * log2(x)
        const DB_PER_LOG2: f32 = 20.0_f32 * std::f32::consts::LOG10_2;
        const LN10_OVER_20: f32 = std::f32::consts::LN_10 / 20.0_f32;
        let level_db = DB_PER_LOG2 * fast_log2_pos(x_in.abs().max(1e-7));
        let target_gr = self.static_gain_reduction_db(level_db);

        // More negative target_gr => attacking (compressing); less negative => releasing
        let coeff = if target_gr < self.gr_db_state {
            self.a_atk
        } else {
            self.a_rel
        };
        self.gr_db_state = coeff * self.gr_db_state + (1.0 - coeff) * target_gr;

        let gain = fast_exp((self.gr_db_state + self.makeup_db) * LN10_OVER_20);
        let wet = x_in * gain;
        let m = self.mix.clamp(0.0, 1.0);
        (1.0 - m) * x_in + m * wet
    }
}
