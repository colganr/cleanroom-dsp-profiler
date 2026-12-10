//! Zero-Allocation, Zero-`libm` Clean-Room Synthesizer DSP Engine (`CleanroomSynthEngine`).
//!
//! Designed for high-accuracy black-box profiling of modern wavetable, virtual-analog (VA),
//! and 2-operator FM/PM synthesizers (e.g., Vital, Surge XT, Diva/OB-Xd-class instruments):
//!
//! - [`WavetableBank`]: Pitch-bandlimited 2D mipmapped wavetable synthesizer constructed from
//!   pitch-synchronous harmonic tensors `(cos_k, sin_k)` across `1..=MAX_WT_FRAMES` morph frames
//!   with zero aliasing from `C0` to `C8` and real-time phase warp (`None`, `Bend`, `Sync`, `Pwm`).
//! - [`SynthZdfFilter`]: Four zero-delay-feedback (ZDF) nonlinear self-oscillating topologies:
//!   - `Ladder24` (4-pole nonlinear transistor ladder with bass-loss resonance compensation)
//!   - `Svf12` (2-pole nonlinear Cytomic TPT SVF with continuous `LP -> BP -> HP` morph)
//!   - `Diode24` (4-pole coupled nonlinear diode ladder)
//!   - `Comb` (fractional Hermite feedback comb resonator with loop damping)
//! - [`CurvedDadsr`]: 6-stage Delay-Attack-Hold-Decay-Sustain-Release envelope with exact
//!   per-segment exponential/linear/concave curve exponents (`attack_curve`, `decay_curve`,
//!   `release_curve`) and click-free legato support.
//! - [`CleanroomSynthEngine`]: Fixed-size 16-voice polyphonic stereo synth with up to 8-voice
//!   detuned stereo unison per voice, 2-operator FM/PM with feedback & modulation envelope,
//!   sub-oscillator, colored noise floor, per-voice analog pitch/cutoff drift, portamento glide,
//!   bus ADAA soft-clipping, and optional 64-tap stereo output voicing FIR.

use crate::simd_ops::{
    adaa_soft_sat_sample, dot_f32, fast_cos_2pi, fast_exp, fast_exp2, fast_powf_pos, fast_sin_2pi,
    fast_tan_svf, fast_tanh, read_hermite_4pt, DenormalGuard,
};
use std::f32::consts::PI;

pub const WT_SIZE: usize = 2048;
pub const WT_STRIDE: usize = WT_SIZE + 4;
pub const WT_MIPMAPS: usize = 9; // Max harmonics per band: [256, 128, 64, 32, 16, 8, 4, 2, 1]
pub const MAX_WT_FRAMES: usize = 32;
pub const MAX_POLY_VOICES: usize = 16;
pub const MAX_UNISON: usize = 8;
pub const SYNTH_VOICING_FIR_LEN: usize = 64;
pub const SYNTH_PARAMS_LEN: usize = 60;
const COMB_BUF_LEN: usize = 2048;

const MIPMAP_MAX_HARMONICS: [usize; WT_MIPMAPS] = [256, 128, 64, 32, 16, 8, 4, 2, 1];

/// Oscillator phase warp mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum OscWarpMode {
    None = 0,
    Bend = 1,
    Sync = 2,
    Pwm = 3,
}

impl OscWarpMode {
    #[inline(always)]
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Bend,
            2 => Self::Sync,
            3 => Self::Pwm,
            _ => Self::None,
        }
    }
}

/// Nonlinear ZDF synth filter topology.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum SynthFilterTopology {
    Ladder24 = 0,
    Svf12 = 1,
    Diode24 = 2,
    Comb = 3,
}

impl SynthFilterTopology {
    #[inline(always)]
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Svf12,
            2 => Self::Diode24,
            3 => Self::Comb,
            _ => Self::Ladder24,
        }
    }
}

/// LFO waveform shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum LfoShape {
    Sine = 0,
    Triangle = 1,
    Saw = 2,
    Square = 3,
}

impl LfoShape {
    #[inline(always)]
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Triangle,
            2 => Self::Saw,
            3 => Self::Square,
            _ => Self::Sine,
        }
    }
}

/// Pitch-bandlimited 2D mipmapped wavetable bank pre-allocated once at init.
#[derive(Clone)]
pub struct WavetableBank {
    n_frames: usize,
    /// Layout: `((frame * WT_MIPMAPS) + mip) * WT_STRIDE + idx`
    data: Vec<f32>,
}

impl Default for WavetableBank {
    fn default() -> Self {
        Self::saw()
    }
}

impl WavetableBank {
    /// Builds a band-limited mipmapped wavetable bank from Fourier `(cos_k, sin_k)` tensors.
    ///
    /// - `cos_flat` and `sin_flat` have length `n_frames * n_harmonics` (row-major `[frame][k-1]`,
    ///   where index `h` corresponds to harmonic `k = h + 1`).
    /// - Synthesized once at init (`O(n_frames * n_harmonics * WT_SIZE)`); zero allocations at runtime.
    pub fn from_harmonics(
        n_frames: usize,
        n_harmonics: usize,
        cos_flat: &[f32],
        sin_flat: &[f32],
    ) -> Self {
        let nf = n_frames.clamp(1, MAX_WT_FRAMES);
        let nh = n_harmonics.min(256);
        let mut data = vec![0.0_f32; nf * WT_MIPMAPS * WT_STRIDE];

        for f in 0..nf {
            let h_off = f * n_harmonics;
            for (mip, &max_h) in MIPMAP_MAX_HARMONICS.iter().enumerate() {
                let h_lim = nh.min(max_h);
                let base = ((f * WT_MIPMAPS) + mip) * WT_STRIDE;
                for i in 0..WT_SIZE {
                    let phase = (i as f32) / (WT_SIZE as f32);
                    let mut sum = 0.0_f32;
                    for h in 0..h_lim {
                        let k = (h + 1) as f32;
                        let idx = h_off + h;
                        let ck = if idx < cos_flat.len() {
                            cos_flat[idx]
                        } else {
                            0.0
                        };
                        let sk = if idx < sin_flat.len() {
                            sin_flat[idx]
                        } else {
                            0.0
                        };
                        if ck != 0.0 || sk != 0.0 {
                            let p = phase * k;
                            sum += ck * fast_cos_2pi(p) + sk * fast_sin_2pi(p);
                        }
                    }
                    data[base + i] = sum;
                }
                // Guard samples for branchless wrap-around interpolation
                for g in 0..4 {
                    data[base + WT_SIZE + g] = data[base + g];
                }
            }
        }
        Self { n_frames: nf, data }
    }

    /// Analytic band-limited sawtooth (`1/k` sine series) for defaults & tests.
    pub fn saw() -> Self {
        let nh = 128;
        let cos_h = vec![0.0_f32; nh];
        let mut sin_h = vec![0.0_f32; nh];
        for (h, slot) in sin_h.iter_mut().enumerate() {
            let k = (h + 1) as f32;
            let sign = if h % 2 == 0 { 1.0 } else { -1.0 };
            *slot = (2.0 / PI) * sign / k;
        }
        Self::from_harmonics(1, nh, &cos_h, &sin_h)
    }

    /// Analytic band-limited square wave (odd harmonics).
    pub fn square() -> Self {
        let nh = 128;
        let cos_h = vec![0.0_f32; nh];
        let mut sin_h = vec![0.0_f32; nh];
        for h in (0..nh).step_by(2) {
            let k = (h + 1) as f32;
            sin_h[h] = (4.0 / PI) / k;
        }
        Self::from_harmonics(1, nh, &cos_h, &sin_h)
    }

    /// Pure fundamental sine wavetable.
    pub fn sine() -> Self {
        Self::from_harmonics(1, 1, &[0.0_f32], &[1.0_f32])
    }

    #[inline(always)]
    pub fn num_frames(&self) -> usize {
        self.n_frames
    }

    #[inline(always)]
    fn lookup_frame_mip(&self, frame: usize, mip: usize, phase_01: f32) -> f32 {
        let p = phase_01 - phase_01.floor();
        let pos = p * (WT_SIZE as f32);
        let i0 = (pos as usize) & (WT_SIZE - 1);
        let frac = pos - (i0 as f32);
        let base = ((frame * WT_MIPMAPS) + mip) * WT_STRIDE;
        let y0 = self.data[base + i0];
        let y1 = self.data[base + i0 + 1];
        y0 + frac * (y1 - y0)
    }

    /// Evaluates the band-limited wavetable at normalized `frame_pos in [0, 1]`,
    /// `phase_01`, and oscillator phase increment `phase_inc = f_hz / sr`.
    #[inline(always)]
    pub fn sample(&self, frame_pos: f32, phase_01: f32, phase_inc: f32) -> f32 {
        // Choose finest mipmap whose top harmonic stays strictly below 0.46 * Nyquist
        let safe_max_h = (0.46_f32 / phase_inc.abs().max(1e-6_f32)).clamp(1.0, 256.0);
        let mut mip = WT_MIPMAPS - 1;
        for (m, &mh) in MIPMAP_MAX_HARMONICS.iter().enumerate() {
            if (mh as f32) <= safe_max_h {
                mip = m;
                break;
            }
        }

        if self.n_frames <= 1 {
            return self.lookup_frame_mip(0, mip, phase_01);
        }
        let f_scaled = frame_pos.clamp(0.0, 1.0) * ((self.n_frames - 1) as f32);
        let f0 = (f_scaled as usize).min(self.n_frames - 1);
        let f1 = (f0 + 1).min(self.n_frames - 1);
        let ff = f_scaled - (f0 as f32);
        let v0 = self.lookup_frame_mip(f0, mip, phase_01);
        if f0 == f1 || ff <= 1e-6 {
            v0
        } else {
            let v1 = self.lookup_frame_mip(f1, mip, phase_01);
            v0 + ff * (v1 - v0)
        }
    }
}

/// Applies real-time phase warp (`Bend`, `Sync`, `Pwm`) with zero `libm` calls.
#[inline(always)]
pub fn apply_phase_warp(phase_01: f32, mode: OscWarpMode, amount: f32) -> (f32, f32) {
    let p = phase_01 - phase_01.floor();
    match mode {
        OscWarpMode::None => (p, 1.0),
        OscWarpMode::Bend => {
            // Smooth asymmetric phase bend: amount in [-0.95, +0.95], 0 = identity
            let a = amount.clamp(-0.92, 0.92);
            let split = 0.5_f32 + 0.45_f32 * a;
            let warped = if p < split {
                0.5_f32 * (p / split.max(1e-4))
            } else {
                0.5_f32 + 0.5_f32 * ((p - split) / (1.0_f32 - split).max(1e-4))
            };
            (warped, 1.0)
        }
        OscWarpMode::Sync => {
            // Hard-sync multiplier in [1.0, 8.0] with gentle cosine edge window
            let mult = (1.0_f32 + 7.0_f32 * amount.clamp(0.0, 1.0)).max(1.0);
            let sp = p * mult;
            let win = if p > 0.96_f32 {
                (1.0_f32 - p) * 25.0_f32
            } else {
                1.0_f32
            };
            (sp - sp.floor(), win)
        }
        OscWarpMode::Pwm => {
            // Symmetric pulse-width remap: amount in [0, 1] maps duty cycle [0.5 .. 0.08]
            let duty = (0.5_f32 - 0.42_f32 * amount.clamp(-0.9, 0.9)).clamp(0.06, 0.94);
            let warped = if p < duty {
                0.5_f32 * (p / duty)
            } else {
                0.5_f32 + 0.5_f32 * ((p - duty) / (1.0_f32 - duty))
            };
            (warped, 1.0)
        }
    }
}

/// Normalized monotonic exponential/linear/concave curve shaping on `u in [0, 1]`.
///
/// - `curve == 0.0`: exact linear `u`.
/// - `curve < 0.0`: fast initial change with analog RC exponential tail (e.g., `-4.0`).
/// - `curve > 0.0`: slow initial start accelerating to endpoint.
#[inline(always)]
pub fn shape_env_curve(u: f32, curve: f32) -> f32 {
    let uc = u.clamp(0.0_f32, 1.0_f32);
    if curve.abs() < 1.0e-4_f32 {
        return uc;
    }
    let c = curve.clamp(-12.0_f32, 12.0_f32);
    let num = 1.0_f32 - fast_exp(c * uc);
    let den = 1.0_f32 - fast_exp(c);
    (num / den).clamp(0.0_f32, 1.0_f32)
}

/// Parameters for a 6-stage curved Delay-Attack-Hold-Decay-Sustain-Release envelope.
#[derive(Clone, Copy, Debug)]
pub struct CurvedDadsrParams {
    pub delay_s: f32,
    pub attack_s: f32,
    pub hold_s: f32,
    pub decay_s: f32,
    pub sustain: f32,
    pub release_s: f32,
    pub attack_curve: f32,
    pub decay_curve: f32,
    pub release_curve: f32,
}

impl Default for CurvedDadsrParams {
    fn default() -> Self {
        Self {
            delay_s: 0.0,
            attack_s: 0.005,
            hold_s: 0.0,
            decay_s: 0.250,
            sustain: 0.70,
            release_s: 0.200,
            attack_curve: -1.5,
            decay_curve: -3.5,
            release_curve: -3.5,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EnvStage {
    Idle,
    Delay,
    Attack,
    Hold,
    Decay,
    Sustain,
    Release,
}

/// Zero-allocation, zero-`libm` 6-stage curved DADSR state machine.
#[derive(Clone, Copy, Debug)]
pub struct CurvedDadsr {
    stage: EnvStage,
    stage_samples: u32,
    level: f32,
    start_level: f32,
}

impl Default for CurvedDadsr {
    fn default() -> Self {
        Self {
            stage: EnvStage::Idle,
            stage_samples: 0,
            level: 0.0,
            start_level: 0.0,
        }
    }
}

impl CurvedDadsr {
    pub fn reset(&mut self) {
        self.stage = EnvStage::Idle;
        self.stage_samples = 0;
        self.level = 0.0;
        self.start_level = 0.0;
    }

    #[inline(always)]
    pub fn is_active(&self) -> bool {
        self.stage != EnvStage::Idle
    }

    #[inline(always)]
    pub fn level(&self) -> f32 {
        self.level
    }

    #[inline(always)]
    pub fn note_on(&mut self, params: &CurvedDadsrParams, legato: bool) {
        self.stage_samples = 0;
        if legato && self.stage != EnvStage::Idle {
            self.start_level = self.level;
            self.stage = EnvStage::Attack;
        } else {
            self.start_level = 0.0;
            self.level = 0.0;
            if params.delay_s > 1e-5 {
                self.stage = EnvStage::Delay;
            } else if params.attack_s > 1e-5 {
                self.stage = EnvStage::Attack;
            } else {
                self.level = 1.0;
                if params.hold_s > 1e-5 {
                    self.stage = EnvStage::Hold;
                } else if params.decay_s > 1e-5 {
                    self.stage = EnvStage::Decay;
                } else {
                    self.level = params.sustain.clamp(0.0, 1.0);
                    self.stage = EnvStage::Sustain;
                }
            }
        }
    }

    #[inline(always)]
    pub fn note_off(&mut self, params: &CurvedDadsrParams) {
        if self.stage == EnvStage::Idle {
            return;
        }
        self.start_level = self.level;
        self.stage_samples = 0;
        if params.release_s > 1e-5 && self.start_level > 1e-6 {
            self.stage = EnvStage::Release;
        } else {
            self.level = 0.0;
            self.stage = EnvStage::Idle;
        }
    }

    /// Advances one sample at `sr` Hz and returns current envelope value in `[0.0, 1.0]`.
    #[inline(always)]
    pub fn process_sample(&mut self, params: &CurvedDadsrParams, sr: f32) -> f32 {
        let sr_safe = sr.max(8_000.0);
        let sus = params.sustain.clamp(0.0, 1.0);
        match self.stage {
            EnvStage::Idle => {
                self.level = 0.0;
            }
            EnvStage::Delay => {
                self.level = 0.0;
                let n_dur = (params.delay_s * sr_safe).round().max(1.0) as u32;
                self.stage_samples = self.stage_samples.saturating_add(1);
                if self.stage_samples >= n_dur {
                    self.stage_samples = 0;
                    if params.attack_s > 1e-5 {
                        self.stage = EnvStage::Attack;
                    } else {
                        self.level = 1.0;
                        self.stage = if params.hold_s > 1e-5 {
                            EnvStage::Hold
                        } else if params.decay_s > 1e-5 {
                            EnvStage::Decay
                        } else {
                            self.level = sus;
                            EnvStage::Sustain
                        };
                    }
                }
            }
            EnvStage::Attack => {
                let n_dur = (params.attack_s.max(1e-5) * sr_safe).round().max(1.0) as u32;
                let u = (self.stage_samples as f32) / (n_dur as f32);
                let shaped = shape_env_curve(u, params.attack_curve);
                self.level = self.start_level + (1.0 - self.start_level) * shaped;
                self.stage_samples = self.stage_samples.saturating_add(1);
                if self.stage_samples >= n_dur {
                    self.level = 1.0;
                    self.stage_samples = 0;
                    self.stage = if params.hold_s > 1e-5 {
                        EnvStage::Hold
                    } else if params.decay_s > 1e-5 {
                        EnvStage::Decay
                    } else {
                        self.level = sus;
                        EnvStage::Sustain
                    };
                }
            }
            EnvStage::Hold => {
                self.level = 1.0;
                let n_dur = (params.hold_s * sr_safe).round().max(1.0) as u32;
                self.stage_samples = self.stage_samples.saturating_add(1);
                if self.stage_samples >= n_dur {
                    self.stage_samples = 0;
                    if params.decay_s > 1e-5 {
                        self.stage = EnvStage::Decay;
                    } else {
                        self.level = sus;
                        self.stage = EnvStage::Sustain;
                    }
                }
            }
            EnvStage::Decay => {
                let n_dur = (params.decay_s.max(1e-5) * sr_safe).round().max(1.0) as u32;
                let u = (self.stage_samples as f32) / (n_dur as f32);
                let shaped = shape_env_curve(u, params.decay_curve);
                self.level = 1.0 - (1.0 - sus) * shaped;
                self.stage_samples = self.stage_samples.saturating_add(1);
                if self.stage_samples >= n_dur {
                    self.level = sus;
                    self.stage_samples = 0;
                    self.stage = EnvStage::Sustain;
                }
            }
            EnvStage::Sustain => {
                self.level = sus;
            }
            EnvStage::Release => {
                let n_dur = (params.release_s.max(1e-5) * sr_safe).round().max(1.0) as u32;
                let u = (self.stage_samples as f32) / (n_dur as f32);
                let shaped = shape_env_curve(u, params.release_curve);
                self.level = self.start_level * (1.0 - shaped);
                self.stage_samples = self.stage_samples.saturating_add(1);
                if self.stage_samples >= n_dur || self.level < 1e-6 {
                    self.level = 0.0;
                    self.stage = EnvStage::Idle;
                }
            }
        }
        self.level
    }
}

/// Parameters for the multi-topology nonlinear self-oscillating ZDF synth filter.
#[derive(Clone, Copy, Debug)]
pub struct SynthFilterParams {
    pub topology: SynthFilterTopology,
    pub drive: f32,     // Pre-filter input drive (>= 0.1)
    pub stage_sat: f32, // Internal tanh saturation rail (1.0..4.0 analog, >= 20.0 linear)
    pub bass_comp: f32, // Ladder resonance bass-loss compensation [0.0..1.0]
    pub svf_morph: f32, // SVF continuous blend: 0.0 = LP, 0.5 = BP, 1.0 = HP
    pub output_trim: f32,
}

impl Default for SynthFilterParams {
    fn default() -> Self {
        Self {
            topology: SynthFilterTopology::Ladder24,
            drive: 1.0,
            stage_sat: 1.6,
            bass_comp: 0.5,
            svf_morph: 0.0,
            output_trim: 1.0,
        }
    }
}

/// Zero-allocation, zero-`libm` 4-topology nonlinear self-oscillating ZDF filter.
#[derive(Clone)]
pub struct SynthZdfFilter {
    // 4-pole Ladder / Diode trapezoidal integrator states
    s0: f32,
    s1: f32,
    s2: f32,
    s3: f32,
    // 2-pole Cytomic TPT SVF states
    ic1eq: f32,
    ic2eq: f32,
    // Comb resonator ring buffer (allocated once in new())
    comb_buf: Vec<f32>,
    comb_wp: usize,
    comb_lp: f32,
}

impl Default for SynthZdfFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl SynthZdfFilter {
    pub fn new() -> Self {
        Self {
            s0: 0.0,
            s1: 0.0,
            s2: 0.0,
            s3: 0.0,
            ic1eq: 0.0,
            ic2eq: 0.0,
            comb_buf: vec![0.0_f32; COMB_BUF_LEN],
            comb_wp: 0,
            comb_lp: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.s0 = 0.0;
        self.s1 = 0.0;
        self.s2 = 0.0;
        self.s3 = 0.0;
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
        self.comb_buf.fill(0.0);
        self.comb_wp = 0;
        self.comb_lp = 0.0;
    }

    #[inline(always)]
    fn sat_stage(v: f32, rail: f32) -> f32 {
        if rail < 20.0_f32 && rail > 1e-4_f32 {
            rail * fast_tanh(v / rail)
        } else {
            v
        }
    }

    /// Processes a single audio sample through the selected nonlinear ZDF synth filter.
    ///
    /// - `fc_hz`: instantaneous cutoff frequency in Hz (clamped safely inside `[18 Hz, 0.43 * sr]`).
    /// - `res_01`: normalized resonance `[0.0 .. 1.05]` (`>= 0.98` self-oscillates smoothly).
    #[inline(always)]
    pub fn process_sample(
        &mut self,
        x_in: f32,
        fc_hz: f32,
        res_01: f32,
        sr: f32,
        params: &SynthFilterParams,
    ) -> f32 {
        let sr_safe = sr.max(8_000.0);
        let fc = fc_hz.clamp(18.0_f32, sr_safe * 0.43_f32);
        let res = res_01.clamp(0.0_f32, 1.05_f32);
        let drive = params.drive.max(0.05_f32);
        let rail = params.stage_sat;
        let x_drv = x_in * drive;

        let raw_out = match params.topology {
            SynthFilterTopology::Ladder24 => {
                // 4-pole nonlinear ZDF transistor ladder (exact Zavalishin TPT feedback + bass comp)
                let g = fast_tan_svf(PI * fc / sr_safe);
                let g1 = g / (1.0_f32 + g);
                let inv_1pg = 1.0_f32 - g1;
                let g2 = g1 * g1;
                let g3 = g2 * g1;
                let g4 = g2 * g2;

                // Keep linear mode (`rail >= 20`) strictly below Nyquist instability while preserving
                // nonlinear self-oscillation (`k = 4.2`) when stage saturation rails are active.
                let k_raw = res * 4.20_f32;
                let k = if rail >= 20.0_f32 || rail <= 1e-4_f32 {
                    k_raw.min(3.92_f32)
                } else {
                    k_raw
                };
                let s_fb = inv_1pg * (g3 * self.s0 + g2 * self.s1 + g1 * self.s2 + self.s3);
                let bass_boost = 1.0_f32 + params.bass_comp.clamp(0.0, 1.0) * k * 0.25_f32;
                let u = (x_drv * bass_boost - k * s_fb) / (1.0_f32 + k * g4);
                let u_nl = Self::sat_stage(u, rail);

                let v0 = (u_nl - self.s0) * g1;
                let y0 = Self::sat_stage(v0 + self.s0, rail);
                self.s0 = y0 + v0;

                let v1 = (y0 - self.s1) * g1;
                let y1 = Self::sat_stage(v1 + self.s1, rail);
                self.s1 = y1 + v1;

                let v2 = (y1 - self.s2) * g1;
                let y2 = Self::sat_stage(v2 + self.s2, rail);
                self.s2 = y2 + v2;

                let v3 = (y2 - self.s3) * g1;
                let y3 = Self::sat_stage(v3 + self.s3, rail);
                self.s3 = y3 + v3;

                y3
            }
            SynthFilterTopology::Svf12 => {
                // 2-pole nonlinear Cytomic TPT SVF with continuous LP -> BP -> HP blend
                let g = fast_tan_svf(PI * fc / sr_safe);
                // Damping k goes from 2.0 (Butterworth-ish) down to 0.015 (self-oscillation)
                let k = (2.0_f32 * (1.0_f32 - 0.992_f32 * res.min(1.0))).max(0.012_f32);
                let a1 = 1.0_f32 / (1.0_f32 + g * (g + k));
                let a2 = g * a1;
                let a3 = g * a2;

                let ic1_nl = Self::sat_stage(self.ic1eq, rail);
                let v3 = x_drv - self.ic2eq;
                let v1 = a1 * ic1_nl + a2 * v3;
                let v2 = self.ic2eq + a2 * ic1_nl + a3 * v3;
                self.ic1eq = 2.0_f32 * v1 - ic1_nl;
                self.ic2eq = 2.0_f32 * v2 - self.ic2eq;

                let lp = v2;
                let bp = v1;
                let hp = x_drv - k * v1 - v2;
                let m = params.svf_morph.clamp(0.0, 1.0);
                if m <= 0.5_f32 {
                    let t = m * 2.0_f32;
                    lp + t * (bp - lp)
                } else {
                    let t = (m - 0.5_f32) * 2.0_f32;
                    bp + t * (hp - bp)
                }
            }
            SynthFilterTopology::Diode24 => {
                // 4-pole coupled diode ladder (characteristic TB-303 / Vital Diode resonance)
                let g = fast_tan_svf(PI * fc / sr_safe);
                let g1 = g / (1.0_f32 + g);
                let k = res * 8.2_f32;
                let s_fb = 0.5_f32 * (g1 * self.s2 + self.s3);
                let u = Self::sat_stage(
                    (x_drv - k * s_fb) / (1.0_f32 + 0.18_f32 * k * g1 * g1),
                    rail,
                );

                let v0 = (u + 0.5_f32 * self.s1 - self.s0) * g1;
                let y0 = Self::sat_stage(v0 + self.s0, rail);
                self.s0 = y0 + v0;

                let v1 = (0.5_f32 * (y0 + self.s2) - self.s1) * g1;
                let y1 = Self::sat_stage(v1 + self.s1, rail);
                self.s1 = y1 + v1;

                let v2 = (0.5_f32 * (y1 + self.s3) - self.s2) * g1;
                let y2 = Self::sat_stage(v2 + self.s2, rail);
                self.s2 = y2 + v2;

                let v3 = (y2 - self.s3) * g1;
                let y3 = Self::sat_stage(v3 + self.s3, rail);
                self.s3 = y3 + v3;

                y3 * 2.0_f32
            }
            SynthFilterTopology::Comb => {
                // Fractional Hermite feedback comb resonator tuned to fc_hz
                let delay = (sr_safe / fc).clamp(2.0_f32, (COMB_BUF_LEN - 8) as f32);
                let delayed = read_hermite_4pt(&self.comb_buf, self.comb_wp, delay);
                // 1-pole loop damping controlled by bass_comp (0 = bright, 1 = dark)
                let damp = params.bass_comp.clamp(0.0, 0.95);
                self.comb_lp = damp * self.comb_lp + (1.0_f32 - damp) * delayed;
                let fb = (res.min(0.985_f32)) * (if params.svf_morph > 0.5 { -1.0 } else { 1.0 });
                let y = Self::sat_stage(x_drv + fb * self.comb_lp, rail);
                self.comb_wp = (self.comb_wp + 1) & (COMB_BUF_LEN - 1);
                self.comb_buf[self.comb_wp] = y;
                y
            }
        };

        (raw_out / drive) * params.output_trim
    }
}

/// Complete parametric + tensor configuration for a captured Clean-Room Synthesizer patch.
#[derive(Clone, Copy, Debug)]
pub struct SynthPatchParams {
    // Oscillator 1 (Wavetable / VA + Unison)
    pub osc1_level: f32,
    pub osc1_frame: f32,      // Normalized wavetable frame [0.0..1.0]
    pub osc1_tune_cents: f32, // Global fine/coarse tuning offset in cents
    pub osc1_warp_mode: OscWarpMode,
    pub osc1_warp_amount: f32,
    pub unison_voices: usize, // 1..=MAX_UNISON
    pub unison_detune_cents: f32,
    pub unison_stereo_spread: f32, // 0.0 = mono center, 1.0 = full stereo spread
    pub unison_phase_spread: f32,  // 0.0 = phase-locked unison, 1.0 = full staggered phase spread
    pub phase_retrigger: bool,
    pub analog_drift_cents: f32, // Per-voice analog pitch slop std-dev (cents)

    // Oscillator 2 / FM Modulator
    pub osc2_level: f32,   // Additive Osc 2 level (0.0 for pure FM modulator)
    pub fm_ratio: f32,     // Modulator frequency ratio f_m / f_c (e.g., 1.0, 2.0, 3.0)
    pub fm_index: f32,     // Base phase modulation index beta (radians)
    pub fm_env_depth: f32, // Additional FM index driven by Env 2 (radians)
    pub fm_feedback: f32,  // Modulator self-feedback beta_fb (radians)

    // Sub-Oscillator & Colored Noise Floor
    pub sub_level: f32,   // -1 octave pure sine sub-oscillator level
    pub noise_level: f32, // Residual broadband noise floor RMS
    pub noise_tilt: f32,  // 1-pole noise low-pass coefficient [0.0..0.98]

    // Nonlinear ZDF Filter + Modulation
    pub filter: SynthFilterParams,
    pub filter_cutoff_hz: f32,
    pub filter_resonance: f32,
    pub filter_keytrack: f32, // 0.0..1.0 (1.0 = 100% pitch tracking anchored at C4=60)
    pub filter_env_depth_oct: f32, // Filter Env modulation in octaves (can be negative)
    pub filter_vel_depth_oct: f32, // Velocity-to-cutoff modulation in octaves

    // Envelopes & LFO
    pub amp_env: CurvedDadsrParams,
    pub filter_env: CurvedDadsrParams,
    pub lfo_rate_hz: f32,
    pub lfo_shape: LfoShape,
    pub lfo_pitch_cents: f32,
    pub lfo_cutoff_oct: f32,
    pub lfo_frame_depth: f32,

    // Articulation, Velocity & Master Bus
    pub vel_amp_depth: f32, // 0.0 = fixed velocity, 1.0 = full velocity sensitivity
    pub vel_amp_curve: f32, // Power curve exponent (1.0 = linear, 2.0 = quadratic)
    pub glide_s: f32,       // Portamento glide time (seconds)
    pub mono_legato: bool,
    pub master_gain: f32,
    pub bus_sat_rail: f32,  // >= 20.0 disables ADAA bus soft-clipper
    pub output_hpf_hz: f32, // 2-stage 1-pole output DC-blocker / HPF cutoff Hz (<= 0.5 disables)
}

impl Default for SynthPatchParams {
    fn default() -> Self {
        Self {
            osc1_level: 1.0,
            osc1_frame: 0.0,
            osc1_tune_cents: 0.0,
            osc1_warp_mode: OscWarpMode::None,
            osc1_warp_amount: 0.0,
            unison_voices: 1,
            unison_detune_cents: 0.0,
            unison_stereo_spread: 0.0,
            unison_phase_spread: 0.0,
            phase_retrigger: true,
            analog_drift_cents: 0.0,
            osc2_level: 0.0,
            fm_ratio: 1.0,
            fm_index: 0.0,
            fm_env_depth: 0.0,
            fm_feedback: 0.0,
            sub_level: 0.0,
            noise_level: 0.0,
            noise_tilt: 0.5,
            filter: SynthFilterParams::default(),
            filter_cutoff_hz: 18_000.0,
            filter_resonance: 0.0,
            filter_keytrack: 0.0,
            filter_env_depth_oct: 0.0,
            filter_vel_depth_oct: 0.0,
            amp_env: CurvedDadsrParams::default(),
            filter_env: CurvedDadsrParams::default(),
            lfo_rate_hz: 2.0,
            lfo_shape: LfoShape::Sine,
            lfo_pitch_cents: 0.0,
            lfo_cutoff_oct: 0.0,
            lfo_frame_depth: 0.0,
            vel_amp_depth: 0.8,
            vel_amp_curve: 1.0,
            glide_s: 0.0,
            mono_legato: false,
            master_gain: 1.0,
            bus_sat_rail: 100.0,
            output_hpf_hz: 0.0,
        }
    }
}

impl SynthPatchParams {
    /// Parses a flat 60-element C ABI parameter array into `SynthPatchParams`.
    pub fn from_slice_60(p: &[f32]) -> Self {
        let mut cfg = Self::default();
        if p.len() < SYNTH_PARAMS_LEN {
            return cfg;
        }
        cfg.osc1_level = p[0];
        cfg.osc1_frame = p[1];
        cfg.osc1_tune_cents = p[2];
        cfg.osc1_warp_mode = OscWarpMode::from_u32(p[3].max(0.0) as u32);
        cfg.osc1_warp_amount = p[4];
        cfg.unison_voices = (p[5].round().clamp(1.0, MAX_UNISON as f32)) as usize;
        cfg.unison_detune_cents = p[6];
        cfg.unison_stereo_spread = p[7];
        cfg.phase_retrigger = p[8] >= 0.5;
        cfg.analog_drift_cents = p[9];
        cfg.osc2_level = p[10];
        cfg.fm_ratio = p[11];
        cfg.fm_index = p[12];
        cfg.fm_env_depth = p[13];
        cfg.fm_feedback = p[14];
        cfg.sub_level = p[15];
        cfg.noise_level = p[16];
        cfg.noise_tilt = p[17];
        cfg.filter = SynthFilterParams {
            topology: SynthFilterTopology::from_u32(p[18].max(0.0) as u32),
            drive: p[19],
            stage_sat: p[20],
            bass_comp: p[21],
            svf_morph: p[22],
            output_trim: p[23],
        };
        cfg.filter_cutoff_hz = p[24];
        cfg.filter_resonance = p[25];
        cfg.filter_keytrack = p[26];
        cfg.filter_env_depth_oct = p[27];
        cfg.filter_vel_depth_oct = p[28];
        cfg.amp_env = CurvedDadsrParams {
            delay_s: p[29],
            attack_s: p[30],
            hold_s: p[31],
            decay_s: p[32],
            sustain: p[33],
            release_s: p[34],
            attack_curve: p[35],
            decay_curve: p[36],
            release_curve: p[37],
        };
        cfg.filter_env = CurvedDadsrParams {
            delay_s: p[38],
            attack_s: p[39],
            hold_s: p[40],
            decay_s: p[41],
            sustain: p[42],
            release_s: p[43],
            attack_curve: p[44],
            decay_curve: p[45],
            release_curve: p[46],
        };
        cfg.lfo_rate_hz = p[47];
        cfg.lfo_shape = LfoShape::from_u32(p[48].max(0.0) as u32);
        cfg.lfo_pitch_cents = p[49];
        cfg.lfo_cutoff_oct = p[50];
        cfg.lfo_frame_depth = p[51];
        cfg.vel_amp_depth = p[52];
        cfg.vel_amp_curve = p[53];
        cfg.glide_s = p[54];
        cfg.mono_legato = p[55] >= 0.5;
        cfg.master_gain = p[56];
        cfg.bus_sat_rail = p[57];
        cfg.unison_phase_spread = p[58];
        cfg.output_hpf_hz = p[59];
        cfg
    }
}

#[derive(Clone)]
struct SynthVoice {
    active: bool,
    note: u8,
    age: u64,
    velocity: f32,
    current_note_f: f32,
    target_note_f: f32,
    uni_phases: [f32; MAX_UNISON],
    mod_phase: f32,
    mod_prev: f32,
    sub_phase: f32,
    lfo_phase: f32,
    drift_offset_cents: f32,
    noise_lp: f32,
    amp_env: CurvedDadsr,
    flt_env: CurvedDadsr,
    flt_l: SynthZdfFilter,
    flt_r: SynthZdfFilter,
}

impl SynthVoice {
    fn new() -> Self {
        Self {
            active: false,
            note: 60,
            age: 0,
            velocity: 1.0,
            current_note_f: 60.0,
            target_note_f: 60.0,
            uni_phases: [0.0; MAX_UNISON],
            mod_phase: 0.0,
            mod_prev: 0.0,
            sub_phase: 0.0,
            lfo_phase: 0.0,
            drift_offset_cents: 0.0,
            noise_lp: 0.0,
            amp_env: CurvedDadsr::default(),
            flt_env: CurvedDadsr::default(),
            flt_l: SynthZdfFilter::new(),
            flt_r: SynthZdfFilter::new(),
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.uni_phases = [0.0; MAX_UNISON];
        self.mod_phase = 0.0;
        self.mod_prev = 0.0;
        self.sub_phase = 0.0;
        self.lfo_phase = 0.0;
        self.drift_offset_cents = 0.0;
        self.noise_lp = 0.0;
        self.amp_env.reset();
        self.flt_env.reset();
        self.flt_l.reset();
        self.flt_r.reset();
    }
}

/// Deterministic XorShift32 PRNG for clean-room noise & reproducible analog voice drift.
#[inline(always)]
fn xorshift32(state: &mut u32) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    // Map u32 -> [-1.0, +1.0]
    ((x as f32) * (1.0_f32 / 2_147_483_648.0_f32)) - 1.0_f32
}

#[inline(always)]
fn eval_lfo(phase_01: f32, shape: LfoShape) -> f32 {
    let p = phase_01 - phase_01.floor();
    match shape {
        LfoShape::Sine => fast_sin_2pi(p),
        LfoShape::Triangle => {
            if p < 0.25 {
                4.0 * p
            } else if p < 0.75 {
                2.0 - 4.0 * p
            } else {
                4.0 * p - 4.0
            }
        }
        LfoShape::Saw => 2.0 * p - 1.0,
        LfoShape::Square => {
            if p < 0.5 {
                1.0
            } else {
                -1.0
            }
        }
    }
}

/// Zero-allocation, zero-`libm` 16-Voice Polyphonic Stereo Clean-Room Synthesizer Engine.
pub struct CleanroomSynthEngine {
    pub sr: f32,
    pub params: SynthPatchParams,
    pub wavetable: WavetableBank,
    pub voicing_fir_enabled: bool,
    pub voicing_fir_l: [f32; SYNTH_VOICING_FIR_LEN],
    pub voicing_fir_r: [f32; SYNTH_VOICING_FIR_LEN],

    voices: [SynthVoice; MAX_POLY_VOICES],
    age_counter: u64,
    pitch_bend_semitones: f32,
    rng_state: u32,
    bus_adaa_l: f32,
    bus_adaa_r: f32,
    hpf_x1_l: f32,
    hpf_y1_l: f32,
    hpf_x2_l: f32,
    hpf_y2_l: f32,
    hpf_x1_r: f32,
    hpf_y1_r: f32,
    hpf_x2_r: f32,
    hpf_y2_r: f32,
    fir_hist_l: [f32; SYNTH_VOICING_FIR_LEN * 2],
    fir_hist_r: [f32; SYNTH_VOICING_FIR_LEN * 2],
    fir_wp: usize,
}

impl Default for CleanroomSynthEngine {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl CleanroomSynthEngine {
    pub fn new(sr: f32) -> Self {
        let mut fir_l = [0.0_f32; SYNTH_VOICING_FIR_LEN];
        let mut fir_r = [0.0_f32; SYNTH_VOICING_FIR_LEN];
        fir_l[0] = 1.0;
        fir_r[0] = 1.0;
        Self {
            sr,
            params: SynthPatchParams::default(),
            wavetable: WavetableBank::saw(),
            voicing_fir_enabled: false,
            voicing_fir_l: fir_l,
            voicing_fir_r: fir_r,
            voices: std::array::from_fn(|_| SynthVoice::new()),
            age_counter: 0,
            pitch_bend_semitones: 0.0,
            rng_state: 0x1234_5678,
            bus_adaa_l: 0.0,
            bus_adaa_r: 0.0,
            hpf_x1_l: 0.0,
            hpf_y1_l: 0.0,
            hpf_x2_l: 0.0,
            hpf_y2_l: 0.0,
            hpf_x1_r: 0.0,
            hpf_y1_r: 0.0,
            hpf_x2_r: 0.0,
            hpf_y2_r: 0.0,
            fir_hist_l: [0.0; SYNTH_VOICING_FIR_LEN * 2],
            fir_hist_r: [0.0; SYNTH_VOICING_FIR_LEN * 2],
            fir_wp: 0,
        }
    }

    pub fn reset(&mut self) {
        for v in &mut self.voices {
            v.reset();
        }
        self.age_counter = 0;
        self.pitch_bend_semitones = 0.0;
        self.rng_state = 0x1234_5678;
        self.bus_adaa_l = 0.0;
        self.bus_adaa_r = 0.0;
        self.hpf_x1_l = 0.0;
        self.hpf_y1_l = 0.0;
        self.hpf_x2_l = 0.0;
        self.hpf_y2_l = 0.0;
        self.hpf_x1_r = 0.0;
        self.hpf_y1_r = 0.0;
        self.hpf_x2_r = 0.0;
        self.hpf_y2_r = 0.0;
        self.fir_hist_l = [0.0; SYNTH_VOICING_FIR_LEN * 2];
        self.fir_hist_r = [0.0; SYNTH_VOICING_FIR_LEN * 2];
        self.fir_wp = 0;
    }

    pub fn note_on(&mut self, note: u8, velocity_u7: u8) {
        let vel = (velocity_u7.clamp(1, 127) as f32) / 127.0_f32;
        let idx = if self.params.mono_legato {
            0
        } else if let Some(free) = self.voices.iter().position(|v| !v.active) {
            free
        } else {
            // Steal oldest active voice
            self.voices
                .iter()
                .enumerate()
                .min_by_key(|(_, v)| v.age)
                .map(|(i, _)| i)
                .unwrap_or(0)
        };

        let was_active = self.voices[idx].active;
        let legato = self.params.mono_legato && was_active;
        self.age_counter = self.age_counter.wrapping_add(1);

        let drift = if self.params.analog_drift_cents > 0.0 {
            // Sum of 3 uniform variates approximates Gaussian(0, 1) cleanly
            let g = (xorshift32(&mut self.rng_state)
                + xorshift32(&mut self.rng_state)
                + xorshift32(&mut self.rng_state))
                * 0.577_350_26_f32;
            g * self.params.analog_drift_cents
        } else {
            0.0
        };

        let v = &mut self.voices[idx];
        v.active = true;
        v.note = note;
        v.age = self.age_counter;
        v.velocity = vel;
        v.target_note_f = note as f32;
        if !legato || self.params.glide_s <= 1e-5 {
            v.current_note_f = note as f32;
        }
        v.drift_offset_cents = drift;

        if !legato {
            if self.params.phase_retrigger {
                let n_uni = self.params.unison_voices.clamp(1, MAX_UNISON);
                let p_spread = self.params.unison_phase_spread.clamp(0.0, 1.0);
                for (u, ph) in v.uni_phases.iter_mut().enumerate() {
                    *ph = if u < n_uni && n_uni > 1 {
                        ((u as f32) / (n_uni as f32)) * p_spread
                    } else {
                        0.0
                    };
                }
                v.mod_phase = 0.0;
                v.mod_prev = 0.0;
                v.sub_phase = 0.0;
                v.lfo_phase = 0.0;
            }
            v.flt_l.reset();
            v.flt_r.reset();
        }
        v.amp_env.note_on(&self.params.amp_env, legato);
        v.flt_env.note_on(&self.params.filter_env, legato);
    }

    pub fn note_off(&mut self, note: u8) {
        for v in &mut self.voices {
            if v.active && v.note == note {
                v.amp_env.note_off(&self.params.amp_env);
                v.flt_env.note_off(&self.params.filter_env);
            }
        }
    }

    pub fn all_notes_off(&mut self) {
        for v in &mut self.voices {
            if v.active {
                v.amp_env.note_off(&self.params.amp_env);
                v.flt_env.note_off(&self.params.filter_env);
            }
        }
    }

    pub fn set_pitch_bend_14bit(&mut self, val_14bit: u16, range_semitones: f32) {
        let norm = ((val_14bit.min(16383) as f32) - 8192.0_f32) / 8192.0_f32;
        self.pitch_bend_semitones = norm * range_semitones;
    }

    /// Processes a single stereo sample `(left, right)` with zero allocations and zero `libm`.
    #[inline(always)]
    pub fn process_sample(&mut self) -> (f32, f32) {
        let sr = self.sr.max(8_000.0);
        let inv_sr = 1.0_f32 / sr;
        let p = self.params;
        let n_uni = p.unison_voices.clamp(1, MAX_UNISON);
        let uni_norm = 1.0_f32 / (n_uni as f32).sqrt();
        let glide_alpha = if p.glide_s > 1e-5 {
            fast_exp(-inv_sr / (p.glide_s * 0.25_f32).max(1e-5))
        } else {
            0.0
        };

        let mut mix_l = 0.0_f32;
        let mut mix_r = 0.0_f32;

        for v in &mut self.voices {
            if !v.active {
                continue;
            }
            let a_env = v.amp_env.process_sample(&p.amp_env, sr);
            let f_env = v.flt_env.process_sample(&p.filter_env, sr);
            if !v.amp_env.is_active() {
                v.active = false;
                continue;
            }

            // Portamento glide
            if glide_alpha > 0.0 {
                v.current_note_f =
                    glide_alpha * v.current_note_f + (1.0 - glide_alpha) * v.target_note_f;
            } else {
                v.current_note_f = v.target_note_f;
            }

            // LFO
            let lfo = eval_lfo(v.lfo_phase, p.lfo_shape);
            v.lfo_phase += p.lfo_rate_hz * inv_sr;
            if v.lfo_phase >= 1.0 {
                v.lfo_phase -= 1.0;
            }

            // Base carrier frequency (Hz) via zero-libm fast_exp2
            let total_semi = v.current_note_f
                + self.pitch_bend_semitones
                + (p.osc1_tune_cents + v.drift_offset_cents + lfo * p.lfo_pitch_cents) * 0.01_f32;
            let f0_hz = 440.0_f32 * fast_exp2((total_semi - 69.0_f32) * (1.0_f32 / 12.0_f32));
            let base_inc = f0_hz * inv_sr;

            // Osc 2 / FM Modulator (with operator feedback)
            let fm_idx_total = p.fm_index + p.fm_env_depth * f_env;
            let need_mod = p.osc2_level.abs() > 1e-6 || fm_idx_total.abs() > 1e-6;
            let mut mod_out = 0.0_f32;
            if need_mod {
                let fb_shift = (p.fm_feedback * v.mod_prev) * (1.0_f32 / std::f32::consts::TAU);
                mod_out = fast_sin_2pi(v.mod_phase + fb_shift);
                v.mod_prev = mod_out;
                v.mod_phase += (f0_hz * p.fm_ratio.max(0.01)) * inv_sr;
                if v.mod_phase >= 1.0 {
                    v.mod_phase -= v.mod_phase.floor();
                }
            }
            let pm_cycles = (fm_idx_total * mod_out) * (1.0_f32 / std::f32::consts::TAU);

            // Osc 1 Wavetable + Unison Stack
            let frame_eff = (p.osc1_frame + lfo * p.lfo_frame_depth).clamp(0.0, 1.0);
            let mut osc_l = 0.0_f32;
            let mut osc_r = 0.0_f32;

            let sync_mult = if p.osc1_warp_mode == OscWarpMode::Sync {
                (1.0_f32 + 7.0_f32 * p.osc1_warp_amount.clamp(0.0, 1.0)).max(1.0)
            } else {
                1.0_f32
            };

            if n_uni == 1 {
                let (wp, win) = apply_phase_warp(
                    v.uni_phases[0] + pm_cycles,
                    p.osc1_warp_mode,
                    p.osc1_warp_amount,
                );
                let s =
                    self.wavetable.sample(frame_eff, wp, base_inc * sync_mult) * win * p.osc1_level;
                v.uni_phases[0] += base_inc;
                if v.uni_phases[0] >= 1.0 {
                    v.uni_phases[0] -= 1.0;
                }
                osc_l = s;
                osc_r = s;
            } else {
                let spread = p.unison_stereo_spread.clamp(0.0, 1.0);
                let inv_span = 2.0_f32 / ((n_uni - 1) as f32);
                for (u, ph) in v.uni_phases.iter_mut().enumerate().take(n_uni) {
                    let pos = (u as f32) * inv_span - 1.0_f32; // symmetric [-1 .. +1]
                    let det_cents = pos * (0.5_f32 * p.unison_detune_cents);
                    let u_inc = base_inc * fast_exp2(det_cents * (1.0_f32 / 1200.0_f32));
                    let (wp, win) =
                        apply_phase_warp(*ph + pm_cycles, p.osc1_warp_mode, p.osc1_warp_amount);
                    let s = self.wavetable.sample(frame_eff, wp, u_inc * sync_mult)
                        * win
                        * p.osc1_level
                        * uni_norm;
                    *ph += u_inc;
                    if *ph >= 1.0 {
                        *ph -= 1.0;
                    }
                    // Equal-power stereo pan spread (alternate L/R pairs)
                    let pan_pos = pos * spread; // [-1..+1]
                    let angle_01 = 0.125_f32 * (pan_pos + 1.0_f32); // [0..0.25] => [0..pi/2]
                    let gl = fast_cos_2pi(angle_01) * std::f32::consts::SQRT_2;
                    let gr = fast_sin_2pi(angle_01) * std::f32::consts::SQRT_2;
                    osc_l += s * gl;
                    osc_r += s * gr;
                }
            }

            // Additive Osc 2, Sub Osc (-1 oct), Colored Noise
            let mut mono_add = p.osc2_level * mod_out;
            if p.sub_level.abs() > 1e-6 {
                mono_add += p.sub_level * fast_sin_2pi(v.sub_phase);
                v.sub_phase += 0.5_f32 * base_inc;
                if v.sub_phase >= 1.0 {
                    v.sub_phase -= 1.0;
                }
            }
            if p.noise_level > 1e-6 {
                let white = xorshift32(&mut self.rng_state);
                let tilt = p.noise_tilt.clamp(0.0, 0.98);
                v.noise_lp = tilt * v.noise_lp + (1.0 - tilt) * white;
                mono_add += p.noise_level * v.noise_lp;
            }
            osc_l += mono_add;
            osc_r += mono_add;

            // Instantaneous Filter Cutoff (Hz): Base * 2^(Keytrack + Env + Vel + LFO)
            let key_oct =
                p.filter_keytrack * ((v.current_note_f - 60.0_f32) * (1.0_f32 / 12.0_f32));
            let env_oct = p.filter_env_depth_oct * f_env;
            let vel_oct = p.filter_vel_depth_oct * (v.velocity - 1.0_f32);
            let lfo_oct = p.lfo_cutoff_oct * lfo;
            let fc_hz = p.filter_cutoff_hz * fast_exp2(key_oct + env_oct + vel_oct + lfo_oct);

            let bypass_filter = p.filter.topology != SynthFilterTopology::Comb
                && fc_hz >= 20_000.0_f32
                && p.filter_resonance <= 1e-4_f32
                && p.filter.stage_sat >= 20.0_f32
                && (p.filter.drive - 1.0_f32).abs() < 1e-4_f32;
            let (flt_out_l, flt_out_r) = if bypass_filter {
                (osc_l * p.filter.output_trim, osc_r * p.filter.output_trim)
            } else {
                let fl = v
                    .flt_l
                    .process_sample(osc_l, fc_hz, p.filter_resonance, sr, &p.filter);
                let fr = if n_uni > 1 && p.unison_stereo_spread > 1e-5 {
                    v.flt_r
                        .process_sample(osc_r, fc_hz, p.filter_resonance, sr, &p.filter)
                } else {
                    fl
                };
                (fl, fr)
            };

            // Velocity-to-Amp scaling + Amp DADSR
            let vel_shaped = fast_powf_pos(v.velocity.max(1e-4), p.vel_amp_curve.max(0.1));
            let vel_gain = (1.0_f32 - p.vel_amp_depth.clamp(0.0, 1.0))
                + p.vel_amp_depth.clamp(0.0, 1.0) * vel_shaped;
            let vca = a_env * vel_gain;

            mix_l += flt_out_l * vca;
            mix_r += flt_out_r * vca;
        }

        // Master gain + optional 2-stage 1-pole output DC-blocker / HPF + optional ADAA bus sat
        let mut out_l = mix_l * p.master_gain;
        let mut out_r = mix_r * p.master_gain;
        if p.output_hpf_hz > 0.5_f32 {
            let a_hp = fast_exp(-std::f32::consts::TAU * p.output_hpf_hz.min(400.0) * inv_sr);
            let s1_l = a_hp * (self.hpf_y1_l + out_l - self.hpf_x1_l);
            self.hpf_x1_l = out_l;
            self.hpf_y1_l = s1_l;
            let s2_l = a_hp * (self.hpf_y2_l + s1_l - self.hpf_x2_l);
            self.hpf_x2_l = s1_l;
            self.hpf_y2_l = s2_l;
            out_l = s2_l;

            let s1_r = a_hp * (self.hpf_y1_r + out_r - self.hpf_x1_r);
            self.hpf_x1_r = out_r;
            self.hpf_y1_r = s1_r;
            let s2_r = a_hp * (self.hpf_y2_r + s1_r - self.hpf_x2_r);
            self.hpf_x2_r = s1_r;
            self.hpf_y2_r = s2_r;
            out_r = s2_r;
        }
        if p.bus_sat_rail < 20.0_f32 && p.bus_sat_rail > 1e-4_f32 {
            out_l =
                adaa_soft_sat_sample(out_l, &mut self.bus_adaa_l, p.bus_sat_rail, p.bus_sat_rail);
            out_r =
                adaa_soft_sat_sample(out_r, &mut self.bus_adaa_r, p.bus_sat_rail, p.bus_sat_rail);
        }

        // Optional 64-tap stereo voicing FIR
        if self.voicing_fir_enabled {
            let wp = (self.fir_wp + SYNTH_VOICING_FIR_LEN - 1) & (SYNTH_VOICING_FIR_LEN - 1);
            self.fir_wp = wp;
            self.fir_hist_l[wp] = out_l;
            self.fir_hist_l[wp + SYNTH_VOICING_FIR_LEN] = out_l;
            self.fir_hist_r[wp] = out_r;
            self.fir_hist_r[wp + SYNTH_VOICING_FIR_LEN] = out_r;
            out_l = dot_f32(
                &self.fir_hist_l[wp..wp + SYNTH_VOICING_FIR_LEN],
                &self.voicing_fir_l,
            );
            out_r = dot_f32(
                &self.fir_hist_r[wp..wp + SYNTH_VOICING_FIR_LEN],
                &self.voicing_fir_r,
            );
        }

        (out_l, out_r)
    }

    /// Renders a block of stereo audio under hardware `DenormalGuard` (FTZ/DAZ).
    pub fn process_block(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let _guard = DenormalGuard::new();
        let n = out_l.len().min(out_r.len());
        for i in 0..n {
            let (l, r) = self.process_sample();
            out_l[i] = l;
            out_r[i] = r;
        }
    }
}
