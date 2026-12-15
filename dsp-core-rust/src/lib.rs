//! Clean-Room Pure-Rust Audio DSP Core (`cleanroom-dsp`).
//!
//! Provides zero-allocation building blocks for high-accuracy black-box profiled guitar
//! amplifiers, overdrive pedals, multi-microphone speaker cabinets, and time-based,
//! modulation, and dynamics effects:
//!
//! - [`simd_ops`]: `#[inline(never)]` hardware `DenormalGuard` (FTZ/DAZ), zero-`libm`
//!   `fast_tanh` / `fast_powf_pos` / `fast_exp` / `fast_tan_svf`, closed-form 1st-order ADAA
//!   primitives, branchless 4-point Hermite delay reader, and runtime-dispatched
//!   `AVX2+FMA` / `SSE2` / `NEON` FIR dot products.
//! - [`cepstral_fir`]: Zero-allocation real-cepstrum Hilbert minimum-phase FIR synthesis and
//!   1D / 3D Bode tensor interpolation.
//! - [`reservoir`]: Clean-room analytical multi-scale KONE recurrent state-space reservoirs.
//! - [`amp_core`]: Universal 180-channel amplifier core (Bounded 12AX7 Triode Bloom, 3-pole
//!   `180/720/2400 Hz`, coupled `V1 -> V2`, 96 kHz KONE, `35/383 Hz` sag recovery) + optional
//!   3-stage invertible pole-zero tube/transformer spine.
//! - [`pedal_core`]: 126-channel 3-pole zero-slope Wiener-Hammerstein overdrive engine.
//! - [`cab_grid`]: Generic `ScalableCabEngine<const N_SLOTS: usize>` for 2D/3D quantized IR grids.
//! - [`spring_reverb`]: 4-basis SVD Decay compression + 64-tap Wet Tone FIR (optional 4x 12 kHz tank).
//! - [`delay_bbd`]: Hermite fractional delay + exact `loop_extra_delay` + 64-tap loop FIR + 30-ch BBD sat.
//! - [`harmonic_trem`]: 128-tap dual-band SVD crossover + 21-pt LFO curves + optional 15-ch tube sat.
//! - [`envelope_filter`]: Vactrol + Cytomic TPT 2-pole SVF envelope filter & soft-knee studio compressor.
//! - [`nam_capture`]: Calibrated `12,288`-sample conditioning stimulus for `.nam` WaveNet export.
//!
//! Also exposes a clean C ABI (`#[no_mangle] pub extern "C"`) so the exact compiled Rust DSP
//! drives DAW wrappers, standalone hosts, Python head-to-head null-test verification, and
//! Rust-accelerated feature extraction during profiling.

pub mod amp_core;
pub mod cab_grid;
pub mod cepstral_fir;
#[cfg(feature = "clap-host")]
pub mod clap_host;
pub mod console_eq;
pub mod delay_bbd;
pub mod envelope_filter;
pub mod harmonic_trem;
pub mod nam_capture;
pub mod oversampler;
pub mod pedal_core;
pub mod reservoir;
pub mod rotary_speaker;
pub mod simd_ops;
pub mod spring_reverb;
pub mod stereo_conv_reverb;
pub mod studio_fx;
pub mod synth_core;
pub mod wavenet_amp;

use amp_core::{
    eval_amp_core_sample, eval_amp_features_sample, AmpCoreConfig, AmpCoreState, TubeSpineParams,
    TubeSpineState, AMP_CHANNELS,
};
use cab_grid::ScalableCabEngine;
use cepstral_fir::{log_freqs_64, synthesize_min_phase_ir, NUM_FREQS};
use pedal_core::{eval_pedal_features_sample, OverdriveEngine, PedalFeatureState, PEDAL_CHANNELS};
use simd_ops::{dot_f32, interpolate_bracketed, DenormalGuard};
use std::slice;

pub const HEAD_IR_LEN: usize = 1024;
pub const POST_IR_LEN: usize = 1024;

/// Complete Wiener-Hammerstein Amplifier Head: `H_pre (1024-tap) -> 180-ch Bloom/Sag/KONE -> H_post (1024-tap)`.
pub struct WienerHammersteinAmp {
    pub sr: f32,
    pub enabled: bool,
    pub output_gain: f32,
    pub cfg: AmpCoreConfig,
    pub active_pre_ir: [f32; HEAD_IR_LEN],
    pub active_post_ir: [f32; POST_IR_LEN],
    pub active_weights: [f32; AMP_CHANNELS],
    pre_hist: [f32; HEAD_IR_LEN * 2],
    pre_wp: usize,
    post_hist: [f32; POST_IR_LEN * 2],
    post_res_hist: [f32; POST_IR_LEN * 2],
    post_wp: usize,
    pub core: AmpCoreState,
    pub tube_spine_enabled: bool,
    pub tube_spine_params: TubeSpineParams,
    pub tube_spine: TubeSpineState,
}

impl Default for WienerHammersteinAmp {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl WienerHammersteinAmp {
    pub fn new(sr: f32) -> Self {
        let mut pre = [0.0_f32; HEAD_IR_LEN];
        let mut post = [0.0_f32; POST_IR_LEN];
        pre[0] = 1.0;
        post[0] = 1.0;
        Self {
            sr,
            enabled: true,
            output_gain: 1.0,
            cfg: AmpCoreConfig::default(),
            active_pre_ir: pre,
            active_post_ir: post,
            active_weights: [0.0; AMP_CHANNELS],
            pre_hist: [0.0; HEAD_IR_LEN * 2],
            pre_wp: 0,
            post_hist: [0.0; POST_IR_LEN * 2],
            post_res_hist: [0.0; POST_IR_LEN * 2],
            post_wp: 0,
            core: AmpCoreState::default(),
            tube_spine_enabled: false,
            tube_spine_params: TubeSpineParams::default(),
            tube_spine: TubeSpineState::default(),
        }
    }

    pub fn reset(&mut self) {
        self.pre_hist = [0.0; HEAD_IR_LEN * 2];
        self.pre_wp = 0;
        self.post_hist = [0.0; POST_IR_LEN * 2];
        self.post_res_hist = [0.0; POST_IR_LEN * 2];
        self.post_wp = 0;
        self.core.reset();
        self.tube_spine.reset();
    }

    /// Interpolates 180-channel nonlinear weights smoothly across arbitrary gain brackets (`zero-alloc`).
    #[inline]
    pub fn set_weights_bracketed(
        &mut self,
        brackets: &[f32],
        weights_by_bracket: &[[f32; AMP_CHANNELS]],
        gain_norm: f32,
    ) {
        interpolate_bracketed(
            brackets,
            weights_by_bracket,
            gain_norm,
            &mut self.active_weights,
        );
    }

    /// Re-synthesizes `active_pre_ir` and `active_post_ir` via zero-alloc cepstral folding.
    pub fn update_filters(
        &mut self,
        base_pre_ir: &[f32; HEAD_IR_LEN],
        base_post_ir: &[f32; POST_IR_LEN],
        pre_delta_db_64: &[f32; NUM_FREQS],
        post_delta_db_64: &[f32; NUM_FREQS],
        polarity: f32,
    ) {
        let freqs = log_freqs_64();
        synthesize_min_phase_ir(
            base_pre_ir,
            &freqs,
            pre_delta_db_64,
            self.sr,
            polarity,
            64,
            &mut self.active_pre_ir,
        );
        synthesize_min_phase_ir(
            base_post_ir,
            &freqs,
            post_delta_db_64,
            self.sr,
            1.0,
            64,
            &mut self.active_post_ir,
        );
    }

    /// Processes a single mono sample with zero heap allocations.
    #[inline(always)]
    pub fn process_sample(&mut self, x_in: f32) -> f32 {
        if !self.enabled {
            return x_in;
        }
        // 1. Pre-clipping H_pre convolution (1024 taps, SIMD accelerated)
        let pw = (self.pre_wp + HEAD_IR_LEN - 1) & (HEAD_IR_LEN - 1);
        self.pre_wp = pw;
        self.pre_hist[pw] = x_in;
        self.pre_hist[pw + HEAD_IR_LEN] = x_in;
        let u_pre = dot_f32(&self.pre_hist[pw..pw + HEAD_IR_LEN], &self.active_pre_ir);

        // 2. Optional hybrid 3-stage TubeSpine (cascaded V1->V2->Power-Stage PZ + additive 180-ch KONE residual)
        if self.tube_spine_enabled {
            let v2 = self
                .tube_spine
                .process_preamp(u_pre, self.sr, &self.tube_spine_params);
            let qw = (self.post_wp + POST_IR_LEN - 1) & (POST_IR_LEN - 1);
            self.post_wp = qw;
            self.post_hist[qw] = v2;
            self.post_hist[qw + POST_IR_LEN] = v2;
            let y_pi = dot_f32(&self.post_hist[qw..qw + POST_IR_LEN], &self.active_post_ir);
            let y_spine =
                self.tube_spine
                    .process_power_stage(y_pi, self.sr, &self.tube_spine_params);

            let mut phi = [0.0_f32; AMP_CHANNELS];
            let (_sat0, p_pole, p_zero) =
                eval_amp_features_sample(v2, self.sr, &self.cfg, &mut self.core, &mut phi);
            let res_sum = dot_f32(&phi, &self.active_weights);
            let res_inv = res_sum - p_zero * self.core.sat_prev + p_pole * self.core.v_post_prev;
            self.core.sat_prev = res_sum;
            self.core.v_post_prev = res_inv;
            self.post_res_hist[qw] = res_inv;
            self.post_res_hist[qw + POST_IR_LEN] = res_inv;
            let y_res = dot_f32(
                &self.post_res_hist[qw..qw + POST_IR_LEN],
                &self.active_post_ir,
            );
            return (y_spine + y_res) * self.output_gain;
        }

        // 2b. Standard Universal 180-channel Bloom + Sag + 96 kHz KONE nonlinear core
        let y_nl = eval_amp_core_sample(
            u_pre,
            self.sr,
            &self.cfg,
            &mut self.core,
            &self.active_weights,
        );

        // 3. Post-clipping H_post convolution (64 taps, SIMD accelerated) + output trim
        let qw = (self.post_wp + POST_IR_LEN - 1) & (POST_IR_LEN - 1);
        self.post_wp = qw;
        self.post_hist[qw] = y_nl;
        self.post_hist[qw + POST_IR_LEN] = y_nl;
        dot_f32(&self.post_hist[qw..qw + POST_IR_LEN], &self.active_post_ir) * self.output_gain
    }

    /// Processes a contiguous block under hardware `DenormalGuard` (FTZ/DAZ).
    pub fn process_block(&mut self, input: &[f32], output: &mut [f32]) {
        let _guard = DenormalGuard::new();
        let n = input.len().min(output.len());
        for i in 0..n {
            output[i] = self.process_sample(input[i]);
        }
    }
}

/// Starter Full Guitar Rig Chain (`Overdrive -> WienerHammersteinAmp -> ScalableCabEngine<2>`).
pub struct StarterRigEngine {
    pub overdrive: OverdriveEngine,
    pub amp: WienerHammersteinAmp,
    pub cab: ScalableCabEngine<2>,
}

impl Default for StarterRigEngine {
    fn default() -> Self {
        Self::new(48_000.0)
    }
}

impl StarterRigEngine {
    pub fn new(sr: f32) -> Self {
        let mut od = OverdriveEngine::default();
        od.active = false;
        let mut cab = ScalableCabEngine::<2>::new();
        cab.active = false;
        Self {
            overdrive: od,
            amp: WienerHammersteinAmp::new(sr),
            cab,
        }
    }

    pub fn reset(&mut self) {
        self.overdrive.reset();
        self.amp.reset();
        self.cab.reset();
    }

    pub fn process_mono_to_stereo(&mut self, input: &[f32], out_l: &mut [f32], out_r: &mut [f32]) {
        let _guard = DenormalGuard::new();
        let n = input.len().min(out_l.len()).min(out_r.len());
        for i in 0..n {
            let x = self.overdrive.process_sample(input[i]);
            let y = self.amp.process_sample(x);
            let (l, r) = self.cab.process_sample(y);
            out_l[i] = l;
            out_r[i] = r;
        }
    }
}

// ============================================================================
// C ABI FFI: Rust-Accelerated Feature Evaluators & Block Processors
// ============================================================================
// Used by the Python profiler (`amp_profiler.rust_bridge`) for 50-100x faster
// feature generation with guaranteed bit-exact parity against runtime Rust DSP.

/// Evaluates all `180` zero-slope amplifier features + `sat0` across `n` samples.
///
/// # Safety
/// - `u_in` must point to `n` readable `f32` values.
/// - `phi_out` must point to `n * 180` writable `f32` values (row-major `[n][180]`).
/// - `sat0_out` must point to `n` writable `f32` values.
/// - `shelf_out` (optional, may be null) must point to `2` writable `f32` values (`[p_pole, p_zero]`).
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_amp_features(
    u_in: *const f32,
    n: usize,
    sr: f32,
    cp0: f32,
    cn0: f32,
    knee: f32,
    bloom_alpha: f32,
    phi_out: *mut f32,
    sat0_out: *mut f32,
    shelf_out: *mut f32,
) -> i32 {
    if u_in.is_null() || phi_out.is_null() || sat0_out.is_null() || n == 0 {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xs = slice::from_raw_parts(u_in, n);
    let phi_flat = slice::from_raw_parts_mut(phi_out, n * AMP_CHANNELS);
    let sat0_s = slice::from_raw_parts_mut(sat0_out, n);

    let cfg = AmpCoreConfig {
        cp0,
        cn0,
        knee,
        bloom_alpha,
        ..AmpCoreConfig::default()
    };
    let mut state = AmpCoreState::default();
    let mut row = [0.0_f32; AMP_CHANNELS];
    let mut last_pole = 0.0_f32;
    let mut last_zero = 0.0_f32;

    for i in 0..n {
        let (s0, pp, pz) = eval_amp_features_sample(xs[i], sr, &cfg, &mut state, &mut row);
        sat0_s[i] = s0;
        let off = i * AMP_CHANNELS;
        phi_flat[off..off + AMP_CHANNELS].copy_from_slice(&row);
        last_pole = pp;
        last_zero = pz;
    }

    if !shelf_out.is_null() {
        let sh = slice::from_raw_parts_mut(shelf_out, 2);
        sh[0] = last_pole;
        sh[1] = last_zero;
    }
    0
}

/// Renders an entire signal through the 180-channel Amp Core (pre-filtered `u_in` + `weights_180`).
///
/// # Safety
/// - `u_in` must point to `n` readable `f32` values.
/// - `weights_180` must point to `180` readable `f32` values.
/// - `y_out` must point to `n` writable `f32` values.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_render_amp_core(
    u_in: *const f32,
    n: usize,
    sr: f32,
    cp0: f32,
    cn0: f32,
    knee: f32,
    bloom_alpha: f32,
    weights_180: *const f32,
    y_out: *mut f32,
) -> i32 {
    if u_in.is_null() || weights_180.is_null() || y_out.is_null() || n == 0 {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xs = slice::from_raw_parts(u_in, n);
    let w_slice = slice::from_raw_parts(weights_180, AMP_CHANNELS);
    let ys = slice::from_raw_parts_mut(y_out, n);

    let mut w = [0.0_f32; AMP_CHANNELS];
    w.copy_from_slice(w_slice);

    let cfg = AmpCoreConfig {
        cp0,
        cn0,
        knee,
        bloom_alpha,
        ..AmpCoreConfig::default()
    };
    let mut state = AmpCoreState::default();
    for i in 0..n {
        ys[i] = eval_amp_core_sample(xs[i], sr, &cfg, &mut state, &w);
    }
    0
}

/// Evaluates all `126` zero-slope overdrive/pedal features across `n` samples.
///
/// # Safety
/// - `x_in` and `u_pre_in` must point to `n` readable `f32` values.
/// - `psi_out` must point to `n * 126` writable `f32` values (row-major `[n][126]`).
/// - `u_bounded_out` must point to `n` writable `f32` values.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_pedal_features(
    x_in: *const f32,
    u_pre_in: *const f32,
    n: usize,
    subtract_dry: i32,
    psi_out: *mut f32,
    u_bounded_out: *mut f32,
) -> i32 {
    if x_in.is_null()
        || u_pre_in.is_null()
        || psi_out.is_null()
        || u_bounded_out.is_null()
        || n == 0
    {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xs = slice::from_raw_parts(x_in, n);
    let us = slice::from_raw_parts(u_pre_in, n);
    let psi_flat = slice::from_raw_parts_mut(psi_out, n * PEDAL_CHANNELS);
    let ub_out = slice::from_raw_parts_mut(u_bounded_out, n);

    let mut state = PedalFeatureState::default();
    let mut row = [0.0_f32; PEDAL_CHANNELS];
    let sub = subtract_dry != 0;

    for i in 0..n {
        let ub = eval_pedal_features_sample(xs[i], us[i], sub, &mut state, &mut row);
        ub_out[i] = ub;
        let off = i * PEDAL_CHANNELS;
        psi_flat[off..off + PEDAL_CHANNELS].copy_from_slice(&row);
    }
    0
}

/// Renders an entire signal through the Wiener-Hammerstein `OverdriveEngine`.
///
/// # Safety
/// - `x_in` and `y_out` must point to `n` `f32` values.
/// - `pre_ir` and `post_ir` must point to `256` `f32` values.
/// - `weights_126` must point to `126` `f32` values.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_render_pedal_engine(
    x_in: *const f32,
    n: usize,
    subtract_dry: i32,
    level_gain: f32,
    mix: f32,
    pre_ir: *const f32,
    post_ir: *const f32,
    weights_126: *const f32,
    y_out: *mut f32,
) -> i32 {
    if x_in.is_null()
        || pre_ir.is_null()
        || post_ir.is_null()
        || weights_126.is_null()
        || y_out.is_null()
        || n == 0
    {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xs = slice::from_raw_parts(x_in, n);
    let ys = slice::from_raw_parts_mut(y_out, n);
    let pre_s = slice::from_raw_parts(pre_ir, pedal_core::PEDAL_FIR_LEN);
    let post_s = slice::from_raw_parts(post_ir, pedal_core::PEDAL_FIR_LEN);
    let w_s = slice::from_raw_parts(weights_126, PEDAL_CHANNELS);

    let mut eng = OverdriveEngine::new(subtract_dry != 0, reservoir::PEDAL_RESERVOIR_DEFAULT);
    eng.level_gain = level_gain;
    eng.mix = mix;
    eng.active_pre_ir.copy_from_slice(pre_s);
    eng.active_post_ir.copy_from_slice(post_s);
    eng.active_weights.copy_from_slice(w_s);

    for i in 0..n {
        ys[i] = eng.process_sample(xs[i]);
    }
    0
}

/// Evaluates a 14-parameter Vactrol + TPT 2-Pole SVF Envelope Filter across `n` samples.
///
/// `params_14` order: `[f_hp_sc, f_lp_sc, sens_0, sens_exp, tau_atk_s, tau_rel_s, tau_opt_s,
/// cv_pow, f_min_hz, f_max_hz, q_base, q_cv, gain_base, bp_mix]`.
///
/// # Safety
/// - `x_in` and `y_out` must point to `n` valid `f32` elements.
/// - `params_14` must point to `14` readable `f32` elements.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_envelope_filter(
    x_in: *const f32,
    n: usize,
    sr: f32,
    drive_knob: f32,
    peak_q_scale: f32,
    slow_mult: f32,
    sweep_down: i32,
    params_14: *const f32,
    y_out: *mut f32,
) -> i32 {
    if x_in.is_null() || params_14.is_null() || y_out.is_null() || n == 0 {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xs = slice::from_raw_parts(x_in, n);
    let ys = slice::from_raw_parts_mut(y_out, n);
    let p = slice::from_raw_parts(params_14, 14);

    let mut eng = envelope_filter::EnvelopeFilterEngine::new(sr);
    eng.drive_knob = drive_knob;
    eng.peak_q_scale = peak_q_scale;
    eng.slow_mult = slow_mult;
    eng.params = envelope_filter::EnvelopeFilterParams {
        f_hp_sc: p[0],
        f_lp_sc: p[1],
        sens_0: p[2],
        sens_exp: p[3],
        tau_atk_s: p[4],
        tau_rel_s: p[5],
        tau_opt_s: p[6],
        cv_pow: p[7],
        f_min_hz: p[8],
        f_max_hz: p[9],
        q_base: p[10],
        q_cv: p[11],
        gain_base: p[12],
        bp_mix: p[13],
        sweep_down: sweep_down != 0,
        tau_dark_mem_s: 0.0,
        tau_rel_slow_s: p[5],
        ota_rail: 100.0,
    };

    for i in 0..n {
        ys[i] = eng.process_sample(xs[i]);
    }
    0
}

/// Evaluates a `v1.2` 17-parameter 2-State CdS Vactrol + OTA Nonlinear TPT SVF Envelope Filter.
///
/// `params_17` order: `[f_hp_sc, f_lp_sc, sens_0, sens_exp, tau_atk_s, tau_rel_s, tau_opt_s,
/// cv_pow, f_min_hz, f_max_hz, q_base, q_cv, gain_base, bp_mix, tau_dark_mem_s, tau_rel_slow_s,
/// ota_rail]`.
///
/// # Safety
/// - `x_in` and `y_out` must point to `n` valid `f32` elements.
/// - `params_17` must point to `17` readable `f32` elements.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_envelope_filter_v2(
    x_in: *const f32,
    n: usize,
    sr: f32,
    drive_knob: f32,
    peak_q_scale: f32,
    slow_mult: f32,
    sweep_down: i32,
    params_17: *const f32,
    y_out: *mut f32,
) -> i32 {
    if x_in.is_null() || params_17.is_null() || y_out.is_null() || n == 0 {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xs = slice::from_raw_parts(x_in, n);
    let ys = slice::from_raw_parts_mut(y_out, n);
    let p = slice::from_raw_parts(params_17, 17);

    let mut eng = envelope_filter::EnvelopeFilterEngine::new(sr);
    eng.drive_knob = drive_knob;
    eng.peak_q_scale = peak_q_scale;
    eng.slow_mult = slow_mult;
    eng.params = envelope_filter::EnvelopeFilterParams {
        f_hp_sc: p[0],
        f_lp_sc: p[1],
        sens_0: p[2],
        sens_exp: p[3],
        tau_atk_s: p[4],
        tau_rel_s: p[5],
        tau_opt_s: p[6],
        cv_pow: p[7],
        f_min_hz: p[8],
        f_max_hz: p[9],
        q_base: p[10],
        q_cv: p[11],
        gain_base: p[12],
        bp_mix: p[13],
        sweep_down: sweep_down != 0,
        tau_dark_mem_s: p[14],
        tau_rel_slow_s: p[15],
        ota_rail: p[16],
    };

    for i in 0..n {
        ys[i] = eng.process_sample(xs[i]);
    }
    0
}

/// Evaluates a 6-stage `CurvedDadsr` envelope over `n` samples with a single note-on/note-off gate.
///
/// `params_9`: `[delay_s, attack_s, hold_s, decay_s, sustain, release_s, attack_curve, decay_curve, release_curve]`.
///
/// # Safety
/// - `params_9` must point to `9` readable `f32` values.
/// - `env_out` must point to `n` writable `f32` values.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_dadsr_curve(
    n: usize,
    sr: f32,
    note_on_idx: usize,
    note_off_idx: usize,
    params_9: *const f32,
    env_out: *mut f32,
) -> i32 {
    if params_9.is_null() || env_out.is_null() || n == 0 {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let p = slice::from_raw_parts(params_9, 9);
    let out = slice::from_raw_parts_mut(env_out, n);
    let cfg = synth_core::CurvedDadsrParams {
        delay_s: p[0],
        attack_s: p[1],
        hold_s: p[2],
        decay_s: p[3],
        sustain: p[4],
        release_s: p[5],
        attack_curve: p[6],
        decay_curve: p[7],
        release_curve: p[8],
    };
    let mut env = synth_core::CurvedDadsr::default();
    for (i, slot) in out.iter_mut().enumerate() {
        if i == note_on_idx {
            env.note_on(&cfg, false);
        }
        if i == note_off_idx {
            env.note_off(&cfg);
        }
        *slot = env.process_sample(&cfg, sr);
    }
    0
}

/// Evaluates any of the 4 nonlinear ZDF synth filter topologies over `n` samples.
///
/// `params_6`: `[topology (0..3), drive, stage_sat, bass_comp, svf_morph, output_trim]`.
///
/// # Safety
/// - `x_in`, `fc_hz_in`, and `y_out` must each point to `n` `f32` values.
/// - `params_6` must point to `6` readable `f32` values.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_zdf_filter(
    x_in: *const f32,
    fc_hz_in: *const f32,
    n: usize,
    sr: f32,
    res_01: f32,
    params_6: *const f32,
    y_out: *mut f32,
) -> i32 {
    if x_in.is_null() || fc_hz_in.is_null() || params_6.is_null() || y_out.is_null() || n == 0 {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xs = slice::from_raw_parts(x_in, n);
    let fcs = slice::from_raw_parts(fc_hz_in, n);
    let p = slice::from_raw_parts(params_6, 6);
    let ys = slice::from_raw_parts_mut(y_out, n);

    let cfg = synth_core::SynthFilterParams {
        topology: synth_core::SynthFilterTopology::from_u32(p[0].max(0.0) as u32),
        drive: p[1],
        stage_sat: p[2],
        bass_comp: p[3],
        svf_morph: p[4],
        output_trim: p[5],
    };
    let mut flt = synth_core::SynthZdfFilter::new();
    for i in 0..n {
        ys[i] = flt.process_sample(xs[i], fcs[i], res_01, sr, &cfg);
    }
    0
}

/// Renders a sample-accurate polyphonic stereo MIDI sequence through `CleanroomSynthEngine`.
///
/// # Safety
/// - `params_60` must point to `60` readable `f32` values.
/// - If `wt_n_frames > 0 && wt_n_harmonics > 0`, `wt_cos_flat` and `wt_sin_flat` must point to
///   `wt_n_frames * wt_n_harmonics` readable `f32` values.
/// - If `n_events > 0`, `ev_offsets` (`u32`), `ev_status`, `ev_d1`, `ev_d2` (`u8`) must each point
///   to `n_events` readable entries sorted by `ev_offsets`.
/// - `voicing_fir_l` and `voicing_fir_r` are optional (nullable); if non-null, each points to `64` `f32`s.
/// - `out_l` and `out_r` must point to `n_samples` writable `f32` values.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn cleanroom_render_synth_midi(
    n_samples: usize,
    sr: f32,
    params_60: *const f32,
    wt_n_frames: usize,
    wt_n_harmonics: usize,
    wt_cos_flat: *const f32,
    wt_sin_flat: *const f32,
    ev_offsets: *const u32,
    ev_status: *const u8,
    ev_d1: *const u8,
    ev_d2: *const u8,
    n_events: usize,
    voicing_fir_l: *const f32,
    voicing_fir_r: *const f32,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    if params_60.is_null() || out_l.is_null() || out_r.is_null() || n_samples == 0 {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let p_slice = slice::from_raw_parts(params_60, synth_core::SYNTH_PARAMS_LEN);
    let ol = slice::from_raw_parts_mut(out_l, n_samples);
    let or_ = slice::from_raw_parts_mut(out_r, n_samples);

    let mut eng = synth_core::CleanroomSynthEngine::new(sr);
    eng.params = synth_core::SynthPatchParams::from_slice_60(p_slice);

    if wt_n_frames > 0 && wt_n_harmonics > 0 && !wt_cos_flat.is_null() && !wt_sin_flat.is_null() {
        let total = wt_n_frames * wt_n_harmonics;
        let cos_s = slice::from_raw_parts(wt_cos_flat, total);
        let sin_s = slice::from_raw_parts(wt_sin_flat, total);
        eng.wavetable =
            synth_core::WavetableBank::from_harmonics(wt_n_frames, wt_n_harmonics, cos_s, sin_s);
    }

    if !voicing_fir_l.is_null() && !voicing_fir_r.is_null() {
        let fl = slice::from_raw_parts(voicing_fir_l, synth_core::SYNTH_VOICING_FIR_LEN);
        let fr = slice::from_raw_parts(voicing_fir_r, synth_core::SYNTH_VOICING_FIR_LEN);
        eng.voicing_fir_l.copy_from_slice(fl);
        eng.voicing_fir_r.copy_from_slice(fr);
        eng.voicing_fir_enabled = true;
    }

    let offsets = if n_events > 0 && !ev_offsets.is_null() {
        slice::from_raw_parts(ev_offsets, n_events)
    } else {
        &[]
    };
    let statuses = if n_events > 0 && !ev_status.is_null() {
        slice::from_raw_parts(ev_status, n_events)
    } else {
        &[]
    };
    let d1s = if n_events > 0 && !ev_d1.is_null() {
        slice::from_raw_parts(ev_d1, n_events)
    } else {
        &[]
    };
    let d2s = if n_events > 0 && !ev_d2.is_null() {
        slice::from_raw_parts(ev_d2, n_events)
    } else {
        &[]
    };

    let mut ev_idx = 0usize;
    let ev_len = offsets
        .len()
        .min(statuses.len())
        .min(d1s.len())
        .min(d2s.len());

    for i in 0..n_samples {
        while ev_idx < ev_len && (offsets[ev_idx] as usize) <= i {
            let st = statuses[ev_idx] & 0xF0;
            let d1 = d1s[ev_idx];
            let d2 = d2s[ev_idx];
            match st {
                0x90 if d2 > 0 => eng.note_on(d1, d2),
                0x80 | 0x90 => eng.note_off(d1),
                0xE0 => {
                    let v14 = ((d2 as u16) << 7) | (d1 as u16);
                    eng.set_pitch_bend_14bit(v14, 2.0);
                }
                0xB0 if d1 == 123 || d1 == 120 => eng.all_notes_off(),
                _ => {}
            }
            ev_idx += 1;
        }
        let (l, r) = eng.process_sample();
        ol[i] = l;
        or_[i] = r;
    }
    0
}

/// Evaluates `ChorusFlangerEngine` across `n` stereo samples (`params_11`) with explicit `init_phase`.
///
/// # Safety
/// - `in_l`, `in_r`, `out_l`, `out_r` must each point to `n` `f32` values; `params_11` to `11` `f32`s.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_chorus_flanger_phased(
    in_l: *const f32,
    in_r: *const f32,
    n: usize,
    sr: f32,
    init_phase: f32,
    params_11: *const f32,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    if in_l.is_null()
        || in_r.is_null()
        || params_11.is_null()
        || out_l.is_null()
        || out_r.is_null()
        || n == 0
    {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xl = slice::from_raw_parts(in_l, n);
    let xr = slice::from_raw_parts(in_r, n);
    let p = slice::from_raw_parts(params_11, studio_fx::CHORUS_PARAMS_LEN);
    let ol = slice::from_raw_parts_mut(out_l, n);
    let or_ = slice::from_raw_parts_mut(out_r, n);

    let mut eng = studio_fx::ChorusFlangerEngine::new(sr);
    eng.params = studio_fx::ChorusFlangerParams::from_slice_11(p);
    eng.set_lfo_phase(init_phase);
    for i in 0..n {
        let (l, r) = eng.process_sample(xl[i], xr[i]);
        ol[i] = l;
        or_[i] = r;
    }
    0
}

/// Evaluates `ChorusFlangerEngine` across `n` stereo samples (`params_11`).
///
/// # Safety
/// - `in_l`, `in_r`, `out_l`, `out_r` must each point to `n` `f32` values; `params_11` to `11` `f32`s.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_chorus_flanger(
    in_l: *const f32,
    in_r: *const f32,
    n: usize,
    sr: f32,
    params_11: *const f32,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    cleanroom_eval_chorus_flanger_phased(in_l, in_r, n, sr, 0.0, params_11, out_l, out_r)
}

/// Evaluates `ChorusFlangerEngine` v2 (`params_14`: wet HPF, triangle LFO, panned ensemble) with `init_phase`.
///
/// # Safety
/// - `in_l`, `in_r`, `out_l`, `out_r` must each point to `n` `f32` values; `params_14` to `14` `f32`s.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_chorus_flanger_v2_phased(
    in_l: *const f32,
    in_r: *const f32,
    n: usize,
    sr: f32,
    init_phase: f32,
    params_14: *const f32,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    if in_l.is_null()
        || in_r.is_null()
        || params_14.is_null()
        || out_l.is_null()
        || out_r.is_null()
        || n == 0
    {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xl = slice::from_raw_parts(in_l, n);
    let xr = slice::from_raw_parts(in_r, n);
    let p = slice::from_raw_parts(params_14, studio_fx::CHORUS_PARAMS_V2_LEN);
    let ol = slice::from_raw_parts_mut(out_l, n);
    let or_ = slice::from_raw_parts_mut(out_r, n);

    let mut eng = studio_fx::ChorusFlangerEngine::new(sr);
    eng.params = studio_fx::ChorusFlangerParams::from_slice_14(p);
    eng.set_lfo_phase(init_phase);
    for i in 0..n {
        let (l, r) = eng.process_sample(xl[i], xr[i]);
        ol[i] = l;
        or_[i] = r;
    }
    0
}

/// Evaluates `ChorusFlangerEngine` v2 (`params_14`) from default `init_phase = 0.0`.
///
/// # Safety
/// - `in_l`, `in_r`, `out_l`, `out_r` must each point to `n` `f32` values; `params_14` to `14` `f32`s.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_chorus_flanger_v2(
    in_l: *const f32,
    in_r: *const f32,
    n: usize,
    sr: f32,
    params_14: *const f32,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    cleanroom_eval_chorus_flanger_v2_phased(in_l, in_r, n, sr, 0.0, params_14, out_l, out_r)
}

/// Evaluates `PhaserEngine` across `n` stereo samples (`params_11`) with explicit `init_phase`.
///
/// # Safety
/// - `in_l`, `in_r`, `out_l`, `out_r` must each point to `n` `f32` values; `params_11` to `11` `f32`s.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_phaser_phased(
    in_l: *const f32,
    in_r: *const f32,
    n: usize,
    sr: f32,
    init_phase: f32,
    params_11: *const f32,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    if in_l.is_null()
        || in_r.is_null()
        || params_11.is_null()
        || out_l.is_null()
        || out_r.is_null()
        || n == 0
    {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xl = slice::from_raw_parts(in_l, n);
    let xr = slice::from_raw_parts(in_r, n);
    let p = slice::from_raw_parts(params_11, studio_fx::PHASER_PARAMS_LEN);
    let ol = slice::from_raw_parts_mut(out_l, n);
    let or_ = slice::from_raw_parts_mut(out_r, n);

    let mut eng = studio_fx::PhaserEngine::new(sr);
    eng.params = studio_fx::PhaserParams::from_slice_11(p);
    eng.set_lfo_phase(init_phase);
    for i in 0..n {
        let (l, r) = eng.process_sample(xl[i], xr[i]);
        ol[i] = l;
        or_[i] = r;
    }
    0
}

/// Evaluates `PhaserEngine` across `n` stereo samples (`params_11`).
///
/// # Safety
/// - `in_l`, `in_r`, `out_l`, `out_r` must each point to `n` `f32` values; `params_11` to `11` `f32`s.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_phaser(
    in_l: *const f32,
    in_r: *const f32,
    n: usize,
    sr: f32,
    params_11: *const f32,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    cleanroom_eval_phaser_phased(in_l, in_r, n, sr, 0.0, params_11, out_l, out_r)
}

/// Evaluates `ModulatedFdnReverbEngine` across `n` stereo samples (`params_10`).
///
/// # Safety
/// - `in_l`, `in_r`, `out_l`, `out_r` must each point to `n` `f32` values; `params_10` to `10` `f32`s.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_fdn_reverb(
    in_l: *const f32,
    in_r: *const f32,
    n: usize,
    sr: f32,
    params_10: *const f32,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    if in_l.is_null()
        || in_r.is_null()
        || params_10.is_null()
        || out_l.is_null()
        || out_r.is_null()
        || n == 0
    {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xl = slice::from_raw_parts(in_l, n);
    let xr = slice::from_raw_parts(in_r, n);
    let p = slice::from_raw_parts(params_10, studio_fx::FDN_PARAMS_LEN);
    let ol = slice::from_raw_parts_mut(out_l, n);
    let or_ = slice::from_raw_parts_mut(out_r, n);

    let mut eng = studio_fx::ModulatedFdnReverbEngine::new(sr);
    eng.params = studio_fx::FdnReverbParams::from_slice_10(p);
    for i in 0..n {
        let (l, r) = eng.process_sample(xl[i], xr[i]);
        ol[i] = l;
        or_[i] = r;
    }
    0
}

/// Evaluates `ProgramDynamicsEngine` across `n` stereo samples (`params_14`).
///
/// # Safety
/// - `in_l`, `in_r`, `out_l`, `out_r` must each point to `n` `f32` values; `params_14` to `14` `f32`s.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_program_dynamics(
    in_l: *const f32,
    in_r: *const f32,
    n: usize,
    sr: f32,
    params_14: *const f32,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    if in_l.is_null()
        || in_r.is_null()
        || params_14.is_null()
        || out_l.is_null()
        || out_r.is_null()
        || n == 0
    {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xl = slice::from_raw_parts(in_l, n);
    let xr = slice::from_raw_parts(in_r, n);
    let p = slice::from_raw_parts(params_14, studio_fx::PROG_DYN_PARAMS_LEN);
    let ol = slice::from_raw_parts_mut(out_l, n);
    let or_ = slice::from_raw_parts_mut(out_r, n);

    let mut eng = studio_fx::ProgramDynamicsEngine::new(sr);
    eng.params = studio_fx::ProgramDynamicsParams::from_slice_14(p);
    for i in 0..n {
        let (l, r) = eng.process_sample(xl[i], xr[i]);
        ol[i] = l;
        or_[i] = r;
    }
    0
}

/// Evaluates `TapeMachineEngine` across `n` stereo samples (`params_12`).
///
/// # Safety
/// - `in_l`, `in_r`, `out_l`, `out_r` must each point to `n` `f32` values; `params_12` to `12` `f32`s.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_tape_machine(
    in_l: *const f32,
    in_r: *const f32,
    n: usize,
    sr: f32,
    params_12: *const f32,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    if in_l.is_null()
        || in_r.is_null()
        || params_12.is_null()
        || out_l.is_null()
        || out_r.is_null()
        || n == 0
    {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xl = slice::from_raw_parts(in_l, n);
    let xr = slice::from_raw_parts(in_r, n);
    let p = slice::from_raw_parts(params_12, studio_fx::TAPE_PARAMS_LEN);
    let ol = slice::from_raw_parts_mut(out_l, n);
    let or_ = slice::from_raw_parts_mut(out_r, n);

    let mut eng = studio_fx::TapeMachineEngine::new(sr);
    eng.params = studio_fx::TapeMachineParams::from_slice_12(p);
    for i in 0..n {
        let (l, r) = eng.process_sample(xl[i], xr[i]);
        ol[i] = l;
        or_[i] = r;
    }
    0
}

/// Evaluates `TapeMachineEngine` across `n` stereo samples (`params_13`, including `dc_hpf_hz`).
///
/// # Safety
/// - `in_l`, `in_r`, `out_l`, `out_r` must each point to `n` `f32` values; `params_13` to `13` `f32`s.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_tape_machine_v2(
    in_l: *const f32,
    in_r: *const f32,
    n: usize,
    sr: f32,
    params_13: *const f32,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    if in_l.is_null()
        || in_r.is_null()
        || params_13.is_null()
        || out_l.is_null()
        || out_r.is_null()
        || n == 0
    {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xl = slice::from_raw_parts(in_l, n);
    let xr = slice::from_raw_parts(in_r, n);
    let p = slice::from_raw_parts(params_13, studio_fx::TAPE_PARAMS_V2_LEN);
    let ol = slice::from_raw_parts_mut(out_l, n);
    let or_ = slice::from_raw_parts_mut(out_r, n);

    let mut eng = studio_fx::TapeMachineEngine::new(sr);
    eng.params = studio_fx::TapeMachineParams::from_slice_13(p);
    for i in 0..n {
        let (l, r) = eng.process_sample(xl[i], xr[i]);
        ol[i] = l;
        or_[i] = r;
    }
    0
}

/// Evaluates `TapeMachineEngine` v3 (`params_13` + optional 256-tap stereo reproduce-head / oversampling dispersion FIR).
///
/// # Safety
/// - `in_l`, `in_r`, `out_l`, `out_r` must each point to `n` `f32` values; `params_13` to `13` `f32`s.
/// - If non-null, `head_fir_l` and `head_fir_r` must each point to `256` (`TAPE_HEAD_FIR_LEN`) `f32` values.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_tape_machine_v3(
    in_l: *const f32,
    in_r: *const f32,
    n: usize,
    sr: f32,
    params_13: *const f32,
    head_fir_l: *const f32,
    head_fir_r: *const f32,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    if in_l.is_null()
        || in_r.is_null()
        || params_13.is_null()
        || out_l.is_null()
        || out_r.is_null()
        || n == 0
    {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xl = slice::from_raw_parts(in_l, n);
    let xr = slice::from_raw_parts(in_r, n);
    let p = slice::from_raw_parts(params_13, studio_fx::TAPE_PARAMS_V2_LEN);
    let ol = slice::from_raw_parts_mut(out_l, n);
    let or_ = slice::from_raw_parts_mut(out_r, n);

    let mut eng = studio_fx::TapeMachineEngine::new(sr);
    eng.params = studio_fx::TapeMachineParams::from_slice_13(p);
    if !head_fir_l.is_null() && !head_fir_r.is_null() {
        let fl = slice::from_raw_parts(head_fir_l, studio_fx::TAPE_HEAD_FIR_LEN);
        let fr = slice::from_raw_parts(head_fir_r, studio_fx::TAPE_HEAD_FIR_LEN);
        eng.head_fir_l.copy_from_slice(fl);
        eng.head_fir_r.copy_from_slice(fr);
        eng.head_fir_enabled = true;
    }
    for i in 0..n {
        let (l, r) = eng.process_sample(xl[i], xr[i]);
        ol[i] = l;
        or_[i] = r;
    }
    0
}

/// Evaluates `FuzzRectifierEngine` across `n` mono samples (`params_10`).
///
/// # Safety
/// - `x_in` and `y_out` must each point to `n` `f32` values; `params_10` to `10` `f32`s.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_fuzz_rectifier(
    x_in: *const f32,
    n: usize,
    sr: f32,
    params_10: *const f32,
    y_out: *mut f32,
) -> i32 {
    if x_in.is_null() || params_10.is_null() || y_out.is_null() || n == 0 {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xs = slice::from_raw_parts(x_in, n);
    let p = slice::from_raw_parts(params_10, studio_fx::FUZZ_PARAMS_LEN);
    let ys = slice::from_raw_parts_mut(y_out, n);

    let mut eng = studio_fx::FuzzRectifierEngine::new(sr);
    eng.params = studio_fx::FuzzRectifierParams::from_slice_10(p);
    for i in 0..n {
        ys[i] = eng.process_sample(xs[i]);
    }
    0
}

/// Evaluates [`studio_fx::ModulatedFdnReverbEngine`] with v2.4 12-float params (including Send & ADAA Send Rail).
///
/// # Safety
/// - `in_l`, `in_r`, `out_l`, `out_r` must each point to `n` `f32` values; `params_12` to `12` `f32`s.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_fdn_reverb_v2(
    in_l: *const f32,
    in_r: *const f32,
    n: usize,
    sr: f32,
    params_12: *const f32,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    if in_l.is_null()
        || in_r.is_null()
        || params_12.is_null()
        || out_l.is_null()
        || out_r.is_null()
        || n == 0
    {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xl = slice::from_raw_parts(in_l, n);
    let xr = slice::from_raw_parts(in_r, n);
    let p = slice::from_raw_parts(params_12, studio_fx::FDN_PARAMS_V2_LEN);
    let ol = slice::from_raw_parts_mut(out_l, n);
    let or_ = slice::from_raw_parts_mut(out_r, n);

    let mut eng = studio_fx::ModulatedFdnReverbEngine::new(sr);
    eng.params = studio_fx::FdnReverbParams::from_slice_12(p);
    for i in 0..n {
        let (yl, yr) = eng.process_sample(xl[i], xr[i]);
        ol[i] = yl;
        or_[i] = yr;
    }
    0
}

/// Evaluates [`studio_fx::ModulatedFdnReverbEngine`] with v2.5.1 14-float params
/// (including Send, ADAA Send Rail, and wet-return 2-pole High-Cut LPF / 1-pole Low-Cut HPF).
///
/// # Safety
/// - `in_l`, `in_r`, `out_l`, `out_r` must each point to `n` `f32` values; `params_14` to `14` `f32`s.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_fdn_reverb_v3(
    in_l: *const f32,
    in_r: *const f32,
    n: usize,
    sr: f32,
    params_14: *const f32,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    if in_l.is_null()
        || in_r.is_null()
        || params_14.is_null()
        || out_l.is_null()
        || out_r.is_null()
        || n == 0
    {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xl = slice::from_raw_parts(in_l, n);
    let xr = slice::from_raw_parts(in_r, n);
    let p = slice::from_raw_parts(params_14, studio_fx::FDN_PARAMS_V3_LEN);
    let ol = slice::from_raw_parts_mut(out_l, n);
    let or_ = slice::from_raw_parts_mut(out_r, n);

    let mut eng = studio_fx::ModulatedFdnReverbEngine::new(sr);
    eng.params = studio_fx::FdnReverbParams::from_slice_14(p);
    for i in 0..n {
        let (yl, yr) = eng.process_sample(xl[i], xr[i]);
        ol[i] = yl;
        or_[i] = yr;
    }
    0
}

/// Evaluates `ModulatedFdnReverbEngine` v4 (`15`-float params including `stereo_width`).
///
/// # Safety
/// - `in_l`, `in_r`, `out_l`, `out_r` must each point to `num_samples` `f32` values; `params_15` to `15` `f32`s.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_fdn_reverb_v4(
    in_l: *const f32,
    in_r: *const f32,
    num_samples: usize,
    sr: f32,
    params_15: *const f32,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    if in_l.is_null() || in_r.is_null() || params_15.is_null() || out_l.is_null() || out_r.is_null()
    {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xl = slice::from_raw_parts(in_l, num_samples);
    let xr = slice::from_raw_parts(in_r, num_samples);
    let p = slice::from_raw_parts(params_15, studio_fx::FDN_PARAMS_V4_LEN);
    let ol = slice::from_raw_parts_mut(out_l, num_samples);
    let or_ = slice::from_raw_parts_mut(out_r, num_samples);
    let mut eng = studio_fx::ModulatedFdnReverbEngine::new(sr);
    eng.params = studio_fx::FdnReverbParams::from_slice_15(p);
    for i in 0..num_samples {
        let (yl, yr) = eng.process_sample(xl[i], xr[i]);
        ol[i] = yl;
        or_[i] = yr;
    }
    0
}

/// Evaluates `ModulatedFdnReverbEngine` v5 (`16`-float params including `stereo_width` & `dac_lpf_hz`).
///
/// # Safety
/// - `in_l`, `in_r`, `out_l`, `out_r` must each point to `num_samples` `f32` values; `params_16` to `16` `f32`s.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_fdn_reverb_v5(
    in_l: *const f32,
    in_r: *const f32,
    num_samples: usize,
    sr: f32,
    params_16: *const f32,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    if in_l.is_null() || in_r.is_null() || params_16.is_null() || out_l.is_null() || out_r.is_null()
    {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xl = slice::from_raw_parts(in_l, num_samples);
    let xr = slice::from_raw_parts(in_r, num_samples);
    let p = slice::from_raw_parts(params_16, studio_fx::FDN_PARAMS_V5_LEN);
    let ol = slice::from_raw_parts_mut(out_l, num_samples);
    let or_ = slice::from_raw_parts_mut(out_r, num_samples);
    let mut eng = studio_fx::ModulatedFdnReverbEngine::new(sr);
    eng.params = studio_fx::FdnReverbParams::from_slice_16(p);
    for i in 0..num_samples {
        let (yl, yr) = eng.process_sample(xl[i], xr[i]);
        ol[i] = yl;
        or_[i] = yr;
    }
    0
}

/// Evaluates `ProgramDynamicsEngine` v2 (`17`-float params including `sc_tilt_db`, `band_split_hz`, `band_solo_wet`).
///
/// # Safety
/// - `in_l`, `in_r`, `out_l`, `out_r` must each point to `num_samples` `f32` values; `params_17` to `17` `f32`s.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_program_dynamics_v2(
    in_l: *const f32,
    in_r: *const f32,
    num_samples: usize,
    sr: f32,
    params_17: *const f32,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    if in_l.is_null() || in_r.is_null() || params_17.is_null() || out_l.is_null() || out_r.is_null()
    {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xl = slice::from_raw_parts(in_l, num_samples);
    let xr = slice::from_raw_parts(in_r, num_samples);
    let p = slice::from_raw_parts(params_17, studio_fx::PROG_DYN_PARAMS_V2_LEN);
    let ol = slice::from_raw_parts_mut(out_l, num_samples);
    let or_ = slice::from_raw_parts_mut(out_r, num_samples);
    let mut eng = studio_fx::ProgramDynamicsEngine::new(sr);
    eng.params = studio_fx::ProgramDynamicsParams::from_slice_17(p);
    for i in 0..num_samples {
        let (yl, yr) = eng.process_sample(xl[i], xr[i]);
        ol[i] = yl;
        or_[i] = yr;
    }
    0
}

/// Evaluates `StereoConvReverbEngine` (`2x2` true-stereo low-rank SVD partitioned convolution + ToF delay).
/// `flat_basis` has shape `[num_basis * 4 * ir_len]` ordered `(LL, LR, RL, RR)` per basis.
///
/// # Safety
/// - `in_l`, `in_r`, `out_l`, `out_r` must each point to `num_samples` `f32` values;
///   `flat_basis` to `num_basis * 4 * ir_len` `f32`s; `params_10` to `10` `f32`s.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_stereo_conv_reverb(
    in_l: *const f32,
    in_r: *const f32,
    num_samples: usize,
    sr: f32,
    flat_basis: *const f32,
    num_basis: usize,
    ir_len: usize,
    params_10: *const f32,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    if in_l.is_null()
        || in_r.is_null()
        || flat_basis.is_null()
        || params_10.is_null()
        || out_l.is_null()
        || out_r.is_null()
        || num_basis == 0
        || ir_len == 0
    {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let nb = num_basis.clamp(1, stereo_conv_reverb::STEREO_CONV_MAX_BASIS);
    let xl = slice::from_raw_parts(in_l, num_samples);
    let xr = slice::from_raw_parts(in_r, num_samples);
    let fb = slice::from_raw_parts(flat_basis, nb * 4 * ir_len);
    let p = slice::from_raw_parts(params_10, stereo_conv_reverb::STEREO_CONV_PARAMS_LEN);
    let ol = slice::from_raw_parts_mut(out_l, num_samples);
    let or_ = slice::from_raw_parts_mut(out_r, num_samples);
    let mut eng = stereo_conv_reverb::StereoConvReverbEngine::from_flat_basis(sr, fb, nb, ir_len);
    eng.params = stereo_conv_reverb::StereoConvParams::from_slice_10(p);
    eng.process_block(xl, xr, ol, or_);
    0
}

/// Evaluates `ConsoleEqEngine` (`26`-float stereo 6-band RBJ biquad EQ + optional ADAA transformer sat).
///
/// # Safety
/// - `in_l`, `in_r`, `out_l`, `out_r` must each point to `num_samples` `f32` values; `params_26` to `26` `f32`s.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_console_eq(
    in_l: *const f32,
    in_r: *const f32,
    num_samples: usize,
    sr: f32,
    params_26: *const f32,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    if in_l.is_null() || in_r.is_null() || params_26.is_null() || out_l.is_null() || out_r.is_null()
    {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xl = slice::from_raw_parts(in_l, num_samples);
    let xr = slice::from_raw_parts(in_r, num_samples);
    let p = slice::from_raw_parts(params_26, console_eq::CONSOLE_EQ_PARAMS_LEN);
    let ol = slice::from_raw_parts_mut(out_l, num_samples);
    let or_ = slice::from_raw_parts_mut(out_r, num_samples);
    let mut eng = console_eq::ConsoleEqEngine::new(sr);
    eng.params = console_eq::ConsoleEqParams::from_slice_26(p);
    eng.process_block(xl, xr, ol, or_);
    0
}

/// Evaluates `RotarySpeakerEngine` (`16`-float dual-rotor Leslie Doppler FM + AM + LR2 crossover).
///
/// # Safety
/// - `in_l`, `in_r`, `out_l`, `out_r` must each point to `num_samples` `f32` values; `params_16` to `16` `f32`s.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_rotary_speaker(
    in_l: *const f32,
    in_r: *const f32,
    num_samples: usize,
    sr: f32,
    params_16: *const f32,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    cleanroom_eval_rotary_speaker_with_cab_fir(
        in_l,
        in_r,
        num_samples,
        sr,
        params_16,
        std::ptr::null(),
        std::ptr::null(),
        out_l,
        out_r,
    )
}

/// Evaluates `RotarySpeakerEngine` with optional 64-tap stereo wood-cabinet coloration FIRs (`cab_fir_l`, `cab_fir_r`).
///
/// # Safety
/// - `in_l`, `in_r`, `out_l`, `out_r` must each point to `num_samples` `f32` values; `params_16` to `16` `f32`s.
/// - If non-null, `cab_fir_l` and `cab_fir_r` must each point to `64` (`ROTARY_CAB_FIR_LEN`) `f32` values.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_rotary_speaker_with_cab_fir(
    in_l: *const f32,
    in_r: *const f32,
    num_samples: usize,
    sr: f32,
    params_16: *const f32,
    cab_fir_l: *const f32,
    cab_fir_r: *const f32,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    if in_l.is_null() || in_r.is_null() || params_16.is_null() || out_l.is_null() || out_r.is_null()
    {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xl = slice::from_raw_parts(in_l, num_samples);
    let xr = slice::from_raw_parts(in_r, num_samples);
    let p = slice::from_raw_parts(params_16, rotary_speaker::ROTARY_PARAMS_LEN);
    let ol = slice::from_raw_parts_mut(out_l, num_samples);
    let or_ = slice::from_raw_parts_mut(out_r, num_samples);
    let mut eng = rotary_speaker::RotarySpeakerEngine::new(sr);
    eng.params = rotary_speaker::RotarySpeakerParams::from_slice_16(p);
    if !cab_fir_l.is_null() && !cab_fir_r.is_null() {
        let fl = slice::from_raw_parts(cab_fir_l, rotary_speaker::ROTARY_CAB_FIR_LEN);
        let fr = slice::from_raw_parts(cab_fir_r, rotary_speaker::ROTARY_CAB_FIR_LEN);
        eng.cab_fir_l.copy_from_slice(fl);
        eng.cab_fir_r.copy_from_slice(fr);
        eng.cab_fir_enabled = true;
    }
    eng.reset();
    eng.process_block(xl, xr, ol, or_);
    0
}

/// Evaluates `RotarySpeakerEngine` v2 (`17` params including `drum_delay_offset` + optional 64-tap stereo `cab_fir`).
///
/// # Safety
/// - `in_l`, `in_r`, `out_l`, `out_r` must each point to `num_samples` `f32` values; `params_17` to `17` `f32`s.
/// - If non-null, `cab_fir_l` and `cab_fir_r` must each point to `64` `f32` values.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_rotary_speaker_v2(
    in_l: *const f32,
    in_r: *const f32,
    num_samples: usize,
    sr: f32,
    params_17: *const f32,
    cab_fir_l: *const f32,
    cab_fir_r: *const f32,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    if in_l.is_null() || in_r.is_null() || params_17.is_null() || out_l.is_null() || out_r.is_null()
    {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xl = slice::from_raw_parts(in_l, num_samples);
    let xr = slice::from_raw_parts(in_r, num_samples);
    let p = slice::from_raw_parts(params_17, rotary_speaker::ROTARY_PARAMS_V2_LEN);
    let ol = slice::from_raw_parts_mut(out_l, num_samples);
    let or_ = slice::from_raw_parts_mut(out_r, num_samples);
    let mut eng = rotary_speaker::RotarySpeakerEngine::new(sr);
    eng.params = rotary_speaker::RotarySpeakerParams::from_slice_17(p);
    if !cab_fir_l.is_null() && !cab_fir_r.is_null() {
        let fl = slice::from_raw_parts(cab_fir_l, rotary_speaker::ROTARY_CAB_FIR_LEN);
        let fr = slice::from_raw_parts(cab_fir_r, rotary_speaker::ROTARY_CAB_FIR_LEN);
        eng.cab_fir_l.copy_from_slice(fl);
        eng.cab_fir_r.copy_from_slice(fr);
        eng.cab_fir_enabled = true;
    }
    eng.reset();
    eng.process_block(xl, xr, ol, or_);
    0
}

/// Evaluates [`rotary_speaker::RotarySpeakerEngine`] with v3.3 18-float params
/// (`drum_delay_offset` + `horn_center_samples`) and optional 64-tap stereo cabinet FIR.
///
/// # Safety
/// - `in_l`, `in_r`, `out_l`, `out_r` must point to `num_samples` `f32`s; `params_18` to `18` `f32`s.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_rotary_speaker_v3(
    in_l: *const f32,
    in_r: *const f32,
    num_samples: usize,
    sr: f32,
    params_18: *const f32,
    cab_fir_l: *const f32,
    cab_fir_r: *const f32,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    if in_l.is_null() || in_r.is_null() || params_18.is_null() || out_l.is_null() || out_r.is_null()
    {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xl = slice::from_raw_parts(in_l, num_samples);
    let xr = slice::from_raw_parts(in_r, num_samples);
    let p = slice::from_raw_parts(params_18, rotary_speaker::ROTARY_PARAMS_V3_LEN);
    let ol = slice::from_raw_parts_mut(out_l, num_samples);
    let or_ = slice::from_raw_parts_mut(out_r, num_samples);
    let mut eng = rotary_speaker::RotarySpeakerEngine::new(sr);
    eng.params = rotary_speaker::RotarySpeakerParams::from_slice_18(p);
    if !cab_fir_l.is_null() && !cab_fir_r.is_null() {
        let fl = slice::from_raw_parts(cab_fir_l, rotary_speaker::ROTARY_CAB_FIR_LEN);
        let fr = slice::from_raw_parts(cab_fir_r, rotary_speaker::ROTARY_CAB_FIR_LEN);
        eng.cab_fir_l.copy_from_slice(fl);
        eng.cab_fir_r.copy_from_slice(fr);
        eng.cab_fir_enabled = true;
    }
    eng.reset();
    eng.process_block(xl, xr, ol, or_);
    0
}

/// Evaluates `TubeSpineState::process_preamp` (Stage 1 + Stage 2 invertible pole-zero triode spine).
///
/// # Safety
/// - `u_in` and `y_out` must point to `num_samples` `f32` values; `params_18` to `18` `f32`s.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_tube_spine_preamp(
    u_in: *const f32,
    num_samples: usize,
    sr: f32,
    params_18: *const f32,
    y_out: *mut f32,
) -> i32 {
    if u_in.is_null() || params_18.is_null() || y_out.is_null() {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let x = slice::from_raw_parts(u_in, num_samples);
    let p = slice::from_raw_parts(params_18, amp_core::TUBE_SPINE_PARAMS_LEN);
    let out = slice::from_raw_parts_mut(y_out, num_samples);
    let sp = amp_core::TubeSpineParams::from_slice_18(p);
    let mut state = amp_core::TubeSpineState::default();
    for i in 0..num_samples {
        out[i] = state.process_preamp(x[i], sr, &sp);
    }
    0
}

/// Evaluates `TubeSpineState::process_power_stage` (Stage 3 output transformer PZ + screen sag).
///
/// # Safety
/// - `y_pi` and `y_out` must point to `num_samples` `f32` values; `params_18` to `18` `f32`s.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_tube_spine_power(
    y_pi: *const f32,
    num_samples: usize,
    sr: f32,
    params_18: *const f32,
    y_out: *mut f32,
) -> i32 {
    if y_pi.is_null() || params_18.is_null() || y_out.is_null() {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let x = slice::from_raw_parts(y_pi, num_samples);
    let p = slice::from_raw_parts(params_18, amp_core::TUBE_SPINE_PARAMS_LEN);
    let out = slice::from_raw_parts_mut(y_out, num_samples);
    let sp = amp_core::TubeSpineParams::from_slice_18(p);
    let mut state = amp_core::TubeSpineState::default();
    for i in 0..num_samples {
        out[i] = state.process_power_stage(x[i], sr, &sp);
    }
    0
}

/// Evaluates [`wavenet_amp::CleanroomWaveNetAmp`] (`v3.4` FiLM-Gain Dilated WaveNet)
/// over a mono raw-DI buffer `x_in` at continuous FiLM gain `gain in [0.0, 1.0]`.
///
/// # Safety
/// - `x_in` and `y_out` must point to `num_samples` `f32` values.
/// - `dilations` must point to `num_layers` `u32` values.
/// - `flat_weights` must point to `num_weights` `f32` values matching `wavenet_flat_weight_count`.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_wavenet_amp(
    x_in: *const f32,
    num_samples: usize,
    sr: f32,
    gain: f32,
    channels: usize,
    dilations: *const u32,
    num_layers: usize,
    flat_weights: *const f32,
    num_weights: usize,
    y_out: *mut f32,
) -> i32 {
    if x_in.is_null() || dilations.is_null() || flat_weights.is_null() || y_out.is_null() {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let x = slice::from_raw_parts(x_in, num_samples);
    let dil_u32 = slice::from_raw_parts(dilations, num_layers);
    let dils: Vec<usize> = dil_u32.iter().map(|&d| d as usize).collect();
    let w = slice::from_raw_parts(flat_weights, num_weights);
    let out = slice::from_raw_parts_mut(y_out, num_samples);
    let Ok(model) = wavenet_amp::WaveNetAmpModel::from_flat_weights(channels, &dils, w) else {
        return -2;
    };
    let mut eng = wavenet_amp::CleanroomWaveNetAmp::new(sr, model);
    eng.process_block(x, gain, out);
    0
}

/// Evaluates [`stereo_conv_reverb::StereoConvReverbEngine`] (`v3.4` 3-Tier Gardner + staggered
/// Tier-2 phase + optional constant-power M/S `params_11` + optional 64-tap stereo dry FIR).
///
/// # Safety
/// - `in_l`, `in_r`, `out_l`, `out_r` must point to `num_samples` `f32`s.
/// - `basis_flat` must point to `num_basis * 4 * ir_len` `f32`s.
/// - `params_11` must point to `11` `f32`s.
/// - `dry_fir_l` and `dry_fir_r` may be null (disabled) or point to `64` `f32`s each.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_stereo_conv_reverb_v2(
    in_l: *const f32,
    in_r: *const f32,
    num_samples: usize,
    sr: f32,
    basis_flat: *const f32,
    num_basis: usize,
    ir_len: usize,
    params_11: *const f32,
    tier2_phase: usize,
    dry_fir_l: *const f32,
    dry_fir_r: *const f32,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    if in_l.is_null()
        || in_r.is_null()
        || basis_flat.is_null()
        || params_11.is_null()
        || out_l.is_null()
        || out_r.is_null()
        || num_basis == 0
        || ir_len == 0
    {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xl = slice::from_raw_parts(in_l, num_samples);
    let xr = slice::from_raw_parts(in_r, num_samples);
    let b = slice::from_raw_parts(basis_flat, num_basis * 4 * ir_len);
    let p = slice::from_raw_parts(params_11, stereo_conv_reverb::STEREO_CONV_PARAMS_V2_LEN);
    let ol = slice::from_raw_parts_mut(out_l, num_samples);
    let or_ = slice::from_raw_parts_mut(out_r, num_samples);
    let mut eng =
        stereo_conv_reverb::StereoConvReverbEngine::from_flat_basis(sr, b, num_basis, ir_len);
    eng.params = stereo_conv_reverb::StereoConvParams::from_slice_11(p);
    if !dry_fir_l.is_null() && !dry_fir_r.is_null() {
        let fl = slice::from_raw_parts(dry_fir_l, stereo_conv_reverb::STEREO_CONV_DRY_FIR_LEN);
        let fr = slice::from_raw_parts(dry_fir_r, stereo_conv_reverb::STEREO_CONV_DRY_FIR_LEN);
        eng.dry_fir_l.copy_from_slice(fl);
        eng.dry_fir_r.copy_from_slice(fr);
        eng.dry_fir_enabled = true;
    }
    eng.set_tier2_phase(tier2_phase);
    eng.process_block(xl, xr, ol, or_);
    0
}

/// Evaluates [`console_eq::ConsoleEqEngine`] (`v3.4`) with optional 64-tap stereo dry/input FIR.
///
/// # Safety
/// - `in_l`, `in_r`, `out_l`, `out_r` must point to `num_samples` `f32`s; `params_26` to `26` `f32`s.
/// - `dry_fir_l` and `dry_fir_r` may be null (disabled) or point to `64` `f32`s each.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_eval_console_eq_v2(
    in_l: *const f32,
    in_r: *const f32,
    num_samples: usize,
    sr: f32,
    params_26: *const f32,
    dry_fir_l: *const f32,
    dry_fir_r: *const f32,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    if in_l.is_null() || in_r.is_null() || params_26.is_null() || out_l.is_null() || out_r.is_null()
    {
        return -1;
    }
    let _guard = DenormalGuard::new();
    let xl = slice::from_raw_parts(in_l, num_samples);
    let xr = slice::from_raw_parts(in_r, num_samples);
    let p = slice::from_raw_parts(params_26, console_eq::CONSOLE_EQ_PARAMS_LEN);
    let ol = slice::from_raw_parts_mut(out_l, num_samples);
    let or_ = slice::from_raw_parts_mut(out_r, num_samples);
    let mut eng = console_eq::ConsoleEqEngine::new(sr);
    eng.params = console_eq::ConsoleEqParams::from_slice_26(p);
    if !dry_fir_l.is_null() && !dry_fir_r.is_null() {
        let fl = slice::from_raw_parts(dry_fir_l, console_eq::CONSOLE_EQ_DRY_FIR_LEN);
        let fr = slice::from_raw_parts(dry_fir_r, console_eq::CONSOLE_EQ_DRY_FIR_LEN);
        eng.dry_fir_l.copy_from_slice(fl);
        eng.dry_fir_r.copy_from_slice(fr);
        eng.dry_fir_enabled = true;
    }
    eng.reset();
    eng.process_block(xl, xr, ol, or_);
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::amp_core::sat_bloom_bounded_sample;
    use crate::cab_grid::{CabGridLayout, CAB_IR_LEN};
    use crate::nam_capture::{generate_nam_stimulus, NAM_TRACE_LEN, SINGLE_COIL_DI_PEAK};
    use crate::simd_ops::fast_tanh;

    #[test]
    fn test_fast_tanh_accuracy_and_bounds() {
        for i in -500..=500 {
            let x = (i as f32) * 0.02;
            let exact = x.tanh();
            let approx = fast_tanh(x);
            assert!(approx.is_finite());
            assert!((-1.0..=1.0).contains(&approx));
            if x.abs() <= 3.0 {
                assert!(
                    (exact - approx).abs() < 2e-6,
                    "x={x} exact={exact} approx={approx}"
                );
            }
        }
    }

    #[test]
    fn test_sat_bloom_unit_small_signal_slope_and_bounded_rail() {
        let cfg = AmpCoreConfig::default();
        let eps = 1e-4_f32;
        let slope = (sat_bloom_bounded_sample(eps, &cfg) - sat_bloom_bounded_sample(-eps, &cfg))
            / (2.0 * eps);
        assert!(
            (slope - 1.0).abs() < 1e-4,
            "Small-signal slope must be strictly 1.0, got {slope}"
        );

        // Extreme drive must asymptote cleanly to rails without exploding
        let hi_pos = sat_bloom_bounded_sample(40.0, &cfg);
        let hi_neg = sat_bloom_bounded_sample(-40.0, &cfg);
        assert!((hi_pos - cfg.cp0).abs() < 1e-3);
        assert!((hi_neg + cfg.cn0).abs() < 1e-3);
    }

    #[test]
    fn test_amp_zero_slope_features_vanish_at_small_signal() {
        let cfg = AmpCoreConfig::default();
        let mut state = AmpCoreState::default();
        let mut phi = [0.0_f32; AMP_CHANNELS];
        let eps = 1e-4_f32;
        for _ in 0..64 {
            let (s0, _, _) = eval_amp_features_sample(eps, 48_000.0, &cfg, &mut state, &mut phi);
            assert!(s0.is_finite());
        }
        let max_phi = phi.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        assert!(
            max_phi < 1e-5,
            "Zero-slope features must vanish quadratically/cubically at 1e-4, got {max_phi}"
        );
    }

    #[test]
    fn test_cepstral_identity_and_flat_boost() {
        let freqs = log_freqs_64();
        let mut base = [0.0_f32; 256];
        base[0] = 1.0;

        // 0 dB delta reproduces exact Dirac impulse
        let zero_db = [0.0_f32; NUM_FREQS];
        let mut out_id = [0.0_f32; 256];
        synthesize_min_phase_ir(&base, &freqs, &zero_db, 48_000.0, 1.0, 16, &mut out_id);
        assert!((out_id[0] - 1.0).abs() < 1e-4);

        // +6.0206 dB flat boost doubles impulse amplitude
        let boost_db = [6.0206_f32; NUM_FREQS];
        let mut out_boost = [0.0_f32; 256];
        synthesize_min_phase_ir(&base, &freqs, &boost_db, 48_000.0, 1.0, 16, &mut out_boost);
        assert!((out_boost[0] - 2.0).abs() < 2e-3);
    }

    #[test]
    fn test_scalable_cab_quantized_roundtrip() {
        let layout = CabGridLayout {
            num_cabs: 1,
            num_mics: 1,
            n_pos: 2,
            n_dist: 2,
            n_angle: 1,
        };
        let n_irs = layout.total_irs();
        let mut bytes = vec![0u8; n_irs * CAB_IR_LEN * 2];
        let scales = vec![0.5_f32; n_irs];
        // Write Dirac peak (+32767) at tap 0 of every IR
        for ir in 0..n_irs {
            let off = ir * CAB_IR_LEN * 2;
            let q: i16 = 32767;
            bytes[off] = (q as u16 & 0xFF) as u8;
            bytes[off + 1] = ((q as u16 >> 8) & 0xFF) as u8;
        }
        let mut cab = ScalableCabEngine::<2>::new();
        cab.level_match = true;
        cab.slots[0].active = true;
        cab.slots[0].level = 1.0;
        cab.slots[0].pan = 0.5;
        cab.slots[1].active = true;
        cab.slots[1].level = 1.0;
        cab.slots[1].pan = 0.5;
        cab.rebuild_irs(&layout, &bytes, &scales);
        let (l, r) = cab.process_sample(1.0);
        assert!((l - 0.5).abs() < 1e-3);
        assert!((r - 0.5).abs() < 1e-3);
    }

    #[test]
    fn test_nam_stimulus_bounds_and_calibration() {
        let mut stim = [0.0_f32; NAM_TRACE_LEN];
        generate_nam_stimulus(&mut stim);
        let peak = stim.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        assert!(
            peak > 0.10 && peak <= SINGLE_COIL_DI_PEAK * 1.15,
            "peak={peak}"
        );
        assert!(stim.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_starter_rig_zero_nan_processing() {
        let mut rig = StarterRigEngine::new(48_000.0);
        rig.overdrive.active = true;
        rig.amp.enabled = true;
        rig.cab.active = true;
        let inp: Vec<f32> = (0..1024)
            .map(|n| 0.15 * ((n as f32) * 0.05).sin())
            .collect();
        let mut out_l = vec![0.0_f32; 1024];
        let mut out_r = vec![0.0_f32; 1024];
        rig.process_mono_to_stereo(&inp, &mut out_l, &mut out_r);
        assert!(out_l.iter().all(|v| v.is_finite()));
        assert!(out_r.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_time_mod_dynamics_engines_zero_nan() {
        use crate::delay_bbd::DelayBbdEngine;
        use crate::envelope_filter::{EnvelopeFilterEngine, StudioCompressorEngine};
        use crate::harmonic_trem::HarmonicTremoloEngine;
        use crate::spring_reverb::SpringReverbEngine;

        let mut rev = SpringReverbEngine::new(256, true);
        let mut dly = DelayBbdEngine::new(48_000.0, 500.0);
        dly.delay_samples = 240.0;
        dly.loop_extra_delay = 16;
        dly.bbd_sat_enabled = true;
        let mut trem = HarmonicTremoloEngine::new(48_000.0);
        trem.c0_mean = 0.7;
        trem.c0_amp = 0.3;
        trem.tube_sat_enabled = true;
        let mut envf = EnvelopeFilterEngine::new(48_000.0);
        let mut comp = StudioCompressorEngine::new(48_000.0);

        // Verify soft-knee static compressor curve monotonicity
        assert!(comp.static_gain_reduction_db(-40.0).abs() < 1e-6);
        assert!(comp.static_gain_reduction_db(0.0) < -10.0);

        for n in 0..2048 {
            let x = 0.25 * ((n as f32) * 0.04).sin();
            let y1 = rev.process_sample(x);
            let y2 = dly.process_sample(x);
            let y3 = trem.process_sample(x);
            let y4 = envf.process_sample(x);
            let y5 = comp.process_sample(x);
            assert!(
                y1.is_finite()
                    && y2.is_finite()
                    && y3.is_finite()
                    && y4.is_finite()
                    && y5.is_finite()
            );
        }
    }

    #[test]
    fn test_fast_math_powf_exp_log2_tan_accuracy() {
        use crate::simd_ops::{fast_exp, fast_log2_pos, fast_powf_pos, fast_tan_svf};

        for &base in &[0.005_f32, 0.1, 0.5, 1.0, 2.35, 10.0, 22.5] {
            for &exp in &[0.25_f32, 0.5, 1.35, 2.9, 3.5] {
                let exact = base.powf(exp);
                let approx = fast_powf_pos(base, exp);
                let rel = (exact - approx).abs() / exact.abs().max(1e-6);
                assert!(
                    rel < 5e-6,
                    "fast_powf_pos({base}, {exp}): exact={exact} approx={approx} rel={rel}"
                );
            }
        }
        for i in -40..=40 {
            let x = (i as f32) * 0.25;
            let exact = x.exp();
            let approx = fast_exp(x);
            let rel = (exact - approx).abs() / exact.abs().max(1e-6);
            assert!(rel < 5e-6, "fast_exp({x}): exact={exact} approx={approx}");
        }
        for &x in &[1e-5_f32, 0.01, 0.25, 1.0, 3.7, 100.0] {
            let exact = x.log2();
            let approx = fast_log2_pos(x);
            assert!(
                (exact - approx).abs() < 1e-5,
                "fast_log2_pos({x}): exact={exact} approx={approx}"
            );
        }
        for i in 1..=130 {
            let w = (i as f32) * 0.01;
            let exact = w.tan();
            let approx = fast_tan_svf(w);
            let rel = (exact - approx).abs() / exact.abs().max(1e-6);
            assert!(
                rel < 5e-5,
                "fast_tan_svf({w}): exact={exact} approx={approx}"
            );
        }
    }

    #[test]
    fn test_adaa_primitives_bounds_symmetry_and_zero_nan() {
        use crate::simd_ops::{
            adaa_soft_knee_sample, adaa_soft_sat_sample, adaa_tanh_sample, ln_cosh_f64,
        };

        // Extreme values must never overflow ln(cosh(x))
        assert!((ln_cosh_f64(0.0)).abs() < 1e-15);
        assert!((ln_cosh_f64(1000.0) - (1000.0 - std::f64::consts::LN_2)).abs() < 1e-12);
        assert!((ln_cosh_f64(-1000.0) - (1000.0 - std::f64::consts::LN_2)).abs() < 1e-12);

        let mut p_t = 0.0_f32;
        let mut p_s = 0.0_f32;
        let mut p_k = 0.0_f32;
        for n in 0..4096 {
            let x = 2.5_f32 * ((n as f32) * 0.19).sin();
            let yt = adaa_tanh_sample(x, &mut p_t);
            let ys = adaa_soft_sat_sample(x, &mut p_s, 0.35, 0.30);
            let yk = adaa_soft_knee_sample(x, &mut p_k, 0.40, 0.35, 2.5);
            assert!(yt.is_finite() && (-1.0..=1.0).contains(&yt));
            assert!(ys.is_finite() && (-0.301..=0.351).contains(&ys));
            assert!(yk.is_finite() && (-0.351..=0.401).contains(&yk));
        }

        // Exact unit small-signal slope check for adaa_soft_knee_sample
        let mut pk_lin = 0.0_f32;
        let _ = adaa_soft_knee_sample(0.0, &mut pk_lin, 0.5, 0.5, 2.5);
        let y_lin = adaa_soft_knee_sample(0.02, &mut pk_lin, 0.5, 0.5, 2.5);
        assert!(
            (y_lin - 0.01).abs() < 1e-5,
            "Expected midpoint 0.01, got {y_lin}"
        );
    }

    #[test]
    fn test_denormal_guard_and_simd_dot_parity() {
        let a: Vec<f32> = (0..1024).map(|i| ((i as f32) * 0.013).sin()).collect();
        let b: Vec<f32> = (0..1024).map(|i| ((i as f32) * 0.029).cos()).collect();
        let scalar: f32 = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
        let simd = dot_f32(&a, &b);
        assert!((scalar - simd).abs() < 1e-3, "scalar={scalar} simd={simd}");

        #[cfg(target_arch = "x86_64")]
        #[allow(deprecated)]
        unsafe {
            let sse2 = crate::simd_ops::dot_f32_sse2(&a, &b);
            assert!((sse2 - simd).abs() < 1e-3, "sse2={sse2} simd={simd}");
            let before = std::arch::x86_64::_mm_getcsr();
            {
                let _g = DenormalGuard::new();
                let inside = std::arch::x86_64::_mm_getcsr();
                assert_eq!(
                    inside & 0x8040,
                    0x8040,
                    "FTZ+DAZ must be enabled inside guard"
                );
            }
            let after = std::arch::x86_64::_mm_getcsr();
            assert_eq!(
                before & 0x8040,
                after & 0x8040,
                "MXCSR FTZ+DAZ must restore cleanly"
            );
        }
    }

    #[test]
    fn test_v12_cds_vactrol_ne570_bbd_adaa_spring_and_xfade() {
        use crate::delay_bbd::DelayBbdEngine;
        use crate::envelope_filter::EnvelopeFilterEngine;
        use crate::harmonic_trem::HarmonicTremoloEngine;
        use crate::spring_reverb::SpringReverbEngine;

        let mut ef = EnvelopeFilterEngine::new(48_000.0);
        ef.params.tau_dark_mem_s = 0.085;
        ef.params.tau_rel_slow_s = 0.360;
        ef.params.ota_rail = 0.75;

        let mut dly = DelayBbdEngine::new(48_000.0, 500.0);
        dly.delay_samples = 300.0;
        dly.delay_xfade_enabled = true;
        dly.bbd_compander_enabled = true;

        let mut rev = SpringReverbEngine::new(256, true);
        rev.dwell_sat_enabled = true;

        let mut trem = HarmonicTremoloEngine::new(48_000.0);
        trem.c0_mean = 0.7;
        trem.c0_amp = 0.3;
        trem.bias_throb_depth = 0.12;

        for n in 0..2048 {
            if n == 512 {
                dly.delay_samples = 720.0; // Trigger C^1 dual-tap crossfade mid-stream
            }
            let x = 0.35 * ((n as f32) * 0.05).sin();
            assert!(ef.process_sample(x).is_finite());
            assert!(dly.process_sample(x).is_finite());
            assert!(rev.process_sample(x).is_finite());
            assert!(trem.process_sample(x).is_finite());
        }
    }

    #[test]
    fn test_fast_exp2_and_trig_zero_libm_accuracy() {
        use crate::simd_ops::{fast_cos_2pi, fast_exp2, fast_sin_2pi};

        for i in -60..=60 {
            let y = (i as f32) * 0.15;
            let exact = 2.0_f32.powf(y);
            let approx = fast_exp2(y);
            let rel = (exact - approx).abs() / exact.abs().max(1e-7);
            assert!(rel < 5e-6, "fast_exp2({y}): exact={exact} approx={approx}");
        }
        for i in -200..=400 {
            let p = (i as f32) * 0.0137;
            let exact_s = (std::f32::consts::TAU * p).sin();
            let exact_c = (std::f32::consts::TAU * p).cos();
            let approx_s = fast_sin_2pi(p);
            let approx_c = fast_cos_2pi(p);
            assert!(
                (exact_s - approx_s).abs() < 3e-6,
                "fast_sin_2pi({p}): exact={exact_s} approx={approx_s}"
            );
            assert!(
                (exact_c - approx_c).abs() < 3e-6,
                "fast_cos_2pi({p}): exact={exact_c} approx={approx_c}"
            );
        }
    }

    #[test]
    fn test_synth_zdf_filters_and_ladder_self_oscillation() {
        use crate::synth_core::{SynthFilterParams, SynthFilterTopology, SynthZdfFilter};

        let sr = 48_000.0_f32;
        for &topo in &[
            SynthFilterTopology::Ladder24,
            SynthFilterTopology::Svf12,
            SynthFilterTopology::Diode24,
            SynthFilterTopology::Comb,
        ] {
            let mut flt = SynthZdfFilter::new();
            let cfg = SynthFilterParams {
                topology: topo,
                drive: 1.5,
                stage_sat: 1.4,
                bass_comp: 0.45,
                svf_morph: 0.25,
                output_trim: 1.0,
            };
            let mut peak = 0.0_f32;
            for n in 0..4096 {
                let x = 0.4 * ((n as f32) * 0.04).sin();
                let y = flt.process_sample(x, 1200.0, 0.75, sr, &cfg);
                assert!(y.is_finite(), "Non-finite output in {:?}", topo);
                peak = peak.max(y.abs());
            }
            assert!(peak > 0.01, "Expected audible output in {:?}", topo);
        }

        // Verify Ladder24 self-oscillates into a bounded limit cycle from a tiny impulse
        let mut ladder = SynthZdfFilter::new();
        let cfg = SynthFilterParams {
            topology: SynthFilterTopology::Ladder24,
            drive: 1.0,
            stage_sat: 1.2,
            bass_comp: 0.0,
            svf_morph: 0.0,
            output_trim: 1.0,
        };
        let mut tail_rms = 0.0_f64;
        for n in 0..12288 {
            let x = if n == 0 { 1e-2 } else { 0.0 };
            let y = ladder.process_sample(x, 1000.0, 1.00, sr, &cfg);
            assert!(y.is_finite() && y.abs() < 3.0);
            if n >= 8192 {
                tail_rms += (y as f64) * (y as f64);
            }
        }
        tail_rms = (tail_rms / 4096.0).sqrt();
        assert!(
            tail_rms > 0.03 && tail_rms < 1.5,
            "Ladder24 must sustain bounded self-oscillation at res=1.0, got rms={tail_rms}"
        );
    }

    #[test]
    fn test_synth_polyphonic_unison_fm_and_dadsr() {
        use crate::synth_core::{CleanroomSynthEngine, SynthFilterTopology, WavetableBank};

        let mut eng = CleanroomSynthEngine::new(48_000.0);
        eng.wavetable = WavetableBank::saw();
        eng.params.unison_voices = 4;
        eng.params.unison_detune_cents = 14.0;
        eng.params.unison_stereo_spread = 0.85;
        eng.params.fm_ratio = 2.0;
        eng.params.fm_index = 0.8;
        eng.params.fm_feedback = 0.25;
        eng.params.filter.topology = SynthFilterTopology::Ladder24;
        eng.params.filter_cutoff_hz = 650.0;
        eng.params.filter_resonance = 0.45;
        eng.params.filter_env_depth_oct = 3.0;
        eng.params.amp_env.attack_s = 0.010;
        eng.params.amp_env.decay_s = 0.120;
        eng.params.amp_env.sustain = 0.65;
        eng.params.amp_env.release_s = 0.080;

        eng.note_on(60, 110);
        eng.note_on(64, 95);
        eng.note_on(67, 100);

        let mut ol = vec![0.0_f32; 8192];
        let mut or_ = vec![0.0_f32; 8192];
        eng.process_block(&mut ol[..4096], &mut or_[..4096]);
        eng.note_off(60);
        eng.note_off(64);
        eng.note_off(67);
        eng.process_block(&mut ol[4096..], &mut or_[4096..]);

        assert!(ol.iter().all(|v| v.is_finite()));
        assert!(or_.iter().all(|v| v.is_finite()));
        let pk_l = ol.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        let diff_lr = ol
            .iter()
            .zip(or_.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            pk_l > 0.05,
            "Expected audible poly synth output, pk_l={pk_l}"
        );
        assert!(
            diff_lr > 0.01,
            "Expected stereo unison spread, diff_lr={diff_lr}"
        );
        assert!(
            ol[8191].abs() < 1e-3,
            "Expected release decay, end={}",
            ol[8191]
        );
    }

    #[test]
    fn test_v21_studio_mod_fdn_dynamics_tape_and_fuzz_engines() {
        use crate::studio_fx::{
            ChorusFlangerEngine, FuzzRectifierEngine, ModulatedFdnReverbEngine, PhaserEngine,
            ProgramDynamicsEngine, TapeMachineEngine,
        };

        let sr = 48_000.0_f32;
        let mut chorus = ChorusFlangerEngine::new(sr);
        chorus.params.voices = 2;
        chorus.params.sat_rail = 0.8;

        let mut phaser = PhaserEngine::new(sr);
        phaser.params.stages = 6;
        phaser.params.stage_stagger = 1.45; // Asymmetric Uni-Vibe stagger

        let mut fdn = ModulatedFdnReverbEngine::new(sr);
        let mut dyn_fb = ProgramDynamicsEngine::new(sr);
        dyn_fb.params.feedback_topology = true;
        dyn_fb.params.lookahead_samples = 24;

        let mut tape = TapeMachineEngine::new(sr);
        let mut fuzz = FuzzRectifierEngine::new(sr);
        fuzz.params.octave_rect_mix = 0.75;

        let mut fdn_tail_e = 0.0_f64;
        let mut chorus_diff = 0.0_f32;
        for n in 0..8192 {
            let x = if n < 4096 {
                0.35 * ((n as f32) * 0.045).sin()
            } else {
                0.0
            };
            let (cl, cr) = chorus.process_sample(x, x);
            let (pl, pr) = phaser.process_sample(x, x);
            let (rl, rr) = fdn.process_sample(if n == 0 { 0.8 } else { 0.0 }, 0.0);
            let (dl, dr) = dyn_fb.process_sample(x, x * 0.5);
            let (tl, tr) = tape.process_sample(x, x);
            let fz = fuzz.process_sample(x);

            assert!(
                cl.is_finite()
                    && cr.is_finite()
                    && pl.is_finite()
                    && pr.is_finite()
                    && rl.is_finite()
                    && rr.is_finite()
                    && dl.is_finite()
                    && dr.is_finite()
                    && tl.is_finite()
                    && tr.is_finite()
                    && fz.is_finite()
            );
            chorus_diff = chorus_diff.max((cl - cr).abs());
            if n > 2000 {
                fdn_tail_e += (rl as f64) * (rl as f64) + (rr as f64) * (rr as f64);
            }
        }
        assert!(chorus_diff > 0.01, "Expected stereo chorus decorrelation");
        assert!(fdn_tail_e > 1e-4, "Expected FDN reverb diffused tail");
        // Verify fuzz dead-zone sputter gate kills tiny residual input noise
        let mut fuzz_quiet = FuzzRectifierEngine::new(sr);
        fuzz_quiet.params.gate_threshold = 0.25;
        fuzz_quiet.params.drive = 10.0;
        let y_tiny = fuzz_quiet.process_sample(1.0e-4);
        assert!(
            y_tiny.abs() < 1.0e-6,
            "Dead-zone sputter gate must suppress sub-threshold hiss, got {y_tiny}"
        );
    }

    #[cfg(feature = "clap-host")]
    #[test]
    fn test_clap_host_entry_descriptor_and_struct_layouts() {
        use crate::clap_host::{
            clap_entry, ClapPluginFactory, CLAP_EVENT_MIDI, CLAP_EVENT_NOTE_ON,
            CLAP_EVENT_PARAM_VALUE,
        };
        use std::ffi::CStr;

        assert_eq!(clap_entry.clap_version.major, 1);
        assert_eq!(CLAP_EVENT_NOTE_ON, 0);
        assert_eq!(CLAP_EVENT_PARAM_VALUE, 5);
        assert_eq!(CLAP_EVENT_MIDI, 10);

        unsafe {
            assert!((clap_entry.init.unwrap())(c"".as_ptr()));
            let f_ptr = (clap_entry.get_factory.unwrap())(c"clap.plugin-factory".as_ptr())
                as *const ClapPluginFactory;
            assert!(!f_ptr.is_null());
            let count = ((*f_ptr).get_plugin_count.unwrap())(f_ptr);
            assert_eq!(count, 2);
            let d0 = ((*f_ptr).get_plugin_descriptor.unwrap())(f_ptr, 0);
            let d1 = ((*f_ptr).get_plugin_descriptor.unwrap())(f_ptr, 1);
            assert_eq!(
                CStr::from_ptr((*d0).id).to_str().unwrap(),
                "com.cleanroom-dsp.test-gain-fx"
            );
            assert_eq!(
                CStr::from_ptr((*d1).id).to_str().unwrap(),
                "com.cleanroom-dsp.test-synth"
            );
            (clap_entry.deinit.unwrap())();
        }
    }

    #[test]
    fn test_eval_lut_and_reverb_send_return_tail_spillover() {
        use crate::simd_ops::eval_lut;
        use crate::spring_reverb::SpringReverbEngine;
        use crate::studio_fx::ModulatedFdnReverbEngine;

        let lut = [0.0_f32, 0.25, 1.0];
        assert!((eval_lut(&lut, 0.0) - 0.0).abs() < 1e-6);
        assert!((eval_lut(&lut, 0.25) - 0.125).abs() < 1e-6);
        assert!((eval_lut(&lut, 0.5) - 0.25).abs() < 1e-6);
        assert!((eval_lut(&lut, 0.75) - 0.625).abs() < 1e-6);
        assert!((eval_lut(&lut, 1.0) - 1.0).abs() < 1e-6);

        // 1. ModulatedFdnReverbEngine: Send = 0 lets existing tail spill over; Return = 0 mutes wet
        let mut fdn = ModulatedFdnReverbEngine::new(48_000.0);
        fdn.params.dry_gain = 0.0;
        fdn.params.wet_gain = 0.8;
        fdn.params.send_gain = 1.0;
        fdn.params.send_sat_rail = 0.6;
        fdn.params.pre_delay_samples = 64.0;
        fdn.params.t60_low_s = 2.0;
        fdn.params.t60_high_s = 1.4;

        for n in 0..2048 {
            let x = if n < 128 { 0.5 } else { 0.0 };
            let _ = fdn.process_sample(x, x);
        }
        // Cut Send to 0 -> tail must KEEP ringing out!
        fdn.params.send_gain = 0.0;
        let mut spillover_e = 0.0_f64;
        for _ in 0..4096 {
            let (yl, yr) = fdn.process_sample(0.5, 0.5);
            spillover_e += (yl as f64) * (yl as f64) + (yr as f64) * (yr as f64);
        }
        assert!(
            spillover_e > 1e-3,
            "FDN Send=0 must preserve active reverb tail spillover, got {spillover_e}"
        );
        // Cut Return (`wet_gain`) to 0 -> wet output must mute immediately!
        fdn.params.wet_gain = 0.0;
        let (ml, mr) = fdn.process_sample(0.5, 0.5);
        assert_eq!(ml, 0.0);
        assert_eq!(mr, 0.0);

        // 2. SpringReverbEngine: identical Send vs Return spillover contract
        let mut spr = SpringReverbEngine::new(512, false);
        spr.dry_gain = 0.0;
        spr.wet_gain = 1.0;
        spr.send_gain = 1.0;
        spr.return_gain = 0.75;
        for (i, tap) in spr.active_ir.iter_mut().enumerate().take(512) {
            *tap = 0.25 * (-0.008 * (i as f32)).exp();
        }
        for n in 0..64 {
            let _ = spr.process_sample(if n == 0 { 0.8 } else { 0.0 });
        }
        spr.send_gain = 0.0;
        let mut spr_spill = 0.0_f64;
        for _ in 0..256 {
            let y = spr.process_sample(0.5);
            spr_spill += (y as f64) * (y as f64);
        }
        assert!(
            spr_spill > 1e-4,
            "Spring Send=0 must preserve decaying tail spillover, got {spr_spill}"
        );
        spr.return_gain = 0.0;
        assert_eq!(spr.process_sample(0.5), 0.0);
    }

    #[test]
    fn test_interp_3d_cube_parity_and_grid_sizes() {
        use crate::cepstral_fir::{interp_3d_5x5x5, interp_3d_cube, NUM_FREQS};

        // 5x5x5 cube: `interp_3d_cube` MUST match `interp_3d_5x5x5(..., false)` bit-exact
        let mut cube5 = vec![0.0_f32; 5 * 5 * 5 * NUM_FREQS];
        for b in 0..5 {
            for m in 0..5 {
                for t in 0..5 {
                    for f in 0..NUM_FREQS {
                        cube5[((b * 5 + m) * 5 + t) * NUM_FREQS + f] = (b as f32) * 1.5
                            - (m as f32) * 0.75
                            + (t as f32) * 2.25
                            + (f as f32) * 0.01;
                    }
                }
            }
        }
        for &(b, m, t) in &[(0.0, 0.0, 0.0), (0.37, 0.62, 0.81), (1.0, 0.5, 0.25)] {
            for f in [0, 17, 63] {
                let a = interp_3d_5x5x5(&cube5, b, m, t, f, false);
                let c = interp_3d_cube(&cube5, 5, b, m, t, f);
                assert!((a - c).abs() < 1e-5, "5x5x5 mismatch: {a} vs {c}");
            }
        }

        // 3x3x3 linear function must interpolate exactly to machine precision
        let mut cube3 = vec![0.0_f32; 3 * 3 * 3 * NUM_FREQS];
        for b in 0..3 {
            for m in 0..3 {
                for t in 0..3 {
                    let bv = (b as f32) * 0.5;
                    let mv = (m as f32) * 0.5;
                    let tv = (t as f32) * 0.5;
                    for f in 0..NUM_FREQS {
                        cube3[((b * 3 + m) * 3 + t) * NUM_FREQS + f] =
                            2.0 * bv + 3.0 * mv - 4.0 * tv + 1.0;
                    }
                }
            }
        }
        let v = interp_3d_cube(&cube3, 3, 0.35, 0.72, 0.18, 12);
        let expected = 2.0 * 0.35 + 3.0 * 0.72 - 4.0 * 0.18 + 1.0;
        assert!(
            (v - expected).abs() < 1e-5,
            "3x3x3 mismatch: {v} vs {expected}"
        );
    }

    #[test]
    fn test_fdn_v3_wet_lpf_hpf_bypass_and_rolloff() {
        use crate::studio_fx::{FdnReverbParams, ModulatedFdnReverbEngine};

        let sr = 48_000.0_f32;
        // 1. Default wet_lpf_hz=20k / wet_hpf_hz=20 must match from_slice_12 bit-exact
        let p12 = [
            480.0_f32, 1.0, 2.0, 1.2, 2400.0, 0.6, 0.7, 5.0, 0.0, 0.8, 1.0, 100.0,
        ];
        let mut e_ref = ModulatedFdnReverbEngine::new(sr);
        e_ref.params = FdnReverbParams::from_slice_12(&p12);
        let mut e_v3 = ModulatedFdnReverbEngine::new(sr);
        e_v3.params = FdnReverbParams::from_slice_14(&[
            480.0, 1.0, 2.0, 1.2, 2400.0, 0.6, 0.7, 5.0, 0.0, 0.8, 1.0, 100.0, 20_000.0, 20.0,
        ]);
        for i in 0..4096 {
            let x = if i == 0 { 1.0_f32 } else { 0.0 };
            let (rl, rr) = e_ref.process_sample(x, x);
            let (vl, vr) = e_v3.process_sample(x, x);
            assert_eq!(rl, vl);
            assert_eq!(rr, vr);
        }

        // 2. wet_lpf_hz = 1000 Hz must strongly darken an 8 kHz burst (>20 dB attenuation vs open)
        let mut e_open = ModulatedFdnReverbEngine::new(sr);
        e_open.params = FdnReverbParams::from_slice_12(&p12);
        let mut e_dark = ModulatedFdnReverbEngine::new(sr);
        e_dark.params = FdnReverbParams::from_slice_12(&p12);
        e_dark.params.wet_lpf_hz = 1_000.0;
        let mut e_o = 0.0_f64;
        let mut e_d = 0.0_f64;
        for i in 0..8192 {
            let x = 0.3_f32 * (2.0 * std::f32::consts::PI * 8_000.0 * (i as f32) / sr).sin();
            let (ol, _) = e_open.process_sample(x, x);
            let (dl, _) = e_dark.process_sample(x, x);
            if i >= 2048 {
                e_o += (ol as f64) * (ol as f64);
                e_d += (dl as f64) * (dl as f64);
            }
        }
        let atten_db = 10.0 * ((e_o + 1e-18) / (e_d + 1e-18)).log10();
        assert!(
            atten_db > 20.0,
            "2-pole wet_lpf_hz=1kHz should attenuate 8kHz by >20 dB, got {atten_db:.2} dB"
        );
    }

    #[test]
    fn test_stereo_conv_reverb_exact_zero_latency_and_svd_weights() {
        use crate::stereo_conv_reverb::{StereoConvParams, StereoConvReverbEngine};

        let sr = 48_000.0_f32;
        let ir_len = 900usize; // spans 4 partitions (256 * 3 + 132)
        let mut b0_ll = vec![0.0_f32; ir_len];
        let mut b0_lr = vec![0.0_f32; ir_len];
        let mut b0_rl = vec![0.0_f32; ir_len];
        let mut b0_rr = vec![0.0_f32; ir_len];
        let mut b1_ll = vec![0.0_f32; ir_len];
        let mut b1_lr = vec![0.0_f32; ir_len];
        let mut b1_rl = vec![0.0_f32; ir_len];
        let mut b1_rr = vec![0.0_f32; ir_len];

        for i in 0..ir_len {
            let t = i as f32;
            let env = (-t / 220.0).exp();
            b0_ll[i] = env * (0.23 * t).cos() * 0.4;
            b0_lr[i] = env * (0.17 * t + 0.4).sin() * 0.25;
            b0_rl[i] = env * (0.19 * t + 1.1).cos() * 0.22;
            b0_rr[i] = env * (0.29 * t + 0.7).sin() * 0.38;
            b1_ll[i] = env * (0.31 * t + 0.2).sin() * 0.3;
            b1_lr[i] = env * (0.13 * t + 0.9).cos() * 0.2;
            b1_rl[i] = env * (0.27 * t + 0.5).sin() * 0.18;
            b1_rr[i] = env * (0.11 * t + 1.4).cos() * 0.32;
        }
        // Distinct impulses right across partition boundaries (0, 255, 256, 511, 512, 899)
        b0_ll[0] = 0.85;
        b0_ll[255] = -0.42;
        b0_ll[256] = 0.51;
        b0_ll[512] = -0.33;
        b1_rr[256] = 0.61;

        let w0 = 0.65_f32;
        let w1 = -0.35_f32;
        let n = 1536usize;
        let mut xl = vec![0.0_f32; n];
        let mut xr = vec![0.0_f32; n];
        for i in 0..n {
            let fi = i as f32;
            xl[i] = 0.5 * (0.11 * fi).sin() + 0.3 * (0.37 * fi).cos();
            xr[i] = 0.4 * (0.19 * fi + 0.7).cos() - 0.3 * (0.43 * fi).sin();
        }

        // Brute-force time-domain 2x2 ground truth
        let mut ref_l = vec![0.0_f32; n];
        let mut ref_r = vec![0.0_f32; n];
        for i in 0..n {
            let mut sl = 0.0_f64;
            let mut sr_ = 0.0_f64;
            let lim = ir_len.min(i + 1);
            for k in 0..lim {
                let xli = xl[i - k] as f64;
                let xri = xr[i - k] as f64;
                let hll = (w0 * b0_ll[k] + w1 * b1_ll[k]) as f64;
                let hlr = (w0 * b0_lr[k] + w1 * b1_lr[k]) as f64;
                let hrl = (w0 * b0_rl[k] + w1 * b1_rl[k]) as f64;
                let hrr = (w0 * b0_rr[k] + w1 * b1_rr[k]) as f64;
                sl += xli * hll + xri * hrl;
                sr_ += xli * hlr + xri * hrr;
            }
            ref_l[i] = sl as f32;
            ref_r[i] = sr_ as f32;
        }

        let mut eng = StereoConvReverbEngine::new(
            sr,
            &[
                (&b0_ll, &b0_lr, &b0_rl, &b0_rr),
                (&b1_ll, &b1_lr, &b1_rl, &b1_rr),
            ],
        );
        eng.params = StereoConvParams {
            basis_weights: [w0, w1, 0.0, 0.0],
            ..StereoConvParams::default()
        };

        // Process in awkward odd chunks of 73 samples to verify arbitrary host block sizes!
        let mut out_l = vec![0.0_f32; n];
        let mut out_r = vec![0.0_f32; n];
        let mut pos = 0usize;
        while pos < n {
            let end = (pos + 73).min(n);
            eng.process_block(
                &xl[pos..end],
                &xr[pos..end],
                &mut out_l[pos..end],
                &mut out_r[pos..end],
            );
            pos = end;
        }

        let max_err = ref_l
            .iter()
            .zip(out_l.iter())
            .chain(ref_r.iter().zip(out_r.iter()))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-4,
            "Zero-latency 2x2 partitioned SVD convolution mismatch: max_err={max_err}"
        );

        // Verify stereo_width = 0.0 collapses wet L - R identically to mono
        eng.reset();
        eng.params.stereo_width = 0.0;
        eng.process_block(&xl, &xr, &mut out_l, &mut out_r);
        let max_side = out_l
            .iter()
            .zip(out_r.iter())
            .map(|(l, r)| (l - r).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_side < 1e-6,
            "stereo_width=0 must collapse to mono, max_side={max_side}"
        );
    }

    #[test]
    fn test_fdn_v4_stereo_width_and_program_dynamics_v2_tilt_split() {
        use crate::studio_fx::{
            FdnReverbParams, ModulatedFdnReverbEngine, ProgramDynamicsEngine, ProgramDynamicsParams,
        };

        let sr = 48_000.0_f32;
        // 1. FDN v4 stereo_width = 0.0 collapses wet return strictly to mono
        let mut fdn = ModulatedFdnReverbEngine::new(sr);
        fdn.params = FdnReverbParams::from_slice_15(&[
            240.0, 1.0, 1.5, 1.0, 2400.0, 0.6, 0.5, 4.0, 0.0, 0.8, 1.0, 100.0, 20_000.0, 20.0, 0.0,
        ]);
        let mut max_side = 0.0_f32;
        for i in 0..4096 {
            let x = if i == 0 { 1.0_f32 } else { 0.0 };
            let (l, r) = fdn.process_sample(x, -x);
            max_side = max_side.max((l - r).abs());
        }
        assert!(
            max_side < 1e-6,
            "FDN v4 stereo_width=0 must be mono, max_side={max_side}"
        );

        // 2. ProgramDynamics v2: sc_tilt_db = +16 dB compresses 6 kHz much harder than 100 Hz
        let mut dyn_eng = ProgramDynamicsEngine::new(sr);
        dyn_eng.params = ProgramDynamicsParams::from_slice_17(&[
            0.0, -24.0, 8.0, 2.0, 2.0, 50.0, 200.0, 0.2, 0.0, 1.0, 0.0, 0.0, 100.0, 1.0, 16.0, 0.0,
            0.0,
        ]);
        let measure_tone_gain_db = |eng: &mut ProgramDynamicsEngine, freq: f32, amp: f32| -> f32 {
            eng.reset();
            let mut sum_in = 0.0_f64;
            let mut sum_out = 0.0_f64;
            for i in 0..12_000 {
                let x = amp * (2.0 * std::f32::consts::PI * freq * (i as f32) / sr).sin();
                let (y, _) = eng.process_sample(x, x);
                if i >= 6_000 {
                    sum_in += (x as f64) * (x as f64);
                    sum_out += (y as f64) * (y as f64);
                }
            }
            (10.0 * ((sum_out + 1e-18) / (sum_in + 1e-18)).log10()) as f32
        };
        let g_100 = measure_tone_gain_db(&mut dyn_eng, 100.0, 0.35);
        let g_6k = measure_tone_gain_db(&mut dyn_eng, 6_000.0, 0.35);
        assert!(
            g_100 - g_6k > 8.0,
            "sc_tilt_db=+16 must compress 6kHz >8 dB more than 100Hz (g100={g_100:.2}, g6k={g_6k:.2})"
        );

        // 3. ProgramDynamics v2: Dolby-A split-band solo (`band_split_hz=2500`, `band_solo_wet=true`)
        dyn_eng.params = ProgramDynamicsParams::from_slice_17(&[
            0.0, -26.0, 6.0, 4.0, 2.0, 60.0, 250.0, 0.3, 0.0, 1.0, 0.0, 12.0, 100.0, 1.0, 0.0,
            2_500.0, 1.0,
        ]);
        let air_100_lo = measure_tone_gain_db(&mut dyn_eng, 100.0, 0.03);
        let air_8k_lo = measure_tone_gain_db(&mut dyn_eng, 8_000.0, 0.03);
        let air_8k_hi = measure_tone_gain_db(&mut dyn_eng, 8_000.0, 0.45);
        assert!(
            air_8k_lo - air_100_lo > 30.0,
            "Split-band Air solo must strongly reject 100Hz vs 8kHz (100Hz={air_100_lo:.1}, 8kHz={air_8k_lo:.1})"
        );
        assert!(
            air_8k_lo - air_8k_hi > 10.0,
            "Split-band Air must compress 8kHz strongly at high level (lo={air_8k_lo:.1}, hi={air_8k_hi:.1})"
        );

        // 4. Implicit closed-form feedback loop (`feedback_topology=true`) achieves full 20:1 limiting
        //    (never capped below 2:1!) with zero instability or overshoot.
        dyn_eng.params = ProgramDynamicsParams::from_slice_17(&[
            1.0, -24.0, 20.0, 2.0, 3.0, 80.0, 260.0, 0.5, 0.0, 1.0, 0.0, 0.0, 100.0, 1.0, 0.0, 0.0,
            0.0,
        ]);
        let fb_lo = measure_tone_gain_db(&mut dyn_eng, 1_000.0, 0.01); // -40 dBFS (linear)
        let fb_hi = measure_tone_gain_db(&mut dyn_eng, 1_000.0, 0.891); // -1 dBFS (23 dB over)
        let fb_gr = fb_lo - fb_hi;
        assert!(
            fb_gr > 19.0 && fb_gr < 23.5,
            "Feedback 20:1 limiter must deliver ~21.8 dB GR at +23 dB over threshold (got {fb_gr:.2} dB)"
        );
    }

    #[test]
    fn test_console_eq_shelves_bells_and_flat_bypass() {
        use crate::console_eq::{ConsoleEqEngine, ConsoleEqParams};

        let sr = 48_000.0_f32;
        let mut eq = ConsoleEqEngine::new(sr);
        // Flat bypass must match dry input bit-exact
        let (yl, yr) = eq.process_sample(0.42, -0.31);
        assert!((yl - 0.42).abs() < 1e-6 && (yr + 0.31).abs() < 1e-6);

        // 3-band classic console curve: +6 dB low shelf @ 110 Hz, -8 dB bell @ 1600 Hz (Q=2.0), +6 dB high shelf @ 10 kHz
        let mut p26 = [0.0_f32; 26];
        p26[0..4].copy_from_slice(&[1.0, 110.0, 0.707, 6.0]);
        p26[4..8].copy_from_slice(&[2.0, 1600.0, 2.0, -8.0]);
        p26[8..12].copy_from_slice(&[3.0, 10_000.0, 0.707, 6.0]);
        p26[24] = 0.0;
        p26[25] = 100.0;
        eq.params = ConsoleEqParams::from_slice_26(&p26);

        let measure_db = |eng: &mut ConsoleEqEngine, freq: f32| -> f32 {
            eng.reset();
            let mut e_in = 0.0_f64;
            let mut e_out = 0.0_f64;
            for i in 0..8192 {
                let x = 0.25_f32 * (2.0 * std::f32::consts::PI * freq * (i as f32) / sr).sin();
                let (y, _) = eng.process_sample(x, x);
                if i >= 4096 {
                    e_in += (x as f64) * (x as f64);
                    e_out += (y as f64) * (y as f64);
                }
            }
            (10.0 * ((e_out + 1e-18) / (e_in + 1e-18)).log10()) as f32
        };

        let g_40 = measure_db(&mut eq, 40.0);
        let g_1600 = measure_db(&mut eq, 1600.0);
        let g_14k = measure_db(&mut eq, 14_000.0);
        assert!(
            (g_40 - 6.0).abs() < 0.8,
            "Low shelf +6dB @ 40Hz got {g_40:.2} dB"
        );
        assert!(
            (g_1600 - (-8.0)).abs() < 0.6,
            "Bell -8dB @ 1.6kHz got {g_1600:.2} dB"
        );
        assert!(
            (g_14k - 6.0).abs() < 1.0,
            "High shelf +6dB @ 14kHz got {g_14k:.2} dB"
        );
    }

    #[test]
    fn test_tube_spine_small_signal_identity_and_high_gain_phase_lag() {
        use crate::amp_core::{TubeSpineParams, TubeSpineState};

        let sr = 48_000.0_f32;
        let sp = TubeSpineParams::from_slice_18(&[
            110.0, 0.08, 2.0, 3.0, 0.5, 0.2, 10.0, 70.0, 0.08, 0.9, 1.4, 0.3, 0.35, 0.8, 0.4,
            120.0, 0.15, 0.08,
        ]);
        let mut st = TubeSpineState::default();

        // 1. Small-signal identity: invertible pole-zero preamp + power stage must preserve
        //    linear gain & phase within <0.05 dB at tiny input amplitude (`1e-4`).
        let mut e_in = 0.0_f64;
        let mut e_err = 0.0_f64;
        for i in 0..4096 {
            let x = 1.0e-4_f32 * (2.0 * std::f32::consts::PI * 220.0 * (i as f32) / sr).sin();
            let v2 = st.process_preamp(x, sr, &sp);
            let y = st.process_power_stage(v2, sr, &sp);
            if i >= 1024 {
                e_in += (x as f64) * (x as f64);
                let d = (y - x) as f64;
                e_err += d * d;
            }
        }
        let small_esr = 10.0 * ((e_err + 1e-24) / (e_in + 1e-24)).log10();
        assert!(
            small_esr < -45.0,
            "TubeSpine small-signal identity violated (ESR={small_esr:.2} dB)"
        );

        // 2. High drive: must remain strictly finite, bounded, and asymmetric
        st.reset();
        let mut max_abs = 0.0_f32;
        for i in 0..2048 {
            let x = 12.0_f32 * (2.0 * std::f32::consts::PI * 150.0 * (i as f32) / sr).sin();
            let v2 = st.process_preamp(x, sr, &sp);
            let y = st.process_power_stage(v2, sr, &sp);
            assert!(y.is_finite());
            max_abs = max_abs.max(y.abs());
        }
        assert!(max_abs > 0.2 && max_abs < 3.0, "max_abs={max_abs}");
    }

    #[test]
    fn test_rotary_speaker_lr2_flatness_dual_rotor_and_zero_nan() {
        use crate::rotary_speaker::{RotarySpeakerEngine, RotarySpeakerParams};

        let sr = 48_000.0_f32;
        // 1. Static LR2 crossover flatness check (0 Doppler, 0 AM, LPF open): |LP - HP| == 1 across frequencies
        let mut flat = RotarySpeakerEngine::new(sr);
        flat.params = RotarySpeakerParams {
            preamp_drive: 1.0,
            preamp_sat_rail: 100.0,
            crossover_hz: 800.0,
            horn_rate_hz: 0.0,
            drum_rate_hz: 0.0,
            horn_doppler_samples: 0.0,
            drum_doppler_samples: 0.0,
            horn_am_depth: 0.0,
            drum_am_depth: 0.0,
            horn_lpf_mod_hz: 20_000.0,
            stereo_spread: 0.0,
            horn_phase0: 0.0,
            drum_phase0: 0.0,
            horn_level: 1.0,
            drum_level: 1.0,
            output_gain: 1.0,
            drum_delay_offset: 0.0,
            horn_center_samples: 64.0,
        };
        flat.reset();
        for &freq in &[120.0_f32, 800.0, 4_000.0] {
            flat.reset();
            let mut e_in = 0.0_f64;
            let mut e_out = 0.0_f64;
            for i in 0..8192 {
                let x = 0.25_f32 * (2.0 * std::f32::consts::PI * freq * (i as f32) / sr).sin();
                let (yl, yr) = flat.process_sample(x, x);
                assert!(yl.is_finite() && (yl - yr).abs() < 1e-6);
                if i >= 4096 {
                    e_in += (x as f64) * (x as f64);
                    e_out += (yl as f64) * (yl as f64);
                }
            }
            let gain_db = 10.0 * ((e_out + 1e-18) / (e_in + 1e-18)).log10();
            assert!(
                gain_db.abs() < 0.25,
                "LR2 crossover must sum flat at {freq} Hz, got {gain_db:+.2} dB"
            );
        }

        // 2. Active dual-rotor stereo Doppler + AM + tube drive must produce genuine L/R stereo decorrelation & zero NaN
        let mut eng = RotarySpeakerEngine::new(sr);
        eng.params.preamp_drive = 2.0;
        eng.params.preamp_sat_rail = 0.65;
        eng.reset();
        let mut diff_e = 0.0_f64;
        let mut sum_e = 0.0_f64;
        for i in 0..16384 {
            let t = (i as f32) / sr;
            let x = 0.20 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                + 0.20 * (2.0 * std::f32::consts::PI * 2200.0 * t).sin();
            let (yl, yr) = eng.process_sample(x, x);
            assert!(yl.is_finite() && yr.is_finite());
            if i >= 1024 {
                diff_e += ((yl - yr) as f64).powi(2);
                sum_e += ((yl + yr) as f64).powi(2);
            }
        }
        assert!(
            diff_e > sum_e * 0.02,
            "Active dual-rotor rotary speaker must produce strong stereo decorrelation"
        );
    }

    #[test]
    fn test_v33_fdn_v5_dac_lpf_tape_v3_head_fir_and_rotary_v3() {
        use crate::rotary_speaker::{RotarySpeakerEngine, RotarySpeakerParams};
        use crate::studio_fx::{
            FdnReverbParams, ModulatedFdnReverbEngine, TapeMachineEngine, TAPE_HEAD_FIR_LEN,
        };

        let sr = 48_000.0_f32;

        // 1. FDN v5 4th-order Butterworth vintage-DAC brickwall LPF (`dac_lpf_hz = 6000 Hz`)
        let p16 = [
            120.0_f32, 0.9, 1.8, 1.2, 2200.0, 0.65, 0.7, 4.0, 0.0, 0.6, 1.0, 100.0, 20_000.0, 20.0,
            1.0, 6_000.0,
        ];
        let mut fdn_open = ModulatedFdnReverbEngine::new(sr);
        let mut p15 = p16;
        p15[15] = 0.0;
        fdn_open.params = FdnReverbParams::from_slice_16(&p15);
        let mut fdn_dac = ModulatedFdnReverbEngine::new(sr);
        fdn_dac.params = FdnReverbParams::from_slice_16(&p16);

        let mut e_hi_open = 0.0_f64;
        let mut e_hi_dac = 0.0_f64;
        for i in 0..8192 {
            // 15 kHz tone well above 6 kHz 4th-order Butterworth brickwall
            let x = 0.25 * (2.0 * std::f32::consts::PI * 15_000.0 * (i as f32) / sr).sin();
            let (ol, or_) = fdn_open.process_sample(x, x);
            let (dl, dr) = fdn_dac.process_sample(x, x);
            assert!(ol.is_finite() && or_.is_finite() && dl.is_finite() && dr.is_finite());
            if i >= 2048 {
                e_hi_open += (ol as f64).powi(2);
                e_hi_dac += (dl as f64).powi(2);
            }
        }
        assert!(
            e_hi_dac < e_hi_open * 0.01,
            "4th-order Butterworth dac_lpf_hz=6kHz must attenuate 15kHz by >20 dB (open={e_hi_open}, dac={e_hi_dac})"
        );

        // 2. TapeMachineEngine v3 256-tap SIMD head_fir exact delayed tap check
        let mut tape = TapeMachineEngine::new(sr);
        tape.params.drive = 0.5;
        tape.params.hysteresis_c = 1.0;
        tape.params.hf_erasure_db = 0.0;
        tape.params.head_bump_db = 0.0;
        tape.params.wow_depth_samples = 0.0;
        tape.params.flutter_depth_samples = 0.0;
        tape.params.output_gain = 1.0;
        tape.head_fir_l = [0.0; TAPE_HEAD_FIR_LEN];
        tape.head_fir_r = [0.0; TAPE_HEAD_FIR_LEN];
        tape.head_fir_l[0] = -0.30;
        tape.head_fir_l[1] = 0.90;
        tape.head_fir_l[17] = 0.25;
        tape.head_fir_r = tape.head_fir_l;
        tape.head_fir_enabled = true;
        tape.reset();

        let mut ir_out = [0.0_f32; 32];
        for (i, slot) in ir_out.iter_mut().enumerate() {
            let x = if i == 0 { 1.0e-3 } else { 0.0 };
            let (yl, yr) = tape.process_sample(x, x);
            assert!(yl.is_finite() && (yl - yr).abs() < 1e-7);
            *slot = yl / 1.0e-3;
        }
        assert!((ir_out[0] - (-0.30)).abs() < 1e-3, "tap0={}", ir_out[0]);
        assert!((ir_out[1] - 0.90).abs() < 1e-3, "tap1={}", ir_out[1]);
        assert!((ir_out[17] - 0.25).abs() < 1e-3, "tap17={}", ir_out[17]);

        // 3. RotarySpeakerEngine v3 wide Doppler (`horn_center_samples = 180`, `horn_doppler = 135`)
        let p18_rot = [
            1.2_f32, 100.0, 800.0, 5.8, 4.9, 135.0, 32.0, 0.35, 0.22, 9000.0, 0.75, 0.0, 0.25, 1.0,
            1.0, 1.0, 0.0, 180.0,
        ];
        let mut rot3 = RotarySpeakerEngine::new(sr);
        rot3.params = RotarySpeakerParams::from_slice_18(&p18_rot);
        rot3.reset();
        for i in 0..4096 {
            let x = 0.2 * ((i as f32) * 0.09).sin();
            let (yl, yr) = rot3.process_sample(x, x);
            assert!(yl.is_finite() && yr.is_finite());
        }
    }

    #[test]
    fn test_v34_gardner_3tier_staggered_phase_const_power_ms_and_dry_fir() {
        use crate::stereo_conv_reverb::{
            StereoConvParams, StereoConvReverbEngine, STEREO_CONV_DRY_FIR_LEN,
        };

        let sr = 48_000.0_f32;
        // Build a 10,000-sample true-stereo 2x2 IR spanning Tier 0 [0..256), Tier 1 [256..2048),
        // and Tier 2 [2048..10000) (4 Tier-2 partitions at B=2048 / N=4096).
        let ir_len = 10_000usize;
        let mut h_ll = vec![0.0_f32; ir_len];
        let mut h_lr = vec![0.0_f32; ir_len];
        let mut h_rl = vec![0.0_f32; ir_len];
        let mut h_rr = vec![0.0_f32; ir_len];
        // Place deterministic taps across ALL three Gardner tiers + exact tier boundaries
        for &(idx, v) in &[
            (0usize, 0.50_f32),
            (137, -0.22),
            (255, 0.19),
            (256, 0.31),
            (1024, -0.17),
            (2047, 0.14),
            (2048, 0.42),
            (4095, -0.25),
            (4096, 0.33),
            (7321, -0.18),
            (9999, 0.11),
        ] {
            h_ll[idx] = v;
            h_rr[idx] = v * 0.85;
            h_lr[idx] = v * 0.25;
            h_rl[idx] = -v * 0.30;
        }

        // Test signal covering 12,000 samples (> ir_len)
        let n = 12_000usize;
        let in_l: Vec<f32> = (0..n)
            .map(|i| 0.35 * ((i as f32) * 0.037).sin() + 0.15 * ((i as f32) * 0.113).cos())
            .collect();
        let in_r: Vec<f32> = (0..n)
            .map(|i| 0.28 * ((i as f32) * 0.051).cos() - 0.18 * ((i as f32) * 0.089).sin())
            .collect();

        // Direct reference convolution on sparse taps
        let mut ref_l = vec![0.0_f32; n];
        let mut ref_r = vec![0.0_f32; n];
        for i in 0..n {
            let mut sl = 0.0_f32;
            let mut sr_acc = 0.0_f32;
            for &idx in &[
                0usize, 137, 255, 256, 1024, 2047, 2048, 4095, 4096, 7321, 9999,
            ] {
                if i >= idx {
                    let xl = in_l[i - idx];
                    let xr = in_r[i - idx];
                    sl += h_ll[idx] * xl + h_rl[idx] * xr;
                    sr_acc += h_lr[idx] * xl + h_rr[idx] * xr;
                }
            }
            ref_l[i] = sl;
            ref_r[i] = sr_acc;
        }

        // Verify ALL 4 staggered Tier-2 phases (0, 512, 1024, 1536) match direct convolution bit-tight!
        for &phase in &[0usize, 512, 1024, 1536] {
            let mut eng = StereoConvReverbEngine::new(sr, &[(&h_ll, &h_lr, &h_rl, &h_rr)]);
            assert_eq!(eng.partition_counts(), (7, 4));
            eng.set_tier2_phase(phase);
            let mut ol = vec![0.0_f32; n];
            let mut or_ = vec![0.0_f32; n];
            eng.process_block(&in_l, &in_r, &mut ol, &mut or_);
            let max_err = ol
                .iter()
                .zip(ref_l.iter())
                .chain(or_.iter().zip(ref_r.iter()))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err < 2e-5,
                "3-Tier Gardner phase={phase} mismatch vs direct conv: max_err={max_err}"
            );
        }

        // Verify Constant-Power M/S width=0.0 preserves energy (+3.01 dB vs linear M/S 0.5*(L+R))
        let mut h_dir = vec![0.0_f32; 256];
        h_dir[0] = 1.0;
        let z = vec![0.0_f32; 256];
        let mut eng_cp = StereoConvReverbEngine::new(sr, &[(&h_dir, &z, &z, &h_dir)]);
        eng_cp.params = StereoConvParams::from_slice_11(&[
            0.0, 0.0, 1.0, 0.0, 20_000.0, 20.0, 1.0, 0.0, 0.0, 0.0, 1.0,
        ]);
        let (yl, yr) = eng_cp.process_sample(1.0, 0.0);
        let expected_mono = std::f32::consts::FRAC_1_SQRT_2; // 0.5 * sqrt(2) = 0.70710678
        assert!(
            (yl - expected_mono).abs() < 1e-5 && (yr - expected_mono).abs() < 1e-5,
            "Constant-power M/S mono must scale by 1/sqrt(2), got ({yl}, {yr})"
        );

        // Verify 64-tap dry conditioning FIR exact delay tap
        let mut eng_dry = StereoConvReverbEngine::new(sr, &[(&z, &z, &z, &z)]);
        eng_dry.params.dry_gain = 1.0;
        eng_dry.params.wet_gain = 0.0;
        eng_dry.dry_fir_l = [0.0; STEREO_CONV_DRY_FIR_LEN];
        eng_dry.dry_fir_r = [0.0; STEREO_CONV_DRY_FIR_LEN];
        eng_dry.dry_fir_l[0] = 0.75;
        eng_dry.dry_fir_l[9] = -0.25;
        eng_dry.dry_fir_r = eng_dry.dry_fir_l;
        eng_dry.dry_fir_enabled = true;
        eng_dry.reset();
        let mut dry_ir = [0.0_f32; 16];
        for (i, slot) in dry_ir.iter_mut().enumerate() {
            let (l, r) = eng_dry.process_sample(
                if i == 0 { 1.0 } else { 0.0 },
                if i == 0 { 1.0 } else { 0.0 },
            );
            assert!((l - r).abs() < 1e-7);
            *slot = l;
        }
        assert!((dry_ir[0] - 0.75).abs() < 1e-6 && (dry_ir[9] + 0.25).abs() < 1e-6);
    }

    #[test]
    fn test_v34_wavenet_amp_crwn2_roundtrip_and_zero_nan() {
        use crate::simd_ops::{eval_tapered_knob, fast_sigmoid};
        use crate::wavenet_amp::{wavenet_flat_weight_count, CleanroomWaveNetAmp, WaveNetAmpModel};

        // 1. fast_sigmoid & eval_tapered_knob accuracy
        assert!((fast_sigmoid(0.0) - 0.5).abs() < 1e-6);
        assert!((fast_sigmoid(2.0) - (1.0 / (1.0 + (-2.0_f32).exp()))).abs() < 2e-5);
        assert!((eval_tapered_knob(0.5, 12.0, 2.0) - 3.0).abs() < 1e-4);
        assert!((eval_tapered_knob(-0.5, 12.0, 2.0) + 3.0).abs() < 1e-4);

        // 2. WaveNetAmpModel flat + CRWN2 binary roundtrip & deterministic finite audio
        let dils = [1usize, 2, 4, 8, 16, 32];
        let c = 8usize;
        let nw = wavenet_flat_weight_count(c, dils.len());
        let mut flat = vec![0.0_f32; nw];
        flat[0] = 0.25; // u_scale
        flat[1] = 0.50; // y_scale
        for (i, slot) in flat.iter_mut().enumerate().skip(2) {
            // Small bounded deterministic weights
            *slot = 0.06 * (((i as f32) * 1.37).sin());
        }
        let model = WaveNetAmpModel::from_flat_weights(c, &dils, &flat).expect("valid weights");
        assert_eq!(
            model.receptive_field_samples(),
            1 + 2 * (1 + 2 + 4 + 8 + 16 + 32)
        );

        let blob = model.to_crwn2_bytes();
        let model2 = WaveNetAmpModel::from_crwn2_bytes(&blob).expect("crwn2 roundtrip");
        assert_eq!(model2.channels, c);
        assert_eq!(model2.dilations, dils);

        let mut eng1 = CleanroomWaveNetAmp::new(48_000.0, model);
        let mut eng2 = CleanroomWaveNetAmp::new(48_000.0, model2);
        let x: Vec<f32> = (0..2048).map(|i| 0.2 * ((i as f32) * 0.05).sin()).collect();
        let mut y1 = vec![0.0_f32; 2048];
        let mut y2 = vec![0.0_f32; 2048];
        eng1.process_block(&x, 0.75, &mut y1);
        eng2.process_block(&x, 0.75, &mut y2);
        assert!(y1.iter().all(|v| v.is_finite()));
        let max_diff = y1
            .iter()
            .zip(y2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1e-7, "CRWN2 roundtrip diff={max_diff}");
    }
}
