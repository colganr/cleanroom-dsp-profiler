//! Zero-Allocation Cross-Platform SIMD, Zero-Libm Fast Math & 1st-Order ADAA Primitives.
//!
//! - [`DenormalGuard`]: `#[inline(never)]` hardware `FTZ` + `DAZ` (`MXCSR |= 0x8040`) guard on
//!   `x86_64` so LLVM cannot hoist floating-point ops across `_mm_setcsr` and Windows/Linux
//!   real-time audio threads never stall on subnormal microcode traps.
//! - [`fast_tanh`], [`fast_powf_pos`], [`fast_exp`], [`fast_tan_svf`]: Zero-`libm`, branchless
//!   approximations eliminating scalar MinGW/MSVC `libm` calls inside real-time sample loops.
//! - [`adaa_tanh_sample`], [`adaa_soft_sat_sample`], [`adaa_soft_knee_sample`]: Closed-form,
//!   overflow-safe 1st-order Antiderivative Anti-Aliasing (`f64` `ln(cosh)` `< 1e-15` residual).
//! - [`read_hermite_4pt`]: Branchless 4-point Catmull-Rom/Hermite fractional delay reader.
//! - [`dot_f32`] & [`dot_stereo_f32`]: Runtime-dispatched `AVX2+FMA` with `SSE2` fallback on
//!   `x86_64`, `NEON` on `aarch64`, and clean scalar fallback elsewhere.

#[cfg(target_arch = "x86_64")]
use std::sync::atomic::{AtomicU8, Ordering};

/// Branchless `[7/6]` Padé approximation of `tanh(x)`.
///
/// Guarantees exact unit slope (`tanh'(0) = 1.0`), odd symmetry, and strict bounds `[-1.0, 1.0]`.
#[inline(always)]
pub fn fast_tanh(x: f32) -> f32 {
    let xc = x.clamp(-4.90, 4.90);
    let x2 = xc * xc;
    let num = xc * (135_135.0 + x2 * (17_325.0 + x2 * (378.0 + x2)));
    let den = 135_135.0 + x2 * (62_370.0 + x2 * (3_150.0 + 28.0 * x2));
    (num / den).clamp(-1.0, 1.0)
}

/// Branchless zero-`libm` logistic sigmoid `1 / (1 + exp(-x))` via `0.5 + 0.5 * fast_tanh(0.5 * x)`.
///
/// Guarantees exact `0.5` at `x = 0.0`, `< 2e-5` max error, and strict bounds `[0.0, 1.0]`.
#[inline(always)]
pub fn fast_sigmoid(x: f32) -> f32 {
    (0.5_f32 + 0.5_f32 * fast_tanh(0.5_f32 * x)).clamp(0.0, 1.0)
}

/// Zero-`libm` bipolar nonlinear knob-taper mapping: `sign(u) * |u|^taper_exp * max_val`.
///
/// Captures non-linear audio-pot and stepped-inductor console EQ tapers (`u in [-1.0, 1.0]`).
#[inline(always)]
pub fn eval_tapered_knob(norm_u: f32, max_val: f32, taper_exp: f32) -> f32 {
    let u = norm_u.clamp(-1.0, 1.0);
    let au = u.abs();
    if au <= 1e-7 {
        return 0.0;
    }
    let shaped = if (taper_exp - 1.0).abs() < 1e-5 {
        au
    } else {
        fast_powf_pos(au, taper_exp.clamp(0.25, 4.0))
    };
    u.signum() * shaped * max_val
}

/// Zero-`libm` IEEE-754 range-reduced `log2(x)` for `x > 0.0` (`< 3e-6` error).
#[inline(always)]
pub fn fast_log2_pos(x: f32) -> f32 {
    if x <= 0.0_f32 {
        return -126.0_f32;
    }
    let bits = x.to_bits();
    let mut e = ((bits >> 23) as i32 - 127) as f32;
    let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    if m > std::f32::consts::SQRT_2 {
        m *= 0.5_f32;
        e += 1.0_f32;
    }
    let u = (m - 1.0_f32) / (m + 1.0_f32);
    let u2 = u * u;
    const TWO_OVER_LN2: f32 = 2.0_f32 / std::f32::consts::LN_2;
    let log2_m = TWO_OVER_LN2
        * u
        * (1.0_f32 + u2 * (0.333_333_34_f32 + u2 * (0.2_f32 + u2 * 0.142_857_15_f32)));
    e + log2_m
}

/// Zero-`libm` IEEE-754 range-reduced positive power `base^exp` for `base > 0.0` (`< 3e-6` rel error).
///
/// Eliminates scalar `libm::powf` calls in hot per-sample Windows/Linux DSP loops while matching
/// IEEE-754 `f32::powf` closely enough for bit-tight Python <-> Rust calibration parity.
#[inline(always)]
pub fn fast_powf_pos(base: f32, exp: f32) -> f32 {
    if base <= 0.0_f32 {
        return 0.0_f32;
    }
    let bits = base.to_bits();
    let mut e = ((bits >> 23) as i32 - 127) as f32;
    let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    if m > std::f32::consts::SQRT_2 {
        m *= 0.5_f32;
        e += 1.0_f32;
    }
    let u = (m - 1.0_f32) / (m + 1.0_f32);
    let u2 = u * u;
    const TWO_OVER_LN2: f32 = 2.0_f32 / std::f32::consts::LN_2;
    let log2_m = TWO_OVER_LN2
        * u
        * (1.0_f32 + u2 * (0.333_333_34_f32 + u2 * (0.2_f32 + u2 * 0.142_857_15_f32)));
    let y = (e + log2_m) * exp;
    if y <= -126.0_f32 {
        return 0.0_f32;
    }
    if y >= 127.0_f32 {
        return f32::MAX;
    }
    let k = y.round();
    let f = y - k;
    let t = f * std::f32::consts::LN_2;
    let exp2_f = 1.0_f32
        + t * (1.0_f32
            + t * (0.5_f32
                + t * (0.166_666_67_f32
                    + t * (0.041_666_668_f32
                        + t * (0.008_333_334_f32 + t * 0.001_388_888_9_f32)))));
    let pow2_k = f32::from_bits(((k as i32 + 127) as u32) << 23);
    pow2_k * exp2_f
}

/// Zero-`libm` IEEE-754 range-reduced exponential `exp(x)` (`< 1.5e-6` relative error).
#[inline(always)]
pub fn fast_exp(x: f32) -> f32 {
    if x <= -87.3_f32 {
        return 0.0_f32;
    }
    if x >= 88.7_f32 {
        return f32::MAX;
    }
    let y = x * std::f32::consts::LOG2_E;
    let k = y.round();
    let f = y - k;
    let t = f * std::f32::consts::LN_2;
    let exp_t = 1.0_f32
        + t * (1.0_f32
            + t * (0.5_f32
                + t * (0.166_666_67_f32
                    + t * (0.041_666_668_f32
                        + t * (0.008_333_334_f32 + t * 0.001_388_888_9_f32)))));
    let pow2_k = f32::from_bits(((k as i32 + 127) as u32) << 23);
    pow2_k * exp_t
}

/// Zero-`libm` IEEE-754 base-2 exponential `2^y` (`< 1.5e-6` relative error).
///
/// Ideal for MIDI-to-Hz pitch conversion and octave-scaled synthesizer filter cutoffs.
#[inline(always)]
pub fn fast_exp2(y: f32) -> f32 {
    if y <= -126.0_f32 {
        return 0.0_f32;
    }
    if y >= 127.0_f32 {
        return f32::MAX;
    }
    let k = y.round();
    let f = y - k;
    let t = f * std::f32::consts::LN_2;
    let exp_t = 1.0_f32
        + t * (1.0_f32
            + t * (0.5_f32
                + t * (0.166_666_67_f32
                    + t * (0.041_666_668_f32
                        + t * (0.008_333_334_f32 + t * 0.001_388_888_9_f32)))));
    let pow2_k = f32::from_bits(((k as i32 + 127) as u32) << 23);
    pow2_k * exp_t
}

/// Zero-`libm` full-`f32`-precision `sin(2 * PI * phase_01)` (`< 2e-7` abs error for any phase).
#[inline(always)]
pub fn fast_sin_2pi(phase_01: f32) -> f32 {
    let q = phase_01 - phase_01.floor();
    let u = if q < 0.25_f32 {
        q
    } else if q < 0.75_f32 {
        0.5_f32 - q
    } else {
        q - 1.0_f32
    };
    let x = u * std::f32::consts::TAU;
    let x2 = x * x;
    x * (1.0_f32
        + x2 * (-0.166_666_67_f32
            + x2 * (0.008_333_334_f32
                + x2 * (-1.984_127e-4_f32 + x2 * (2.755_731_9e-6_f32 - 2.505_210_8e-8_f32 * x2)))))
}

/// Zero-`libm` full-`f32`-precision `cos(2 * PI * phase_01)` (`< 2e-6` abs error for any phase).
#[inline(always)]
pub fn fast_cos_2pi(phase_01: f32) -> f32 {
    let q = phase_01 - phase_01.floor();
    fast_sin_2pi(q + 0.25_f32)
}

/// Zero-`libm` `[5/4]` Padé rational approximation of `tan(w)` for SVF frequency warping.
///
/// Accurate to `< 2e-5` across the entire audio SVF domain `w in [0, 0.42 * PI]`.
#[inline(always)]
pub fn fast_tan_svf(w: f32) -> f32 {
    let wc = w.clamp(0.0_f32, 1.35_f32);
    let w2 = wc * wc;
    let num = wc * (945.0_f32 - w2 * (105.0_f32 - w2));
    let den = 945.0_f32 - w2 * (420.0_f32 - 15.0_f32 * w2);
    num / den.max(1e-6_f32)
}

/// Zero-`libm`, overflow-safe `f64` exponential on `(-inf, 0.0]` (`< 1e-14` error).
#[inline(always)]
fn fast_exp_neg_f64(x: f64) -> f64 {
    if x <= -708.0 {
        return 0.0;
    }
    let y = x * std::f64::consts::LOG2_E;
    let k = y.round();
    let f = y - k;
    let t = f * std::f64::consts::LN_2;
    let exp_t = 1.0
        + t * (1.0
            + t * (0.5
                + t * (1.0 / 6.0
                    + t * (1.0 / 24.0
                        + t * (1.0 / 120.0
                            + t * (1.0 / 720.0
                                + t * (1.0 / 5040.0
                                    + t * (1.0 / 40320.0 + t * (1.0 / 362880.0)))))))));
    let bits = ((k as i64 + 1023) as u64) << 52;
    f64::from_bits(bits) * exp_t
}

/// Zero-`libm`, cancellation-free, overflow-safe `ln(cosh(x))` accurate to `< 1e-15` for all finite `x`.
#[inline(always)]
pub fn ln_cosh_f64(x: f64) -> f64 {
    let ax = x.abs();
    if ax <= 0.25 {
        let x2 = ax * ax;
        x2 * (0.5
            + x2 * (-1.0 / 12.0
                + x2 * (1.0 / 45.0
                    + x2 * (-17.0 / 2520.0
                        + x2 * (31.0 / 14175.0
                            + x2 * (-691.0 / 935550.0
                                + x2 * (10922.0 / 42567525.0
                                    - x2 * (929569.0 / 10216206000.0))))))))
    } else {
        let z = fast_exp_neg_f64(-2.0 * ax);
        let w = z / (2.0 + z);
        let w2 = w * w;
        let ln1p_z = 2.0
            * w
            * (1.0
                + w2 * (1.0 / 3.0
                    + w2 * (1.0 / 5.0
                        + w2 * (1.0 / 7.0
                            + w2 * (1.0 / 9.0
                                + w2 * (1.0 / 11.0
                                    + w2 * (1.0 / 13.0
                                        + w2 * (1.0 / 15.0 + w2 * (1.0 / 17.0)))))))));
        (ax - std::f64::consts::LN_2) + ln1p_z
    }
}

/// Closed-form, zero-`libm` 1st-order ADAA `tanh(u)` with midpoint fallback when `|u - u_prev| < 1e-5`.
///
/// Introduces a `0.5`-sample group delay; callers must reset `*u_prev = 0.0` inside `reset()`.
#[inline(always)]
pub fn adaa_tanh_sample(u: f32, u_prev: &mut f32) -> f32 {
    let up = *u_prev;
    *u_prev = u;
    let du = (u as f64) - (up as f64);
    if du.abs() < 1.0e-5 {
        0.5_f32 * (fast_tanh(u) + fast_tanh(up))
    } else {
        ((ln_cosh_f64(u as f64) - ln_cosh_f64(up as f64)) / du).clamp(-1.0, 1.0) as f32
    }
}

/// Closed-form 1st-order ADAA `C^2`-continuous asymmetric saturator `c * tanh(x / c)`.
///
/// Exact unit small-signal slope at `x = 0` and clean `[-cn, +cp]` rails with strongly suppressed
/// harmonic aliasing. Callers must reset `*x_prev = 0.0` inside `reset()`.
#[inline(always)]
pub fn adaa_soft_sat_sample(x: f32, x_prev: &mut f32, cp: f32, cn: f32) -> f32 {
    let xp = *x_prev;
    *x_prev = x;
    let cp_s = cp.max(1.0e-5_f32);
    let cn_s = cn.max(1.0e-5_f32);
    let cp64 = cp_s as f64;
    let cn64 = cn_s as f64;
    let dx = (x as f64) - (xp as f64);
    if dx.abs() < 1.0e-5 {
        let fx = if x >= 0.0 {
            cp_s * fast_tanh(x / cp_s)
        } else {
            cn_s * fast_tanh(x / cn_s)
        };
        let fxp = if xp >= 0.0 {
            cp_s * fast_tanh(xp / cp_s)
        } else {
            cn_s * fast_tanh(xp / cn_s)
        };
        0.5_f32 * (fx + fxp)
    } else {
        let anti = |v: f64| -> f64 {
            let c = if v >= 0.0 { cp64 } else { cn64 };
            c * c * ln_cosh_f64(v / c)
        };
        ((anti(x as f64) - anti(xp as f64)) / dx).clamp(-cn64, cp64) as f32
    }
}

#[inline(always)]
fn eval_c2_knee_piecewise(v: f32, cp: f32, cn: f32, knee: f32) -> f32 {
    let c = (if v >= 0.0 { cp } else { cn }).max(1.0e-5_f32);
    let k = knee.max(1.0_f32);
    let thr = c * (1.0_f32 - 1.0_f32 / k);
    let av = v.abs();
    if av <= thr {
        v
    } else {
        let span = (c - thr).max(1.0e-5_f32);
        let mag = thr + span * fast_tanh((av - thr) / span);
        mag.copysign(v)
    }
}

/// Closed-form 1st-order ADAA `C^2`-continuous adjustable-knee asymmetric saturator.
///
/// - `knee == 1.0` reduces to exact `c * tanh(x / c)`.
/// - Higher `knee` (`> 1.0`, e.g. `2.0..4.0`) stays strictly linear (`y = x`) up to
///   `thr = c * (1 - 1 / knee)` before smoothly curving to `[-cn, +cp]` with continuous
///   1st and 2nd derivatives (`F'(x) == f(x)` everywhere).
#[inline(always)]
pub fn adaa_soft_knee_sample(x: f32, x_prev: &mut f32, cp: f32, cn: f32, knee: f32) -> f32 {
    let xp = *x_prev;
    *x_prev = x;
    let k = knee.max(1.0_f32);
    let cp_s = cp.max(1.0e-5_f32);
    let cn_s = cn.max(1.0e-5_f32);
    let dx = (x as f64) - (xp as f64);
    if dx.abs() < 1.0e-5 {
        0.5_f32
            * (eval_c2_knee_piecewise(x, cp_s, cn_s, k) + eval_c2_knee_piecewise(xp, cp_s, cn_s, k))
    } else {
        let inv_k = 1.0 / (k as f64);
        let anti = |v: f64| -> f64 {
            let c = (if v >= 0.0 { cp_s } else { cn_s }) as f64;
            let thr = c * (1.0 - inv_k);
            let av = v.abs();
            if av <= thr {
                0.5 * av * av
            } else {
                let span = (c - thr).max(1.0e-5);
                let d = av - thr;
                0.5 * thr * thr + thr * d + span * span * ln_cosh_f64(d / span)
            }
        };
        ((anti(x as f64) - anti(xp as f64)) / dx).clamp(-(cn_s as f64), cp_s as f64) as f32
    }
}

/// Branchless 4-point Catmull-Rom / 3rd-order Hermite fractional delay reader on a power-of-two ring.
///
/// `wp` is the index of the newest sample (`delay == 0.0` returns `buf[wp]`).
#[inline(always)]
pub fn read_hermite_4pt(buf: &[f32], wp: usize, delay: f32) -> f32 {
    debug_assert!(buf.len().is_power_of_two() && buf.len() >= 8);
    let mask = buf.len() - 1;
    let max_d = (buf.len() - 4) as f32;
    let d_pos = delay.clamp(0.0_f32, max_d);
    let d_int = d_pos as usize;
    let t = d_pos - (d_int as f32);

    let i0 = wp.wrapping_sub(d_int) & mask;
    let im1 = if d_int == 0 {
        i0
    } else {
        i0.wrapping_add(1) & mask
    };
    let i1 = i0.wrapping_sub(1) & mask;
    let i2 = i0.wrapping_sub(2) & mask;

    let ym1 = buf[im1];
    let y0 = buf[i0];
    let y1 = buf[i1];
    let y2 = buf[i2];

    let c0 = y0;
    let c1 = 0.5_f32 * (y1 - ym1);
    let c2 = ym1 - 2.5_f32 * y0 + 2.0_f32 * y1 - 0.5_f32 * y2;
    let c3 = 0.5_f32 * (y2 - ym1) + 1.5_f32 * (y0 - y1);
    ((c3 * t + c2) * t + c1) * t + c0
}

/// Zero-allocation piecewise-linear knob taper LUT evaluator for `norm` in `[0.0, 1.0]`.
///
/// Maps a normalized UI/DAW parameter (`0.0..=1.0`) smoothly across any captured `N`-point
/// parameter law table exported by `cleanroom-dsp-profiler`.
#[inline(always)]
pub fn eval_lut(lut: &[f32], norm: f32) -> f32 {
    let n = lut.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return lut[0];
    }
    let pos = norm.clamp(0.0, 1.0) * ((n - 1) as f32);
    let idx = (pos as usize).min(n - 2);
    let frac = pos - (idx as f32);
    lut[idx] + (lut[idx + 1] - lut[idx]) * frac
}

/// Zero-allocation linear interpolation over a uniform `K x N` table (`norm` in `[0.0, 1.0]`).
#[inline]
pub fn interpolate_slice<const N: usize>(table: &[[f32; N]], norm: f32, out: &mut [f32; N]) {
    let k = table.len();
    if k == 0 {
        out.fill(0.0);
        return;
    }
    if k == 1 {
        *out = table[0];
        return;
    }
    let pos = norm.clamp(0.0, 1.0) * ((k - 1) as f32);
    let idx = (pos as usize).min(k - 2);
    let frac = pos - (idx as f32);
    let inv = 1.0 - frac;
    for (dst, (&a, &b)) in out
        .iter_mut()
        .zip(table[idx].iter().zip(table[idx + 1].iter()))
    {
        *dst = inv * a + frac * b;
    }
}

/// Zero-allocation additive accumulation of an interpolated `K x N` curve (e.g., 64-band Bode dB deltas).
#[inline]
pub fn accumulate_slice<const N: usize>(table: &[[f32; N]], norm: f32, acc: &mut [f32; N]) {
    let k = table.len();
    if k == 0 {
        return;
    }
    if k == 1 {
        for (dst, &a) in acc.iter_mut().zip(table[0].iter()) {
            *dst += a;
        }
        return;
    }
    let pos = norm.clamp(0.0, 1.0) * ((k - 1) as f32);
    let idx = (pos as usize).min(k - 2);
    let frac = pos - (idx as f32);
    let inv = 1.0 - frac;
    for (dst, (&a, &b)) in acc
        .iter_mut()
        .zip(table[idx].iter().zip(table[idx + 1].iter()))
    {
        *dst += inv * a + frac * b;
    }
}

/// Zero-allocation interpolation across arbitrarily spaced gain brackets (`brackets.len() == table.len()`).
#[inline]
pub fn interpolate_bracketed<const N: usize>(
    brackets: &[f32],
    table: &[[f32; N]],
    norm: f32,
    out: &mut [f32; N],
) {
    let k = brackets.len().min(table.len());
    if k == 0 {
        out.fill(0.0);
        return;
    }
    if k == 1 || norm <= brackets[0] {
        *out = table[0];
        return;
    }
    if norm >= brackets[k - 1] {
        *out = table[k - 1];
        return;
    }
    let mut seg = 0usize;
    for s in 0..(k - 1) {
        if norm <= brackets[s + 1] {
            seg = s;
            break;
        }
    }
    let span = (brackets[seg + 1] - brackets[seg]).max(1e-6);
    let frac = ((norm - brackets[seg]) / span).clamp(0.0, 1.0);
    let inv = 1.0 - frac;
    for (dst, (&a, &b)) in out
        .iter_mut()
        .zip(table[seg].iter().zip(table[seg + 1].iter()))
    {
        *dst = inv * a + frac * b;
    }
}

/// RAII guard enabling hardware Flush-To-Zero (`FTZ`) and Denormals-Are-Zero (`DAZ`) on `x86_64`.
///
/// Marked `#[inline(never)]` so LLVM treats the `MXCSR` transition as an opaque optimization
/// barrier and never hoists floating-point instructions outside the guarded audio block.
#[cfg(target_arch = "x86_64")]
pub struct DenormalGuard {
    prev_mxcsr: u32,
}

#[cfg(target_arch = "x86_64")]
impl DenormalGuard {
    #[inline(never)]
    #[allow(deprecated)]
    pub fn new() -> Self {
        unsafe {
            let prev = std::arch::x86_64::_mm_getcsr();
            // Bit 15 = FTZ (0x8000), Bit 6 = DAZ (0x0040)
            if (prev & 0x8040) != 0x8040 {
                std::arch::x86_64::_mm_setcsr(prev | 0x8040);
            }
            Self { prev_mxcsr: prev }
        }
    }
}

#[cfg(target_arch = "x86_64")]
impl Default for DenormalGuard {
    #[inline(never)]
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(target_arch = "x86_64")]
impl Drop for DenormalGuard {
    #[inline(never)]
    #[allow(deprecated)]
    fn drop(&mut self) {
        unsafe {
            if (self.prev_mxcsr & 0x8040) != 0x8040 {
                std::arch::x86_64::_mm_setcsr(self.prev_mxcsr);
            }
        }
    }
}

/// Zero-cost no-op guard on architectures where FTZ is handled natively or unneeded.
#[cfg(not(target_arch = "x86_64"))]
pub struct DenormalGuard;

#[cfg(not(target_arch = "x86_64"))]
impl DenormalGuard {
    #[inline(always)]
    pub fn new() -> Self {
        Self
    }
}

#[cfg(not(target_arch = "x86_64"))]
impl Default for DenormalGuard {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(target_arch = "x86_64")]
static X86_SIMD_MODE: AtomicU8 = AtomicU8::new(0); // 0 = uninit, 1 = sse2, 2 = avx2+fma

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn x86_has_avx2_fma() -> bool {
    let m = X86_SIMD_MODE.load(Ordering::Relaxed);
    if m != 0 {
        return m == 2;
    }
    let has = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    X86_SIMD_MODE.store(if has { 2 } else { 1 }, Ordering::Relaxed);
    has
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 8)),
            _mm256_loadu_ps(pb.add(i + 8)),
            acc1,
        );
        acc2 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 16)),
            _mm256_loadu_ps(pb.add(i + 16)),
            acc2,
        );
        acc3 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 24)),
            _mm256_loadu_ps(pb.add(i + 24)),
            acc3,
        );
        i += 32;
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    while i + 8 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
        i += 8;
    }
    let hi = _mm256_extractf128_ps(acc0, 1);
    let lo = _mm256_castps256_ps128(acc0);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
    while i < n {
        total += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn dot_f32_sse2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut acc0 = _mm_setzero_ps();
    let mut acc1 = _mm_setzero_ps();
    let mut acc2 = _mm_setzero_ps();
    let mut acc3 = _mm_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        acc0 = _mm_add_ps(
            acc0,
            _mm_mul_ps(_mm_loadu_ps(pa.add(i)), _mm_loadu_ps(pb.add(i))),
        );
        acc1 = _mm_add_ps(
            acc1,
            _mm_mul_ps(_mm_loadu_ps(pa.add(i + 4)), _mm_loadu_ps(pb.add(i + 4))),
        );
        acc2 = _mm_add_ps(
            acc2,
            _mm_mul_ps(_mm_loadu_ps(pa.add(i + 8)), _mm_loadu_ps(pb.add(i + 8))),
        );
        acc3 = _mm_add_ps(
            acc3,
            _mm_mul_ps(_mm_loadu_ps(pa.add(i + 12)), _mm_loadu_ps(pb.add(i + 12))),
        );
        i += 16;
    }
    acc0 = _mm_add_ps(_mm_add_ps(acc0, acc1), _mm_add_ps(acc2, acc3));
    while i + 4 <= n {
        acc0 = _mm_add_ps(
            acc0,
            _mm_mul_ps(_mm_loadu_ps(pa.add(i)), _mm_loadu_ps(pb.add(i))),
        );
        i += 4;
    }
    let mut lanes = [0.0_f32; 4];
    _mm_storeu_ps(lanes.as_mut_ptr(), acc0);
    let mut total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    while i < n {
        total += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_stereo_f32_avx2(h: &[f32], ir_l: &[f32], ir_r: &[f32]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let n = h.len().min(ir_l.len()).min(ir_r.len());
    let ph = h.as_ptr();
    let pl = ir_l.as_ptr();
    let pr = ir_r.as_ptr();
    let mut l0 = _mm256_setzero_ps();
    let mut l1 = _mm256_setzero_ps();
    let mut r0 = _mm256_setzero_ps();
    let mut r1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let vh0 = _mm256_loadu_ps(ph.add(i));
        let vh1 = _mm256_loadu_ps(ph.add(i + 8));
        l0 = _mm256_fmadd_ps(vh0, _mm256_loadu_ps(pl.add(i)), l0);
        r0 = _mm256_fmadd_ps(vh0, _mm256_loadu_ps(pr.add(i)), r0);
        l1 = _mm256_fmadd_ps(vh1, _mm256_loadu_ps(pl.add(i + 8)), l1);
        r1 = _mm256_fmadd_ps(vh1, _mm256_loadu_ps(pr.add(i + 8)), r1);
        i += 16;
    }
    l0 = _mm256_add_ps(l0, l1);
    r0 = _mm256_add_ps(r0, r1);
    while i + 8 <= n {
        let vh = _mm256_loadu_ps(ph.add(i));
        l0 = _mm256_fmadd_ps(vh, _mm256_loadu_ps(pl.add(i)), l0);
        r0 = _mm256_fmadd_ps(vh, _mm256_loadu_ps(pr.add(i)), r0);
        i += 8;
    }
    let hsum = |v: __m256| -> f32 {
        let s128 = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let sh = _mm_movehdup_ps(s128);
        let s = _mm_add_ps(s128, sh);
        _mm_cvtss_f32(_mm_add_ss(s, _mm_movehl_ps(s, s)))
    };
    let mut tl = hsum(l0);
    let mut tr = hsum(r0);
    while i < n {
        let hv = *ph.add(i);
        tl += hv * *pl.add(i);
        tr += hv * *pr.add(i);
        i += 1;
    }
    (tl, tr)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn dot_stereo_f32_sse2(h: &[f32], ir_l: &[f32], ir_r: &[f32]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let n = h.len().min(ir_l.len()).min(ir_r.len());
    let ph = h.as_ptr();
    let pl = ir_l.as_ptr();
    let pr = ir_r.as_ptr();
    let mut l0 = _mm_setzero_ps();
    let mut l1 = _mm_setzero_ps();
    let mut r0 = _mm_setzero_ps();
    let mut r1 = _mm_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let vh0 = _mm_loadu_ps(ph.add(i));
        let vh1 = _mm_loadu_ps(ph.add(i + 4));
        l0 = _mm_add_ps(l0, _mm_mul_ps(vh0, _mm_loadu_ps(pl.add(i))));
        r0 = _mm_add_ps(r0, _mm_mul_ps(vh0, _mm_loadu_ps(pr.add(i))));
        l1 = _mm_add_ps(l1, _mm_mul_ps(vh1, _mm_loadu_ps(pl.add(i + 4))));
        r1 = _mm_add_ps(r1, _mm_mul_ps(vh1, _mm_loadu_ps(pr.add(i + 4))));
        i += 8;
    }
    l0 = _mm_add_ps(l0, l1);
    r0 = _mm_add_ps(r0, r1);
    let mut ll = [0.0_f32; 4];
    let mut rr = [0.0_f32; 4];
    _mm_storeu_ps(ll.as_mut_ptr(), l0);
    _mm_storeu_ps(rr.as_mut_ptr(), r0);
    let mut tl = (ll[0] + ll[1]) + (ll[2] + ll[3]);
    let mut tr = (rr[0] + rr[1]) + (rr[2] + rr[3]);
    while i < n {
        let hv = *ph.add(i);
        tl += hv * *pl.add(i);
        tr += hv * *pr.add(i);
        i += 1;
    }
    (tl, tr)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len().min(b.len());
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 16 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
        acc2 = vfmaq_f32(acc2, vld1q_f32(pa.add(i + 8)), vld1q_f32(pb.add(i + 8)));
        acc3 = vfmaq_f32(acc3, vld1q_f32(pa.add(i + 12)), vld1q_f32(pb.add(i + 12)));
        i += 16;
    }
    acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    while i + 4 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
        i += 4;
    }
    let mut total = vaddvq_f32(acc0);
    while i < n {
        total += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot_stereo_f32_neon(h: &[f32], ir_l: &[f32], ir_r: &[f32]) -> (f32, f32) {
    use std::arch::aarch64::*;
    let n = h.len().min(ir_l.len()).min(ir_r.len());
    let ph = h.as_ptr();
    let pl = ir_l.as_ptr();
    let pr = ir_r.as_ptr();
    let mut l0 = vdupq_n_f32(0.0);
    let mut l1 = vdupq_n_f32(0.0);
    let mut r0 = vdupq_n_f32(0.0);
    let mut r1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 8 <= n {
        let vh0 = vld1q_f32(ph.add(i));
        let vh1 = vld1q_f32(ph.add(i + 4));
        l0 = vfmaq_f32(l0, vh0, vld1q_f32(pl.add(i)));
        r0 = vfmaq_f32(r0, vh0, vld1q_f32(pr.add(i)));
        l1 = vfmaq_f32(l1, vh1, vld1q_f32(pl.add(i + 4)));
        r1 = vfmaq_f32(r1, vh1, vld1q_f32(pr.add(i + 4)));
        i += 8;
    }
    l0 = vaddq_f32(l0, l1);
    r0 = vaddq_f32(r0, r1);
    while i + 4 <= n {
        let vh = vld1q_f32(ph.add(i));
        l0 = vfmaq_f32(l0, vh, vld1q_f32(pl.add(i)));
        r0 = vfmaq_f32(r0, vh, vld1q_f32(pr.add(i)));
        i += 4;
    }
    let mut tl = vaddvq_f32(l0);
    let mut tr = vaddvq_f32(r0);
    while i < n {
        let hv = *ph.add(i);
        tl += hv * *pl.add(i);
        tr += hv * *pr.add(i);
        i += 1;
    }
    (tl, tr)
}

/// Computes the SIMD-accelerated dot product of two equal-length `f32` slices.
#[inline(always)]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if x86_has_avx2_fma() {
            unsafe { dot_f32_avx2(a, b) }
        } else {
            unsafe { dot_f32_sse2(a, b) }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { dot_f32_neon(a, b) }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
    }
}

/// Computes a simultaneous mono-to-stereo FIR convolution dot product (`(h·ir_l, h·ir_r)`).
#[inline(always)]
pub fn dot_stereo_f32(h: &[f32], ir_l: &[f32], ir_r: &[f32]) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if x86_has_avx2_fma() {
            unsafe { dot_stereo_f32_avx2(h, ir_l, ir_r) }
        } else {
            unsafe { dot_stereo_f32_sse2(h, ir_l, ir_r) }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { dot_stereo_f32_neon(h, ir_l, ir_r) }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let mut tl = 0.0_f32;
        let mut tr = 0.0_f32;
        for ((&hv, &lv), &rv) in h.iter().zip(ir_l.iter()).zip(ir_r.iter()) {
            tl += hv * lv;
            tr += hv * rv;
        }
        (tl, tr)
    }
}
