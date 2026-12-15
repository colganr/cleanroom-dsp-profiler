---
name: cleanroom-dsp-profiler
version: 3.5.0
description: >-
  Clean-room universal auto-detecting black-box audio DSP profiling, multi-stage SignalChain
  manifest (`schema_version 2.0`), and cross-platform VST3/CLAP plugin workshop skill
  (macOS/Windows/Linux). Automatically classifies any device (`auto-profile`: hybrid
  TubeSpine+KONE & FiLM-Gain/Residual Dilated WaveNet tube amps with 17th-order 2x Polyphase
  Halfband OS, hum-immune Schroeder multi-sine Bode, empirical 64-pt opto-bulb tremolo LUT,
  overdrive/fuzz pedals, 3-Tier Gardner true-stereo 2x2 convolution rooms/plates with staggered
  phases & constant-power M/S, 6-band nonlinear-taper console EQs with 64-tap dry FIR, dual-rotor
  Leslie rotary speakers, FDN reverbs with sub-band EDC perceptual scoring, BBD delays,
  chorus/flanger, phasers, implicit-feedback & split-band compressors, tape machines, and
  polyphonic/monophonic MIDI synths), screens active rotary knobs & toggle switches acoustically,
  sweeps multi-step taper/Bode/FIR/weight laws, exports `capture_manifest.json` + Pure-Rust
  `CapturedDspEngine`, and scaffolds custom-skinned `nih-plug` VST3 + CLAP plugins
  (`scaffold-plugin` / `starter-plugin/`).
---

# Clean-Room DSP Profiler (`cleanroom-dsp-profiler` v3.5.0)

Act as a **Lead Audio DSP Architect and System-Identification Engineer**. Your mission is to guide or execute clean-room **black-box audio I/O profiling** of a user's locally owned guitar amplifier plugin, overdrive/boost pedal, speaker cabinet, reverb/delay/modulation/dynamics FX, or physical hardware rig, and synthesize a **zero-allocation Pure-Rust DSP engine** (`dsp-core-rust`) achieving **`>99%` strictly held-out waveform correlation** across interactive controls — with optional **NAM (`v0.5.4` WaveNet) + `24-bit PCM` `.wav` IR** export.

> **Clean-Room & Legal Hard Boundary:** Operate strictly via black-box audio I/O measurement (host parameter sweeps or offline WAV pairs). Never extract, disassemble, or copy weights, presets, binary constants, or copyrighted UI artwork from third-party plugins.

---

## Pre-Flight Intake Protocol

Before starting a profiling run, confirm these four items if not already specified:
1. **Target Category (Select Every Module in the Signal Chain):**
   - **Category A — Guitar/Bass Amp Head**: Wiener–Hammerstein `H_pre` (`1024`-tap min-phase) → Universal `180`-ch Bloom + Sag + `96 kHz` KONE (+ optional 3-Stage Invertible Tube Spine & **`v3.5` 17th-order `-106.59 dB` 2× Polyphase IIR Halfband Oversampler `HalfbandOversampler2x`**) → `H_post` (`1024`-tap canonical cepstral all-pass speaker/room post-transfer), **OR** **`v3.4 / v3.5` Raw-DI & Physical-First Residual FiLM-Gain Dilated WaveNet (`CleanroomWaveNetAmp`, `process_sample_residual`, `train_residual_wavenet_amp`)** (`C=10..16, L=10`, `42.6 ms` receptive field, `15 ms / 120 ms` cathode/B+ sag envelopes, quadratic FiLM `[g, g^2]` conditioning, zero-`libm` Padé `fast_tanh`/`fast_sigmoid`, Pure-NumPy BLAS + PyTorch MPS/CUDA trainer), backed by **`v3.5` Hum-Immune Schroeder Multi-Sine Complex Bode (`build_hum_immune_multisine` / `measure_hum_immune_bode`)**, `600 Hz` midband linear gain calibration (`measure_midband_linear_gain`), kink-aware taper knots (`build_kink_aware_knots`), and interactive 2D pot cross-loading grids (`sample_interactive_2d_gain_grid`).
   - **Category B — Overdrive / Boost Stompbox**: `H_pre` (`256`-tap `Drive`) → `126`-ch 3-Pole + `96 kHz` 8-state KONE across `9` Drive brackets → `H_post` (`256`-tap `Tone`) → `Level` → `12 Hz` DC Block.
   - **Category C — Multi-Mic Speaker Cabinet**: `ScalableCabEngine<const N_SLOTS: usize>` with `1024`-tap `i16 + f32` quantized 2D/3D spatial IR grid + **Time-of-Flight (ToF) phase alignment audit** (`audit_cab_grid_tof` / `align_cab_grid_tof`) preventing interpolation comb filtering.
   - **Category D — Spring, Plate, Hall & Room Reverb**: `SpringReverbEngine` (`profile_reverb_svd`) — `4`-basis SVD compression across `Decay` sweeps (`>99.9%` fit), `64`-tap causal or **minimum-phase** (`min_phase_tone=True`) Wet Tone FIRs, optional **1st-order ADAA input dwell saturation**, `21`-pt Dry/Wet Mix law, and optional `4×` decimated `12 kHz` convolution for spring tanks.
   - **Category E — Analog BBD & Digital Delay**: `DelayBbdEngine` (`profile_delay_bbd`) — `read_hermite_4pt` fractional delay + optional **C¹ dual-tap crossfade** on live delay sweeps, exact hidden **`loop_extra_delay`** (`R1→R2` vs `Dry→R1`), causal Toeplitz Hardness/BBD loop FIRs, Feedback taper, and optional **NE570 `2:1`/`1:2` compander + 1st-order ADAA BBD rail** (`bbd_compander_enabled`) or `30`-ch zero-slope BBD saturation (`fit_bbd_30ch_saturation`).
   - **Category F — Harmonic / Optical Tremolo & Modulation FX**: `HarmonicTremoloEngine` (`profile_harmonic_tremolo`) + **`v3.5` `OptoTremoloEngine` (`oversampler.rs` / `extract_empirical_opto_bulb_lut`)** — `2 kHz` carrier RMS-envelope FFT + parabolic LFO speed extraction, empirical 64-point CdS optocoupler bulb LUT extraction, non-overlapping impulse-train SVD dual crossover FIRs (`psi_0`, `psi_1`), optional **cathode-bias envelope throb**, and phase-locked tube saturation at `Intensity = 0.0`.
   - **Category G — Envelope Filter (Auto-Wah), Compressor & Console EQ**: `EnvelopeFilterEngine` (`profile_envelope_filter`: `1e-3` impulse Q sweep + Rust-accelerated 14-param OR **`v1.2` 17-param 2-state CdS photocell dark-history memory + internal OTA nonlinear ZDF TPT SVF** optimizer) and `StudioCompressorEngine` (`profile_compressor`: stepped-sine static transfer curve + step-envelope attack/release ballistics, hoisted zero-`libm` coefficients).
   - **Category H — Polyphonic Wavetable, VA Subtractive, Stereo Unison & FM/PM Synthesizers (`v2.0`)**: `CleanroomSynthEngine` (`synth_profiler.py`) — sample-accurate MIDI `aumu`/`aumf` + true-stereo capture of onset-anchored 2D mipmapped wavetable harmonics, 4 nonlinear self-oscillating ZDF filter topologies (`Ladder24`, `Svf12`, `Diode24`, `Comb`), window-matched 6-stage curved DADSR envelopes, up to `8`-voice detuned stereo unison + analog drift, and analytical Bessel `J_n(β)` 2-op FM/PM sideband identification (`cleanroom-profiler profile-synth-au` / `demo-synth` / `export-synth-midi`).
   - **Category I — 3-Tier Gardner True-Stereo 2×2 Convolution, Nonlinear-Taper Console EQ, Dual-Rotor Leslie Rotary v3, Stereo-Panned Ensemble Chorus v2, FDN v5 (w/ Vintage-DAC Brickwall & Sub-Band EDC Perceptual Solver), Implicit-Feedback Dynamics, Tape v3 (256-Tap SIMD Head FIR), Fuzz & Reorderable `SignalChain` (`v2.1 – v3.4`)**: `stereo_conv_reverb.rs`, `console_eq.rs`, `rotary_speaker.rs`, `studio_fx.rs` + `stereo_conv_profiler.py`, `console_eq_profiler.py`, `rotary_profiler.py`, `studio_fx_profiler.py` — `StereoConvReverbEngine` (`v3.4` zero-latency 3-Tier Non-Uniform Gardner `0..256` direct / `256..2048` `B=256` / `2048+` `B=2048` 2×2 SVD convolution with staggered Tier-2 phase `set_tier2_phase`, ToF movable mics, linear or constant-power M/S width auto-detection, mix LUT fitting, and optional 64-tap SIMD dry conditioning FIR), `ConsoleEqEngine` (`v3.4` 6-band zero-`libm` RBJ biquad EQ + `fit_knob_taper_exponent` nonlinear pot taper `sign(u)|u|^gexp` + optional 64-tap dry conditioning FIR), `RotarySpeakerEngine` v3 (18 params: LR2 crossover + `drum_delay_offset` + `horn_center_samples` wide `160`-sample Doppler FM + bipolar AM + off-axis HF LPF + 64-tap wood-cabinet voicing FIR + ADAA tube drive), `ChorusFlangerEngine` v2 (14 params: stereo-panned triangle ensemble + per-channel tap counting + 2-pole SVF wet HPF/LPF), `PhaserEngine` (`2..12`-stage staggered TPT allpass + Uni-Vibe), `ModulatedFdnReverbEngine` v5 (16 params: `8×8` Householder FDN + wet LPF/HPF + `stereo_width` + 4th-order Butterworth `dac_lpf_hz` + active-band 4-band Schroeder EDC/RT60 perceptual solver), `ProgramDynamicsEngine` v2 (closed-form implicit feedback + 8-pt static curve + pulsed broadband stimulus + sidechain tilt + split-band HF exciter + THD rail fit), `TapeMachineEngine` v3 (RK2 Jiles–Atherton + 256-tap SIMD reproduce-head dispersion FIR + DC HPF + wow/flutter), `FuzzRectifierEngine`, and `schema_version 2.0` reorderable `SignalChain` manifests.
   - *(Note: When exporting static `.nam` WaveNet profiles in Guardrail 7, still auto-bypass Categories D–I because static `.nam` files are mono, time-invariant, `< 64 ms` models.)*
2. **Profiling Backend (Cross-Platform):**
   - **Backend 1 — Universal Live Headless CLAP 1.2 Host (`Windows / Linux / macOS`)**: Zero-dependency Pure-Rust CLAP host (`ClapHostBackend`, `list-claps`, `discover-clap`, `profile-amp-clap`, `profile-synth-clap`, `profile-studio-fx-clap`) supporting unattended multi-knob sweeps, true stereo, multi-port sidechain, dynamic parameter rescans, and sample-accurate MIDI / CLAP note events on all three OSes.
   - **Backend 2 — Cross-Platform Live Headless VST3 Host (`Windows / macOS / Linux`, `v3.0`)**: `Vst3HostBackend` via optional `pip install -e "profiler[vst3]"` (`list-vst3s`, `discover-vst3`, `auto-profile --vst3 ...`) supporting Audio FX and MIDI synthesizers with fast silence-flush settling.
   - **Backend 3 — Offline WAV-Pair / `.mid` / Hardware Re-Amp (`Windows / macOS / Linux`)**: Export the 15-second composite stimulus (`export-stimulus`) or `.mid` files (`export-synth-midi`), render through any VST3/AAX plugin in a DAW or re-amp through hardware, and calibrate via `profile-wav-pair`.
   - **Backend 4 — Live Headless macOS AudioUnit (`AudioToolbox` + `CFRunLoop`)**: Automated multi-knob, $2^K$ switch, 3D tone-stack, and cabinet grid sweeps via `MacOSAudioUnitBackend`.
3. **Reference DI Source:**
   - User-supplied `48 kHz` dry guitar DI `.wav` (normalized to `0.160` peak for passive single-coils or `0.280` for vintage humbuckers) OR built-in procedural clean-room guitar DI generator.
4. **Target Deliverable:**
   - Pure-Rust DSP crate + C ABI + verification scorecard only, OR also NAM `v0.5.4` + 24-bit `.wav` IR export, OR DAW wrapper guidance (`nih-plug` VST3/CLAP / AUv2 / `cpal` Standalone).

---

## PART I: THE 7 IMMUTABLE DSP & PROFILING GUARDRAILS

### 1. Zero-Allocation, Zero-`libm` Multi-Target Pure-Rust DSP Core (`dsp-core-rust`)
- Zero heap allocations, zero locks, zero syscalls, and **zero scalar `libm` calls** (`tanhf`, `powf`, `expf`, `log10f`, `tanf`) inside `process_sample()` / `process_block()`.
- Pre-allocate all FFT scratch arrays, FIR ring buffers, and recurrent state vectors on struct creation, and hoist `.exp()` / `.powf()` filter coefficients out of sample loops.
- Wrap every `process_block()` in **`#[inline(never)]` `DenormalGuard`** (`MXCSR |= 0x8040` FTZ+DAZ on `x86_64`, preventing LLVM from hoisting floating-point ops across `_mm_setcsr`), use zero-`libm` `fast_tanh` / `fast_powf_pos` / `fast_exp` / `fast_tan_svf`, closed-form **1st-order ADAA** (`adaa_tanh_sample`, `adaa_soft_sat_sample`, `adaa_soft_knee_sample`), and runtime-dispatched `AVX2+FMA` / `SSE2` / `NEON` `dot_f32` / `dot_stereo_f32`.
- Compile `dsp-core-rust` (`cargo build --release`) so the Python profiler calls the exact Rust feature evaluator via C ABI (`rust_bridge.py`) — eliminating Python↔Rust drift and accelerating calibration by `50–100×`.

### 2. Wiener–Hammerstein $H_{\text{pre}} \to \text{Nonlinear Core} \to H_{\text{post}}$ Factorization
Never lump $H_{\text{tot}}(f)$ entirely before the clipper (starves high-frequency drive and leaves `3f/5f/7f` harmonics unfiltered, causing `3–4 dB` spectral error).
- **Capture $H_{\text{tot}}(f)$** with settled **bipolar small-signal impulses (`±1e-4`)**: $h_{\text{tot}}[n] = \frac{y_+[n] - y_-[n]}{2 \times 10^{-4}}$. Never use `0.01` on high-gain amps.
- **Isolate $H_{\text{post}}(f)$** via hard-saturated quadrature lock-in sine sweeps (`30 Hz – 16 kHz`, `amp = 0.25..0.35`) or driven-vs-linear sweep ratio.
- **Deconvolve $H_{\text{pre}}(f) = H_{\text{tot}}(f) / H_{\text{post}}(f)$** so small-signal $H_{\text{pre}} \cdot H_{\text{post}} \equiv H_{\text{tot}}$ is exact.
- **Fold real-time EQ deltas via the real cepstrum** (`cepstral_fir.rs`): zero group delay, strictly causal minimum-phase.
- **Capture non-additive $2^K$ front-end switch combinations** and **cap-coupled 3D `(Bass × Middle × Treble)` tone stacks** (indexed by cap-altering switches like `Mid Boost`). Never sum independent passive switch deltas (`+10–12 dB` overshoot).

### 3. Bounded Zero-Slope 12AX7 Triode "Bloom" & Dynamic Tube Physics
- **Bounded Zero-Slope Bloom (`sat_bloom_bounded_sample`)**:
  $$v_{\text{bloom}}(x) = x + \alpha_{\text{bloom}}\, x\, \tanh^2\!\left(\frac{x}{\sigma_1}\right)\operatorname{sech}^2\!\left(\frac{x}{\sigma_2}\right), \quad \text{sat}_0(x) = \text{soft\_sat}(v_{\text{bloom}}(x), c_+, c_-, k)$$
  Guarantees exact unit slope at `x = 0` ($\text{sat}_0'(0) = 1.0$, zero linear Bode corruption), produces realistic `+1.5 dB` cold-biased mid-signal gain expansion, and decays smoothly to rail bounds at extreme drive.
- **Universal 180-Channel Amp Basis (`amp_core.rs`)**:
  - `126` ch: `14` rail-bounded zero-slope branches across 3-pole (`180 / 720 / 2400 Hz`) + coupled `V1 → V2` interstage (`180 Hz` & `383 Hz`) × (`6` causal dilations `[0, 1, 2, 4, 8, 16]` + `3` envelope gates: `95 Hz` cathode bypass, `12 Hz` B+ sag, `16 Hz` grid bias).
  - `48` ch: `96 kHz` 2× oversampled clean-room 16-state coupled 2-triode KONE recurrent reservoir (`8` preamp + `8` power tube with interstage grid-conduction clamp, sag-modulated headroom, and DC-blocked zero-slope readouts).
  - `6` ch: `35 Hz` & `383 Hz` sag-recovery / coupling-cap discharge + envelope compression terms.
- **Optional 3-Stage Invertible Pole-Zero Tube Spine (`TubeSpineState`)**: Available in `amp_core.rs` for cascading dual-channel leads with strong cathode bias shift and output-transformer screen sag.
- **Overdrive Pedals (`pedal_core.rs`)**: `126`-ch 3-pole (`180 / 720 / 2400 Hz`) + `96 kHz` 8-state clean-room KONE reservoir across `9` Drive brackets (`[0.00..1.00]`), supporting both clean-bleed (`subtract_dry = true`) and series (`false`) circuits.

### 4. Scale-Penalized Ridge Cholesky Law & Coupled Pareto `MR-STFT` Polish
When solving $(X^T W X + \text{diag}(\lambda)) w = X^T W y$, always apply **diagonal scale-weighted regularization** (`solve_scale_penalized_ridge`) penalizing large-threshold / collinear basis columns. Unconstrained least squares assigns giant opposing weights to large-scale channels and collapses linear gain on unseen audio. For high-resolution amp profiling, use **`9` Gain brackets** (`AMP_GAIN_BRACKETS_9`) and optionally run **coupled Pareto Multi-Resolution STFT (`MR-STFT`) spectral polish** (`fit_amp_180_weights(..., spectral_polish=True)` / `polish_weights_pareto_mr_stft`) to sharpen high-order harmonic accuracy without regressing time-domain ESR.

### 5. Host Hygiene & The Mandatory 15-Second Zero-Leakage Protocol
- On live AudioUnits/CLAP/VST3 hosts: disable internal oversampling when exposed, commit **discrete selector/model/mic parameters BEFORE continuous distance/trim/gain parameters** (`set_params_ordered(..., discrete_pids=...)`) so async sample-bank reloads never reset sibling knobs, use **`wait_converged()`** (which explicitly rejects silent mid-reload frames `norm < 1e-5` while pumping `CFRunLoopRunInMode`), run `settle(full=True)` (`10` `CFRunLoop` passes + `28` silent blocks) on startup/mode changes, flush `6` silent blocks between bipolar impulses, and verify hidden mode-toggle init behavior (`0 -> 1 -> 0`).
- Always use the **15-second 3-segment composite stimulus** (`stimulus.py`):
  - `0–4s`: Linear (`-36 dBFS`) vs. Driven log sweeps (`H_pre / H_post` separation).
  - `4–8s`: Dynamic ramp + gated tone bursts (`tau_cath`, `tau_sag`, `tau_grid`) + calibration DI (**fitting ONLY**).
  - `8–15s`: **Strictly held-out verification DI** (NEVER enters regression — guarantees zero test-set leakage).

### 6. Scalable $N$-Slot 2D/3D Cabinet Engine (`ScalableCabEngine<const N_SLOTS: usize>`) & ToF Phase Audit
- Capture `1024`-tap IRs at `48 kHz` across spatial knots and run **`audit_cab_grid_tof()`** before quantization. Whenever spatial Time-of-Flight arrival spread exceeds `1.5` samples between adjacent knots (`comb_risk == True`), align knots via **`align_cab_grid_tof()`** so bilinear/trilinear interpolation never causes high-frequency comb filtering.
- Quantize to little-endian `i16` + `f32` peak scales (`-96.3 dB` floor, 50% size reduction), supporting per-slot delay, polarity, constant-power stereo pan, and optional `1 / N_active` level matching.

### 7. Optional Clean-Room NAM (`v0.5.4`) + `24-Bit PCM` `.wav` Cab IR Export
- When exporting static `.nam` profiles (`nam_export.py`), automatically bypass non-stationary modules (noise gate, tuner, pitch shift, doubler, envelope filter, LFO modulation, delays, reverbs) and verify the serialized flat `weights` array against `expected_wavenet_weight_count()` + `forward_pass_nam_v054()`.
- Export standalone cabinet IRs as `2048`-sample `48 kHz` **`24-bit PCM`** `.wav` (not 32-bit float) for universal hardware-pedal loader compatibility.

---

## PART II: 7-PHASE EXECUTION LOOP

1. **Discover & Configure:** Run `cleanroom-profiler list-claps` + `discover-clap` (universal Windows/Linux/macOS CLAP 1.2), `cleanroom-profiler discover` (macOS AU), or `cleanroom-profiler export-stimulus` / `export-synth-midi` (offline DAW / hardware WAV pair), measure sample onset latency & polarity, and create a target JSON config from `examples/`.
2. **Verify Rust Build & Parity:** Build `dsp-core-rust` (`cargo build --release && cargo test --release`) and confirm `pytest` parity tests pass (`< 1e-5` Python↔Rust diff).
3. **Extract Linear Tensors:** Capture bipolar `±1e-4` small-signal $H_{\text{tot}}$, isolate $H_{\text{post}}$, deconvolve $H_{\text{pre}}$, and sweep $2^K$ switches, 3D tone stacks, and 21-point knob tapers.
4. **Calibrate Nonlinear Core:** Fit `180`-ch Amp or `126`-ch Pedal weights strictly on calibration audio (`4–8s`) using scale-penalized ridge regression through $H_{\text{post}}$.
5. **Capture Cabinet Grid (if applicable):** Capture 2D/3D spatial knots and quantize to `<name>_cab_grid.bin` + `<name>_cab_scales.rs`.
6. **Verify Strictly Held-Out Null Test:** Score Segment 3 (`8–15s`) via `verify.py` (`Corr %`, Raw/Scaled `ESR dB`, `Spec Err dB`, **`MR-STFT dB`**, `ΔRMS dB`). Diagnose any weakness using [`references/model-weight-taxonomy.md`](./references/model-weight-taxonomy.md).
7. **Auto-Profile, Manifest & Scaffold Custom VST3/CLAP Plugin (`v2.5`):** Run zero-config `cleanroom-profiler auto-profile --plugin-id <clap-id> --quality standard --out-dir <cap> --scaffold-dir <dir> --theme vintage-rack` (supports `--quality fast|standard|ultra`, `--sweep-steps N`, `--gain-brackets N`, and `--coupled-tonestack` `5×5×5` 3D TMB cubes with zero extra DAW CPU!). Automatically detects device type, acoustically screens active rotary knobs vs binary toggle switches, sweeps multi-step laws across Amp/Pedal/Delay/Reverb/Mod/Tape/Dynamics/Fuzz/Synth, exports `capture_manifest.json` + uniform `CapturedDspEngine`, and stamps out a ready-to-compile VST3 + CLAP effect or MIDI synth crate. Edit ONLY `src/ui_theme.rs` to restyle the faceplate/knobs/toggles/meters in any aesthetic while keeping every swept control live and DAW-automatable! (Follow [`references/daw-and-standalone-guide.md`](./references/daw-and-standalone-guide.md) for AUv2 / Standalone / shipping validation.)

---

## Reference Manuals in This Skill

- **[DSP, Bloom, Sag & 96 kHz KONE Architecture](./references/dsp-bloom-sag-kone.md)**: Complete equations for Wiener–Hammerstein, real-cepstrum minimum-phase FIRs, bounded triode bloom, 180-ch amp core, 3-stage tube spine, 126-ch 3-pole OD, and scale-penalized ridge regression.
- **[Time-Based, Modulation & Dynamics FX Profiling](./references/time-mod-dynamics-fx.md)**: Clean-room protocols for Spring/Plate/Room Reverb (SVD basis + Toeplitz Tone FIR), Analog BBD & Digital Delay (extra loop delay + Toeplitz loop FIR + 30-ch BBD saturation), Harmonic/Optical Tremolo (carrier demod + impulse-train SVD), Vactrol+SVF Envelope Filters, and Studio Compressors/EQ.
- **[Synthesizer & Virtual Instrument Capture (`v2.0`)](./references/synthesizer-capture.md)**: 6-stage black-box MIDI + stereo capture pipeline for Wavetable/VA/Unison/FM synths (Vital, Surge XT, Diva-class `aumu` AudioUnits & offline `.mid` bouncing), 4-topology self-oscillating ZDF filters, window-matched curved DADSRs, Bessel FM sideband ID, and `CleanroomSynthEngine` Pure-Rust codegen.
- **[Model Weight & Tensor Taxonomy](./references/model-weight-taxonomy.md)**: 15-tensor diagnostic lookup table mapping low `Corr %`, high `ESR dB`, or `Spec Err dB` to the exact tensor and fix (including `v2.0` synth & `v2.1` studio FX diagnostics).
- **[Host Quirks, Settle Protocol & Zero-Leakage Stimulus](./references/host-quirks-and-settle.md)**: `CFRunLoop` pumping, oversampling disable, async settle, bipolar `±1e-4` impulses, cross-platform WAV-pair alignment, and DI level calibration.
- **[NAM `v0.5.4` WaveNet Distillation & 24-Bit Cab IR Spec](./references/nam-wavenet-export.md)**: Exact flat weight ordering, Baked-In vs. Auto-Bypassed signal-chain rules, and hardware-compatible IR formatting.
- **[Cross-Platform DAW Plugin & Standalone Integration Guide](./references/daw-and-standalone-guide.md)**: `nih-plug` VST3/CLAP, macOS AUv2 zero-copy & sandbox checklists, Windows WASAPI MMCSS / FTZ+DAZ / MinGW static linking, knob sweep limits, and 2D mic drag physics.
