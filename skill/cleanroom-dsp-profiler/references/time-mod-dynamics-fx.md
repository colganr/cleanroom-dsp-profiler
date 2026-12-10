# Profiling Time-Based, Modulation & Dynamics FX

Static nonlinear models (like 180-ch KONE or `.nam` WaveNets) assume time-invariant, short-memory responses (`< 64 ms`). Reverbs, delays, LFO modulation pedals, envelope filters, and compressors violate those assumptions in specific, physically structured ways—requiring dedicated clean-room system-identification protocols.

All five engines below have matching **NumPy-only Python profilers** (`profiler/amp_profiler/time_mod_fx.py`) and **zero-allocation Pure-Rust starter engines** (`dsp-core-rust/src/`).

---

## 1. Spring, Plate, Hall & Room Reverbs (`SpringReverbEngine` + `profile_reverb_svd`)

### Why Naive Single-IR Capture Fails
Storing 21 full-length `1.0s` (`49,152`-sample) IRs across a `Decay` knob wastes `4+ MB` per tank and cannot smoothly interpolate `Decay` or `Tone` in real time.

### Proven Clean-Room Protocol
1. **Separate Mix Law First (`dry_gain_21`, `wet_gain_21`):**
   - Measure `100% Dry` (`Mix = 0.0`) and `100% Wet` (`Mix = 1.0`) reference impulses.
   - Across `21` `Mix` points, estimate wet gain from the reverb tail (`samples [32..4096]`, zero dry contamination) via dot-product projection, and extract dry gain from tap `0` residual.
2. **Low-Rank SVD Basis Compression Across `Decay` (`4` Orthogonal Basis IRs):**
   - Set `Mix = 1.0`, `Tone = 1.0`, and sweep `Decay` across `21` steps (`0.00..1.00`), capturing settled impulses (`49,152` samples = `1.024s` @ `48 kHz` for outboard spring tanks; `32,768` samples for studio plates; `8,192` samples for room mics).
   - Stack into matrix $M \in \mathbb{R}^{L \times 21}$ and compute thin SVD $M = U \Sigma V^T$.
   - Retain the top `4` basis vectors (`basis_4 = U[:, :4].T`) and `21 × 4` projection weights (`weights = (S[:4, None] * Vt[:4, :]).T`). Typically achieves **`99.92% – 99.98%`** reconstruction correlation across every decay setting!
3. **Causal / Minimum-Phase Toeplitz Wet Tone FIR (`tone_fir_21`, `64` taps):**
   - Fix `Decay = 0.65`, capture reference tail `ref` at `Tone = 1.0`, then sweep `Tone = 0.00..1.00` and solve the Tikhonov + smoothness-regularized causal Toeplitz system:
     $$(X^T X + \lambda I + \alpha D^T D)\, h_{\text{tone}} = X^T y_{\text{tone}}$$
   - Pass `min_phase_tone=True` (`v1.2+`) to fold each deconvolved tone magnitude through the real cepstrum into a strictly zero-excess-phase minimum-phase FIR.
   - Achieves `99.5% – 99.999%` spectral/time accuracy with a tiny `64`-tap SIMD FIR.
4. **ADAA Input Dwell Saturation (`dwell_sat_enabled`) & `4×` Decimated Spring Tank:**
   - Real tube-driven spring tanks gently saturate high-amplitude pick attacks before the transducer coil. Enable `dwell_sat_enabled = true` in `SpringReverbEngine` (`v1.2+`) to apply closed-form 1st-order ADAA asymmetric saturation (`adaa_soft_sat_sample`) before tank convolution.
   - Real mechanical spring tanks roll off sharply above `4.5–5.5 kHz`. Enabling `decimate_4x = true` boxcar-decimates to `12 kHz` (`6 kHz` Nyquist) and linearly upsamples back to `48 kHz`, cutting convolution CPU by **`16×`** with zero audible loss! Use `decimate_4x = false` for bright studio plates and room mics. *(For ultra-long `4–8s` lush hall/studio tails where static SVD IRs become too long, pair early-reflection convolution with a modulated Hybrid DiffFDN late tail.)*

---

## 2. Harmonic / Optical Tube Tremolo & Dual-Band Modulation (`HarmonicTremoloEngine` + `profile_harmonic_tremolo`)

### Why Static Sweeps Fail
A free-running LFO shifts phase continuously between captures, so naive impulse or waveform subtraction averages out to mush.

### Proven Clean-Room Protocol
1. **Exact LFO Speed (`Hz`) via 2 kHz Carrier Envelope Demodulation:**
   - Set `Intensity = 0.85` (strong modulation), feed a `3–4s` `2 kHz` sine carrier at each `Speed` knob step, take a `1 ms` moving-RMS envelope, subtract DC, apply a Hann window, and run FFT + **3-bin log-parabolic peak interpolation** to resolve exact LFO frequency to `±0.01 Hz`.
2. **Non-Overlapping Impulse-Train SVD Crossover Extraction (`psi_0`, `psi_1`):**
   - Set `Speed = 0.50` (~`3–5 Hz` = `6–10` full LFO cycles over `2.0s`).
   - Send a **non-overlapping impulse train** (`200` impulses/sec, `step = 240` samples > `128`-tap FIR length, `amp = 0.01`) across every `Intensity` step (`0.00..1.00`).
   - Slice all `~400` instantaneous `128`-tap responses per step into matrix $A$ and run SVD: the top **2 singular vectors (`psi_0`, `psi_1`)** capture **`>99.99%` of total crossover energy**!
   - Project each `Intensity` step's snapshots onto `psi_0` and `psi_1` to extract exact `c0_mean`, `c0_amp`, `c1_mean`, `c1_amp` modulation curves.
3. **Phase-Locked Tube / VCA Saturation (`Intensity = 0.0`) & Cathode-Bias Throb (`v1.2+`):**
   - Set `Intensity = 0.0` so LFO modulation is strictly zero (`100%` phase-locked!), align lag against `conv(cal_stim, psi_0)`, and fit the optional zero-slope saturation residual (`15` ch or `180` ch) with scale-penalized ridge regression.
   - For vintage bias-modulated tube tremolos where loud chords subtly compress modulation depth, enable `bias_throb_depth > 0.0` in `HarmonicTremoloEngine` (`14 Hz` envelope modulation coupled to LFO phase).

*(Tip for Analog BBD Chorus / Vibrato: use the same 2 kHz carrier demodulation to measure LFO rate, plus a `1 kHz` FM instantaneous-phase unwrap `np.unwrap(np.angle(hilbert(y)))` to extract exact peak delay-time modulation depth in milliseconds!)*

---

## 3. Analog BBD & Studio Digital Delays (`DelayBbdEngine` + `profile_delay_bbd`)

### The Hidden Trap Almost Everyone Misses: `loop_extra_delay`
In many real analog BBD and digital delay plugins, the spacing between the first echo (`R1`) and second echo (`R2`) is **NOT** equal to `Dry → R1` — anti-aliasing, clock-aperture, or DSP loop framing adds **`24–33` extra samples** (`loop_extra_delay = (R2 - R1) - (R1 - Dry)`). Ignoring this causes comb-filtering and rhythmic drift on multi-repeat tails!

### Proven Clean-Room Protocol
1. **Measure Dry Gain (`Mix = 0`), Delay Time Law (`delay_samples_21`), and `loop_extra_delay`:**
   - Capture an impulse at `Mix = 1.0`, `Feedback = 0.55`, locate `R1` and `R2` peaks, and compute `loop_extra_delay = (r2_abs - r1_abs) - (r1_abs - dry_pk)`.
   - Sweep `Time` across `21` steps at `Feedback = 0.0` to map exact sample delay law (watch for integer-ms stepping vs. continuous curves!).
2. **Capture Base Wet Reconstruction FIR (`64` taps) & Loop / Hardness / BBD Aperture FIRs (`21 × 64` taps):**
   - Extract the causal `R1` impulse (using causal `0.1%`-of-peak leading tap detection, not raw `argmax`!) as `wet_base_fir`.
   - If the delay has a `Hardness` / `Tone` knob, deconvolve each `Tone` step against `Tone = 1.0` via `_solve_causal_toeplitz_fir`. If fixed analog BBD, deconvolve `R2` against `R1` (`R2 / ||R2||` vs `R1`) to extract the exact per-repeat darkening filter!
3. **Map Feedback Gain Taper (`fb_gain_21`), NE570 Compander + ADAA Rail (`v1.2+`), & 30-Ch BBD Saturation:**
   - Sweep `Feedback` (`0.00..1.00`) and compute `||R2|| / ||R1||` per step.
   - **NE570 Compander + 1st-Order ADAA BBD Rail (`bbd_compander_enabled = true`):** Classic MN3005/MN3205 analog delays wrap the BBD line inside a loop-stable unity-steady-state `2:1` compressor (`(V_ref / env_c)^0.5`) → 1st-order ADAA BBD bucket rail (`adaa_soft_sat_sample`) → `1:2` expander (`(env_e / V_ref)^0.5`). Pair with **`delay_xfade_enabled = true`** for click-free C¹ raised-cosine dual-tap crossfades during DAW delay-time automation.
   - Alternatively (or in series), drive the delay at `Feedback = 0.0`, `Mix = 1.0` with a multi-level calibration riff (`peak = 0.45`) and fit the `30`-channel (`6` knee ratios × `5` causal dilations `[0, 1, 2, 4, 8]`) zero-slope saturation core (`fit_bbd_30ch_saturation`).

---

## 4. Dynamic Envelope Filter / Auto-Wah (`EnvelopeFilterEngine` + `profile_envelope_filter`)

### Proven Clean-Room Protocol
1. **Small-Signal `Peak` / Resonance Q Sweep (`1e-3` Impulses):**
   - Sweep `Peak` across `21` steps with tiny `1e-3` impulses (so the envelope detector barely opens) and extract equivalent 2-pole SVF resonance $Q = \max |H(f)| / |H_{\text{DC}}|$.
2. **Multi-Corner Vactrol + TPT 2-Pole SVF Optimization (`14`-Param Classic or `17`-Param `v1.2` CdS + OTA):**
   - Capture `3` distinct `(Drive, Peak)` corners on a `1.2–1.5s` disjoint funky dynamic guitar phrase (with crisp staccato pick attacks and decays).
   - **Classic 14-Param Mode:** Optimizes `[f_hp_sc, f_lp_sc, sens_0, sens_exp, tau_atk_s, tau_rel_s, tau_opt_s, cv_pow, f_min_hz, f_max_hz, q_base, q_cv, gain_base, bp_mix]` via multi-scale coordinate + random subspace search minimizing `(1 - corr) + 0.35 * rel_err`.
   - **`v1.2` 17-Param 2-State CdS Photocell + OTA Nonlinear SVF Mode (`use_cds_vactrol_v2=True`):** Adds `[tau_dark_mem_s, tau_rel_slow_s, ota_rail]` — modeling real CdS light-history memory (bright chords slow the subsequent release tail) and internal OTA resonance limiting (`ota_rail * fast_tanh(ic1eq / ota_rail)` inside the Cytomic ZDF TPT integrator). On hardware/modeled analog envelope filters where 1-state linear SVFs plateau around `~81%`, 2-state CdS + OTA pushes held-out correlation above `99%`!
   - Automatically accelerated via compiled Rust FFI (`cleanroom_eval_envelope_filter` / `cleanroom_eval_envelope_filter_v2`) with hoisted zero-`libm` coefficients (`fast_exp`, `fast_powf_pos`, Padé `[5/4]` `fast_tan_svf`).
   - For `Fast` vs `Slow` response switches, freeze the base parameters and 1D-sweep `slow_mult` (`[1.2 .. 8.0]`) against `Slow` target audio.

---

## 5. Studio Compressor & Parametric / Console EQ (`StudioCompressorEngine` + `profile_compressor`)

### Compressor Profiling Protocol
1. **Static Transfer Curve (Stepped `1 kHz` Sine Tones, `-48 dBFS` to `-2 dBFS`):**
   - Hold each tone for `350 ms` and measure steady-state RMS over the final `130 ms` (fully settled!).
   - Low-level linear region (`-48 .. -38 dBFS`) yields exact **`makeup_db`**.
   - High-level compressed asymptote (`-12 .. -2 dBFS`) linear fit gives **`ratio = 1 / (1 + slope)`** and **`threshold_db = -intercept / slope`**.
   - Gain reduction right at `input == threshold_db` gives quadratic soft **`knee_db = 8 * GR(T) / slope`**.
2. **Dynamic Attack & Release Ballistics (Step-Envelope Burst):**
   - Feed a `1 kHz` burst stepping `-36 dBFS` (`250 ms`) → `-4 dBFS` (`350 ms`) → `-36 dBFS` (`600 ms`).
   - Compute `1 ms` moving-RMS gain reduction in dB and read the `63.2%` (`1 - 1/e`) drop time (`attack_ms`) and `63.2%` recovery time (`release_ms`).

### Parametric / Console EQ Profiling Protocol
- Sweep each EQ band's `Gain` (`21` steps) and `Freq` (`11–21` steps) using settled **bipolar `±1e-4` impulses** (`capture_bipolar_ir`), convert to `FREQS_64` dB deltas (`ir_to_bode64`), and either fit analytic RBJ biquad `(fc, Q, gain_db)` parameters or fold directly via `synthesize_min_phase_ir`.

---

## 6. `v2.1` Studio Modulation, Algorithmic FDN Reverb, Program Dynamics, Magnetic Tape & Fuzz/Octave (`studio_fx.rs` + `studio_fx_profiler.py`)

All six `v2.1` engines execute with zero allocations and zero scalar `libm` calls inside `process_sample()` / `process_block()`, expose bit-exact C ABI evaluators in `libcleanroom_dsp`, and export ready-to-compile Rust arrays via `export_studio_fx_rust_weights`.

1. **True-Stereo Multi-Voice BBD Chorus, Ensemble & Flanger (`ChorusFlangerEngine` + `profile_chorus_flanger`):**
   - Separate tap-`0` dry feedthrough via unit impulse, then send a dual-tone (`1000 Hz + 1020 Hz`, `Δf = 20 Hz` → `2400`-sample unambiguous range) stereo probe.
   - Boxcar-notch `Δf` (`2400`-sample window), unwrap `φ_1(t)` to recover instantaneous delay modulation `δτ(t)` (giving `lfo_rate_hz`, `depth_samples`, `lfo_harm2`, and L-vs-R `stereo_phase_offset`), and use beat phase `angle(z_1 · conj(z_2))` for `base_delay_samples`.
   - Automatically detects **free-running LFO plugins** (whose LFO phase is not reset by `AudioUnitReset`) and synchronizes initial LFO start phase `init_phase ∈ [0, 1)` during calibration and held-out verification (`cleanroom_eval_chorus_flanger_phased`).
2. **Multi-Stage (`2..12`) Staggered Analog Phaser & Uni-Vibe (`PhaserEngine` + `profile_phaser`):**
   - Probe with a 32-tone log-spaced comb (`110 Hz .. 6.2 kHz`), compute the sliding STFT transfer matrix `|H(t, f)|`, extract the first principal temporal component via SVD to lock `lfo_rate_hz` and `stereo_phase_offset`, then run fast C-ABI multi-stage (`2, 4, 6, 8, 12`) + octave-anchor search (remembering an $N$-stage allpass places notches away from $f_c$, e.g. $0.414 f_c$ and $2.414 f_c$ for `4`-stage!) and coordinate polish across `stage_stagger` and incandescent `bulb_skew`.
3. **Modulated `8×8` Lossless Householder FDN Reverb (`ModulatedFdnReverbEngine` + `profile_fdn_reverb`):**
   - Measure dry tap and early wet arrival geometry, compute 2-band (`< 650 Hz` / `> 3.2 kHz`) **Schroeder backward-integrated Energy Decay Curves** (`-4 .. -26 dB` linear regression) for `t60_low_s` and `t60_high_s`, demodulate complex I/Q tail deviation on a `1.2 kHz` steady carrier (avoiding `|z|` envelope rectification, which doubles `f_mod → 2 f_mod`!), scan `room_size` globally on the early-reflection window to avoid comb-filter local minima, and polish against hybrid waveform + log-EDC loss.
4. **Program-Dependent Feed-Forward / Feedback Compressor & Lookahead Limiter (`ProgramDynamicsEngine` + `profile_program_dynamics`):**
   - Measure `lookahead_samples` (`0..250`) and linear `makeup_db` with a `-60 dBFS` sub-threshold impulse.
   - Concatenate a `3.2s` stereo suite probing the static `1 kHz` staircase, a **`45 ms` short burst** (`attack_ms`, `rel_fast_ms`), a **`1.0 s` sustained soak** (`rel_slow_ms`, `program_mem_weight` on the `350 ms` T4B/dual-cap memory), a `55 Hz` sidechain HPF tone (`sc_hpf_hz`), and an `L`-loud / `R`-quiet bleed tone (`stereo_link`), selecting between Feed-Forward and classic Feedback (`1176`/`LA-2A`) topologies via C-ABI residual comparison.
5. **Analog Magnetic Tape Machine (`TapeMachineEngine` + `profile_tape_machine`):**
   - Demodulate a `-28 dBFS` `2 kHz` carrier via unwrapped phase FFT to separate `wow_rate_hz` / `wow_depth_samples` (`0.15..3.8 Hz`) from `flutter_rate_hz` / `flutter_depth_samples` (`4..23 Hz`).
   - Measure IPS `head_bump_hz` and `head_bump_db` using tones spaced `≥ 18 Hz` apart integrated over `±7.5 Hz` Bessel sideband windows (100% invariant to wow/flutter FM!).
   - Exploit the Jiles–Atherton small-signal susceptibility identity (`small_signal_gain = hysteresis_c * output_gain`) when initializing RK2 hysteresis (`drive`, `hysteresis_c`, `hysteresis_k`, `alpha_fb`) and complementary `2.4 kHz` `hf_erasure_db`.
6. **Bias-Starve Velcro Sputter Fuzz & Analog Octave-Up Rectifier (`FuzzRectifierEngine` + `profile_fuzz_rectifier`):**
   - Probe with a steady-to-exponentially-decaying `220 Hz` sine to classify `octave_rect_mix` from the `440 Hz / 220 Hz` harmonic ratio, then fit pickup loading `input_lpf_hz`, zero-slope dead-zone `gate_threshold` (`u - thr * tanh(u / thr)`), collector `bias_shift` / `bias_tau_ms`, asymmetric ADAA rails (`rail_cp`, `rail_cn`), and `tone_lpf_hz` on calibration guitar DI containing long decay tails down to `-65 dBFS`.
