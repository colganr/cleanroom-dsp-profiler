# Clean-Room DSP Profiler — Reproducible Open-Source Benchmark Report Card (`v3.5.0`)

Every benchmark below is **100% clean-room black-box audio/MIDI I/O** (zero binary inspection, zero preset scraping) measured strictly on **held-out evaluation signals** that never enter fitting. Every third-party target is a **free, open-source plugin** (`MIT` / `GPLv3` / `AGPLv3`) so anyone can download the exact binaries and verify every number locally.

![cleanroom-dsp-profiler v3.4 Open-Source & Reference Benchmark Report Card](docs/benchmarks_v34.png)

---

## Executive Scorecard (`v3.5.0`)

| Benchmark Suite | Targets ($n$) | Median Accuracy | Mean Accuracy | Pass Rate | Highlights |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Live Open-Source Plugins** (`CLAP` / `AU`, GPLv3 / AGPLv3) | **19** | **98.40%** | **95.11%** *(+6.54% vs v3.1)* | **15 / 19 ≥ 95%** *(19 / 19 ≥ 78.7%)* | `100.0%` Dragonfly Early Reflections (`v3.4` 3-Tier Gardner) & BYOD, `99.91%` Driven CHOWTapeModel, `99.79%` Surge XT Stereo Delay, **`99.73%` Surge XT Continuous-Drive Feedback Distortion (`v3.4` `CleanroomWaveNetAmp` at unseen Drive `0.62`)**, `99.66%` Surge XT Guitar Distortion, `98.50%` Surge XT Stereo Chorus, `92.6%` wf / `96.5%` perc Surge XT Dual-Rotor Rotary, `88.7%` perc Dragonfly Hall Reverb |
| **Built-In Clean-Room Reference Engines** (`MIT`) | **20** | **99.99%** | **99.53%** | **19 / 20 ≥ 95%** | **`99.91%` (`-27.62 dB` ESR, `-12.14 dB` drop vs physical baseline) `v3.5` Physical-First Residual `CRWN2` WaveNet at unseen Gain `0.65`**, **`0.047 dB / 0.13°` Hum-Immune Multi-Sine Bode under `-72 dBFS` 60/120 Hz hum**, **`100.00%` 3.20 s 3-Tier Gardner 2×2 Room (`32.9×` RT @ `0` smp)**, **`100.00%` Nonlinear-Taper Console EQ (`-71.1 dB` ESR)**, **`99.63%` 5-Stage Cascaded High-Gain + Sag Tube Amp** |

> **What’s New in `v3.5.0`:**
> - **17th-Order (`4+4`) 2× Polyphase IIR Halfband Oversampler (`HalfbandOversampler2x`, `oversampler.rs`):** Zero-`libm`, zero-allocation elliptic polyphase allpass oversampler achieving **`0.0000000 dB`** passband ripple (`0..0.45*Fs`) and **`-106.59 dB`** stopband attenuation for alias-free high-gain nonlinear cores, paired with **`AllpassPhaseAlign`** (`0..3.8`-sample fractional-delay unity-magnitude aligner), **`algebraic_p8_clip`** (zero-`powf` saturation rail), and **`TwoSlopeSoftKnee`** dynamics.
> - **Physical-First Residual FiLM-Gain Dilated WaveNet Mode (`process_sample_residual`, `train_residual_wavenet_amp`, `eval_residual_wavenet_amp`):** Trains a compact `30–43 KB` `CRWN2` residual layer directly on `y_target - y_physical` so 100% of interactive front-panel physical controls stay live while eliminating extreme cranked blocking/sag residuals (unseen-gain MIT synthetic blocking amp: `99.62%` / `-15.48 dB` ESR → **`99.91%` / `-27.62 dB` ESR**), with automatic MPS cache cleanup between sequential multi-model runs.
> - **Hum-Immune Schroeder Multi-Sine Complex Bode, Midband Gain Probe, 2D Pot Grids & Empirical 64-pt Opto-Bulb Tremolo (`linear_bode.py`, `OptoTremoloEngine`):** Avoids `60/120 Hz` mains hum harmonics cleanly (`0.047 dB` mag / `0.13°` phase MAE under `-72 dBFS` hum), adds `measure_midband_linear_gain` (`600 Hz` anti-compression calibration), `build_kink_aware_knots`, `sample_interactive_2d_gain_grid`, `extract_empirical_opto_bulb_lut` (`64`-pt CdS lamp curve), and `MacOSAudioUnitBackend` `.latency_samples` / `.tail_time_s` properties.

> **What’s New in `v3.4.0`:**
> - **FiLM-Gain Dilated WaveNet Backend (`CleanroomWaveNetAmp`, `wavenet_amp.rs` / `wavenet_profiler.py`):** Optional zero-allocation, zero-`libm` Pure-Rust dilated WaveNet (`C=16, L=10`, `42.6 ms` / `2,047`-sample receptive field, `15 ms` cathode-bias + `120 ms` B+ sag envelopes, quadratic FiLM `[g, g^2]` conditioning, `[7/6]` Padé `fast_tanh`/`fast_sigmoid`, SIMD `dot_f32` tap planes, `CRWN2` binary format) paired with BOTH a zero-dependency **Pure-NumPy BLAS vectorized backprop + AdamW trainer** AND an automatic **PyTorch MPS/CUDA accelerator** (`pip install -e "profiler[neural]"`). Solves extreme multi-stage cascaded high-gain & heavy tube-sag amplifiers at unseen interpolated gain settings (`99.63%` MIT 5-stage sag amp, `99.73%` live Surge XT continuous-Drive feedback distortion).
> - **3-Tier Non-Uniform Gardner True-Stereo `2×2` Convolver (`stereo_conv_reverb.rs` v3.4):** Upgrades `StereoConvReverbEngine` from uniform `B=256` to 3-Tier Gardner (`0..256` direct SIMD, `256..2048` at `B=256 / N=512`, `2048+` at `B=2048 / N=4096`) with **staggered Tier-2 firing phase (`set_tier2_phase`)** across sibling convolvers (~2× lower `p99` jitter), **constant-power M/S width (`params_11` + dry-immune in-phase auto-detector)**, **multi-point mix LUT solver (`fit_mix_lut`)**, and **optional 64-tap SIMD stereo dry conditioning FIR (`fit_dry_conditioning_fir`)** — executing a `3.20 s` (`153,600`-tap) true-stereo `2×2` room at **`32.9×` realtime** with exact **`0` samples latency**.
> - **Nonlinear Knob-Taper Identification & Hardened Async Sample-Bank Probing (`console_eq_profiler.py`, `backends/base.py`, `backends/macos_au.py`):** Adds zero-`libm` `eval_tapered_knob` (`sign(u)|u|^gexp`), pure-NumPy `fit_knob_taper_exponent` (`< 0.001 dB` RMS error), optional 64-tap `ConsoleEqEngine` dry FIR, pulsed broadband dynamics calibration stimulus, discrete-before-continuous `set_params_ordered()`, and non-silent `wait_converged()` reload rejection.

> **Methodology Note on Phase-Decorrelated Engines:** Sample-by-sample waveform correlation (`Wf Corr %`) is physically uninformative whenever internal free-running oscillator phases or modulated reverb delay lines decorrelate instantaneous sample phase. For **Modulated FDN Reverbs**, **Dual-Rotor Leslie Rotary Speakers**, and **Free-Running Synthesizers**, `v3.5.0` reports **both** raw sample-exact waveform correlation **and** calibrated phase-invariant perceptual metrics:
> - **Modulated FDN Reverbs (`compute_reverb_perceptual_metrics`):** 4-band Schroeder Energy Decay Curve (EDC) MAE & per-band RT60 error (`60–300`, `300–1200`, `1200–4800`, `4800–14000 Hz`), held-out 20 ms wet-tail envelope correlation, 28-band 1/3-octave wet spectral balance MAE (with active-band `-28 dB` stopband masking + `FDN_PARAMS_V5_LEN = 16` 4th-order Butterworth vintage-DAC reconstruction LPF), wet-RMS loudness delta, and stereo width parity.
> - **Dual-Rotor Rotary Speakers (`profile_rotary_speaker`):** Dual-band stereo envelope correlation + 24-band 1/3-octave spectral balance alongside phase-synced waveform correlation (`ROTARY_PARAMS_V3_LEN = 18` with `horn_center_samples`, `512`-sample wide-radius Doppler buffer, `drum_delay_offset`, bipolar rotor AM, and 64-tap wood-cabinet voicing FIR).
> - **Synthesizers (`verify_synth_capture`):** 10 ms RMS envelope correlation + 63-band 1/12-octave log-spectral correlation with automatic monophonic vs. polyphonic detection and `CC7`/`CC11` expression wake-up.
>
> *(Beyond these 38 reproducible public targets, `cleanroom-dsp-profiler` has also been internally stress-tested against third-party studio plugins across 8 DSP categories; proprietary products are never named, captured, or distributed in this repository.)*

---

## Part A: Live Open-Source Plugin Benchmarks (`n = 19`)

All third-party plugins below are open-source and freely downloadable from their upstream projects ([Surge XT](https://surge-synthesizer.github.io/), [CHOWTapeModel / BYOD](https://chowdsp.com/), [Dragonfly Reverb](https://michaelwillis.github.io/dragonfly-reverb/), [ZL Compressor](https://github.com/ZL-Audio/ZLCompressor), [Dexed](https://asb2m10.github.io/dexed/)).

| # | Open-Source Plugin Target | License | Category | Engine | Held-Out Wf Corr | Perceptual / Env | Raw ESR (dB) | MR-STFT (dB) | Notes |
| :-: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | **Dragonfly Early Reflections** | GPLv3 | Reverbs & Rooms | `stereo_conv_reverb` | **100.00%** | — | -95.86 | 0.00 | **v3.4:** Zero-latency 3-Tier Gardner 2×2 SVD convolution |
| 2 | **ChowDSP BYOD** *(Default Drive Rig)* | GPLv3 | Amps, Drives & Fuzz | `amp` / `wavenet_amp` | **100.00%** | — | -50.24 | 0.02 | Open-source modular guitar pedalboard/amp (`99.84%` Pure-NumPy WN2) |
| 3 | **CHOWTapeModel** *(Warm Driven 7.5 IPS)* | GPLv3 | Tape & Analog | `tape_machine` | **99.91%** | — | -24.98 | 0.24 | Heavy Jiles–Atherton hysteresis + HF self-erasure |
| 4 | **CHOWTapeModel** *(Default 15 IPS)* | GPLv3 | Tape & Analog | `tape_machine` | **99.86%** | — | -24.97 | 0.41 | Physical magnetic tape transport + head bump |
| 5 | **Surge XT Effects** *(Stereo Delay)* | GPLv3 | Delay, Mod & Rotary | `delay_bbd` | **99.79%** | — | -23.72 | 0.30 | Twin L/R linking + slew settle + 128-tap wet FIR |
| 6 | **Surge XT Effects** *(Continuous-Drive Feedback Dist)* | GPLv3 | Amps, Drives & Fuzz | `wavenet_amp` | **99.73%** | — | -19.04 | 3.03 | **NEW v3.4:** FiLM-Gain `C=16, L=10` (`42.6 ms` RF) at unseen Drive `0.62` (`98.37%` Pure-NumPy `C=12`) |
| 7 | **Surge XT Effects** *(Guitar Distortion)* | GPLv3 | Amps, Drives & Fuzz | `amp` | **99.66%** | — | -21.53 | 0.78 | 180-ch Bloom + Sag + 96 kHz KONE + 1024-tap all-pass `H_post` |
| 8 | **Surge XT Effects** *(3-Band Parametric EQ)* | GPLv3 | EQs & Tone Shaping | `console_eq` | **99.59%** | — | -20.86 | 0.60 | 6-band zero-`libm` RBJ Bode fit (`+5/-5/+4 dB`) |
| 9 | **Surge XT Effects** *(Stereo Chorus)* | GPLv3 | Delay, Mod & Rotary | `chorus_flanger` | **98.50%** | — | -14.87 | 3.10 | 3-voice stereo-panned triangle ensemble + 2-pole SVF wet bandpass |
| 10 | **Surge XT Effects** *(ChowTape Hysteresis)* | GPLv3 | Tape & Analog | `tape_machine` | **98.40%** | — | -14.70 | 0.45 | Embedded tape hysteresis module |
| 11 | **ZL Compressor v0.6** *(Lookahead Dynamics)* | AGPLv3 | Compressors & Dynamics | `program_dynamics` | **97.69%** | — | -11.64 | 2.39 | Open-source JUCE 8 studio dynamics |
| 12 | **Dragonfly Plate Reverb** *(Algorithmic)* | GPLv3 | Reverbs & Rooms | `fdn_reverb` | **97.19%** | **92.98%** | -12.55 | 2.14 | Sub-band EDC MAE `0.88 dB`, WetEnv `96.4%` |
| 13 | **Dragonfly Room Reverb** *(ProG Room)* | GPLv3 | Reverbs & Rooms | `fdn_reverb` | **96.44%** | **83.24%** | -11.53 | 2.13 | Sub-band EDC MAE `2.69 dB`, WetEnv `84.6%` |
| 14 | **Surge XT Effects** *(Dual-Rotor Rotary)* | GPLv3 | Delay, Mod & Rotary | `rotary_speaker` | **92.62%** | **96.54%** | -8.47 | 4.09 | 64-tap wood-cab FIR (`SpecMAE 0.61 dB`, `StereoEnv 97.8%`) |
| 15 | **Surge XT** *(Polyphonic Wavetable/VA Synth)* | GPLv3 | Synthesizers | `synth` | -20.46%* | **95.15%** | — | 5.17 | Free-running CLAP osc phase; Env `95.2%`, Spec `99.0%` |
| 16 | **Dragonfly Hall Reverb** *(Modulated Hall)* | GPLv3 | Reverbs & Rooms | `fdn_reverb` | 74.88%* | **88.72%** | -3.20 | 4.42 | 4-band EDC MAE `0.98 dB`, WetEnv `88.1%` |
| 17 | **Surge XT Effects** *(Staggered Phaser)* | GPLv3 | Delay, Mod & Rotary | `phaser` | **82.35%** | — | -4.91 | 6.47 | Multi-stage TPT allpass phaser |
| 18 | **Dexed** *(6-Op DX7 FM Synth)* | GPLv3 | Synthesizers | `synth` | 48.88%* | 78.83% | — | 13.74 | 6-op FM routing gap *(Env `78.8%`, Spec `86.6%`)* |
| 19 | **Surge XT Effects** *(Stereo Flanger)* | GPLv3 | Delay, Mod & Rotary | `chorus_flanger` | 78.69% | — | -3.92 | 4.83 | 4-comb pitch-spaced flanger *(see Limitations)* |

*\*Sample-exact waveform correlation is expected to be lower on free-running oscillator/LFO patches; see the adjacent Perceptual / Envelope column for phase-invariant accuracy.*

---

## Part B: Built-In Clean-Room Reference Engines (`n = 20`, Zero External Dependencies)

Run these anytime on Windows, macOS, or Linux directly via `cleanroom-profiler demo*` or `pytest`:

| # | Built-In Reference Engine | Category | Engine | Held-Out Wf Corr | Perceptual / Env | Raw ESR (dB) | MR-STFT (dB) | Reproduce Command |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | **3.20 s 3-Tier Gardner 2×2 Room + CP-MS + Dry FIR (`v3.4`)** | Reverbs & Rooms | `stereo_conv_reverb` | **100.00%** | — | -82.10 | 0.00 | `pytest profiler/tests/test_v34_wavenet_gardner_taper.py` |
| 2 | **Nonlinear-Taper Console EQ (`gexp`) + 64-Tap Dry FIR (`v3.4`)** | EQs & Tone Shaping | `console_eq` | **100.00%** | — | -71.12 | 0.01 | `pytest profiler/tests/test_v34_wavenet_gardner_taper.py` |
| 3 | **2×2 Movable-Mic Room (SVD + ToF)** | Reverbs & Rooms | `stereo_conv_reverb` | **100.00%** | — | -82.13 | 0.00 | `pytest profiler/tests/test_v26_stereo_conv_and_dynamics_v2.py` |
| 4 | **Split-Band HF Dynamics (`>3.2 kHz`)** | Compressors & Dynamics | `program_dynamics` | **100.00%** | — | -43.75 | 0.05 | `pytest profiler/tests/test_v26_stereo_conv_and_dynamics_v2.py` |
| 5 | **Dual-Rotor Leslie Rotary Speaker (`v3.3`)** | Delay, Mod & Rotary | `rotary_speaker` | **100.00%** | **99.82%** | -41.86 | 0.12 | `pytest profiler/tests/test_v32_accuracy_breakthroughs.py` |
| 6 | **Sputter Fuzz & Octave Rectifier** | Amps, Drives & Fuzz | `fuzz_rectifier` | **100.00%** | — | -39.74 | 0.23 | `cleanroom-profiler demo-studio-fx` |
| 7 | **Program Dynamics (Implicit FB + Lookahead)** | Compressors & Dynamics | `program_dynamics` | **100.00%** | — | -35.72 | 0.15 | `cleanroom-profiler demo-studio-fx` |
| 8 | **6-Band Console EQ (RBJ)** | EQs & Tone Shaping | `console_eq` | **99.99%** | — | -38.27 | 0.14 | `pytest profiler/tests/test_v30_console_eq_and_signal_chain.py` |
| 9 | **Staggered Analog Phaser** | Delay, Mod & Rotary | `phaser` | **99.99%** | — | -36.34 | 0.16 | `cleanroom-profiler demo-studio-fx` |
| 10 | **Jiles–Atherton Tape + Wow/Flutter** | Tape & Analog | `tape_machine` | **99.99%** | — | -32.50 | 0.12 | `cleanroom-profiler demo-studio-fx` |
| 11 | **Physical-First Residual `CRWN2` Blocking Amp (`v3.5`)** | Amps, Drives & Fuzz | `wavenet_amp` (residual) | **99.91%** | — | -27.62 | — | `pytest profiler/tests/test_v35_hum_os_residual_opto.py` |
| 12 | **Tube Amp Head (180-Ch + 2^K Switches)** | Amps, Drives & Fuzz | `amp` | **99.98%** | — | -34.34 | 0.39 | `cleanroom-profiler demo-auto-profile --target amp` |
| 13 | **Wavetable/VA Synth (Ladder24 ZDF)** | Synthesizers | `synth` | **96.49%** | **99.88%** | -11.27 | 6.36 | `cleanroom-profiler demo-synth` |
| 14 | **True-Stereo BBD Chorus / Flanger (`v3.2`)** | Delay, Mod & Rotary | `chorus_flanger` | **99.84%** | — | -24.95 | 0.96 | `cleanroom-profiler demo-studio-fx` |
| 15 | **Overdrive Pedal (126-Ch 3-Pole)** | Amps, Drives & Fuzz | `pedal` | **99.82%** | — | -24.42 | 0.73 | `cleanroom-profiler demo-auto-profile --target pedal` |
| 16 | **Modulated 8×8 Householder FDN (`v3.3` v5)** | Reverbs & Rooms | `fdn_reverb` | **99.76%** | **97.55%** | -23.14 | 1.71 | `cleanroom-profiler demo-studio-fx` |
| 17 | **Dispersive Tape + 256-Tap SIMD Head FIR (`v3.3`)** | Tape & Analog | `tape_machine` | **99.69%** | — | -21.84 | 0.31 | `pytest profiler/tests/test_v33_live_hardening.py` |
| 18 | **5-Stage Cascaded High-Gain + Sag Tube Amp (`v3.4` WN2)** | Amps, Drives & Fuzz | `wavenet_amp` | **99.63%** | — | -21.28 | 4.53 | `pytest profiler/tests/test_v34_wavenet_gardner_taper.py` |
| 19 | **Analog BBD Delay (128-Tap + 24-smp Loop)** | Delay, Mod & Rotary | `delay_bbd` | **99.38%** | — | -18.45 | 1.52 | `cleanroom-profiler demo-auto-profile --target delay` |
| 20 | **2-Op FM/PM Synth (Bessel `J_n`)** | Synthesizers | `synth` | 81.59% | **92.78%** | -3.58 | 5.76 | `cleanroom-profiler demo-synth` |

---

## Honest Limitations & `v3.6+` Roadmap

Transparency matters more than cherry-picked numbers. After `v3.2.0 – v3.5.0` closed 17th-order 2× Polyphase Halfband oversampling (`-106.59 dB` stopband), physical-first residual `CRWN2` WaveNet refinement (`99.62% → 99.91%`, `-12.14 dB` ESR drop), hum-immune multi-sine complex Bode (`0.047 dB / 0.13°` under `-72 dBFS` hum), empirical 64-pt opto-bulb LUT extraction, raw-DI FiLM-Gain Dilated WaveNet high-gain/tube-sag capture (`99.63%–99.73%`), long-tail zero-latency 3-Tier Gardner true-stereo convolution (`32.9×` realtime on `3.20 s` `2×2` rooms), nonlinear audio-pot knob-taper fitting (`< 0.001 dB`), async sample-bank convergence guards, multi-voice triangle ensemble chorus (`23.0% → 98.5%`), slewing stereo delay (`71.7% → 99.8%`), rotary wood-cabinet & wide-radius Doppler (`80.7% → 92.6%` wf / `96.5%` perc), 256-tap dispersive reproduce-head tape (`92.1% → 99.4%`), and vintage-DAC perceptual FDN reverb (`83.7% → 88.7%` perc), four genuine architectural boundaries remain on our `v3.6+` roadmap (PRs welcome!):

1. **Arbitrary 6-Operator FM Routing Graphs & Additive Drawbar Organs (`Dexed`: `78.8%` env/spec):** `CleanroomSynthEngine` analytically solves 2-oscillator wavetable/VA + 2-operator Bessel FM/PM (`J_n(β)`). Deep multi-algorithm 6-operator DX7 feedback trees with per-operator envelopes (and 91-tonewheel polyphonic drawbar organs with key-click + scanner vibrato) require dedicated multi-operator / additive organ engines.
2. **4-Comb Pitch-Spaced Harmonic Flangers (`Surge XT Stereo Flanger`: `78.7%`):** `ChorusFlangerEngine` v2 models `1..4` LFO-phase-spread BBD/ensemble delay lines around a shared base delay, whereas pitch-spaced chordal/harmonic comb flangers stack 4 independent base delay times (`1×, 2×, 3×, 4×` pitch periods) simultaneously.
3. **Blind Monolithic Multi-FX Stage Auto-Soloing:** When a single monolithic plugin bundles a nonlinear tube amp ahead of a multi-second spring or plate reverb tank *and* an unseen knob sweep turns up the reverb tank, a single `1024`-tap (`21.3 ms`) `WienerHammersteinAmp` post-cab FIR cannot hold a `2.0 s` reverb tail. Automatically discovering post-FX bypass knobs and emitting a 2-stage `SignalChain` (`amp → spring_reverb` / `fdn_reverb`) will lift monolithic amp+reverb combos to `98%+` across all knob combinations.
4. **Pitch / Formant Shifters & Granular Processors:** Fixed-pitch system identification does not yet cover monophonic pitch correction, phase-vocoder pitch shifters, or stochastic granular clouds.
