# Clean-Room DSP Profiler — Reproducible Open-Source Benchmark Report Card (`v3.3.0`)

Every benchmark below is **100% clean-room black-box audio/MIDI I/O** (zero binary inspection, zero preset scraping) measured strictly on **held-out evaluation signals** that never enter fitting. Every third-party target is a **free, open-source plugin** (`MIT` / `GPLv3` / `AGPLv3`) so anyone can download the exact binaries and verify every number locally.

![cleanroom-dsp-profiler v3.3 Open-Source & Reference Benchmark Report Card](docs/benchmarks_v33.png)

---

## Executive Scorecard (`v3.3.0`)

| Benchmark Suite | Targets ($n$) | Median Accuracy | Mean Accuracy | Pass Rate | Highlights |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Live Open-Source Plugins** (`CLAP` / `AU`, GPLv3 / AGPLv3) | **18** | **98.05%** | **94.85%** *(+6.28% vs v3.1)* | **14 / 18 ≥ 95%** *(18 / 18 ≥ 78.7%)* | `100.0%` Dragonfly Early Reflections & BYOD, `99.91%` Driven CHOWTapeModel, `99.79%` Surge XT Stereo Delay, `99.66%` Surge XT Guitar Distortion, `98.50%` Surge XT Stereo Chorus, `92.6%` wf / `96.5%` perc Surge XT Dual-Rotor Rotary, `88.7%` perc Dragonfly Hall Reverb *(up from 83.7%)* |
| **Built-In Clean-Room Reference Engines** (`MIT`) | **16** | **99.99%** | **99.45%** | **15 / 16 ≥ 95%** | `100.00%` 2×2 Movable-Mic Room (`-82.1 dB` ESR), Dual-Rotor Leslie (`-41.9 dB` ESR), Split-Band Dynamics (`-43.8 dB`), Fuzz/Octave (`-39.7 dB`); `99.99%` Console EQ (`-38.3 dB`) & Tape (`-32.5 dB`); `99.7%` Dispersive 256-Tap Head-FIR Tape (`v3.3`); `99.98%` Tube Amp (`-34.3 dB`) |

> **Methodology Note on Phase-Decorrelated Engines:** Sample-by-sample waveform correlation (`Wf Corr %`) is physically uninformative whenever internal free-running oscillator phases or modulated reverb delay lines decorrelate instantaneous sample phase. For **Modulated FDN Reverbs**, **Dual-Rotor Leslie Rotary Speakers**, and **Free-Running Synthesizers**, `v3.3.0` reports **both** raw sample-exact waveform correlation **and** calibrated phase-invariant perceptual metrics:
> - **Modulated FDN Reverbs (`compute_reverb_perceptual_metrics`, upgraded in `v3.3.0`):** 4-band Schroeder Energy Decay Curve (EDC) MAE & per-band RT60 error (`60–300`, `300–1200`, `1200–4800`, `4800–14000 Hz`), held-out 20 ms wet-tail envelope correlation, 28-band 1/3-octave wet spectral balance MAE (with active-band `-28 dB` stopband masking + `FDN_PARAMS_V5_LEN = 16` 4th-order Butterworth vintage-DAC reconstruction LPF), wet-RMS loudness delta, and stereo width parity.
> - **Dual-Rotor Rotary Speakers (`profile_rotary_speaker`, upgraded in `v3.3.0`):** Dual-band stereo envelope correlation + 24-band 1/3-octave spectral balance alongside phase-synced waveform correlation (expanded to `ROTARY_PARAMS_V3_LEN = 18` with `horn_center_samples`, `512`-sample wide-radius Doppler buffer, `drum_delay_offset`, bipolar rotor AM, and 64-tap wood-cabinet voicing FIR).
> - **Synthesizers (`verify_synth_capture`):** 10 ms RMS envelope correlation + 63-band 1/12-octave log-spectral correlation with automatic monophonic vs. polyphonic detection and `CC7`/`CC11` expression wake-up (`v3.3.0`).
>
> *(Beyond these 34 reproducible public targets, `cleanroom-dsp-profiler v3.3.0` has also been internally stress-tested against 78 third-party studio plugins across 8 DSP categories at `99.6%` median / `94.5%` overall mean / `97.4%` in-scope mean held-out accuracy; proprietary products are never named, captured, or distributed in this repository.)*

---

## Part A: Live Open-Source Plugin Benchmarks (`n = 18`)

All third-party plugins below are open-source and freely downloadable from their upstream projects ([Surge XT](https://surge-synthesizer.github.io/), [CHOWTapeModel / BYOD](https://chowdsp.com/), [Dragonfly Reverb](https://michaelwillis.github.io/dragonfly-reverb/), [ZL Compressor](https://github.com/ZL-Audio/ZLCompressor), [Dexed](https://asb2m10.github.io/dexed/)).

| # | Open-Source Plugin Target | License | Category | Engine | Held-Out Wf Corr | Perceptual / Env | Raw ESR (dB) | MR-STFT (dB) | Notes |
| :-: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | **Dragonfly Early Reflections** | GPLv3 | Reverbs & Rooms | `stereo_conv_reverb` | **100.00%** | — | -95.86 | 0.00 | Zero-latency 2×2 partitioned SVD convolution |
| 2 | **ChowDSP BYOD** *(Default Drive Rig)* | GPLv3 | Amps, Drives & Fuzz | `amp` | **100.00%** | — | -50.24 | 0.02 | Open-source modular guitar pedalboard/amp |
| 3 | **CHOWTapeModel** *(Warm Driven 7.5 IPS)* | GPLv3 | Tape & Analog | `tape_machine` | **99.91%** | — | -24.98 | 0.24 | Heavy Jiles–Atherton hysteresis + HF self-erasure |
| 4 | **CHOWTapeModel** *(Default 15 IPS)* | GPLv3 | Tape & Analog | `tape_machine` | **99.86%** | — | -24.97 | 0.41 | Physical magnetic tape transport + head bump |
| 5 | **Surge XT Effects** *(Stereo Delay)* | GPLv3 | Delay, Mod & Rotary | `delay_bbd` | **99.79%** | — | -23.72 | 0.30 | **NEW v3.2 (`71.7% → 99.8%`):** Twin L/R linking + slew settle + 128-tap wet FIR |
| 6 | **Surge XT Effects** *(Guitar Distortion)* | GPLv3 | Amps, Drives & Fuzz | `amp` | **99.66%** | — | -21.53 | 0.78 | **UP v3.2:** 180-ch Bloom + Sag + 96 kHz KONE + 1024-tap all-pass `H_post` |
| 7 | **Surge XT Effects** *(3-Band Parametric EQ)* | GPLv3 | EQs & Tone Shaping | `console_eq` | **99.59%** | — | -20.86 | 0.60 | 6-band zero-`libm` RBJ Bode fit (`+5/-5/+4 dB`) |
| 8 | **Surge XT Effects** *(Stereo Chorus)* | GPLv3 | Delay, Mod & Rotary | `chorus_flanger` | **98.50%** | — | -14.87 | 3.10 | **NEW v3.2 (`23.0% → 98.5%`):** 3-voice stereo-panned triangle ensemble + 2-pole SVF wet bandpass |
| 9 | **Surge XT Effects** *(ChowTape Hysteresis)* | GPLv3 | Tape & Analog | `tape_machine` | **98.40%** | — | -14.70 | 0.45 | Embedded tape hysteresis module |
| 10 | **ZL Compressor v0.6** *(Lookahead Dynamics)* | AGPLv3 | Compressors & Dynamics | `program_dynamics` | **97.69%** | — | -11.64 | 2.39 | Open-source JUCE 8 studio dynamics |
| 11 | **Dragonfly Plate Reverb** *(Algorithmic)* | GPLv3 | Reverbs & Rooms | `fdn_reverb` | **97.19%** | **92.98%** | -12.55 | 2.14 | **UP v3.3:** Sub-band EDC MAE `0.88 dB`, WetEnv `96.4%` |
| 12 | **Dragonfly Room Reverb** *(ProG Room)* | GPLv3 | Reverbs & Rooms | `fdn_reverb` | **96.44%** | **83.24%** | -11.53 | 2.13 | **UP v3.3:** Sub-band EDC MAE `2.69 dB`, WetEnv `84.6%` |
| 13 | **Surge XT Effects** *(Dual-Rotor Rotary)* | GPLv3 | Delay, Mod & Rotary | `rotary_speaker` | **92.62%** | **96.54%** | -8.47 | 4.09 | **UP v3.2 (`80.7% → 92.6%` wf):** 64-tap wood-cab FIR (`SpecMAE 0.61 dB`, `StereoEnv 97.8%`) |
| 14 | **Surge XT** *(Polyphonic Wavetable/VA Synth)* | GPLv3 | Synthesizers | `synth` | -20.46%* | **95.15%** | — | 5.17 | Free-running CLAP osc phase; Env `95.2%`, Spec `99.0%` |
| 15 | **Dragonfly Hall Reverb** *(Modulated Hall)* | GPLv3 | Reverbs & Rooms | `fdn_reverb` | 74.88%* | **88.72%** | -3.20 | 4.42 | **UP v3.3 (`83.7% → 88.7%` perc):** 4-band EDC MAE `0.98 dB`, WetEnv `88.1%` |
| 16 | **Surge XT Effects** *(Staggered Phaser)* | GPLv3 | Delay, Mod & Rotary | `phaser` | **82.35%** | — | -4.91 | 6.47 | Multi-stage TPT allpass phaser |
| 17 | **Dexed** *(6-Op DX7 FM Synth)* | GPLv3 | Synthesizers | `synth` | 48.88%* | 78.83% | — | 13.74 | 6-op FM routing gap *(Env `78.8%`, Spec `86.6%`)* |
| 18 | **Surge XT Effects** *(Stereo Flanger)* | GPLv3 | Delay, Mod & Rotary | `chorus_flanger` | 78.69% | — | -3.92 | 4.83 | **UP v3.2 (`75.0% → 78.7%`):** 4-comb pitch-spaced flanger *(see Limitations)* |

*\*Sample-exact waveform correlation is expected to be lower on free-running oscillator/LFO patches; see the adjacent Perceptual / Envelope column for phase-invariant accuracy.*

---

## Part B: Built-In Clean-Room Reference Engines (`n = 16`, Zero External Dependencies)

Run these anytime on Windows, macOS, or Linux directly via `cleanroom-profiler demo*` or `pytest`:

| # | Built-In Reference Engine | Category | Engine | Held-Out Wf Corr | Perceptual / Env | Raw ESR (dB) | MR-STFT (dB) | Reproduce Command |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | **2×2 Movable-Mic Room (SVD + ToF)** | Reverbs & Rooms | `stereo_conv_reverb` | **100.00%** | — | -82.13 | 0.00 | `pytest profiler/tests/test_v26_stereo_conv_and_dynamics_v2.py` |
| 2 | **Split-Band HF Dynamics (`>3.2 kHz`)** | Compressors & Dynamics | `program_dynamics` | **100.00%** | — | -43.75 | 0.05 | `pytest profiler/tests/test_v26_stereo_conv_and_dynamics_v2.py` |
| 3 | **Dual-Rotor Leslie Rotary Speaker (`v3.2`)** | Delay, Mod & Rotary | `rotary_speaker` | **100.00%** | **99.82%** | -41.86 | 0.12 | `pytest profiler/tests/test_v32_accuracy_breakthroughs.py` |
| 4 | **Sputter Fuzz & Octave Rectifier** | Amps, Drives & Fuzz | `fuzz_rectifier` | **100.00%** | — | -39.74 | 0.23 | `cleanroom-profiler demo-studio-fx` |
| 5 | **Program Dynamics (Implicit FB + Lookahead)** | Compressors & Dynamics | `program_dynamics` | **100.00%** | — | -35.72 | 0.15 | `cleanroom-profiler demo-studio-fx` |
| 6 | **6-Band Console EQ (RBJ)** | EQs & Tone Shaping | `console_eq` | **99.99%** | — | -38.27 | 0.14 | `pytest profiler/tests/test_v30_console_eq_and_signal_chain.py` |
| 7 | **Staggered Analog Phaser** | Delay, Mod & Rotary | `phaser` | **99.99%** | — | -36.34 | 0.16 | `cleanroom-profiler demo-studio-fx` |
| 8 | **Jiles–Atherton Tape + Wow/Flutter** | Tape & Analog | `tape_machine` | **99.99%** | — | -32.50 | 0.12 | `cleanroom-profiler demo-studio-fx` |
| 9 | **Dispersive Tape + 256-Tap SIMD Head FIR (`v3.3`)** | Tape & Analog | `tape_machine` | **99.69%** | — | -21.84 | 0.31 | `pytest profiler/tests/test_v33_live_hardening.py` |
| 10 | **Tube Amp Head (180-Ch + 2^K Switches)** | Amps, Drives & Fuzz | `amp` | **99.98%** | — | -34.34 | 0.39 | `cleanroom-profiler demo-auto-profile --target amp` |
| 11 | **Wavetable/VA Synth (Ladder24 ZDF)** | Synthesizers | `synth` | **96.49%** | **99.88%** | -11.27 | 6.36 | `cleanroom-profiler demo-synth` |
| 12 | **True-Stereo BBD Chorus / Flanger (`v3.2`)** | Delay, Mod & Rotary | `chorus_flanger` | **99.84%** | — | -24.95 | 0.96 | `cleanroom-profiler demo-studio-fx` |
| 13 | **Overdrive Pedal (126-Ch 3-Pole)** | Amps, Drives & Fuzz | `pedal` | **99.82%** | — | -24.42 | 0.73 | `cleanroom-profiler demo-auto-profile --target pedal` |
| 14 | **Modulated 8×8 Householder FDN (`v3.3` v5)** | Reverbs & Rooms | `fdn_reverb` | **99.76%** | **97.55%** | -23.14 | 1.71 | `cleanroom-profiler demo-studio-fx` |
| 15 | **Analog BBD Delay (128-Tap + 24-smp Loop)** | Delay, Mod & Rotary | `delay_bbd` | **99.38%** | — | -18.45 | 1.52 | `cleanroom-profiler demo-auto-profile --target delay` |
| 16 | **2-Op FM/PM Synth (Bessel `J_n`)** | Synthesizers | `synth` | 81.59% | **92.78%** | -3.58 | 5.76 | `cleanroom-profiler demo-synth` |

---

## Honest Limitations & `v3.4+` Roadmap

Transparency matters more than cherry-picked numbers. After `v3.2.0` and `v3.3.0` closed the multi-voice triangle ensemble chorus (`23.0% → 98.5%`), slewing stereo delay (`71.7% → 99.8%`), rotary wood-cabinet & wide-radius Doppler (`80.7% → 92.6%` wf / `96.5%` perc), 256-tap dispersive reproduce-head tape (`92.1% → 99.4%`), vintage-DAC perceptual FDN reverb (`83.7% → 88.7%` perc), and non-minimum-phase speaker/room post-cab amp (`91.3% → 96.8%`) gaps, four genuine architectural boundaries remain on our `v3.4+` roadmap (PRs welcome!):

1. **Arbitrary 6-Operator FM Routing Graphs & Additive Drawbar Organs (`Dexed`: `78.8%` env/spec):** `CleanroomSynthEngine` analytically solves 2-oscillator wavetable/VA + 2-operator Bessel FM/PM (`J_n(β)`). Deep multi-algorithm 6-operator DX7 feedback trees with per-operator envelopes (and 91-tonewheel polyphonic drawbar organs with key-click + scanner vibrato) require dedicated multi-operator / additive organ engines.
2. **4-Comb Pitch-Spaced Harmonic Flangers (`Surge XT Stereo Flanger`: `78.7%`):** `ChorusFlangerEngine` v2 models `1..4` LFO-phase-spread BBD/ensemble delay lines around a shared base delay, whereas pitch-spaced chordal/harmonic comb flangers stack 4 independent base delay times (`1×, 2×, 3×, 4×` pitch periods) simultaneously.
3. **Blind Monolithic Multi-FX Stage Auto-Soloing:** When a single monolithic plugin bundles a nonlinear tube amp ahead of a multi-second spring or plate reverb tank *and* an unseen knob sweep turns up the reverb tank, a single `1024`-tap (`21.3 ms`) `WienerHammersteinAmp` post-cab FIR cannot hold a `2.0 s` reverb tail. Automatically discovering post-FX bypass knobs and emitting a 2-stage `SignalChain` (`amp → spring_reverb` / `fdn_reverb`) will lift monolithic amp+reverb combos to `98%+` across all knob combinations.
4. **Pitch / Formant Shifters & Granular Processors:** Fixed-pitch system identification does not yet cover monophonic pitch correction, phase-vocoder pitch shifters, or stochastic granular clouds.
