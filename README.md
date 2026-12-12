# Clean-Room DSP Profiler (`cleanroom-dsp-profiler`)

[![CI](https://github.com/colganr/cleanroom-dsp-profiler/actions/workflows/ci.yml/badge.svg)](https://github.com/colganr/cleanroom-dsp-profiler/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> [!TIP]
> **Created & Maintained by The Tone Geek** — Companion Open-Source MIT DSP Engine
> Want to hear this Pure-Rust architecture in ready-to-play standalone + AUv2 / VST3 / CLAP guitar plugins? Try **Slow Burn Trio** (`$49` perpetual / `$0` 7-day offline trial) and **Tunxis Drive** (`$29` perpetual / `$0` 7-day offline trial), or explore our free browser SPICE Labs.
>
> [🎸 Pure-Rust Plugins (`/shop`)](https://www.thetonegeek.com/shop?utm_source=github&utm_medium=readme&utm_campaign=cleanroom-dsp-profiler) · [🧪 Interactive SPICE Labs](https://www.thetonegeek.com/labs?utm_source=github&utm_medium=readme&utm_campaign=cleanroom-dsp-profiler) · [📺 YouTube @TheToneGeek](https://www.youtube.com/@TheToneGeek) · [🔗 All Links](https://www.thetonegeek.com/links?utm_source=github&utm_medium=readme&utm_campaign=cleanroom-dsp-profiler)

A **clean-room, black-box audio DSP profiling toolkit, Pure-Rust starter engine, and portable AI coding-agent skill** for capturing **guitar amplifiers, overdrive/boost & bias-starve fuzz/octave pedals, multi-microphone speaker cabinets, spring/plate & modulated `8×8` Householder FDN reverbs, analog BBD & digital delays, true-stereo BBD chorus/flangers, multi-stage staggered analog phasers/Uni-Vibe, harmonic/optical tremolos, Vactrol+SVF envelope filters, program-dependent feedback/FF studio compressors & lookahead limiters, Jiles–Atherton magnetic tape machines, and polyphonic wavetable/VA/FM synthesizers** with **>99% held-out waveform correlation** across interactive knobs, switches, and MIDI performance.

Built to help audio DSP engineers and fellow AI-agent users skip months of trial and error on Wiener–Hammerstein separation, 12AX7 triode **bloom**, B+ power-supply **sag**, cathode-bypass dynamics, coupled `V1 → V2` interstage saturation, 96 kHz recurrent **KONE** reservoirs, closed-form **1st-order ADAA**, **coupled Pareto MR-STFT** spectral polish, **Speaker Cab Time-of-Flight (ToF)** phase alignment, low-rank SVD reverb/tremolo factorization, NE570 BBD delay companding & loop deconvolution, 2-state CdS Vactrol+OTA SVF optimization, **true-stereo + MIDI (`aumu`/`aumf`) synthesizer capture** (mipmapped 2D wavetables, 4-topology self-oscillating ZDF filters, curved DADSR envelopes, stereo unison detune, and Bessel `J_n(β)` FM sideband ID), scale-penalized ridge regression, and hardened zero-allocation, zero-`libm` Pure-Rust SIMD code (`#[inline(never)]` `x86_64` FTZ/DAZ + AVX2/SSE2/NEON).

---

## Architecture Overview

Static neural snapshots freeze every knob and toggle at one setting. Naive block models that lump the entire linear impulse response before a waveshaper starve highs entering clipping stages and leave distortion harmonics unfiltered (`3–4 dB` spectral error).

`cleanroom-dsp-profiler` factors nonlinear, dynamic, modulated, and time-based gear into composable, interactive **Pure-Rust DSP engines**:

```mermaid
flowchart TD
    X["Input x[n]"] --> PREFX
    MIDI["MIDI Notes / Velocity / CC"] --> SYNTH["CleanroomSynthEngine (v2.0: 2D Mipmapped WT + Unison + 4-Topo ZDF + DADSR + FM)"]

    subgraph PREFX["Pre-Amp Dynamics, Fuzz & Drive"]
        direction LR
        EF["EnvelopeFilterEngine (2-State CdS + OTA SVF)"]
        CMP["ProgramDynamicsEngine (v2.1: FF/FB 1176/LA-2A + Soak + Lookahead)"]
        FZ["FuzzRectifierEngine (v2.1: Sputter Gate + Octave Rect)"]
        OD["OverdriveEngine (126-Ch 3-Pole + 96 kHz KONE)"]
        EF --> CMP --> FZ --> OD
    end

    PREFX --> AMP

    subgraph AMP["Wiener-Hammerstein Amp Head"]
        direction LR
        HPRE["H_pre (1024-tap Min-Phase FIR: 2^K Switches + 3D Tone Stack + Bright Cap)"]
        NL["180-Ch Tube Amp Core (Bounded Bloom + Cathode/Sag/Grid + 96 kHz KONE)"]
        HPOST["H_post (64-tap Min-Phase FIR: Output De-Fizz + Master + Presence)"]
        HPRE --> NL --> HPOST
    end

    AMP --> POSTFX
    SYNTH --> POSTFX

    subgraph POSTFX["True-Stereo Modulation, Delay, Tape & Reverb FX"]
        direction LR
        MOD["ChorusFlanger / Phaser / HarmonicTremolo (v2.1 Stereo)"]
        DLY["DelayBbdEngine (Hermite + NE570 + Loop FIR)"]
        TAPE["TapeMachineEngine (v2.1: Jiles-Atherton + Wow/Flutter)"]
        REV["SpringReverb (SVD) / ModulatedFdnReverb (v2.1 8x8 FDN)"]
        MOD --> DLY --> TAPE --> REV
    end

    POSTFX --> CAB["ScalableCabEngine (N-Slot 2D/3D i16+f32 Quantized IR Grid, 1024-tap SIMD)"]
    CAB --> OUT["Stereo Output L / R"]
    AMP -. "Optional Snapshot" .-> NAM["NAM v0.5.4 WaveNet + 24-Bit WAV Cab IR"]
```

### Core Innovations Distilled in This Toolkit

#### Amplifiers, Overdrives & Speaker Cabinets
- **Exact Wiener–Hammerstein $H_{\text{pre}} / H_{\text{post}}$ Separation:** Captures small-signal total response via settled **bipolar `±1e-4` impulses** (eliminating DC drift and high-gain clipping), isolates post-clipping $H_{\text{post}}(f)$ via **hard-saturated quadrature lock-in sine sweeps**, deconvolves $H_{\text{pre}} = H_{\text{tot}} / H_{\text{post}}$, and folds interactive EQ deltas in real time using the **real cepstrum** (`cepstral_fir.rs`).
- **Bounded Zero-Slope 12AX7 Triode "Bloom" (`sat_bloom_bounded`):** Captures the `+1.5–1.8 dB` mid-signal gain expansion of cold-biased triodes while enforcing exact unit small-signal slope ($\text{sat}_0'(0) = 1.0$) and clean rail asymptotes at extreme drive.
- **Universal 180-Channel Amplifier Core (`amp_core.rs`):** Combines `126` 3-pole (`180 / 720 / 2400 Hz`) + coupled `V1 → V2` interstage zero-slope branches, `48` channels of a **96 kHz 2× oversampled clean-room 16-state KONE recurrent reservoir** modulated by `95 Hz` cathode bypass, `12 Hz` B+ sag, and `16 Hz` grid conduction, plus `6` `35 Hz / 383 Hz` sag-recovery & envelope-compression channels (plus an optional **3-stage invertible pole-zero tube/transformer spine**).
- **126-Channel 3-Pole Overdrive Core (`pedal_core.rs`):** Models op-amp/diode feedback loops (both clean-bleed TS/Klon topologies and pure series clippers) across `9` gain brackets (`[0.00..1.00]`).
- **Non-Additive $2^K$ Switch Tensors & Cap-Coupled 3D Tone Stacks:** Captures real passive divider loading instead of summing independent dB deltas (which overshoots by `+10–12 dB` when multiple switches are engaged).
- **Zero-Leakage 15-Second Composite Stimulus, 9-Bracket Grids & Coupled Pareto `MR-STFT` Polish (`v1.2`):** Enforces strict separation between calibration (`4–8s`) and held-out verification (`8–15s`), with column-scaled Cholesky regularization, optional **9-bracket amp grids** (`AMP_GAIN_BRACKETS_9`), and optional **coupled Pareto Multi-Resolution STFT (`MR-STFT`)** spectral polish (`--spectral-polish` / `polish_weights_pareto_mr_stft`) plus `MR-STFT (dB)` reporting in every held-out scorecard.
- **Speaker Cab Time-of-Flight (`ToF`) Phase Alignment Audit (`cab_grid.py`, `v1.2`):** Automatically detects inter-knot arrival spread (`audit_cab_grid_tof`) and fractionally phase-aligns spatial IRs (`align_cab_grid_tof`) so bilinear/trilinear mic blending never introduces high-frequency comb filtering.
- **Hardened Windows/Linux `x86_64` Zero-`libm` Math & Closed-Form 1st-Order ADAA (`simd_ops.rs`, `v1.2`):** Uses `#[inline(never)]` `DenormalGuard` (`MXCSR |= 0x8040` FTZ+DAZ so LLVM never hoists FP ops across `_mm_setcsr`), zero-`libm` IEEE-754 `fast_powf_pos` / `fast_exp` / `fast_log2_pos` / Padé `[5/4]` `fast_tan_svf`, and overflow-safe `f64` `ln(cosh)` 1st-order ADAA (`adaa_tanh_sample`, `adaa_soft_sat_sample`, `adaa_soft_knee_sample`).

#### Time-Based, Modulation & Dynamics FX
- **Low-Rank SVD Spring/Plate Reverb, Minimum-Phase Wet Tone & ADAA Dwell (`spring_reverb.rs`):** Compresses multi-step `Decay` IR sweeps into a `4`-basis SVD tensor (`99.5–100%` fidelity, with an optional `4×` decimated `12 kHz` spring-tank mode for `16×` CPU savings), supports causal or cepstrally folded **minimum-phase** `64`-tap Wet Tone FIRs (`min_phase_tone=True`), and adds optional **1st-order ADAA input dwell saturation** (`dwell_sat_enabled`).
- **Analog BBD & Digital Delay with NE570 Compander, C¹ Crossfade & Exact Loop Compensation (`delay_bbd.rs`):** Uses shared branchless `read_hermite_4pt` fractional interpolation with optional **C¹ raised-cosine dual-tap crossfades** on live delay-time automation (`delay_xfade_enabled`), exact hidden `loop_extra_delay` compensation, `64`-tap causal loop-darkening FIRs, optional **NE570 `2:1` compressor → 1st-order ADAA BBD rail → `1:2` expander** (`bbd_compander_enabled`), and `30`-channel zero-slope BBD saturation.
- **Carrier-Demodulated Harmonic/Optical Tremolo (`harmonic_trem.rs`):** Extracts true LFO rates & modulation depths via fixed-phase sine carrier lock-in + FFT analysis, compresses dual-band crossover impulse trains into a `2`-basis `128`-tap SIMD stereo FIR (`dot_stereo_f32`), and supports optional **cathode-bias envelope throb** (`bias_throb_depth`) plus phase-locked `Intensity=0` tube coloration (`15`-ch zero-slope saturation).
- **2-State CdS Vactrol + OTA Nonlinear TPT SVF Envelope Filters & Zero-`libm` Studio Compressors (`envelope_filter.rs`):** Supports both classic `14`-param and **`v1.2` `17`-param 2-state CdS photocell dark-history memory + internal OTA nonlinear ZDF TPT SVF** optimization (`use_cds_vactrol_v2=True`, Rust FFI `cleanroom_eval_envelope_filter_v2`), plus hoisted zero-`libm` soft-knee compressor ballistics (`StudioCompressorEngine`).
- **True-Stereo Modulation, Algorithmic FDN Reverb, Program-Dependent Optical/FET Dynamics, Magnetic Tape & Sputter Fuzz/Octave Suite (`studio_fx.rs`, `studio_fx_profiler.py`, `v2.1`):**
  - **`ChorusFlangerEngine` (`profile_chorus_flanger`):** Multi-voice (`1..4`) true-stereo BBD/tape chorus, quadrature ensemble & bipolar flanger identified via tap-0 dry separation + dual-tone (`1000 / 1020 Hz`) quadrature phase-unwrap demodulation + automatic free-running LFO clock sync.
  - **`PhaserEngine` (`profile_phaser`):** `2..12`-stage staggered TPT allpass analog phaser & asymmetric incandescent-lamp Uni-Vibe (`stage_stagger`, `bulb_skew`, internal OTA `fast_tanh`).
  - **`ModulatedFdnReverbEngine` (`profile_fdn_reverb`, `v2.5.1`):** Pre-delay + 4-stage stereo allpass input diffusion + lossless `8×8` Householder FDN with exact 2-band Schroeder `T60_low / T60_high` shelves, quadrature LFO tail modulation, ADAA tank send rail, zero-`libm` wet-return 2-pole High-Cut LPF & 1-pole Low-Cut HPF (`FDN_PARAMS_V3_LEN = 14`), 65-knot decay-loudness compensation, and dry-subtracted acoustic calibration for third-party algorithmic reverbs.
  - **`ProgramDynamicsEngine` (`profile_program_dynamics`):** Feed-forward OR classic feedback (`1176` / `LA-2A` / Vari-Mu) compressor & true-peak lookahead limiter (`0..250` samples) with 2-stage program-dependent soak release memory (`45 ms` burst vs. `1.0 s` soak), sidechain HPF, stereo link, parallel mix, and ADAA transformer saturation.
  - **`TapeMachineEngine` (`profile_tape_machine`):** RK2 dynamic Jiles–Atherton magnetic hysteresis core, complementary `2.4 kHz` high-frequency self-erasure, IPS head-bump ZDF resonator, and Hermite wow/flutter transport FM.
  - **`FuzzRectifierEngine` (`profile_fuzz_rectifier`):** Guitar-pickup impedance LPF, smooth zero-slope dead-zone Velcro sputter gate (`u - thr * tanh(u / thr)`), dynamic collector bias starve, analog octave-up full-wave rectifier blend, and asymmetric 1st-order ADAA.
- **Bit-Exact Python ↔ Rust Parity + 50–100× Rust FFI Acceleration:** The Python profiler automatically loads the compiled Pure-Rust `cdylib` (`libcleanroom_dsp`) when present, guaranteeing exact feature parity with runtime audio playback (and falling back to pure NumPy when `rustc` isn't installed).

#### Polyphonic Synthesizers & Virtual Instruments (`v2.0`)
- **True-Stereo ($2\times 2$) & Sample-Accurate MIDI (`aumu` / `aumf`) Backend (`base.py`, `macos_au.py`, `wav_pair.py`):** Supports live macOS `AudioUnit` instrument hosting (`MusicDeviceMIDIEvent`, deterministic `HostCallbackInfo` BPM/beat clock, `list-aus`), true independent L/R stereo WAV I/O, $2\times 2$ stereo impulse matrix probes (`probe_stereo_matrix`), and zero-dependency Standard MIDI File (`.mid`) export (`export-synth-midi`) for cross-platform DAW synth bouncing.
- **Pitch-Synchronous 2D Mipmapped Wavetable, Stereo Unison & Nonlinear Self-Oscillating ZDF Filters (`synth_core.rs`, `synth_profiler.py`):** Captures onset-anchored complex Fourier harmonic tensors `(wt_cos, wt_sin)` with zero non-integer period leakage, classifies and solves **4 nonlinear self-oscillating ZDF filter topologies** (`Ladder24`, `Svf12`, `Diode24`, `Comb`) + keytracking + filter DADSR via Rust FFI (`cleanroom_eval_zdf_filter`), extracts window-matched **6-stage curved DADSR envelopes** (`cleanroom_eval_dadsr_curve`), resolves up to `8`-voice stereo detuned unison + analog drift, and identifies 2-operator FM/PM (`ratio`, `beta0`, `beta_env`, `feedback`) via analytical **Bessel `J_n(β)` sideband matching**.

---

## What This Repository Includes

| Component | Location | Description |
| :--- | :--- | :--- |
| **Portable AI Agent Skill** | `skill/cleanroom-dsp-profiler/` | Ready-to-load `SKILL.md` (`v2.5.1`) + **7 technical reference manuals** (including universal zero-config `auto-profile`, Time-Based/Mod/Dynamics/Tape/Fuzz FX, **Synthesizer Capture**, interactive multi-knob/switch sweeps, and hardened Windows/CLAP/Linux DAW integration) compatible with **Antigravity, Claude Code, Codex, and Cursor** so your AI coding agent follows every guardrail automatically. |
| **End-to-End Profiling Workflow** | `WORKFLOW.md` | Complete 7-stage engineering playbook from automatic device classification & acoustic control discovery to multi-knob/switch sweeps, `capture_manifest.json`, Rust `CapturedDspEngine` codegen, Pareto MR-STFT polish, Cab ToF audit, studio FX & synth capture, held-out null testing, custom-skinned VST3/CLAP scaffolding, and NAM export. |
| **Cross-Platform Python Profiler & Scaffolder** | `profiler/amp_profiler/` | Lightweight **NumPy-only** profiling engine (no PyTorch/SciPy required) featuring **automatic black-box device classification & acoustic control discovery (`auto_detect.py`, `universal_profiler.py`, `v2.5`)** covering Tube Amps (with non-additive $2^K$ switches), Overdrives, Fuzz/Octave, 2D/3D Cabs, Spring/Plate & Modulated `8×8` FDN Reverbs (with **Send/Return spillover + ADAA tank drive**), Analog BBD Delays, Chorus/Flanger, Phasers, Tremolo, Vactrol Envelope Filters, Program Dynamics, Tape Machines, and Polyphonic MIDI Synths, plus standardized **`capture_manifest.json` (`v1.0`)** and universal **`scaffold-plugin`** (`auto-profile`, `demo-auto-profile`, `scaffold-plugin`, `list-claps`, `discover-clap`, `profile-amp-clap`, `profile-synth-clap`, `profile-studio-fx-clap`, `demo-interactive-reverb`, `list-aus`, `discover`, `demo`, `demo-fx`, `demo-studio-fx`, `demo-synth`, `export-stimulus`, `export-synth-midi`, `profile-wav-pair`, `profile-studio-fx-au`, `profile-synth-au`). |
| **Clean-Room Starter DAW Plugin (`VST3` + `CLAP` + Custom UI)** | `starter-plugin/` | Ready-to-compile MIT-licensed `nih-plug` VST3 + CLAP starter crate (`v2.5`) supporting **all device families** (audio effects AND polyphonic MIDI synthesizers), **decoupled GPU faceplate (`src/ui_theme.rs`)** with 270-degree hardware rotary knobs, metallic toggle switches, stereo L/R peak meters, 4 built-in themes (`vintage-rack`, `neon-pedal`, `dark-studio`, `tweed-combo`), `DenormalGuard`, accurate PDC & TailTime, and live `CapturedDspEngine` bindings generated straight from `capture_manifest.json`. |
| **Triple Target Backends** | `profiler/amp_profiler/backends/` | (1) **Universal Live Headless CLAP 1.2 Host (`Windows / Linux / macOS`)** (`ClapHostBackend`: zero-dependency Pure-Rust `LoadLibraryW` / `dlopen`, true stereo, multi-port sidechain, sample-accurate MIDI & CLAP note events, deterministic BPM transport, `on_main_thread` pumping); (2) **Cross-Platform Offline Stereo WAV-Pair / `.mid` / Hardware Re-Amp** (`Windows / macOS / Linux`); (3) **Live Headless macOS AudioUnit (`aufx`, `aumf`, `aumu`)**; plus a clean `TargetBackend` ABC for community PRs. |
| **Clean-Room Pure-Rust DSP Crate** | `dsp-core-rust/` | Zero-dependency, zero-allocation, zero-`libm` `rlib` + `cdylib` crate (`v2.5.1`, with feature-gated `clap-host` so downstream user plugins link with `default-features = false` and zero `_clap_entry` symbol collisions): `#[inline(never)]` `DenormalGuard` (FTZ/DAZ), zero-`libm` fast math, `eval_lut` / `interpolate_slice` / `accumulate_slice` / `interpolate_bracketed`, closed-form **1st-order ADAA**, `read_hermite_4pt`, runtime-dispatched `AVX2+FMA` / `SSE2` / `NEON` SIMD dot products, `cepstral_fir`, `amp_core`, `pedal_core`, `cab_grid`, `spring_reverb` (with Send/Return spillover), `delay_bbd`, `harmonic_trem`, `envelope_filter`, `studio_fx` (FDN v3 with Send/Return + ADAA send rail + wet LPF/HPF), `synth_core` (unconditionally stable Zavalishin TPT Ladder24), `clap_host`, `nam_capture`, and C ABI FFI. |
| **NAM `v0.5.4` & 24-Bit Cab IR Exporter** | `profiler/amp_profiler/nam_export.py` | Clean-room WaveNet distiller (`standard` / `feather` / `nano`) matching NeuralAmpModelerCore's exact flat weight layout, plus `2048`-sample `48 kHz` `24-bit PCM` `.wav` IR writer. |
| **Synthetic Reference Demo & Test Suite** | `examples/` & `profiler/tests/` | Built-in copyright-free procedural guitar DI + MIDI suites + **16 synthetic clean-room targets** + **built-in CLAP 1.2 self-test plugins**, verified by `20` Rust unit tests and `47` Python parity, universal auto-profile (`--quality` + 3D tone-stack), FDN v3 wet LPF/HPF & codegen ordering, cross-platform CLAP dynamic-loading, MR-STFT, Cab ToF & held-out accuracy tests across Windows, Linux, and macOS in CI. |
| **Privacy & Clean-Room Audit Gate** | `scripts/audit_public_release.py` | Automated scanner run locally and in GitHub Actions CI to prevent accidental PII, hardcoded OS paths, secrets, or proprietary assets from entering commits or PRs. |

---

## What This Repository Does NOT Include

To keep this project strictly clean-room, legally sound, and focused on core DSP profiling, the following are **explicitly excluded**:

- **No commercial plugin weights, captures, factory presets, IRs, or `.nam` files** — you must supply and locally profile only plugins or hardware you own/have the right to measure.
- **No third-party artwork, UI skins, brand logos, or sprite/asset extractors** — zero copyrighted graphics or UI cloning tools.
- **No binary disassembly, memory dumping, or reverse-engineering scripts** — this toolkit performs **strictly black-box audio I/O system identification** (feeding test signals in and measuring audio out). All KONE reservoir matrices in `reservoir.rs` / `reservoir.py` are 100% mathematically generated clean-room constants.
- **No DRM/licensing, encrypted weight vaults, commercial installers, or cloud update backends** — `starter-plugin/` and `cleanroom-profiler scaffold-plugin` provide a clean-room MIT-licensed VST3 + CLAP + themeable `egui` GUI plugin starter (`src/ui_theme.rs` decoupled from DSP) plus engineering guidance (`skill/cleanroom-dsp-profiler/references/daw-and-standalone-guide.md`) for AUv2 and native standalone apps.
- **No copyrighted guitar DI audio stems** — includes a procedural multi-harmonic guitar DI generator for demos/CI; drop in your own `48 kHz` dry guitar `.wav` for musical profiling.
- **No native live VST3 headless host driver yet** — live unattended headless hosting is now **100% cross-platform on Windows, Linux, and macOS via CLAP 1.2 (`ClapHostBackend`)**, plus native macOS AudioUnit (`MacOSAudioUnitBackend`) and cross-platform offline DAW WAV-pair / `.mid` capture (`WavPairBackend`) for VST3/AAX plugins and hardware rigs. *(Native VST3 headless hosting and live ASIO/CoreAudio/PipeWire hardware loopback drivers are welcome PR contributions!)*
- **No pitch/formant shifters, multiband dynamic EQ, or 6-operator arbitrary FM routing graphs yet** — time, modulation, dynamics, tape, fuzz, and synthesizer capture now cover SVD + modulated `8×8` Householder FDN reverbs, Hermite/BBD delays, true-stereo BBD chorus/flanger, `2..12`-stage staggered phasers/Uni-Vibe, harmonic/optical tremolos, 2-state CdS Vactrol+SVF envelope filters, feed-forward & feedback program-dependent compressors/limiters, Jiles–Atherton tape machines, bias-starve sputter fuzz + octave rectifiers, and wavetable/VA/unison/2-op FM synthesizers. *(Granular/phase-vocoder pitch shifters, multiband dynamic EQ, rotary Leslie horn/drum doppler fields, and 6-op DX7 FM graphs are welcome PR additions!)*

---

## 5-Minute Quickstart (Windows, macOS & Linux)

### Prerequisites
- **Python `>= 3.10`** (`numpy` installed automatically; zero PyTorch/SciPy dependency)
- **Rust stable toolchain** *(optional but recommended for 50–100× faster feature extraction and compiling your own plugins)*

### 1. Run the Built-In Clean-Room Synthetic Demos (All 16 Targets)

```bash
git clone https://github.com/colganr/cleanroom-dsp-profiler.git
cd cleanroom-dsp-profiler

# Option A: One-command build & full demo suite (macOS / Linux)
# Builds libcleanroom_dsp, creates .venv, runs Amp+OD + 5 FX + 3 Synth + 6 v2.1 Studio FX demos
./examples/run_synthetic_demo.sh

# Option B: Cross-platform manual commands (Windows PowerShell / macOS / Linux)
cd dsp-core-rust && cargo build --release && cd ..
python3 -m venv .venv
# macOS / Linux: source .venv/bin/activate   |   Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ./profiler
cleanroom-profiler demo --out-dir captures/demo
cleanroom-profiler demo-fx
cleanroom-profiler demo-synth --out-dir captures/demo_synth
cleanroom-profiler demo-studio-fx --out-dir captures/demo_studio_fx
```

This builds the Pure-Rust DSP `cdylib`, profiles all **16 built-in clean-room synthetic targets** on strictly held-out evaluation audio/MIDI, exports ready-to-compile Rust weights + a `.nam` file for the synthetic Tube Amp, and prints the null-test scorecards:

| Built-In Synthetic Target | CLI Command | Verified Clean-Room Benchmark |
| :--- | :--- | :--- |
| **Tube Amplifier (180-Ch Bloom+Sag+KONE)** | `cleanroom-profiler demo` | **`99.98%`** held-out corr / **`-33.71 dB`** ESR / **`0.43 dB`** MR-STFT |
| **Overdrive Pedal (126-Ch 3-Pole)** | `cleanroom-profiler demo` | **`99.81%`** held-out corr / **`-24.29 dB`** ESR / **`0.77 dB`** MR-STFT |
| **Spring Reverb (4-Basis SVD + Toeplitz Tone)** | `cleanroom-profiler demo-fx` | **`100.00%`** SVD corr / **`100.00%`** tone corr |
| **Harmonic Tremolo (2-Basis SVD + Carrier Demod)** | `cleanroom-profiler demo-fx` | **`100.000%`** 2-basis energy + exact LFO Hz |
| **Analog BBD Delay (Loop FIR + 30-Ch Sat)** | `cleanroom-profiler demo-fx` | Exact **`24`**-sample extra delay / **`100.00%`** loop & sat |
| **Vactrol + TPT SVF Envelope Filter (14-Param)** | `cleanroom-profiler demo-fx` | **`99.69%`** 3-corner mean waveform corr |
| **Soft-Knee Studio Compressor** | `cleanroom-profiler demo-fx` | `-20.05 dB` thresh (`-20.0`), `4.0:1` ratio, `6.07 dB` knee (`6.0`) |
| **Wavetable/VA Synth (Ladder24 + Curved DADSR)** | `cleanroom-profiler demo-synth` | **`99.80%`** held-out poly corr / **`-23.99 dB`** ESR / **`0.40 dB`** Spec Err |
| **4-Voice Stereo Unison Synth** | `cleanroom-profiler demo-synth` | **`99.64%`** held-out poly corr / **`-21.43 dB`** ESR / **`-0.10 dB`** ΔWidth |
| **2-Operator FM / PM Synth (Bessel `J_n(β)`)** | `cleanroom-profiler demo-synth` | **`99.96%`** held-out poly corr / **`-31.28 dB`** ESR / **`0.37 dB`** MR-STFT |
| **True-Stereo BBD Chorus / Flanger (`v2.1`)** | `cleanroom-profiler demo-studio-fx` | **`99.98%`** held-out stereo corr / **`-34.11 dB`** ESR / **`0.62 dB`** MR-STFT |
| **Multi-Stage Staggered Analog Phaser (`v2.1`)** | `cleanroom-profiler demo-studio-fx` | **`99.99%`** held-out stereo corr / **`-38.15 dB`** ESR / **`0.14 dB`** MR-STFT |
| **Modulated `8×8` Householder FDN Reverb (`v2.1`)** | `cleanroom-profiler demo-studio-fx` | **`99.93%`** held-out stereo corr / **`-28.47 dB`** ESR / **`1.31 dB`** MR-STFT |
| **Program-Dependent Feedback/FF Dynamics (`v2.1`)** | `cleanroom-profiler demo-studio-fx` | **`99.99%`** held-out stereo corr / **`-37.66 dB`** ESR / **`0.17 dB`** MR-STFT |
| **Jiles–Atherton Magnetic Tape + Wow/Flutter (`v2.1`)** | `cleanroom-profiler demo-studio-fx` | **`99.96%`** held-out stereo corr / **`-28.34 dB`** ESR / **`0.14 dB`** MR-STFT |
| **Bias-Starve Sputter Fuzz & Octave Rectifier (`v2.1`)** | `cleanroom-profiler demo-studio-fx` | **`99.995%`** held-out corr / **`-39.74 dB`** ESR / **`0.23 dB`** MR-STFT |

### 2. Profile Any Plugin or Hardware Rig Cross-Platform (Windows / macOS / Linux)

```bash
# Step 1: Export the 15-second zero-leakage 24-bit WAV stimulus (optional: pass --di-wav your_guitar_di_48k.wav)
cleanroom-profiler export-stimulus --out captures/stim_15s.wav

# Step 2: Render captures/stim_15s.wav through your VST3/CLAP/AAX plugin in any DAW
#         (or re-amp through a physical amp/pedal at 48 kHz) -> save as captures/wet_15s.wav

# Step 3: Auto-align latency, factor H_pre/H_post, fit 180-ch Bloom+Sag+KONE, verify held-out accuracy & export Rust + NAM
cleanroom-profiler profile-wav-pair \
  --input-wav captures/stim_15s.wav \
  --output-wav captures/wet_15s.wav \
  --name "My Custom Amp" \
  --out-dir captures/my_amp \
  --export-nam
```

### 3. Live Headless Parameter Sweep, Studio FX & Synthesizer Capture (Cross-Platform CLAP 1.2 + macOS AudioUnit)

**Universal Cross-Platform CLAP 1.2 (`Windows`, `Linux`, and `macOS` — zero third-party SDK dependencies):**

```bash
# List installed `.clap` plugins across standard OS directories (and $CLAP_PATH)
cleanroom-profiler list-claps

# Inspect any `.clap` FX or synth plugin (parameters, ports, latency, impulse or MIDI probe)
cleanroom-profiler discover-clap --plugin-id org.surge-synth-team.surge-xt --probe-midi-note 60
cleanroom-profiler discover-clap --plugin-id org.surge-synth-team.surge-xt-fx --probe-impulse

# Profile a live `.clap` synthesizer cross-platform (Windows / Linux / macOS) into Pure-Rust weights
cleanroom-profiler profile-synth-clap --config examples/config_surge_xt_template.json --out-dir captures/surge_xt_clap
cleanroom-profiler profile-synth-clap --config examples/config_vital_template.json --out-dir captures/vital_clap

# Profile a live `.clap` guitar amp / overdrive / distortion plugin cross-platform (180-ch Bloom+Sag+KONE + optional NAM)
cleanroom-profiler profile-amp-clap \
  --plugin-id org.surge-synth-team.surge-xt-fx \
  --name "Surge XT Guitar Drive" \
  --set-param "FX Type=0.14814815" \
  --set-param "Distortion Feedback=0.0" \
  --set-param "Distortion Drive=0.65" \
  --auto-onset \
  --out-dir captures/guitar_drive_clap

# Profile a live `.clap` Studio FX plugin cross-platform (e.g., open-source CHOWTapeModel v2.11.4 — Tape, Chorus/Flanger, Phaser, FDN Reverb, Dynamics, Fuzz)
cleanroom-profiler profile-studio-fx-clap \
  --plugin-id org.chowdsp.CHOWTapeModel \
  --fx-type tape_machine \
  --name "CHOWTapeModel v2.11.4 (Warm Driven Tape)" \
  --set-param "Tape Drive=0.78" \
  --set-param "Tape Saturation=0.72" \
  --set-param "Tape Bias=0.55" \
  --set-param "Tape Speed=0.35" \
  --auto-onset \
  --out-dir captures/chowtape_clap
```

**macOS AudioUnit (`aumu` / `aumf` / `aufx`) & Cross-Platform Offline `.mid`:**

```bash
# List installed AudioUnits with exact FourCCs
cleanroom-profiler list-aus --type aumu

# Capture a live macOS `aumu` synth or `aufx` Studio FX AudioUnit
cleanroom-profiler profile-synth-au --config examples/config_surge_xt_template.json --out-dir captures/surge_xt_patch
cleanroom-profiler profile-studio-fx-au --subtype SFXT --mfg VmbA --fx-type tape_machine --auto-onset --out-dir captures/tape_fx

# Or export calibration + held-out `.mid` files for cross-platform VST3/AAX synth bouncing in any DAW
cleanroom-profiler export-synth-midi --out-dir captures/synth_midi --bpm 120
```

Then copy `examples/config_amp_template.json`, `examples/config_pedal_template.json`, `examples/config_cab_template.json`, `examples/config_surge_xt_template.json`, or `examples/config_vital_template.json`, fill in your discovered PIDs or parameter names, and follow [`WORKFLOW.md`](WORKFLOW.md) (plus [`skill/cleanroom-dsp-profiler/references/time-mod-dynamics-fx.md`](skill/cleanroom-dsp-profiler/references/time-mod-dynamics-fx.md) and [`skill/cleanroom-dsp-profiler/references/synthesizer-capture.md`](skill/cleanroom-dsp-profiler/references/synthesizer-capture.md)).

#### Verified Real-World Third-Party CLAP & AudioUnit Benchmarks (Strictly Held-Out, Clean-Room Black-Box I/O)

| Live Open-Source C++ Plugin Target | Host Backend | CLI Command | Held-Out Corr % | Raw / Scaled ESR | Spec Err / MR-STFT |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **Surge XT Guitar Drive (`org.surge-synth-team.surge-xt-fx`)** | **CLAP 1.2 (Win/Linux/macOS)** | `profile-amp-clap --auto-onset` | **`100.00%`** | `-48.20 / -48.25 dB` | `0.02 / 0.03 dB` |
| **CHOWTapeModel v2.11.4 (`org.chowdsp.CHOWTapeModel`, Warm Driven 7.5 IPS)** | **CLAP 1.2 (Win/Linux/macOS)** | `profile-studio-fx-clap --fx-type tape_machine --auto-onset` | **`99.91%`** | `-24.98 / -27.59 dB` | `0.36 / 0.24 dB` |
| **CHOWTapeModel v2.11.4 (`org.chowdsp.CHOWTapeModel`, Default 15 IPS)** | **CLAP 1.2 (Win/Linux/macOS)** | `profile-studio-fx-clap --fx-type tape_machine --auto-onset` | **`99.86%`** | `-24.97 / -25.55 dB` | `0.28 / 0.41 dB` |
| **Dragonfly Plate Reverb v3.2.10 (`michaelwillis.dragonfly.plate`, DPF)** | **CLAP 1.2 (Win/Linux/macOS)** | `profile-studio-fx-clap --fx-type fdn_reverb` (`99.9987%` 4-basis SVD) | **`98.35%`** | `-14.84 / -14.84 dB` | `1.10 / 1.96 dB` |
| **ZL Compressor v0.6.1 (`aufx/Comp/Zliu`, JUCE 8 Lookahead / Bus Comp)** | macOS AudioUnit | `profile-studio-fx-au --fx-type program_dynamics` | **`99.86%`** (`99.01%` Bus) | `-20.91 / -25.40 dB` | `0.60 / 0.77 dB` |
| **Surge XT (`org.surge-synth-team.surge-xt`)** | **CLAP 1.2 (Win/Linux/macOS)** | `profile-synth-clap --config examples/config_surge_xt_template.json` | **`95.64%`** (`99.69%` AU) | `-10.58 / -10.69 dB` | `1.54 / 2.12 dB` |
| **Surge XT Effects ChowTape (`org.surge-synth-team.surge-xt-fx`)** | **CLAP 1.2 (Win/Linux/macOS)** | `profile-studio-fx-clap --fx-type tape_machine --auto-onset` | **`99.78%`** | `-23.56 / -23.61 dB` | `0.10 / 0.29 dB` |
| **Surge XT (`aumu/SgXT/VmbA`) Polyphonic Synth** | macOS AudioUnit | `profile-synth-au --config examples/config_surge_xt_template.json` | **`99.69%`** | `-22.10 / -22.11 dB` | `0.21 / 0.94 dB` |
| **Surge XT Effects ChowTape (`aufx/SFXT/VmbA`)** | macOS AudioUnit | `profile-studio-fx-au --fx-type tape_machine --auto-onset` | **`99.79%`** | `-22.01 / -23.77 dB` | `0.38 / 0.71 dB` |
| **Surge XT Effects Stereo Flanger (`aufx/SFXT/VmbA`)** | macOS AudioUnit | `profile-studio-fx-au --fx-type chorus_flanger` | **`98.39%`** | `-14.94 / -14.96 dB` | `1.15 / 1.84 dB` |

*(No third-party plugin binaries, presets, or captured weights are distributed in this repository — install any CLAP/AudioUnit/VST3 you own locally and run the commands above to verify.)*

---

### 4. Zero-Config Universal Auto-Profile → Custom-Skinned VST3 + CLAP Plugin (`v2.5`)

Point `cleanroom-profiler auto-profile` at **ANY** plugin (Tube Amp, Overdrive Pedal, Delay, Reverb, Tape Machine, Chorus/Phaser, Compressor, Fuzz, or Polyphonic MIDI Synthesizer) with **zero manual `--fx-type` or `--sweep` flags**. The engine automatically classifies the device acoustically, screens every parameter to separate live rotary knobs from binary toggle switches (skipping silent/dead controls), sweeps multi-step curves, exports `capture_manifest.json` + Pure-Rust `CapturedDspEngine`, and scaffolds a ready-to-compile **VST3 + CLAP** plugin:

```bash
# 1. Zero-config auto-profile across ALL 5 built-in synthetic device families (Amp, Pedal, Delay, Reverb, Synth):
cleanroom-profiler demo-auto-profile --target all --out-dir captures/demo_auto --scaffold-dir plugins/demo_auto

# 2. Zero-config auto-profile of ANY live open-source CLAP plugin -> custom-styled VST3 + CLAP crate:
#    Control resolution vs. capture time with `--quality fast | standard | ultra`, `--sweep-steps N`, `--gain-brackets N`, and `--coupled-tonestack`!
cleanroom-profiler auto-profile --plugin-id michaelwillis.dragonfly.plate --quality standard --out-dir captures/my_plate --scaffold-dir my-plate-reverb --theme vintage-rack
cleanroom-profiler auto-profile --plugin-id org.chowdsp.CHOWTapeModel     --quality standard --out-dir captures/my_tape  --scaffold-dir my-tape-machine --theme dark-studio
cleanroom-profiler auto-profile --plugin-id org.surge-synth-team.surge-xt --quality standard --out-dir captures/my_synth --scaffold-dir my-custom-synth --theme neon-pedal

# 2b. Studio-reference Ultra capture (21 knob steps, 9 nonlinear Gain brackets, coupled 5x5x5 = 125-knot 3D Bass x Mid x Treble cube):
cleanroom-profiler demo-auto-profile --target amp --quality ultra --out-dir captures/amp_ultra --scaffold-dir my-ultra-amp

# 3. Compile REAL cross-platform VST3 & CLAP bundles (works for Audio FX AND Polyphonic MIDI Synths!):
cd my-plate-reverb && cargo xtask bundle dragonfly-plate-reverb --release
```

| Capture Resolution Preset (`--quality`) | `--sweep-steps` | `--gain-brackets` | Coupled 3D Tone Stack (`--coupled-tonestack`) | Use Case |
| :--- | :---: | :---: | :---: | :--- |
| **`fast`** | `5` | `3` | Off (`1D` per EQ knob) | Rapid draft & UI layout iteration |
| **`standard`** *(default)* | `9` | `5` | Off (`1D` per EQ knob) | Balanced high-accuracy capture (`>99.8%`) |
| **`ultra`** | `21` | `9` | **On (`5×5×5 = 125` knots)** | Studio reference across steep tapers, edge-of-breakup, and passive TMB interaction *(zero extra DAW runtime CPU!)* |

| Compiled `.clap` / `.vst3` Binary (Verified Head-to-Head via `ClapHostBackend`) | Auto-Detected Engine | Auto-Discovered Live Controls | Unseen Multi-Knob / MIDI Result |
| :--- | :---: | :--- | :---: |
| **Tube Amplifier Head** (`SyntheticAmpBackend`) | `amp` (`0.92`) | **6 knobs + 2 switches** (`Bright`, `Mid Boost`, `Gain`, `Bass`, `Middle`, `Treble`, `Master`, `Presence`) | **`99.926%`** corr / `-28.25 dB` ESR at unseen 8-control combo |
| **Overdrive Stompbox** (`SyntheticOverdriveBackend`) | `pedal` (`0.90`) | `Drive`, `Tone`, `Level` | **`99.803%`** corr / `-23.99 dB` ESR at unseen 3-knob combo |
| **Analog BBD Delay** (`SyntheticBbdDelayBackend`) | `delay_bbd` (`0.94`) | `Time`, `Feedback`, `Mix`, `Tone` | Exact `24`-smp loop offset; live `50.4 → 208.8 ms` Time sweep |
| **Send/Return Plate Reverb** (`SyntheticSendReturnReverbBackend`) | `fdn_reverb` (`0.95`) | `Send`, `Return`, `Dry Level`, `Decay`, `Pre-Delay` | **L `99.70%` / R `99.74%`** corr at unseen 5-knob combo + ADAA rail |
| **Polyphonic Wavetable Synth** (`SyntheticWavetableVaSynthBackend`) | `synth` (`0.98`) | 8 live synth knobs (`Frame`, `Cutoff`, `Res`, `Drive`, `Env`, `A/D/S`) | **`99.81%`** poly corr; live MIDI triad Cutoff `176 → 11,519 Hz` |
| **Live `Dragonfly Plate Reverb.clap`** (Open-Source DPF) | `fdn_reverb` (`0.95`) | `Dry Level`, `Wet Level`, `Predelay`, `Decay`, `High Cut` *(dead `early_damp` auto-skipped)* | **`98.35%`** corr; `0.0` smp Pre-Delay err, `0.01%` High Cut err |
| **Live `CHOWTapeModel.clap`** (Open-Source JUCE) | `tape_machine` (`0.94`) | 8 tape knobs (`In/Out`, `Bass/Treble`, `Sat`, `Bias`, `Wow`, `Flutter`) | **`99.87%`** corr / `-24.71 dB` ESR / `0.36 dB` MR-STFT |
| **Live `Surge XT.clap`** (Open-Source Synth) | `synth` (`0.98`) | 8 Scene-A knobs (`Drive`, `Cutoff`, `Res`, `ADSR`, `Gain`) | Real MIDI `.clap`+`.vst3`; live triad Cutoff `227 → 2,974 Hz` |

Every visual element lives strictly in **`src/ui_theme.rs`** (palette, faceplate, corner screws, power LED, 270-degree hardware rotary knobs, metallic toggle switches, stereo peak meters) while DSP weights and control LUTs stay safely isolated in **`src/captured_weights.rs`** (`CapturedDspEngine`) and **`src/lib.rs`** — so you can ask any AI coding agent to redesign the plugin in any aesthetic without breaking audio, MIDI, or DAW automation.

---

## Using the Portable AI Agent Skill

Drop `skill/cleanroom-dsp-profiler/` into your AI coding agent's skills directory so your assistant can drive discovery, profiling, Rust DSP scaffolding, and diagnostic null-test debugging end-to-end:

- **Antigravity:** Copy `skill/cleanroom-dsp-profiler` to `~/.gemini/config/skills/cleanroom-dsp-profiler`
- **Claude Code / Codex / Cursor:** Copy `skill/cleanroom-dsp-profiler` into your workspace `.skills/` or `.claude/skills/` directory and reference `skill/cleanroom-dsp-profiler/SKILL.md`

Example prompts once installed:
> *"Use the `cleanroom-dsp-profiler` skill to help me profile my guitar amp capture in `captures/wet_15s.wav`, export Pure-Rust weights into `dsp-core-rust`, and verify held-out waveform correlation and spectral error."*
>
> *"Use the `cleanroom-dsp-profiler` skill (`references/time-mod-dynamics-fx.md`) to profile my tape machine, stereo chorus/phaser, and modulated FDN reverb AudioUnits into Pure-Rust `studio_fx` weights."*
>
> *"Use the `cleanroom-dsp-profiler` skill (`references/synthesizer-capture.md`) to profile my `aumu` wavetable/VA synthesizer AudioUnit with 4-topology ZDF filter ID and curved DADSR envelopes, and verify held-out polyphonic chord accuracy."*

---

## Legal, Clean-Room & Disclaimer Notice

This software is provided **strictly for clean-room acoustic system identification, audio DSP education, and personal/authorized engineering research** under the [MIT License](LICENSE) (`AS IS`, without warranty or liability of any kind).

Users are solely responsible for complying with all applicable laws, intellectual property rights, and End-User License Agreements (EULAs) of any third-party software or hardware they measure. Never redistribute third-party plugin binaries, proprietary presets, copyrighted IRs, or third-party artwork.

---

## Contributing & Pull Requests

Pull requests are warmly welcomed! See [`CONTRIBUTING.md`](CONTRIBUTING.md) for dev setup, invariants, and high-priority contribution ideas (including native live VST3 host backends, live ASIO/CoreAudio/PipeWire hardware loopback drivers, rotary Leslie horn/drum doppler models, granular/phase-vocoder pitch shifters, multiband dynamic EQ, 6-op arbitrary FM graphs, and SIMD/solver optimizations).

---

## Built by The Tone Geek

`cleanroom-dsp-profiler` is maintained in the open under the MIT License by **The Tone Geek** alongside our commercial Pure-Rust audio plugins, interactive browser circuit labs, and open-source hardware schematics:

- **[Slow Burn Trio](https://www.thetonegeek.com/shop?utm_source=github&utm_medium=readme&utm_campaign=cleanroom-dsp-profiler)** (`$49` perpetual / `$0` 7-day offline trial) — Pure-Rust 3-amp suite (`'64 Austin`, `Steel String #002`, `Trio Custom`) + full pedalboard (TS10, Klon, Bluesbreaker, Katana, Q-Tron+, Gravity Tank trem/reverb, BBD delay) + NAM A2 & IR export.
- **[Tunxis Drive](https://www.thetonegeek.com/shop?utm_source=github&utm_medium=readme&utm_campaign=cleanroom-dsp-profiler)** (`$29` perpetual / `$0` 7-day offline trial) — Boutique dual-channel Clean/Lead tube amp Pure-Rust suite + NAM A2 & IR export.
- **[Interactive Browser SPICE Labs](https://www.thetonegeek.com/labs?utm_source=github&utm_medium=readme&utm_campaign=cleanroom-dsp-profiler)** — Free browser circuit simulations: [UltraPhonix Bandmaster](https://www.thetonegeek.com/ultraphonix-bandmaster?utm_source=github&utm_medium=readme&utm_campaign=cleanroom-dsp-profiler) · [Box-a-Later](https://www.thetonegeek.com/box-a-later?utm_source=github&utm_medium=readme&utm_campaign=cleanroom-dsp-profiler) · [Dumbleland #011](https://www.thetonegeek.com/dumbleland-011?utm_source=github&utm_medium=readme&utm_campaign=cleanroom-dsp-profiler) · [Steel String Singer #002](https://www.thetonegeek.com/sss-002?utm_source=github&utm_medium=readme&utm_campaign=cleanroom-dsp-profiler).
- **[YouTube @TheToneGeek](https://www.youtube.com/@TheToneGeek)** · **[All Links Hub](https://www.thetonegeek.com/links?utm_source=github&utm_medium=readme&utm_campaign=cleanroom-dsp-profiler)**
