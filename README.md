# Clean-Room DSP Profiler (`cleanroom-dsp-profiler`)

[![CI](https://github.com/colganr/cleanroom-dsp-profiler/actions/workflows/ci.yml/badge.svg)](https://github.com/colganr/cleanroom-dsp-profiler/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A **clean-room, black-box audio DSP profiling toolkit, Pure-Rust starter engine, and portable AI coding-agent skill** for capturing **guitar amplifiers, overdrive/boost pedals, multi-microphone speaker cabinets, spring/plate reverbs, analog BBD & digital delays, harmonic/optical tremolos, Vactrol+SVF envelope filters, and soft-knee studio compressors** with **>99% held-out waveform correlation** across interactive knobs and switches.

Built to help audio DSP engineers and fellow AI-agent users skip months of trial and error on Wiener–Hammerstein separation, 12AX7 triode **bloom**, B+ power-supply **sag**, cathode-bypass dynamics, coupled `V1 → V2` interstage saturation, 96 kHz recurrent **KONE** reservoirs, closed-form **1st-order ADAA**, **coupled Pareto MR-STFT** spectral polish, **Speaker Cab Time-of-Flight (ToF)** phase alignment, low-rank SVD reverb/tremolo factorization, NE570 BBD delay companding & loop deconvolution, 2-state CdS Vactrol+OTA SVF optimization, scale-penalized ridge regression, and hardened zero-allocation, zero-`libm` Pure-Rust SIMD code (`#[inline(never)]` `x86_64` FTZ/DAZ + AVX2/SSE2/NEON).

---

## Architecture Overview

Static neural snapshots freeze every knob and toggle at one setting. Naive block models that lump the entire linear impulse response before a waveshaper starve highs entering clipping stages and leave distortion harmonics unfiltered (`3–4 dB` spectral error).

`cleanroom-dsp-profiler` factors nonlinear, dynamic, modulated, and time-based gear into composable, interactive **Pure-Rust DSP engines**:

```mermaid
flowchart TD
    X["Input x[n]"] --> PREFX

    subgraph PREFX["Pre-Amp Dynamics & Drive"]
        direction LR
        EF["EnvelopeFilterEngine (Vactrol + TPT 2-Pole SVF)"]
        CMP["StudioCompressorEngine (Soft-Knee Feed-Forward)"]
        OD["OverdriveEngine (126-Ch 3-Pole + 96 kHz KONE)"]
        EF --> CMP --> OD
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

    subgraph POSTFX["Post-Amp Time & Modulation FX"]
        direction LR
        TREM["HarmonicTremoloEngine (128-tap Dual SVD Crossover + LFO)"]
        DLY["DelayBbdEngine (Hermite + Loop FIR + 30-Ch BBD Sat)"]
        REV["SpringReverbEngine (4-Basis SVD Decay + 64-tap Wet Tone)"]
        TREM --> DLY --> REV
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
- **Bit-Exact Python ↔ Rust Parity + 50–100× Rust FFI Acceleration:** The Python profiler automatically loads the compiled Pure-Rust `cdylib` (`libcleanroom_dsp`) when present, guaranteeing exact feature parity with runtime audio playback (and falling back to pure NumPy when `rustc` isn't installed).

---

## What This Repository Includes

| Component | Location | Description |
| :--- | :--- | :--- |
| **Portable AI Agent Skill** | `skill/cleanroom-dsp-profiler/` | Ready-to-load `SKILL.md` (`v1.2.0`) + **6 technical reference manuals** (including Time-Based/Mod/Dynamics FX and hardened Windows/CLAP/Linux DAW integration) compatible with **Antigravity, Claude Code, Codex, and Cursor** so your AI coding agent follows every guardrail automatically. |
| **End-to-End Profiling Workflow** | `WORKFLOW.md` | Complete 7-stage engineering playbook from parameter discovery & host settling to Rust codegen, Pareto MR-STFT polish, Cab ToF audit, held-out null testing, DAW wrapping, and NAM export. |
| **Cross-Platform Python Profiler** | `profiler/amp_profiler/` | Lightweight **NumPy-only** profiling engine (no PyTorch/SciPy required) covering **Amps, Overdrives, 2D/3D Cabs (with ToF phase audit), Spring/Plate Reverbs (SVD + Min-Phase/Causal Tone), Analog BBD & Digital Delays, Harmonic/Optical Tremolo, 2-State CdS Vactrol+OTA SVF Envelope Filters, and Studio Compressors** via the unified `cleanroom-profiler` CLI (`demo`, `demo-fx`, `discover`, `export-stimulus`, `profile-wav-pair`). |
| **Dual Target Backends** | `profiler/amp_profiler/backends/` | (1) **Cross-Platform Offline WAV-Pair / Hardware Re-Amp** (`Windows / macOS / Linux` — profile any VST3/CLAP/AAX rendered in any DAW or any physical amp/pedal); (2) **Live Headless macOS AudioUnit** (`AudioToolbox` + `CFRunLoop`); plus a clean `TargetBackend` ABC for community PRs. |
| **Clean-Room Pure-Rust DSP Crate** | `dsp-core-rust/` | Zero-allocation, zero-`libm` `rlib` + `cdylib` crate (`v1.2.0`): `#[inline(never)]` `DenormalGuard` (FTZ/DAZ), `fast_tanh` / `fast_powf_pos` / `fast_exp` / `fast_log2_pos` / `fast_tan_svf`, closed-form **1st-order ADAA**, `read_hermite_4pt`, runtime-dispatched `AVX2+FMA` / `SSE2` / `NEON` SIMD dot products, `cepstral_fir`, `amp_core`, `pedal_core`, `cab_grid`, `spring_reverb`, `delay_bbd`, `harmonic_trem`, `envelope_filter`, `nam_capture`, and C ABI FFI. |
| **NAM `v0.5.4` & 24-Bit Cab IR Exporter** | `profiler/amp_profiler/nam_export.py` | Clean-room WaveNet distiller (`standard` / `feather` / `nano`) matching NeuralAmpModelerCore's exact flat weight layout, plus `2048`-sample `48 kHz` `24-bit PCM` `.wav` IR writer. |
| **Synthetic Reference Demo & Test Suite** | `examples/` & `profiler/tests/` | Built-in copyright-free procedural guitar DI generator + **7 synthetic clean-room targets** (Tube Amp, Overdrive Pedal, Spring Reverb, Analog BBD Delay, Harmonic Tremolo, Classic & 2-State CdS Vactrol+OTA SVF Envelope Filter, and Soft-Knee Studio Compressor), verified by `12` Rust unit tests and `18` Python parity, MR-STFT, Cab ToF & accuracy tests in CI. |
| **Privacy & Clean-Room Audit Gate** | `scripts/audit_public_release.py` | Automated scanner run locally and in GitHub Actions CI to prevent accidental PII, hardcoded OS paths, secrets, or proprietary assets from entering commits or PRs. |

---

## What This Repository Does NOT Include

To keep this project strictly clean-room, legally sound, and focused on core DSP profiling, the following are **explicitly excluded**:

- **No commercial plugin weights, captures, factory presets, IRs, or `.nam` files** — you must supply and locally profile only plugins or hardware you own/have the right to measure.
- **No third-party artwork, UI skins, brand logos, or sprite/asset extractors** — zero copyrighted graphics or UI cloning tools.
- **No binary disassembly, memory dumping, or reverse-engineering scripts** — this toolkit performs **strictly black-box audio I/O system identification** (feeding test signals in and measuring audio out). All KONE reservoir matrices in `reservoir.rs` / `reservoir.py` are 100% mathematically generated clean-room constants.
- **No turnkey DAW plugin installers, GUI frameworks, DRM/licensing, encrypted weight vaults, or cloud update backends** — `dsp-core-rust` provides the compiled audio engine + C ABI + engineering guide (`skill/cleanroom-dsp-profiler/references/daw-and-standalone-guide.md`) for integrating into `nih-plug` (VST3/CLAP), AUv2, or `cpal` standalone apps.
- **No copyrighted guitar DI audio stems** — includes a procedural multi-harmonic guitar DI generator for demos/CI; drop in your own `48 kHz` dry guitar `.wav` for musical profiling.
- **No native live VST3/CLAP headless host driver yet** — use the **Cross-Platform Offline WAV-Pair backend** on Windows/Linux/macOS today, or the native macOS AudioUnit backend on macOS. *(Native VST3/CLAP host backends are our #1 welcome PR contribution!)*
- **No pitch-shifters, algorithmic FDN reverbs, BBD chorus FM-depth profilers, or polyphonic synth profilers** — reverb profiling uses low-rank SVD convolution (`SpringReverbEngine`), delays use parametric Hermite + BBD loop FIR/saturation (`DelayBbdEngine`), and modulation covers dual-band LFO crossover tremolos (`HarmonicTremoloEngine`) + Vactrol/SVF envelope filters (`EnvelopeFilterEngine`). *(BBD chorus/flanger FM depth, multi-stage phasers, and algorithmic FDN reverbs are welcome PR additions!)*

---

## 5-Minute Quickstart (Windows, macOS & Linux)

### Prerequisites
- **Python `>= 3.10`** (`numpy` installed automatically; zero PyTorch/SciPy dependency)
- **Rust stable toolchain** *(optional but recommended for 50–100× faster feature extraction and compiling your own plugins)*

### 1. Run the Built-In Clean-Room Synthetic Demos (All 7 Targets)

```bash
git clone https://github.com/colganr/cleanroom-dsp-profiler.git
cd cleanroom-dsp-profiler

# Option A: One-command build & full demo suite (macOS / Linux)
# Builds libcleanroom_dsp, creates .venv, runs Amp+OD demo + all 5 FX demos
./examples/run_synthetic_demo.sh

# Option B: Cross-platform manual commands (Windows PowerShell / macOS / Linux)
cd dsp-core-rust && cargo build --release && cd ..
python3 -m venv .venv
# macOS / Linux: source .venv/bin/activate   |   Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ./profiler
cleanroom-profiler demo --out-dir captures/demo
cleanroom-profiler demo-fx
```

This builds the Pure-Rust DSP `cdylib`, profiles all **7 built-in clean-room synthetic targets** on strictly held-out evaluation audio, exports ready-to-compile Rust weights + a `.nam` file for the synthetic Tube Amp, and prints the null-test scorecard:

| Built-In Synthetic Target | CLI Command | Verified Clean-Room Benchmark |
| :--- | :--- | :--- |
| **Tube Amplifier (180-Ch Bloom+Sag+KONE)** | `cleanroom-profiler demo` | **`99.98%`** held-out corr / **`-33.71 dB`** ESR / **`0.43 dB`** MR-STFT |
| **Overdrive Pedal (126-Ch 3-Pole)** | `cleanroom-profiler demo` | **`99.81%`** held-out corr / **`-24.29 dB`** ESR / **`0.77 dB`** MR-STFT |
| **Spring Reverb (4-Basis SVD + Toeplitz Tone)** | `cleanroom-profiler demo-fx` | **`100.00%`** SVD corr / **`100.00%`** tone corr |
| **Harmonic Tremolo (2-Basis SVD + Carrier Demod)** | `cleanroom-profiler demo-fx` | **`100.000%`** 2-basis energy + exact LFO Hz |
| **Analog BBD Delay (Loop FIR + 30-Ch Sat)** | `cleanroom-profiler demo-fx` | Exact **`24`**-sample extra delay / **`100.00%`** loop & sat |
| **Vactrol + TPT SVF Envelope Filter (14-Param)** | `cleanroom-profiler demo-fx` | **`99.69%`** 3-corner mean waveform corr |
| **Soft-Knee Studio Compressor** | `cleanroom-profiler demo-fx` | `-20.05 dB` thresh (`-20.0`), `4.0:1` ratio, `6.07 dB` knee (`6.0`) |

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

### 3. Live Headless Parameter Sweep (macOS AudioUnit)

```bash
# Discover parameter IDs, min/max/defaults, and exact sample onset latency
cleanroom-profiler discover --type aufx --subtype XXXX --mfg YYYY --probe-impulse
```

Then copy `examples/config_amp_template.json`, `examples/config_pedal_template.json`, or `examples/config_cab_template.json`, fill in your discovered PIDs, and follow [`WORKFLOW.md`](WORKFLOW.md) (plus [`skill/cleanroom-dsp-profiler/references/time-mod-dynamics-fx.md`](skill/cleanroom-dsp-profiler/references/time-mod-dynamics-fx.md) for reverbs, delays, tremolo, envelope filters, and compressors).

---

## Using the Portable AI Agent Skill

Drop `skill/cleanroom-dsp-profiler/` into your AI coding agent's skills directory so your assistant can drive discovery, profiling, Rust DSP scaffolding, and diagnostic null-test debugging end-to-end:

- **Antigravity:** Copy `skill/cleanroom-dsp-profiler` to `~/.gemini/config/skills/cleanroom-dsp-profiler`
- **Claude Code / Codex / Cursor:** Copy `skill/cleanroom-dsp-profiler` into your workspace `.skills/` or `.claude/skills/` directory and reference `skill/cleanroom-dsp-profiler/SKILL.md`

Example prompts once installed:
> *"Use the `cleanroom-dsp-profiler` skill to help me profile my guitar amp capture in `captures/wet_15s.wav`, export Pure-Rust weights into `dsp-core-rust`, and verify held-out waveform correlation and spectral error."*
>
> *"Use the `cleanroom-dsp-profiler` skill (`references/time-mod-dynamics-fx.md`) to profile my spring reverb and analog BBD delay AudioUnits, fit the 4-basis SVD decay + BBD loop FIR/saturation, and wire them into `SpringReverbEngine` and `DelayBbdEngine`."*

---

## Legal, Clean-Room & Disclaimer Notice

This software is provided **strictly for clean-room acoustic system identification, audio DSP education, and personal/authorized engineering research** under the [MIT License](LICENSE) (`AS IS`, without warranty or liability of any kind).

Users are solely responsible for complying with all applicable laws, intellectual property rights, and End-User License Agreements (EULAs) of any third-party software or hardware they measure. Never redistribute third-party plugin binaries, proprietary presets, copyrighted IRs, or third-party artwork.

---

## Contributing & Pull Requests

Pull requests are warmly welcomed! See [`CONTRIBUTING.md`](CONTRIBUTING.md) for dev setup, invariants, and high-priority contribution ideas (including native live VST3/CLAP host backends, germanium/silicon fuzz circuits, BBD chorus/flanger FM depth, multi-stage phasers, algorithmic FDN reverbs, optical/FET program-dependent compressors, and SIMD/solver optimizations).
