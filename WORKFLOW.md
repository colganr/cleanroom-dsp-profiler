# End-to-End Profiling-to-Plugin Workflow (`WORKFLOW.md`)

This workflow takes you (or your AI coding agent) from a target amplifier, overdrive pedal, speaker cabinet, or time-based / modulation / dynamics effect to a **verified, zero-allocation Pure-Rust DSP engine** achieving `>99%` held-out waveform correlation across interactive controls.

---

## Stage 0 — Choose Your Target Category & Profiling Path

| Category | Core DSP Engine | Recommended Profiling Path |
| :--- | :--- | :--- |
| **A. Guitar / Bass Amplifier Head** | Wiener–Hammerstein `H_pre` (`1024`-tap) → **180-Ch Bloom + Sag + 96 kHz KONE** (+ optional 3-Stage Invertible Tube Spine) → `H_post` (`64`-tap) | **Live Cross-Platform CLAP 1.2 (`Windows/Linux/macOS`)** OR **macOS Live AU** (full multi-knob/switch sweeps) OR **Offline WAV-Pair** (VST3/AAX/Hardware) |
| **B. Overdrive / Boost Stompbox** | `H_pre` (`256`-tap `Drive`) → **126-Ch 3-Pole + 96 kHz KONE** across `9` Gain brackets → `H_post` (`256`-tap `Tone`) → `Level` → `12 Hz` DC Block | Live CLAP 1.2, macOS AU, or Offline WAV-Pair |
| **C. Speaker Cabinet (2D / 3D Multi-Mic)** | `ScalableCabEngine<const N_SLOTS: usize>` (`1024`-tap `i16 + f32` quantized grid, bilinear/trilinear interpolation) | Live CLAP 1.2 / AU grid sweep or exported IR WAV folder |
| **D. Spring / Plate / Hall / Room Reverb** | `SpringReverbEngine` (`4`-basis SVD Decay compression + `64`-tap causal Toeplitz Wet Tone FIR + optional `4×` decimated `12 kHz` mode) | `profile_reverb_svd()` (`time_mod_fx.py`) |
| **E. Analog BBD & Digital Delay** | `DelayBbdEngine` (Hermite delay line + hidden `loop_extra_delay` + Toeplitz Hardness/BBD FIR + `30`-ch BBD bucket-rail saturation) | `profile_delay_bbd()` + `fit_bbd_30ch_saturation()` |
| **F. Harmonic / Optical Tremolo & Mod** | `HarmonicTremoloEngine` (carrier-demod LFO speed + impulse-train SVD dual crossover FIRs + phase-locked `Intensity=0` saturation) | `profile_harmonic_tremolo()` |
| **G. Envelope Filter & Compressor / EQ** | `EnvelopeFilterEngine` (Vactrol + TPT 2-pole SVF) & `StudioCompressorEngine` (soft-knee static + attack/release ballistics) | `profile_envelope_filter()` & `profile_compressor()` |
| **H. Polyphonic Wavetable / VA / Unison / FM Synth (`v2.0`)** | `CleanroomSynthEngine` (2D mipmapped wavetables, 8-voice stereo unison, 4-topology nonlinear ZDF filters, curved DADSRs, 2-op FM/PM) | `cleanroom-profiler profile-synth-clap` (Win/Linux/macOS CLAP 1.2), `profile-synth-au` (macOS AU), or `export-synth-midi` |
| **I. Studio Chorus/Flanger, Phaser/Uni-Vibe, Modulated FDN Reverb, Program Dynamics, Jiles–Atherton Tape & Sputter Fuzz/Octave (`v2.1`)** | `ChorusFlangerEngine`, `PhaserEngine`, `ModulatedFdnReverbEngine`, `ProgramDynamicsEngine`, `TapeMachineEngine`, `FuzzRectifierEngine` (`studio_fx.rs`) | `cleanroom-profiler demo-studio-fx`, `profile-studio-fx-clap` (Win/Linux/macOS CLAP 1.2), or `profile-studio-fx-au` |

*(For detailed step-by-step capture protocols for Categories D–I, see [`skill/cleanroom-dsp-profiler/references/time-mod-dynamics-fx.md`](skill/cleanroom-dsp-profiler/references/time-mod-dynamics-fx.md) and [`skill/cleanroom-dsp-profiler/references/synthesizer-capture.md`](skill/cleanroom-dsp-profiler/references/synthesizer-capture.md), or run `cleanroom-profiler demo-fx` / `cleanroom-profiler demo-studio-fx` / `cleanroom-profiler demo-synth`.)*

---

## Stage 1 — Discovery, Host Hygiene & Onset Latency

### Path A: Live Headless macOS AudioUnit
1. **Enumerate all host parameters & measure onset latency:**
   ```bash
   cleanroom-profiler discover --type aufx --subtype XXXX --mfg YYYY --probe-impulse
   ```
   *(If `aufx` returns not found, try `--type aumf`, which many multi-FX guitar suites use for MIDI-controlled FX.)*
2. **Disable internal oversampling (if exposed) and bypass all other modules** (noise gate, tuner, cab, reverb, delay, limiter) so you isolate one nonlinear block at a time.
3. **Always run a full async settle** (`backend.settle(full=True)`) on every worker process and after every channel/mode toggle. Many plugins load internal models asynchronously over the first `~300 ms` or only initialize hidden charge-pump stages after cycling their mode toggle `0 → 1 → 0`.
4. Record the exact `onset_latency_samples` (commonly `0`, `16`, `32`, `64`, or `184` samples at `48 kHz`) and verify polarity (`+1` vs `-1`).

### Path B: Cross-Platform Offline WAV-Pair (Windows / macOS / Linux / Hardware)
1. **Export the 15-second zero-leakage composite stimulus:**
   ```bash
   cleanroom-profiler export-stimulus --out captures/stim_15s.wav
   # Or pass your own 48 kHz dry guitar DI recording:
   cleanroom-profiler export-stimulus --di-wav my_dry_guitar_48k.wav --di-peak 0.160 --out captures/stim_15s.wav
   ```
   - Use `--di-peak 0.160` (`-15.9 dBFS`) for passive single-coil pickups or `--di-peak 0.280` (`-11.1 dBFS`) for vintage humbuckers. Raw `-0.4 dBFS` normalized WAVs are `+15.5 dB` too hot and will slam clean amps into unrealistic distortion!
2. **Render `captures/stim_15s.wav`** at `48,000 Hz` (24-bit or 32-bit float mono WAV, zero dithering, zero limiter/gate/reverb) through your VST3/CLAP/AAX plugin in any DAW or through your physical hardware amp/pedal, saving as `captures/wet_15s.wav`.

---

## Stage 2 — Wiener–Hammerstein Linear Factorization (`H_pre` & `H_post`)

Never place the entire small-signal impulse response $H_{\text{tot}}(f)$ before the clipper!

1. **Small-Signal Total Response $H_{\text{tot}}(f)$:**
   - Capture with **symmetric bipolar impulses (`±1e-4`)** (`capture_bipolar_ir`):
     $$h_{\text{tot}}[n] = \frac{y_+[n] - y_-[n]}{2 \times 10^{-4}}$$
   - Why `±1e-4` instead of `0.01`? High-gain amps (`+40..+50 dB` linear gain) clip a `0.01` impulse, corrupting linear EQ curves. Bipolar subtraction also cancels tube bias drift and DC offsets.
2. **Post-Clipping Filter $H_{\text{post}}(f)$:**
   - Drive the target with hard-saturated log-spaced sine tones (`measure_post_ir_hard_sat`, `amp = 0.25..0.35`) so the clipper outputs a rail-to-rail square wave whose fundamental entering $H_{\text{post}}$ is flat across frequency; extract the fundamental via quadrature lock-in and fold into a `64`-tap minimum-phase FIR.
3. **Pre-Clipping Filter $H_{\text{pre}}(f)$:**
   - Deconvolve in the FFT domain (`deconvolve_pre_from_total`):
     $$H_{\text{pre}}(f) = \frac{H_{\text{tot}}(f)}{H_{\text{post}}(f) + \epsilon}$$
   - Route **pre-clipping controls** (`Gain`, `Bright`, `Mid`, `Deep`, `EQ1/EQ2`, `Bass/Middle/Treble`, `OD Drive`) into $H_{\text{pre}}$, and **post-clipping controls** (`Master`, `Presence`, `Half Power`, `6L6/6V6`, `OD Tone`) into $H_{\text{post}}$.
4. **Interactive Control Tensors (for multi-knob live sweeps):**
   - **Non-Additive $2^K$ Passive Switches (`capture_switch_combo_tensor`):** Passive switches share a `0 dB` divider ceiling; never add independent dB deltas (`+10–12 dB` overshoot bug!). Capture all $2^K$ states.
   - **Cap-Coupled 3D Tone Stack (`capture_tonestack_3d`):** Capture `5×5×5` `(Bass × Middle × Treble)` for each switch state that alters a tone-stack capacitor (e.g., `Mid Boost` paralleling a cap across `C_treble`).
   - **21-Point Pot Tapers (`capture_knob_bode_21`):** Sweep `Gain` (captures bright-cap bleed vs. wiper position), `Master`, and `Presence` across `[0.01 .. 1.00]`.

---

## Stage 3 — Nonlinear Core Calibration (Bloom, Sag & 96 kHz KONE)

1. **Zero-Leakage Split:**
   - Train **exclusively** on Segment 2 (`4.0s – 8.0s`: dynamic ramp + gated tone bursts + calibration DI).
   - **Never** include Segment 3 (`8.0s – 15.0s`) in regression fitting!
2. **Compile `dsp-core-rust` first** (`cd dsp-core-rust && cargo build --release`) so Python uses the compiled Rust FFI bridge (`rust_bridge.py`) — 50–100× faster and bit-identical to runtime DSP.
3. **Fit the Nonlinear Readout Weights:**
   - **Amplifiers (`fit_amp_180_weights`):** Evaluates the 180 zero-slope channels (`126` 3-pole + coupled `V1 → V2`, `48` 96 kHz coupled 2-triode KONE, `6` `35/383 Hz` sag recovery) + Bounded 12AX7 Triode Bloom `sat_0`, convolves all basis columns through $H_{\text{post}}$, and solves with **Scale-Penalized Ridge Cholesky Regression** across `5` or high-resolution **`9` gain brackets** (`AMP_GAIN_BRACKETS_9`). Pass `spectral_polish=True` (or `--spectral-polish` in `profile-wav-pair`) to run **coupled Pareto `MR-STFT` spectral polish** for cleaner upper-harmonic response without regressing ESR.
   - **Overdrive Pedals (`fit_pedal_126_weights`):** Evaluates the 126 3-pole + 96 kHz 8-state KONE features across `9` Drive brackets (`[0.00..1.00]`), setting `subtract_dry=True` for op-amp clean-bleed topologies (TS/Klon) or `False` for pure series clippers.
   - *(Tip for stacked pedals: include hot input peaks `0.40..0.70` in your calibration pass so overdrive stages stay well-behaved when boosted by another pedal!)*

---

## Stage 4 — Scalable Speaker Cabinet IR Grid & ToF Phase Audit (Optional)

1. Capture `1024`-tap IRs at `48 kHz` (`imp_amp = 0.5`) across spatial knots:
   - 2D: `(Position × Distance)` (e.g., `6 × 3`)
   - 3D: `(Axis × Distance × Angle)` (e.g., `3 × 2 × 2`)
2. Run **`audit_cab_grid_tof()`** (automatically enabled in `capture_cab_grid`). If adjacent distance knots show `> 1.5` samples of Time-of-Flight arrival spread (`comb_risk: True`), pass `align_tof=True` (or call `align_cab_grid_tof()`) before quantization so bilinear/trilinear blending stays phase-coherent without comb filtering.
3. Quantize via `quantize_cab_grid` into `<name>_cab_grid.bin` (`i16` little-endian) + `<name>_cab_scales.rs` (`f32` peak scales, `-96.3 dB` floor, 50% binary savings).
4. Wire directly into `ScalableCabEngine<N>` in `dsp-core-rust/src/cab_grid.rs`.

---

## Stage 5 — Export Pure-Rust Weights & Verify Held-Out Null Test

1. Export Rust weight tables with `export_amp_rust_weights` / `export_pedal_rust_weights`.
2. Run strictly held-out verification (`verify.py::compute_null_metrics`) on Segment 3 (`8.0s – 15.0s`):

| Metric | Target (Clean / Mid-Gain / OD) | Target (Cascading High-Gain / Sag-Heavy) | If Worse, Inspect |
| :--- | :---: | :---: | :--- |
| **Held-Out Waveform Correlation** | **`> 99.0%`** | **`> 97.5%`** | Polarity sign, lag alignment, `H_post` separation |
| **Raw ESR** | **`< -20 dB`** | **`< -15 dB`** | `sat_0` bloom knee (`cp0/cn0`), gain-bracket density |
| **Mean Spectral Error (`80 Hz–6 kHz`) / `MR-STFT`** | **`< 0.5 dB`** | **`< 1.0 dB`** | Unfactored `H_post`, missing `2^K` switch combo, cap-coupled tone stack, or enable `--spectral-polish` |
| **Output RMS Delta** | **`< ±0.3 dB`** | **`< ±0.5 dB`** | `post_scale` / `level_gain` normalization or scale-collapse ridge penalty |

Consult `skill/cleanroom-dsp-profiler/references/model-weight-taxonomy.md` to map any remaining error directly to the responsible weight tensor.

---

## Stage 6 — Optional `.nam` (`v0.5.4`) + 24-Bit Cab IR Export

If you want to take a snapshot of your dialed-in Pure-Rust chain onto a hardware player (Neural Amp Modeler, Valeton, Dimehead, Mod Dwarf, etc.):
- Run `distill_nam_v054` (or pass `--export-nam` to `cleanroom-profiler profile-wav-pair`) to generate a spec-compliant `v0.5.4` WaveNet `.nam` file + optional `2048`-sample `48 kHz` **`24-bit PCM`** `.wav` cabinet IR.
- Always bypass non-stationary FX (noise gate, pitch shift, stereo doubler, LFO modulation, delays, reverbs) during static `.nam` capture!

---

## Stage 7 — Interactive Knob Sweeps, `capture_manifest.json` & Custom-Skinned VST3/CLAP Plugin (`v2.4`)

Once a base capture passes held-out verification, turn it into a **functional, custom-styled cross-platform VST3 + CLAP plugin** in three commands:

1. **Zero-Config Universal Auto-Profile (`auto-profile`, `v2.5`) OR Explicit `--sweep`:**
   Point `cleanroom-profiler auto-profile` at ANY CLAP or AudioUnit plugin (Tube Amp, Overdrive Pedal, Delay, Reverb, Tape, Chorus/Flanger, Phaser, Dynamics, Fuzz, or Polyphonic MIDI Synth). It automatically classifies the device via acoustic/MIDI probes, screens active rotary knobs vs. binary toggle switches (skipping silent/bypassed parameters), sweeps multi-step curves, exports **`capture_manifest.json`** + **`captured_*_weights.rs`** (`CapturedDspEngine`), and optionally scaffolds a ready-to-compile VST3 + CLAP plugin in one shot:
   ```bash
   # Zero-config auto-profile across ALL 5 built-in clean-room device families (Amp, Pedal, Delay, Reverb, Synth):
   cleanroom-profiler demo-auto-profile \
     --target all \
     --out-dir captures/demo_auto \
     --scaffold-dir plugins/demo_auto

   # Zero-config auto-profile of ANY live open-source CLAP plugin -> ready-to-compile VST3 + CLAP:
   # Use `--quality fast | standard | ultra` (plus optional `--sweep-steps N`, `--gain-brackets N`, `--coupled-tonestack`, `--tonestack-grid N`)
   # to trade capture time against knot density with ZERO extra runtime DAW CPU!
   cleanroom-profiler auto-profile \
     --plugin-id michaelwillis.dragonfly.plate \
     --quality standard \
     --out-dir captures/my_plate_reverb \
     --scaffold-dir my-custom-reverb \
     --theme vintage-rack

   # Studio-reference Ultra amp capture (21 steps, 9 nonlinear Gain brackets, coupled 5x5x5 3D Bass x Mid x Treble cube):
   cleanroom-profiler demo-auto-profile --target amp --quality ultra --out-dir captures/amp_ultra --scaffold-dir my-ultra-amp

   # Works identically on Tape Machines & Polyphonic MIDI Synthesizers:
   cleanroom-profiler auto-profile --plugin-id org.chowdsp.CHOWTapeModel     --out-dir captures/my_tape  --scaffold-dir my-tape  --theme dark-studio
   cleanroom-profiler auto-profile --plugin-id org.surge-synth-team.surge-xt --out-dir captures/my_synth --scaffold-dir my-synth --theme neon-pedal

   # Or use explicit manual `--sweep` overrides on `profile-studio-fx-clap` / `profile-studio-fx-au` / `demo-interactive-reverb`:
   cleanroom-profiler demo-interactive-reverb \
     --out-dir captures/demo_interactive_reverb \
     --scaffold-dir my-custom-reverb \
     --theme vintage-rack
   ```
2. **Scaffold & Build Real VST3 + CLAP Bundles (`starter-plugin` / `scaffold-plugin`):**
   ```bash
   cleanroom-profiler scaffold-plugin \
     --manifest captures/my_plate_reverb/capture_manifest.json \
     --out-dir my-custom-reverb \
     --theme neon-pedal   # vintage-rack | neon-pedal | dark-studio | tweed-combo

   cd my-custom-reverb
   cargo xtask bundle <crate-name> --release
   # Outputs target/bundled/<crate-name>.clap AND target/bundled/<crate-name>.vst3!
   # (Synthesizers automatically compile as true polyphonic MIDI instruments!)
   ```
3. **Restyle Visually With Any AI Coding Agent (Zero Risk to DSP):**
   Every visual detail (palette, faceplate, screws, power LED, 270-degree hardware rotary knobs, metallic toggle switches, stereo peak meters) lives cleanly inside **`src/ui_theme.rs`**, decoupled from `src/captured_weights.rs` (`CapturedDspEngine`) and `src/lib.rs`. Tell your AI agent:
   > *"Open `my-custom-reverb/src/ui_theme.rs` and redesign it into a 1970s brushed-aluminum studio rack with warm amber meters, toggle switches, and bakelite knobs — leave `src/captured_weights.rs` and `src/lib.rs` untouched."*
4. **Advanced Integration (AUv2 / Standalone / Hardened Shipping Checklist):**
   - Your `dsp-core-rust` crate compiles with zero heap allocations and zero hot-loop `libm` calls on `aarch64-apple-darwin`, `x86_64-pc-windows-gnu`/`msvc`, and `x86_64-unknown-linux-gnu`. Downstream VST3/CLAP plugins depend with `default-features = false` so the built-in CI test `clap_entry` symbol never collides with `nih_export_clap!`.
   - **macOS AUv2:** Link `libcleanroom_dsp` via C ABI into an `AudioComponent` bundle and validate with `auval -v`.
   - **Standalone App:** Drive `process_mono_to_stereo` (`48,000 Hz / 512` default, supporting `32–128` low latency via CoreAudio on macOS, native Win32 COM `IASIO` + `IAudioClient3` low-latency WASAPI on Windows, and `ALSA / PipeWire` + `SCHED_FIFO` on Linux).
   - **Linux `x86_64` Cross-Builds on Apple Silicon:** Cross-compile inside a native `--platform linux/arm64` Docker container using `gcc-x86-64-linux-gnu` rather than `--platform linux/amd64` QEMU emulation.

See [`skill/cleanroom-dsp-profiler/references/daw-and-standalone-guide.md`](skill/cleanroom-dsp-profiler/references/daw-and-standalone-guide.md) for the complete cross-platform DAW, Windows ASIO/WASAPI, Linux cross-build, and real-time QA guide.
