# Synthesizer & Virtual Instrument Capture Protocol (`v2.2`)

`cleanroom-dsp-profiler` `v2.0+` extends clean-room black-box system identification from mono audio-in → audio-out processors (`aufx`) to **true-stereo, MIDI-driven polyphonic synthesizers (`CLAP 1.2` on Windows/Linux/macOS, plus `aumu`/`aumf` AUv2 on macOS)** — covering modern **wavetable**, **virtual-analog (VA) subtractive**, **stereo unison**, and **2-operator FM / phase-modulation** instruments (e.g., Vital, Surge XT, Diva/OB-Xd-class plugins).

> **Clean-Room Invariant:** Every synthesizer model is extracted strictly via black-box MIDI/CLAP event injection and stereo audio observation (`ClapHostBackend` native `dlopen`/`LoadLibraryW` across Windows/Linux/macOS, `MusicDeviceMIDIEvent` + `AudioUnitRender` on macOS AUv2, or offline `.mid` → stereo `.wav` bouncing). Never inspect or redistribute third-party binaries, factory wavetables, or commercial presets.

---

## 1. Signal Chain Modeled by `CleanroomSynthEngine` (`synth_core.rs`)

```mermaid
flowchart LR
    MIDI["MIDI Events\n(NoteOn/Off, Vel, PitchBend)"] --> OSC
    subgraph VOICE["16-Voice Zero-Alloc Polyphonic Stereo Voice"]
        direction LR
        OSC["WavetableBank (2D Mipmap)\n+ Phase Warp (Bend/Sync/PWM)\n+ 1..8 Stereo Unison + Drift"]
        FM["Osc 2 / FM Modulator\n(Ratio + Index + Env + Feedback)"]
        SUB["Sub Osc (-1 Oct)\n+ Colored Noise"]
        FLT["Dual-Ch Nonlinear ZDF Filter\n(Ladder24 / Svf12 / Diode24 / Comb)\n+ Keytrack + Filter DADSR + LFO"]
        VCA["VCA\n(Amp DADSR + Velocity Curve)"]
        FM --> OSC
        OSC --> FLT
        SUB --> FLT
        FLT --> VCA
    end
    VOICE --> BUS["Master Gain + Optional ADAA Bus Sat\n+ Optional 64-Tap Stereo Voicing FIR"]
```

All hot-path math is **zero-allocation and zero-`libm`** (`fast_exp2`, `fast_sin_2pi`, `fast_cos_2pi`, `fast_exp`, `fast_powf_pos`, `fast_tan_svf`, `fast_tanh`, `adaa_soft_sat_sample`) wrapped in `#[inline(never)]` `DenormalGuard` (FTZ/DAZ).

---

## 2. The 6-Stage Black-Box Synth Capture Pipeline (`synth_profiler.py`)

| Stage | Function | Physical Parameters & Tensors Captured | Key Mathematical Technique |
| :---: | :--- | :--- | :--- |
| **S1** | `profile_synth_onset_and_velocity` | `onset_samples`, `osc1_tune_cents`, `phase_retrigger`, `vel_amp_depth`, `vel_amp_curve` | First-nonzero onset back-check (`t=0` attack/sine zero handling), zero-padded parabolic FFT pitch refine, back-to-back retrigger correlation, velocity ladder `[32, 64, 96, 127]` power-law fit. |
| **S4** | `profile_synth_envelope` | `amp_env` 9-param `CurvedDadsrParams` (`delay, attack, hold, decay, sustain, release, atk/dec/rel curves`) | Pitch-synchronous moving-RMS envelope (`P = round(sr / f0)` eliminates waveform ripple) + **window-matched Rust-FFI coordinate descent** (eliminates moving-window attack blur bias). |
| **S2** | `profile_synth_wavetable` | `wt_cos[F][H]`, `wt_sin[F][H]`, `master_gain`, `noise_level`, `noise_tilt` | Hann-weighted least-squares harmonic projection anchored to exact `t = 0` at `note_on + onset_samples` (zero non-integer period leakage; exact multi-frame phase preservation). |
| **S3** | `profile_synth_unison_and_drift` | `unison_voices` (`1..8`), `unison_detune_cents`, `unison_stereo_spread`, `analog_drift_cents` | High-order harmonic (`k = 8, 12, 16`) narrowband peak magnification + Mid/Side ratio + direct Rust-FFI stereo beating refinement + multi-hit pitch-variance drift estimate. |
| **S5** | `profile_synth_filter` | `topology` (`Ladder24`/`Svf12`/`Diode24`/`Comb`), `cutoff_hz`, `resonance`, `drive`, `stage_sat`, `bass_comp`, `keytrack`, `filter_env_depth_oct`, `filter_env` DADSR, `cutoff_hz_lut` | Uses the captured Stage S2 oscillator as a known broadband harmonic comb; classifies topology & optimizes nonlinear ZDF params via `cleanroom_eval_zdf_filter` (`C2` static, `C2 vs C4` keytrack, `C2` dynamic env sweep, optional 9-point cutoff taper LUT). |
| **S6** | `profile_synth_fm` | `fm_ratio`, `fm_index`, `fm_env_depth`, `fm_feedback`, `mod_env` + coupled `amp_env` | Analytical Bessel sideband `|J_n(beta)|` matching across folded frequencies `|f_c + n f_m|` + joint Rust-FFI time-domain refinement (decouples `2:1` FM Bessel RMS shift from Amp Decay!). |

---

## 3. Profiling a Real Installed CLAP 1.2 Synth (Universal: Windows, Linux & macOS)

### Step 1: Discover Installed `.clap` Plugins & Plugin IDs

```bash
cleanroom-profiler list-claps
```

### Step 2: Inspect Parameters & Verify Live MIDI Stereo Audio

```bash
cleanroom-profiler discover-clap \
  --plugin-id org.surge-synth-team.surge-xt \
  --probe-midi-note 60
```

Verify that `midi_probe.left_peak > 0.01` and note the exposed parameter names (or integer CLAP `param_id`s) for Wave Frame, Filter Cutoff/Resonance/Drive, Filter Env Mod Depth, and Unison Voices.

### Step 3: Run End-to-End Automated Capture & Strictly Held-Out Polyphonic Verification

Copy [`examples/config_surge_xt_template.json`](../../../examples/config_surge_xt_template.json) or [`examples/config_vital_template.json`](../../../examples/config_vital_template.json) (both include `"clap_plugin_id"` and macOS AU FourCCs) and run:

```bash
cleanroom-profiler profile-synth-clap \
  --config examples/config_surge_xt_template.json \
  --name "My Surge XT Patch" \
  --out-dir captures/surge_xt_patch
```

The profiler automatically resolves parameter names to live CLAP `param_id`s, applies any `"init_params"` (e.g., oscillator retrigger), executes Stages S1–S5, restores the plugin's exact patch state, verifies against a **strictly held-out unseen polyphonic chord & melody MIDI sequence** (`build_synth_heldout_midi`), prints both Left/Right correlation + ESR + `MR-STFT (dB)` + stereo width delta, and writes drop-in Pure-Rust weights (`captured_synth_weights.rs`) + `synth_diagnostics.json`.

---

## 4. Profiling a macOS AudioUnit Synth (`aumu` — Alternative on macOS)

```bash
cleanroom-profiler list-aus --type aumu
cleanroom-profiler discover --type aumu --subtype Vita --mfg Tyte --probe-midi-note 60
cleanroom-profiler profile-synth-au \
  --config examples/config_vital_template.json \
  --name "My Vital Patch" \
  --out-dir captures/vital_patch
```

---

## 5. Offline DAW Synth Capture (VST3 / AAX / Hardware MIDI Synths on Any OS)

```bash
# Export calibration & strictly held-out .mid files (120 BPM, Type 0 SMF)
cleanroom-profiler export-synth-midi --out-dir captures/synth_midi --bpm 120
```

Load `synth_calibration.mid` and `synth_heldout_test.mid` onto a `48 kHz` MIDI track hosting any VST3/CLAP/AAX synth (or routed to a hardware MIDI synth) in any DAW (Reaper, Ableton, Logic, Cubase, FL Studio), render stereo 24-bit WAV stems, and load them via `load_wav_stereo()` + `synth_profiler` functions.

---

## 6. Interpreting Phase-Locked vs. Free-Running / Drifting Synth Scorecards

- **Phase-retriggered patches (`phase_retrigger == true`, zero analog drift):** Expect **`>99.0%`** held-out waveform correlation, **`< -20 dB`** Raw ESR, and **`< 1.5 dB`** MR-STFT.
- **Free-running oscillators or heavy analog per-voice drift (`analog_drift_cents > 0`):** Exact sample-by-sample waveform correlation naturally drops because oscillator phase is intentionally stochastic per note. Judge fidelity primarily by **phase-invariant `MR-STFT (dB)` (`< 2.0 dB`)**, **Spectral Error (`< 1.0 dB`)**, **Envelope Corr % (`> 99.0%`)**, and **Stereo Width Delta (`|ΔWidth| < 0.5 dB`)**.
