# Cross-Platform DAW Plugin & Standalone Integration Guide (`v2.4.0`)

Once your profiled weights and interactive knob LUTs are exported into `capture_manifest.json` + `captured_*_weights.rs`, you can ship the exact same zero-allocation Pure-Rust engine across macOS, Windows, and Linux as VST3, CLAP, AUv2, and Standalone apps.

## 0. Fast Path: `scaffold-plugin` & Clean-Room `starter-plugin/` (`v2.4`)

1. **Generate a Ready-to-Compile VST3 + CLAP Crate From Any Capture Manifest:**
   ```bash
   cleanroom-profiler scaffold-plugin \
     --manifest captures/<my_capture>/capture_manifest.json \
     --out-dir my-custom-plugin \
     --theme vintage-rack   # vintage-rack | neon-pedal | dark-studio | tweed-combo
   cd my-custom-plugin && cargo xtask bundle my-custom-plugin --release
   ```
2. **Always Depend on `cleanroom-dsp` with `default-features = false` in User CLAP Plugins:**
   `dsp-core-rust` enables `clap-host` by default (which exports a built-in CI self-test `clap_entry` symbol). Passing `default-features = false` in your plugin's `Cargo.toml` prevents duplicate `_clap_entry` linker collisions with `nih_export_clap!` across macOS, Windows, and Linux.
3. **Decoupled Visual Styling (`src/ui_theme.rs`):**
   Keep all palette colors, faceplate geometry, 270-degree rotary knobs, and peak meters inside `src/ui_theme.rs` so AI agents or designers can freely restyle the look without touching `src/captured_weights.rs` or `src/lib.rs`.

---

## 1. Real-Time Audio CPU & Anti-Crackling Checklist (All Platforms)

1. **`#[inline(never)]` Hardware Denormal Guard (`x86_64`):**
   - Always wrap `process_block()` in `DenormalGuard::new()` (`MXCSR |= 0x8040`, FTZ + DAZ) and mark both `new()` and `Drop::drop()` **`#[inline(never)]`** (with a fast-path check `if (prev & 0x8040) != 0x8040` before `_mm_setcsr`).
   - **Why `#[inline(never)]` matters:** If `DenormalGuard::new()` / `drop()` are marked `#[inline(always)]`, LLVM can reorder or hoist floating-point instructions outside `_mm_setcsr` on `x86_64`, defeating denormal protection or causing host MXCSR restoration failures under `clap-validator`.
2. **Zero-`libm` Fast Math & Hoisted Filter Coefficients:**
   - Use zero-`libm` `simd_ops::fast_tanh`, `fast_powf_pos`, `fast_exp`, `fast_log2_pos`, and `fast_tan_svf` instead of scalar `libm` (`tanhf`, `powf`, `expf`, `log10f`, `tanf`) inside sample loops — eliminates millions of scalar calls/sec under Windows MinGW/MSVC and keeps even non-AVX `x86_64` CPUs well below `64`-sample real-time deadlines.
   - Precompute/cache all `exp(-2π f_c / sr)` filter coefficients when sample rate or parameters change, never per sample.
3. **Runtime-Dispatched SIMD FIRs (Portable Non-AVX `x86_64` Fallback):**
   - `simd_ops::dot_f32` and `dot_stereo_f32` automatically dispatch `AVX2+FMA` (falling back cleanly to `SSE2` on non-AVX `x86_64` CPUs) and `NEON vfmaq_f32` on `aarch64` without `-C target-cpu=native` (so binaries never crash with `SIGILL` on older Intel/AMD CPUs).
   - Always verify `SSE2` fallback matches `AVX2+FMA` and `NEON` to `< 1e-3` in unit tests and cross-OS null tests.
4. **Mono-Input Fast Path (Guitar/Bass Chains):**
   - Process mono guitar input through pre-FX and amp head once, splitting to stereo only at the speaker cabinet or stereo post-FX (cuts amp CPU in half compared to redundant dual-mono processing). *(Never force mono summing for true-stereo studio FX!)*
5. **Tight Non-48 kHz DAW Resampler Ring Lead:**
   - When resampling non-48 kHz DAW sessions (`44.1 / 88.2 / 96 / 192 kHz`) around a `48 kHz` internal DSP core, keep the output FIFO ring lead tight (**`4` samples** = `0.10 ms`, down from `24` samples = `0.50 ms`) while maintaining `>= 99.9%` multi-sample-rate null parity and reporting exact PDC via `set_latency_samples`.

---

## 2. VST3 & CLAP (`nih-plug` on Windows, macOS & Linux)

- Wrap a **per-instance** engine inside your `nih_plug::Plugin` struct (never use global mutable state so multiple DAW tracks never collide).
- Support `2→2` (default), `1→2`, and `1→1` channel layouts, report exact latency (`set_latency_samples`) and accurate tail (`ProcessStatus::Tail` vs `Normal`).
- **4 Real-World `nih-plug` CLAP / VST3 Traps Caught by `clap-validator`:**
  1. **Explicit Layout Names on Asymmetric Layouts:** Always declare explicit `PortNames { layout: Some("Mono -> Stereo"), ..PortNames::const_default() }` on your `1→2` `AudioIOLayout` so CLAP hosts never reject unnamed secondary layouts.
  2. **Equal-Channel-Count Gate on CLAP `in_place_pair`:** In asymmetric `1→2` processing, never advertise `in_place_pair` across mismatched input/output channel counts; gate `in_place_pair` strictly on equal channel counts so hosts don't alias mono input buffers over stereo outputs.
  3. **Bounded Chunked State Loader (`64 MiB` Cap) + `Task::RescanParamValues`:** Hosts may deliver CLAP/VST3 state streams in arbitrary small chunks (`16–4096` bytes). Loop reads until `0` bytes with a hard `64 MiB` ceiling (preventing truncation on chunked hosts and OOM on malformed payloads), and trigger `Task::RescanParamValues` immediately after loading state so host automation lanes stay synced.
  4. **`#[inline(never)]` `FTZ|DAZ` (`0x8040`) Wrapper Guard:** Ensure the wrapper's `ScopedFtz` sets **both** `FTZ` (`0x8000`) and `DAZ` (`0x0040`) with `#[inline(never)]` and restores the host's original `MXCSR` cleanly on exit (passing `clap-validator`'s strict denormal/state/out-of-place checks).
- **Windows MinGW (`x86_64-pc-windows-gnu`) Watchouts:**
  - Statically link C/C++ runtimes (`-static-libgcc -static-libstdc++`, zero external `libstdc++`, `libgcc`, `libwinpthread` DLL dependencies — verify with `x86_64-w64-mingw32-objdump -p`).
  - Gate `nih-plug`'s debug `assert_process_allocs` feature off for `x86_64-pc-windows-gnu` release builds if it conflicts with MinGW TLS unwind hooks.
  - If embedding Microsoft Edge WebView2 inside `ParentWindowHandle::Win32Hwnd`, dynamically load `WebView2Loader.dll` via `LoadLibraryW` (falling back to EdgeUpdate Registry or system browser) rather than hard-linking a PE import.
- **Linux `x86_64` Cross-Builds on Apple Silicon (`arm64`):**
  - **Prefer native `--platform linux/arm64` + `gcc-x86-64-linux-gnu` cross-compilation** (`rustup target add x86_64-unknown-linux-gnu` + `CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=x86_64-linux-gnu-gcc`) over running `rustc` under `--platform linux/amd64` QEMU emulation! Native arm64→x86_64 cross-builds are `5–10×` faster and completely eliminate QEMU `collect2` memory-exhaustion segfaults on Docker/Colima VMs.

---

## 3. macOS AUv2 (Logic Pro & GarageBand `.component`) Watchouts

1. **Zero-Copy `AudioBufferList` Handoff:**
   - In Logic Pro, `AudioUnitRender` / `inputProc` may swap `pullABL->mBuffers[i].mData` to point directly at upstream zero-copy buffers. **Always read `(const float *)pullABL->mBuffers[i].mData` *after* pulling input** — never assume the host copied samples into your pre-allocated scratch pointer.
2. **CocoaUI Export Symbols:**
   - When linking with `-Wl,-dead_strip -Wl,-exported_symbol`, explicitly export `_OBJC_CLASS_$_*CocoaViewFactory` and `_OBJC_METACLASS_$_*CocoaViewFactory` alongside `_<Product>AUFactory`, or Logic Pro will silently fall back to generic sliders.
3. **App Sandbox (`AUHostingService` / GarageBand):**
   - Avoid spawning shell subprocesses from inside an AUv2 binary; resolve user paths cleanly and declare required entitlements in `Info.plist`.
4. **Always Validate with `auval`:**
   - Run `auval -v aufx <SubType> <Mfg>` (or `aumf`) and require `AU VALIDATION SUCCEEDED` with zero warnings.
   - Bump `AudioComponents[0].version` (`(Major << 16) | (Minor << 8) | Patch`) on every update so Logic Pro refreshes cached metadata.

---

## 4. Standalone Host (`48,000 Hz / 512` Default, True `32–128` Low Latency)

- Default to **`48,000 Hz`** and **`512` samples** (`10.67 ms`), while supporting real `32–128` sample low-latency playback across every OS:
- **Windows (`x86_64`) — Native Win32 COM `IASIO` + `IAudioClient3` Low-Latency WASAPI:**
  - Do **not** ship unwired buffer-size dropdowns or rely solely on `cpal` shared-mode defaults (`480`-frame clamp + oversized ring buffer).
  - Host installed `HKLM\SOFTWARE\ASIO` drivers natively via Win32 COM **`IASIO`** (`CoCreateInstance`, synchronous lockstep input+output `bufferSwitch` with zero extra ring cushion, plus an **Open ASIO Control Panel** hook).
  - For users without ASIO interfaces, use Windows 10/11 **`IAudioClient3::InitializeSharedAudioStream`** (`AUDCLNT_STREAMFLAGS_EVENTCALLBACK` + `SetThreadPriority(15)` + MMCSS `"Pro Audio"`) to negotiate hardware minimum shared-mode periods (`128`–`480` frames).
  - When populating buffer-size `<select>` UI controls, dynamically insert non-power-of-two hardware periods (e.g. `480` or `441`) before setting `.value` so dropdowns never render blank.
- **macOS CoreAudio:** Enumerate live non-hidden devices (`kAudioHardwarePropertyDevices`) and 1-indexed channel names (`kAudioObjectPropertyElementName` `'lchn'`), offering a `<< none >>` mute option and a live device refresh button.
- **Linux (`ALSA / PipeWire`):** Native `cpal` + `SCHED_FIFO` realtime thread promotion.

---

## 5. Cross-Platform Host Validation & Real-Time Audible QA

Before shipping any compiled plugin binary, verify across all target OSes:
1. **Format Validators:**
   - **CLAP:** `clap-validator validate <plugin>.clap` (strict zero-failure across audio-thread allocs, out-of-place/in-place buffers, state save/load chunking, parameter rescan, and denormals).
   - **VST3:** `pluginval --strictness-level 5 --validate <plugin>.vst3` (or higher).
   - **AUv2 (macOS):** `auval -v aufx <SubType> <Mfg>` with zero warnings.
2. **Real-Time Callback & Audible Cross-OS Null Check:**
   - Drive a real guitar DI stream through the compiled `.clap`/`.vst3` at `48 kHz / 64` samples (1.33 ms callback budget) and `96 kHz / 64` samples on both Apple Silicon (`aarch64` NEON) and `x86_64` (ideally including a non-AVX `SSE2`-only CPU) and record:
     - `0` xruns (`max_callback_ms < buffer_budget_ms`), `0` `NaN`/`Inf`, and active output RMS (`> -50 dBFS` — catches silent init/gate bugs!).
     - Cross-OS WAV null (`macOS aarch64` vs `Windows x86_64` vs `Linux x86_64`) verifying bit-tight deterministic parity (`< -115 dB` on deterministic DSP, or exact noise-floor match on stochastic analog-hiss stages).

---

## 6. Hardware-Accurate UI Control Physics (If Building a Custom GUI)

- **Standard Potentiometers (`270°` sweep, 7 o'clock to 5 o'clock):**
  $$\theta_{\text{std}}(\text{norm}) = -135^\circ + 270^\circ \cdot \operatorname{clamp}(\text{norm}, 0, 1)$$
- **Numbered Skirted Knobs (`1..10` around a `300°` dial with fixed 12 o'clock pointer):**
  $$\theta_{\text{skirt}}(\text{norm}) = +150^\circ - 300^\circ \cdot \operatorname{clamp}(\text{norm}, 0, 1)$$
- **2D Speaker-Cone Microphone Drag Physics:**
  - Record `(startX, startY, startPos, startDist)` on `pointerdown` + `setPointerCapture` and apply relative deltas so grabbing never jumps.
  - Dragging **down (`+dy`)** increases `Distance` (`0 → 1`) and scales the microphone **larger** (pulling back from the grille toward the viewer); dragging **outward** from the dustcap center increases `Position` (`0 → 1`).
