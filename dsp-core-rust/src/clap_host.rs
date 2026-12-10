//! Cross-Platform Clean-Room CLAP 1.2 Headless Plugin Host (macOS, Linux & Windows).
//!
//! Zero external crate dependencies: implements the MIT CLAP 1.2 C ABI directly alongside native
//! OS dynamic loading (`dlopen`/`dlsym`/`dlclose` on macOS & Linux; `LoadLibraryW`/`GetProcAddress`/
//! `FreeLibrary` on Windows) and macOS `.clap` bundle `Contents/MacOS/` resolution.
//!
//! Features:
//! - True-stereo & multi-port audio hosting (auto-discovers input/output/sidechain ports via
//!   `clap.audio-ports`, supporting instruments `0-in/2-out`, mono FX, and stereo FX).
//! - Sample-accurate MIDI & CLAP native note event delivery (`CLAP_EVENT_NOTE_ON/OFF` +
//!   `CLAP_EVENT_MIDI`), deterministic `clap_event_transport` BPM/beat clock, and cookie-cached
//!   `CLAP_EVENT_PARAM_VALUE` flushing.
//! - Thread-check state tracking (`clap.thread-check` `is_main_thread` / `is_audio_thread`) and
//!   automatic `on_main_thread()` callback pumping so JUCE, `nih-plug`, and Surge XT CLAP plugins
//!   operate deterministically in headless offline sweeps.
//! - Exports a clean-room built-in `clap_entry` (`com.cleanroom-dsp.test-gain-fx` and
//!   `com.cleanroom-dsp.test-synth`) inside `libcleanroom_dsp` so cross-platform CI exercises real
//!   OS dynamic loading, parameter automation, stereo audio, and polyphonic MIDI on macOS, Linux,
//!   and Windows without committing any third-party binaries.

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::simd_ops::DenormalGuard;
use crate::synth_core::{CleanroomSynthEngine, SynthFilterTopology, WavetableBank};

// ============================================================================
// 1. Official MIT CLAP 1.2.2 C ABI Types & Constants (Zero External Crates)
// ============================================================================

pub const CLAP_NAME_SIZE: usize = 256;
pub const CLAP_PATH_SIZE: usize = 1024;
pub const CLAP_BEATTIME_FACTOR: i64 = 1_i64 << 31;
pub const CLAP_SECTIME_FACTOR: i64 = 1_i64 << 31;
pub const CLAP_CORE_EVENT_SPACE_ID: u16 = 0;

pub const CLAP_EVENT_NOTE_ON: u16 = 0;
pub const CLAP_EVENT_NOTE_OFF: u16 = 1;
pub const CLAP_EVENT_PARAM_VALUE: u16 = 5;
pub const CLAP_EVENT_TRANSPORT: u16 = 9;
pub const CLAP_EVENT_MIDI: u16 = 10;

pub const CLAP_NOTE_DIALECT_CLAP: u32 = 1 << 0;
pub const CLAP_NOTE_DIALECT_MIDI: u32 = 1 << 1;

pub const CLAP_AUDIO_PORT_IS_MAIN: u32 = 1 << 0;
pub const CLAP_PARAM_IS_AUTOMATABLE: u32 = 1 << 5;

pub const CLAP_TRANSPORT_HAS_TEMPO: u32 = 1 << 0;
pub const CLAP_TRANSPORT_HAS_BEATS_TIMELINE: u32 = 1 << 1;
pub const CLAP_TRANSPORT_HAS_SECONDS_TIMELINE: u32 = 1 << 2;
pub const CLAP_TRANSPORT_HAS_TIME_SIGNATURE: u32 = 1 << 3;
pub const CLAP_TRANSPORT_IS_PLAYING: u32 = 1 << 4;

pub const CLAP_PROCESS_CONTINUE: i32 = 1;

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct ClapVersion {
    pub major: u32,
    pub minor: u32,
    pub revision: u32,
}

pub const CLAP_VERSION_1_2_2: ClapVersion = ClapVersion {
    major: 1,
    minor: 2,
    revision: 2,
};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapPluginEntry {
    pub clap_version: ClapVersion,
    pub init: Option<unsafe extern "C" fn(plugin_path: *const c_char) -> bool>,
    pub deinit: Option<unsafe extern "C" fn()>,
    pub get_factory: Option<unsafe extern "C" fn(factory_id: *const c_char) -> *const c_void>,
}
unsafe impl Sync for ClapPluginEntry {}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapPluginDescriptor {
    pub clap_version: ClapVersion,
    pub id: *const c_char,
    pub name: *const c_char,
    pub vendor: *const c_char,
    pub url: *const c_char,
    pub manual_url: *const c_char,
    pub support_url: *const c_char,
    pub version: *const c_char,
    pub description: *const c_char,
    pub features: *const *const c_char,
}
unsafe impl Sync for ClapPluginDescriptor {}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapPluginFactory {
    pub get_plugin_count: Option<unsafe extern "C" fn(factory: *const ClapPluginFactory) -> u32>,
    pub get_plugin_descriptor: Option<
        unsafe extern "C" fn(
            factory: *const ClapPluginFactory,
            index: u32,
        ) -> *const ClapPluginDescriptor,
    >,
    pub create_plugin: Option<
        unsafe extern "C" fn(
            factory: *const ClapPluginFactory,
            host: *const ClapHost,
            plugin_id: *const c_char,
        ) -> *const ClapPlugin,
    >,
}
unsafe impl Sync for ClapPluginFactory {}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapHost {
    pub clap_version: ClapVersion,
    pub host_data: *mut c_void,
    pub name: *const c_char,
    pub vendor: *const c_char,
    pub url: *const c_char,
    pub version: *const c_char,
    pub get_extension: Option<
        unsafe extern "C" fn(host: *const ClapHost, extension_id: *const c_char) -> *const c_void,
    >,
    pub request_restart: Option<unsafe extern "C" fn(host: *const ClapHost)>,
    pub request_process: Option<unsafe extern "C" fn(host: *const ClapHost)>,
    pub request_callback: Option<unsafe extern "C" fn(host: *const ClapHost)>,
}
unsafe impl Sync for ClapHost {}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapAudioBuffer {
    pub data32: *mut *mut f32,
    pub data64: *mut *mut f64,
    pub channel_count: u32,
    pub latency: u32,
    pub constant_mask: u64,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapEventHeader {
    pub size: u32,
    pub time: u32,
    pub space_id: u16,
    pub type_: u16,
    pub flags: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapEventNote {
    pub header: ClapEventHeader,
    pub note_id: i32,
    pub port_index: i16,
    pub channel: i16,
    pub key: i16,
    pub velocity: f64,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapEventParamValue {
    pub header: ClapEventHeader,
    pub param_id: u32,
    pub cookie: *mut c_void,
    pub note_id: i32,
    pub port_index: i16,
    pub channel: i16,
    pub key: i16,
    pub value: f64,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapEventTransport {
    pub header: ClapEventHeader,
    pub flags: u32,
    pub song_pos_beats: i64,
    pub song_pos_seconds: i64,
    pub tempo: f64,
    pub tempo_inc: f64,
    pub loop_start_beats: i64,
    pub loop_end_beats: i64,
    pub loop_start_seconds: i64,
    pub loop_end_seconds: i64,
    pub bar_start: i64,
    pub bar_number: i32,
    pub tsig_num: u16,
    pub tsig_denom: u16,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapEventMidi {
    pub header: ClapEventHeader,
    pub port_index: u16,
    pub data: [u8; 3],
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapInputEvents {
    pub ctx: *mut c_void,
    pub size: Option<unsafe extern "C" fn(list: *const ClapInputEvents) -> u32>,
    pub get: Option<
        unsafe extern "C" fn(list: *const ClapInputEvents, index: u32) -> *const ClapEventHeader,
    >,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapOutputEvents {
    pub ctx: *mut c_void,
    pub try_push: Option<
        unsafe extern "C" fn(list: *const ClapOutputEvents, event: *const ClapEventHeader) -> bool,
    >,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapProcess {
    pub steady_time: i64,
    pub frames_count: u32,
    pub transport: *const ClapEventTransport,
    pub audio_inputs: *const ClapAudioBuffer,
    pub audio_outputs: *mut ClapAudioBuffer,
    pub audio_inputs_count: u32,
    pub audio_outputs_count: u32,
    pub in_events: *const ClapInputEvents,
    pub out_events: *const ClapOutputEvents,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapPlugin {
    pub desc: *const ClapPluginDescriptor,
    pub plugin_data: *mut c_void,
    pub init: Option<unsafe extern "C" fn(plugin: *const ClapPlugin) -> bool>,
    pub destroy: Option<unsafe extern "C" fn(plugin: *const ClapPlugin)>,
    pub activate: Option<
        unsafe extern "C" fn(
            plugin: *const ClapPlugin,
            sample_rate: f64,
            min_frames_count: u32,
            max_frames_count: u32,
        ) -> bool,
    >,
    pub deactivate: Option<unsafe extern "C" fn(plugin: *const ClapPlugin)>,
    pub start_processing: Option<unsafe extern "C" fn(plugin: *const ClapPlugin) -> bool>,
    pub stop_processing: Option<unsafe extern "C" fn(plugin: *const ClapPlugin)>,
    pub reset: Option<unsafe extern "C" fn(plugin: *const ClapPlugin)>,
    pub process:
        Option<unsafe extern "C" fn(plugin: *const ClapPlugin, process: *const ClapProcess) -> i32>,
    pub get_extension:
        Option<unsafe extern "C" fn(plugin: *const ClapPlugin, id: *const c_char) -> *const c_void>,
    pub on_main_thread: Option<unsafe extern "C" fn(plugin: *const ClapPlugin)>,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapParamInfo {
    pub id: u32,
    pub flags: u32,
    pub cookie: *mut c_void,
    pub name: [c_char; CLAP_NAME_SIZE],
    pub module: [c_char; CLAP_PATH_SIZE],
    pub min_value: f64,
    pub max_value: f64,
    pub default_value: f64,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapPluginParams {
    pub count: Option<unsafe extern "C" fn(plugin: *const ClapPlugin) -> u32>,
    pub get_info: Option<
        unsafe extern "C" fn(
            plugin: *const ClapPlugin,
            param_index: u32,
            param_info: *mut ClapParamInfo,
        ) -> bool,
    >,
    pub get_value: Option<
        unsafe extern "C" fn(plugin: *const ClapPlugin, param_id: u32, out_value: *mut f64) -> bool,
    >,
    pub value_to_text: Option<
        unsafe extern "C" fn(
            plugin: *const ClapPlugin,
            param_id: u32,
            value: f64,
            out_buffer: *mut c_char,
            out_buffer_capacity: u32,
        ) -> bool,
    >,
    pub text_to_value: Option<
        unsafe extern "C" fn(
            plugin: *const ClapPlugin,
            param_id: u32,
            param_value_text: *const c_char,
            out_value: *mut f64,
        ) -> bool,
    >,
    pub flush: Option<
        unsafe extern "C" fn(
            plugin: *const ClapPlugin,
            in_: *const ClapInputEvents,
            out: *const ClapOutputEvents,
        ),
    >,
}
unsafe impl Sync for ClapPluginParams {}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapAudioPortInfo {
    pub id: u32,
    pub name: [c_char; CLAP_NAME_SIZE],
    pub flags: u32,
    pub channel_count: u32,
    pub port_type: *const c_char,
    pub in_place_pair: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapPluginAudioPorts {
    pub count: Option<unsafe extern "C" fn(plugin: *const ClapPlugin, is_input: bool) -> u32>,
    pub get: Option<
        unsafe extern "C" fn(
            plugin: *const ClapPlugin,
            index: u32,
            is_input: bool,
            info: *mut ClapAudioPortInfo,
        ) -> bool,
    >,
}
unsafe impl Sync for ClapPluginAudioPorts {}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapNotePortInfo {
    pub id: u32,
    pub supported_dialects: u32,
    pub preferred_dialect: u32,
    pub name: [c_char; CLAP_NAME_SIZE],
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapPluginNotePorts {
    pub count: Option<unsafe extern "C" fn(plugin: *const ClapPlugin, is_input: bool) -> u32>,
    pub get: Option<
        unsafe extern "C" fn(
            plugin: *const ClapPlugin,
            index: u32,
            is_input: bool,
            info: *mut ClapNotePortInfo,
        ) -> bool,
    >,
}
unsafe impl Sync for ClapPluginNotePorts {}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapPluginLatency {
    pub get: Option<unsafe extern "C" fn(plugin: *const ClapPlugin) -> u32>,
}
unsafe impl Sync for ClapPluginLatency {}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapHostThreadCheck {
    pub is_main_thread: Option<unsafe extern "C" fn(host: *const ClapHost) -> bool>,
    pub is_audio_thread: Option<unsafe extern "C" fn(host: *const ClapHost) -> bool>,
}
unsafe impl Sync for ClapHostThreadCheck {}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapHostParams {
    pub rescan: Option<unsafe extern "C" fn(host: *const ClapHost, flags: u32)>,
    pub clear: Option<unsafe extern "C" fn(host: *const ClapHost, param_id: u32, flags: u32)>,
    pub request_flush: Option<unsafe extern "C" fn(host: *const ClapHost)>,
}
unsafe impl Sync for ClapHostParams {}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapHostLatency {
    pub changed: Option<unsafe extern "C" fn(host: *const ClapHost)>,
}
unsafe impl Sync for ClapHostLatency {}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapHostAudioPorts {
    pub is_rescan_flag_supported:
        Option<unsafe extern "C" fn(host: *const ClapHost, flag: u32) -> bool>,
    pub rescan: Option<unsafe extern "C" fn(host: *const ClapHost, flags: u32)>,
}
unsafe impl Sync for ClapHostAudioPorts {}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapHostNotePorts {
    pub supported_dialects: Option<unsafe extern "C" fn(host: *const ClapHost) -> u32>,
    pub rescan: Option<unsafe extern "C" fn(host: *const ClapHost, flags: u32)>,
}
unsafe impl Sync for ClapHostNotePorts {}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ClapHostLog {
    pub log: Option<unsafe extern "C" fn(host: *const ClapHost, severity: i32, msg: *const c_char)>,
}
unsafe impl Sync for ClapHostLog {}

// ============================================================================
// 2. Cross-Platform Native Dynamic Library Loader (macOS / Linux / Windows)
// ============================================================================

struct DynLib {
    handle: *mut c_void,
}

#[cfg(unix)]
mod os_dl {
    use std::ffi::{c_char, c_int, c_void};

    #[cfg(target_os = "macos")]
    pub const RTLD_OPEN_FLAGS: c_int = 0x2 | 0x4; // RTLD_NOW | RTLD_LOCAL
    #[cfg(not(target_os = "macos"))]
    pub const RTLD_OPEN_FLAGS: c_int = 0x2; // RTLD_NOW | RTLD_LOCAL (0x0 on Linux)

    #[cfg_attr(target_os = "linux", link(name = "dl"))]
    extern "C" {
        pub fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        pub fn dlclose(handle: *mut c_void) -> c_int;
    }
}

#[cfg(windows)]
mod os_dl {
    use std::ffi::{c_char, c_void};

    #[link(name = "kernel32")]
    extern "system" {
        pub fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        pub fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
        pub fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
    }
}

impl DynLib {
    fn open(path: &Path) -> Result<Self, String> {
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            let cpath = CString::new(path.as_os_str().as_bytes())
                .map_err(|_| "Invalid NUL byte in plugin path".to_string())?;
            let h = unsafe { os_dl::dlopen(cpath.as_ptr(), os_dl::RTLD_OPEN_FLAGS) };
            if h.is_null() {
                return Err(format!("dlopen failed for {}", path.display()));
            }
            Ok(Self { handle: h })
        }
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
            let h = unsafe { os_dl::LoadLibraryW(wide.as_ptr()) };
            if h.is_null() {
                return Err(format!("LoadLibraryW failed for {}", path.display()));
            }
            Ok(Self { handle: h })
        }
    }

    unsafe fn symbol(&self, name: &CStr) -> *mut c_void {
        #[cfg(unix)]
        {
            os_dl::dlsym(self.handle, name.as_ptr())
        }
        #[cfg(windows)]
        {
            os_dl::GetProcAddress(self.handle, name.as_ptr())
        }
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                #[cfg(unix)]
                {
                    let _ = os_dl::dlclose(self.handle);
                }
                #[cfg(windows)]
                {
                    let _ = os_dl::FreeLibrary(self.handle);
                }
            }
            self.handle = ptr::null_mut();
        }
    }
}

/// Resolves macOS `.clap` bundle directories (`Foo.clap/Contents/MacOS/<exec>`) while passing
/// regular ELF `.clap`/`.so` and PE `.clap`/`.dll` files straight through.
fn resolve_clap_binary_path(bundle_or_file: &Path) -> PathBuf {
    if bundle_or_file.is_dir() {
        let macos_dir = bundle_or_file.join("Contents").join("MacOS");
        if macos_dir.is_dir() {
            // Check Contents/Info.plist for CFBundleExecutable first
            let plist_path = bundle_or_file.join("Contents").join("Info.plist");
            if let Ok(plist_txt) = std::fs::read_to_string(&plist_path) {
                if let Some(pos) = plist_txt.find("<key>CFBundleExecutable</key>") {
                    let rest = &plist_txt[pos..];
                    if let (Some(s0), Some(s1)) = (rest.find("<string>"), rest.find("</string>")) {
                        let exe = rest[s0 + 8..s1].trim();
                        let cand = macos_dir.join(exe);
                        if cand.is_file() {
                            return cand;
                        }
                    }
                }
            }
            // Fallback: pick the first regular file inside Contents/MacOS/
            if let Ok(entries) = std::fs::read_dir(&macos_dir) {
                for ent in entries.flatten() {
                    let p = ent.path();
                    if p.is_file() {
                        return p;
                    }
                }
            }
        }
    }
    bundle_or_file.to_path_buf()
}

// ============================================================================
// 3. Host Callbacks, Event Queue & JSON Helpers
// ============================================================================

struct HostSharedState {
    in_audio_thread: AtomicBool,
    needs_main_callback: AtomicBool,
    needs_param_rescan: AtomicBool,
    needs_param_flush: AtomicBool,
    latency_changed: AtomicBool,
}

impl HostSharedState {
    fn new() -> Self {
        Self {
            in_audio_thread: AtomicBool::new(false),
            needs_main_callback: AtomicBool::new(false),
            needs_param_rescan: AtomicBool::new(false),
            needs_param_flush: AtomicBool::new(false),
            latency_changed: AtomicBool::new(false),
        }
    }
}

unsafe fn state_from_host(host: *const ClapHost) -> Option<&'static HostSharedState> {
    if host.is_null() || (*host).host_data.is_null() {
        return None;
    }
    Some(&*((*host).host_data as *const HostSharedState))
}

unsafe extern "C" fn host_is_main_thread(host: *const ClapHost) -> bool {
    state_from_host(host).is_none_or(|s| !s.in_audio_thread.load(Ordering::Acquire))
}

unsafe extern "C" fn host_is_audio_thread(host: *const ClapHost) -> bool {
    state_from_host(host).is_some_and(|s| s.in_audio_thread.load(Ordering::Acquire))
}

unsafe extern "C" fn host_params_rescan(host: *const ClapHost, _flags: u32) {
    if let Some(s) = state_from_host(host) {
        s.needs_param_rescan.store(true, Ordering::Release);
    }
}

unsafe extern "C" fn host_params_clear(_host: *const ClapHost, _param_id: u32, _flags: u32) {}

unsafe extern "C" fn host_params_request_flush(host: *const ClapHost) {
    if let Some(s) = state_from_host(host) {
        s.needs_param_flush.store(true, Ordering::Release);
    }
}

unsafe extern "C" fn host_latency_changed(host: *const ClapHost) {
    if let Some(s) = state_from_host(host) {
        s.latency_changed.store(true, Ordering::Release);
    }
}

unsafe extern "C" fn host_audio_ports_rescan_supported(_host: *const ClapHost, _flag: u32) -> bool {
    false
}

unsafe extern "C" fn host_audio_ports_rescan(_host: *const ClapHost, _flags: u32) {}

unsafe extern "C" fn host_note_ports_dialects(_host: *const ClapHost) -> u32 {
    CLAP_NOTE_DIALECT_CLAP | CLAP_NOTE_DIALECT_MIDI
}

unsafe extern "C" fn host_note_ports_rescan(_host: *const ClapHost, _flags: u32) {}

unsafe extern "C" fn host_log(_host: *const ClapHost, _severity: i32, _msg: *const c_char) {}

static HOST_EXT_THREAD_CHECK: ClapHostThreadCheck = ClapHostThreadCheck {
    is_main_thread: Some(host_is_main_thread),
    is_audio_thread: Some(host_is_audio_thread),
};
static HOST_EXT_PARAMS: ClapHostParams = ClapHostParams {
    rescan: Some(host_params_rescan),
    clear: Some(host_params_clear),
    request_flush: Some(host_params_request_flush),
};
static HOST_EXT_LATENCY: ClapHostLatency = ClapHostLatency {
    changed: Some(host_latency_changed),
};
static HOST_EXT_AUDIO_PORTS: ClapHostAudioPorts = ClapHostAudioPorts {
    is_rescan_flag_supported: Some(host_audio_ports_rescan_supported),
    rescan: Some(host_audio_ports_rescan),
};
static HOST_EXT_NOTE_PORTS: ClapHostNotePorts = ClapHostNotePorts {
    supported_dialects: Some(host_note_ports_dialects),
    rescan: Some(host_note_ports_rescan),
};
static HOST_EXT_LOG: ClapHostLog = ClapHostLog {
    log: Some(host_log),
};

unsafe extern "C" fn host_get_extension(
    _host: *const ClapHost,
    extension_id: *const c_char,
) -> *const c_void {
    if extension_id.is_null() {
        return ptr::null();
    }
    match CStr::from_ptr(extension_id).to_bytes() {
        b"clap.thread-check" => &HOST_EXT_THREAD_CHECK as *const _ as *const c_void,
        b"clap.params" => &HOST_EXT_PARAMS as *const _ as *const c_void,
        b"clap.latency" => &HOST_EXT_LATENCY as *const _ as *const c_void,
        b"clap.audio-ports" => &HOST_EXT_AUDIO_PORTS as *const _ as *const c_void,
        b"clap.note-ports" => &HOST_EXT_NOTE_PORTS as *const _ as *const c_void,
        b"clap.log" => &HOST_EXT_LOG as *const _ as *const c_void,
        _ => ptr::null(),
    }
}

unsafe extern "C" fn host_request_restart(_host: *const ClapHost) {}
unsafe extern "C" fn host_request_process(_host: *const ClapHost) {}
unsafe extern "C" fn host_request_callback(host: *const ClapHost) {
    if let Some(s) = state_from_host(host) {
        s.needs_main_callback.store(true, Ordering::Release);
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
union ClapEventPayload {
    header: ClapEventHeader,
    param: ClapEventParamValue,
    note: ClapEventNote,
    midi: ClapEventMidi,
}

impl ClapEventPayload {
    fn from_param(ev: ClapEventParamValue) -> Self {
        Self { param: ev }
    }
    fn from_note(ev: ClapEventNote) -> Self {
        Self { note: ev }
    }
    fn from_midi(ev: ClapEventMidi) -> Self {
        Self { midi: ev }
    }
    fn time(&self) -> u32 {
        unsafe { self.header.time }
    }
}

struct EventListCtx {
    events: Vec<ClapEventPayload>,
}

unsafe extern "C" fn in_events_size(list: *const ClapInputEvents) -> u32 {
    if list.is_null() || (*list).ctx.is_null() {
        return 0;
    }
    let ctx = &*((*list).ctx as *const EventListCtx);
    ctx.events.len() as u32
}

unsafe extern "C" fn in_events_get(
    list: *const ClapInputEvents,
    index: u32,
) -> *const ClapEventHeader {
    if list.is_null() || (*list).ctx.is_null() {
        return ptr::null();
    }
    let ctx = &*((*list).ctx as *const EventListCtx);
    match ctx.events.get(index as usize) {
        Some(ev) => ev as *const ClapEventPayload as *const ClapEventHeader,
        None => ptr::null(),
    }
}

unsafe extern "C" fn out_events_try_push(
    _list: *const ClapOutputEvents,
    _event: *const ClapEventHeader,
) -> bool {
    true
}

unsafe fn cstr_to_string(ptr_c: *const c_char) -> String {
    if ptr_c.is_null() {
        return String::new();
    }
    CStr::from_ptr(ptr_c).to_string_lossy().into_owned()
}

fn c_char_buf_to_string(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v}")
    } else {
        "0.0".to_string()
    }
}

fn write_json_to_buf(json: &str, out_buf: *mut u8, out_cap: usize) -> i32 {
    let bytes = json.as_bytes();
    if out_buf.is_null() || out_cap == 0 {
        return bytes.len() as i32;
    }
    let n = bytes.len().min(out_cap.saturating_sub(1));
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, n);
        *out_buf.add(n) = 0;
    }
    n as i32
}

// ============================================================================
// 4. Headless Cross-Platform CLAP Host Instance (`ClapHostInstance`)
// ============================================================================

#[derive(Clone)]
struct CachedParam {
    id: u32,
    cookie: *mut c_void,
    name: String,
    module: String,
    min_value: f64,
    max_value: f64,
    default_value: f64,
    flags: u32,
}

struct PortBuffers {
    channels: Vec<Vec<f32>>,
    ptrs: Vec<*mut f32>,
}

impl PortBuffers {
    fn new(n_ch: usize, block_size: usize) -> Self {
        let ch = n_ch.max(1);
        let mut channels = vec![vec![0.0_f32; block_size]; ch];
        let ptrs = channels.iter_mut().map(|v| v.as_mut_ptr()).collect();
        Self { channels, ptrs }
    }

    fn zero(&mut self, n: usize) {
        for c in &mut self.channels {
            let take = n.min(c.len());
            c[..take].fill(0.0);
        }
    }

    fn as_clap_buffer(&mut self) -> ClapAudioBuffer {
        for (p, c) in self.ptrs.iter_mut().zip(self.channels.iter_mut()) {
            *p = c.as_mut_ptr();
        }
        ClapAudioBuffer {
            data32: self.ptrs.as_mut_ptr(),
            data64: ptr::null_mut(),
            channel_count: self.channels.len() as u32,
            latency: 0,
            constant_mask: 0,
        }
    }
}

pub struct ClapHostInstance {
    entry: *const ClapPluginEntry,
    plugin: *const ClapPlugin,
    _host_box: Box<ClapHost>,
    host_state: Box<HostSharedState>,
    params_ext: *const ClapPluginParams,
    latency_ext: *const ClapPluginLatency,
    id: String,
    name: String,
    vendor: String,
    version: String,
    sr: f64,
    block_size: usize,
    bpm: f64,
    steady_time: i64,
    in_ports: Vec<PortBuffers>,
    out_ports: Vec<PortBuffers>,
    note_in_ports: u32,
    prefers_clap_notes: bool,
    supports_midi_dialect: bool,
    cached_params: Vec<CachedParam>,
    pending_params: Vec<(u32, f64)>,
    activated: bool,
    _lib: DynLib,
}

impl ClapHostInstance {
    pub fn open(
        bundle_path: &Path,
        plugin_index: u32,
        plugin_id_filter: Option<&str>,
        sr: f64,
        block_size: u32,
    ) -> Result<Self, String> {
        let bin_path = resolve_clap_binary_path(bundle_path);
        let lib = DynLib::open(&bin_path)?;

        let entry_ptr = unsafe { lib.symbol(c"clap_entry") as *const ClapPluginEntry };
        if entry_ptr.is_null() {
            return Err("Missing `clap_entry` symbol in CLAP binary".to_string());
        }
        let entry = unsafe { *entry_ptr };
        if entry.clap_version.major < 1 {
            return Err("Incompatible CLAP version (< 1.0)".to_string());
        }

        let bundle_cstr = CString::new(bundle_path.to_string_lossy().as_bytes())
            .map_err(|_| "Invalid NUL in bundle path".to_string())?;
        if let Some(init_fn) = entry.init {
            if !unsafe { init_fn(bundle_cstr.as_ptr()) } {
                return Err("clap_entry.init() returned false".to_string());
            }
        }

        let factory_ptr = match entry.get_factory {
            Some(f) => unsafe { f(c"clap.plugin-factory".as_ptr()) as *const ClapPluginFactory },
            None => ptr::null(),
        };
        if factory_ptr.is_null() {
            if let Some(deinit_fn) = entry.deinit {
                unsafe { deinit_fn() };
            }
            return Err("CLAP bundle did not expose clap.plugin-factory".to_string());
        }
        let factory = unsafe { *factory_ptr };
        let count = factory
            .get_plugin_count
            .map(|f| unsafe { f(factory_ptr) })
            .unwrap_or(0);
        if count == 0 {
            if let Some(deinit_fn) = entry.deinit {
                unsafe { deinit_fn() };
            }
            return Err("CLAP factory reported 0 plugins".to_string());
        }

        // Select matching plugin descriptor
        let mut chosen_desc: Option<ClapPluginDescriptor> = None;
        if let Some(get_desc) = factory.get_plugin_descriptor {
            if let Some(target_id) = plugin_id_filter.filter(|s| !s.is_empty()) {
                for i in 0..count {
                    let d_ptr = unsafe { get_desc(factory_ptr, i) };
                    if !d_ptr.is_null() {
                        let d = unsafe { *d_ptr };
                        if unsafe { cstr_to_string(d.id) } == target_id {
                            chosen_desc = Some(d);
                            break;
                        }
                    }
                }
            } else if plugin_index < count {
                let d_ptr = unsafe { get_desc(factory_ptr, plugin_index) };
                if !d_ptr.is_null() {
                    chosen_desc = Some(unsafe { *d_ptr });
                }
            }
        }
        let desc = match chosen_desc {
            Some(d) => d,
            None => {
                if let Some(deinit_fn) = entry.deinit {
                    unsafe { deinit_fn() };
                }
                return Err("Requested CLAP plugin index/ID not found in bundle".to_string());
            }
        };

        let host_state = Box::new(HostSharedState::new());
        let host_data_ptr = (&*host_state as *const HostSharedState) as *mut c_void;
        let host_box = Box::new(ClapHost {
            clap_version: CLAP_VERSION_1_2_2,
            host_data: host_data_ptr,
            name: c"cleanroom-dsp-profiler".as_ptr(),
            vendor: c"Clean-Room DSP Profiler".as_ptr(),
            url: c"https://github.com/colganr/cleanroom-dsp-profiler".as_ptr(),
            version: c"2.2.0".as_ptr(),
            get_extension: Some(host_get_extension),
            request_restart: Some(host_request_restart),
            request_process: Some(host_request_process),
            request_callback: Some(host_request_callback),
        });

        let create_fn = factory
            .create_plugin
            .ok_or_else(|| "CLAP factory missing create_plugin".to_string())?;
        let plugin = unsafe { create_fn(factory_ptr, &*host_box as *const ClapHost, desc.id) };
        if plugin.is_null() {
            if let Some(deinit_fn) = entry.deinit {
                unsafe { deinit_fn() };
            }
            return Err("CLAP factory.create_plugin() returned null".to_string());
        }

        if let Some(p_init) = unsafe { (*plugin).init } {
            if !unsafe { p_init(plugin) } {
                if let Some(p_dest) = unsafe { (*plugin).destroy } {
                    unsafe { p_dest(plugin) };
                }
                if let Some(deinit_fn) = entry.deinit {
                    unsafe { deinit_fn() };
                }
                return Err("clap_plugin.init() returned false".to_string());
            }
        }

        let get_ext = unsafe { (*plugin).get_extension };
        let query_ext = |id: &CStr| -> *const c_void {
            get_ext.map_or(ptr::null(), |f| unsafe { f(plugin, id.as_ptr()) })
        };

        let params_ext = query_ext(c"clap.params") as *const ClapPluginParams;
        let audio_ports_ext = query_ext(c"clap.audio-ports") as *const ClapPluginAudioPorts;
        let note_ports_ext = query_ext(c"clap.note-ports") as *const ClapPluginNotePorts;
        let latency_ext = query_ext(c"clap.latency") as *const ClapPluginLatency;

        let bs = (block_size as usize).clamp(32, 4096);

        // Query audio ports
        let mut in_ports = Vec::new();
        let mut out_ports = Vec::new();
        if !audio_ports_ext.is_null() {
            let ap = unsafe { *audio_ports_ext };
            let n_in = ap.count.map_or(0, |f| unsafe { f(plugin, true) });
            let n_out = ap.count.map_or(0, |f| unsafe { f(plugin, false) });
            for i in 0..n_in {
                let mut info: ClapAudioPortInfo = unsafe { std::mem::zeroed() };
                let ok = ap
                    .get
                    .is_some_and(|f| unsafe { f(plugin, i, true, &mut info) });
                let ch = if ok { info.channel_count as usize } else { 2 };
                in_ports.push(PortBuffers::new(ch.clamp(1, 8), bs));
            }
            for i in 0..n_out {
                let mut info: ClapAudioPortInfo = unsafe { std::mem::zeroed() };
                let ok = ap
                    .get
                    .is_some_and(|f| unsafe { f(plugin, i, false, &mut info) });
                let ch = if ok { info.channel_count as usize } else { 2 };
                out_ports.push(PortBuffers::new(ch.clamp(1, 8), bs));
            }
        }
        if out_ports.is_empty() {
            out_ports.push(PortBuffers::new(2, bs));
        }

        // Query note ports (for MIDI / CLAP instrument & MIDI-FX detection)
        let mut note_in_ports = 0_u32;
        let mut prefers_clap_notes = false;
        let mut supports_midi_dialect = false;
        if !note_ports_ext.is_null() {
            let np = unsafe { *note_ports_ext };
            note_in_ports = np.count.map_or(0, |f| unsafe { f(plugin, true) });
            if note_in_ports > 0 {
                let mut info: ClapNotePortInfo = unsafe { std::mem::zeroed() };
                if np
                    .get
                    .is_some_and(|f| unsafe { f(plugin, 0, true, &mut info) })
                {
                    prefers_clap_notes = (info.preferred_dialect & CLAP_NOTE_DIALECT_CLAP) != 0
                        || ((info.supported_dialects & CLAP_NOTE_DIALECT_CLAP) != 0
                            && (info.supported_dialects & CLAP_NOTE_DIALECT_MIDI) == 0);
                    supports_midi_dialect = (info.supported_dialects & CLAP_NOTE_DIALECT_MIDI) != 0;
                }
            }
        }

        // Activate plugin
        let mut activated = false;
        if let Some(act) = unsafe { (*plugin).activate } {
            if !unsafe { act(plugin, sr, 1, bs as u32) } {
                if let Some(p_dest) = unsafe { (*plugin).destroy } {
                    unsafe { p_dest(plugin) };
                }
                if let Some(deinit_fn) = entry.deinit {
                    unsafe { deinit_fn() };
                }
                return Err("clap_plugin.activate() returned false".to_string());
            }
            activated = true;
        }

        let mut inst = Self {
            _lib: lib,
            entry: entry_ptr,
            plugin,
            _host_box: host_box,
            host_state,
            params_ext,
            latency_ext,
            id: unsafe { cstr_to_string(desc.id) },
            name: unsafe { cstr_to_string(desc.name) },
            vendor: unsafe { cstr_to_string(desc.vendor) },
            version: unsafe { cstr_to_string(desc.version) },
            sr,
            block_size: bs,
            bpm: 120.0,
            steady_time: 0,
            in_ports,
            out_ports,
            note_in_ports,
            prefers_clap_notes,
            supports_midi_dialect,
            cached_params: Vec::new(),
            pending_params: Vec::new(),
            activated,
        };
        inst.pump_main_thread();
        inst.refresh_params();
        Ok(inst)
    }

    fn pump_main_thread(&mut self) {
        self.host_state
            .in_audio_thread
            .store(false, Ordering::Release);
        for _ in 0..8 {
            if !self
                .host_state
                .needs_main_callback
                .swap(false, Ordering::AcqRel)
            {
                break;
            }
            if let Some(cb) = unsafe { (*self.plugin).on_main_thread } {
                unsafe { cb(self.plugin) };
            }
        }
        if self
            .host_state
            .needs_param_rescan
            .swap(false, Ordering::AcqRel)
        {
            self.refresh_params();
        }
    }

    fn refresh_params(&mut self) {
        self.cached_params.clear();
        if self.params_ext.is_null() {
            return;
        }
        let pe = unsafe { *self.params_ext };
        let count = pe.count.map_or(0, |f| unsafe { f(self.plugin) });
        if let Some(get_info) = pe.get_info {
            for i in 0..count {
                let mut info: ClapParamInfo = unsafe { std::mem::zeroed() };
                if unsafe { get_info(self.plugin, i, &mut info) } {
                    self.cached_params.push(CachedParam {
                        id: info.id,
                        cookie: info.cookie,
                        name: c_char_buf_to_string(&info.name),
                        module: c_char_buf_to_string(&info.module),
                        min_value: info.min_value,
                        max_value: info.max_value,
                        default_value: info.default_value,
                        flags: info.flags,
                    });
                }
            }
        }
    }

    fn lookup_cookie(&self, param_id: u32) -> *mut c_void {
        self.cached_params
            .iter()
            .find(|p| p.id == param_id)
            .map_or(ptr::null_mut(), |p| p.cookie)
    }

    fn build_param_event(&self, param_id: u32, value: f64) -> ClapEventPayload {
        ClapEventPayload::from_param(ClapEventParamValue {
            header: ClapEventHeader {
                size: std::mem::size_of::<ClapEventParamValue>() as u32,
                time: 0,
                space_id: CLAP_CORE_EVENT_SPACE_ID,
                type_: CLAP_EVENT_PARAM_VALUE,
                flags: 0,
            },
            param_id,
            cookie: self.lookup_cookie(param_id),
            note_id: -1,
            port_index: -1,
            channel: -1,
            key: -1,
            value,
        })
    }

    pub fn set_param(&mut self, param_id: u32, value: f64) {
        self.pending_params.push((param_id, value));
    }

    fn flush_pending_params_stopped(&mut self) {
        if self.pending_params.is_empty()
            && !self.host_state.needs_param_flush.load(Ordering::Acquire)
        {
            return;
        }
        self.host_state
            .needs_param_flush
            .store(false, Ordering::Release);
        if self.params_ext.is_null() {
            self.pending_params.clear();
            return;
        }
        let queued: Vec<(u32, f64)> = std::mem::take(&mut self.pending_params);
        let events: Vec<ClapEventPayload> = queued
            .into_iter()
            .map(|(pid, val)| self.build_param_event(pid, val))
            .collect();
        if let Some(flush_fn) = unsafe { (*self.params_ext).flush } {
            let mut in_ctx = EventListCtx { events };
            let in_list = ClapInputEvents {
                ctx: (&mut in_ctx as *mut EventListCtx) as *mut c_void,
                size: Some(in_events_size),
                get: Some(in_events_get),
            };
            let out_list = ClapOutputEvents {
                ctx: ptr::null_mut(),
                try_push: Some(out_events_try_push),
            };
            self.host_state
                .in_audio_thread
                .store(false, Ordering::Release);
            unsafe { flush_fn(self.plugin, &in_list, &out_list) };
        }
        self.pump_main_thread();
    }

    pub fn get_param(&mut self, param_id: u32) -> Result<f64, String> {
        self.flush_pending_params_stopped();
        if self.params_ext.is_null() {
            return Err("Plugin does not expose clap.params".to_string());
        }
        let mut out_val = 0.0_f64;
        let ok = unsafe {
            (*self.params_ext)
                .get_value
                .is_some_and(|f| f(self.plugin, param_id, &mut out_val))
        };
        if ok {
            Ok(out_val)
        } else {
            Err(format!("get_value failed for param_id {param_id}"))
        }
    }

    pub fn latency_samples(&self) -> u32 {
        if self.latency_ext.is_null() {
            return 0;
        }
        unsafe { (*self.latency_ext).get.map_or(0, |f| f(self.plugin)) }
    }

    pub fn info_json(&mut self) -> String {
        self.flush_pending_params_stopped();
        self.refresh_params();
        let main_in_ch = self.in_ports.first().map_or(0, |p| p.channels.len());
        let main_out_ch = self.out_ports.first().map_or(0, |p| p.channels.len());
        let latency = self.latency_samples();

        let mut s = String::with_capacity(4096);
        s.push('{');
        s.push_str(&format!("\"id\":{},", json_escape(&self.id)));
        s.push_str(&format!("\"name\":{},", json_escape(&self.name)));
        s.push_str(&format!("\"vendor\":{},", json_escape(&self.vendor)));
        s.push_str(&format!("\"version\":{},", json_escape(&self.version)));
        s.push_str(&format!("\"audio_in_ports\":{},", self.in_ports.len()));
        s.push_str(&format!("\"audio_out_ports\":{},", self.out_ports.len()));
        s.push_str(&format!("\"main_in_channels\":{main_in_ch},"));
        s.push_str(&format!("\"main_out_channels\":{main_out_ch},"));
        s.push_str(&format!("\"note_in_ports\":{},", self.note_in_ports));
        s.push_str(&format!("\"supports_midi\":{},", self.note_in_ports > 0));
        s.push_str(&format!(
            "\"prefers_clap_notes\":{},",
            self.prefers_clap_notes
        ));
        s.push_str(&format!(
            "\"supports_midi_dialect\":{},",
            self.supports_midi_dialect
        ));
        s.push_str(&format!("\"latency_samples\":{latency},"));
        s.push_str("\"parameters\":[");
        for (i, p) in self.cached_params.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push('{');
            s.push_str(&format!("\"pid\":{},", p.id));
            s.push_str(&format!("\"name\":{},", json_escape(&p.name)));
            s.push_str(&format!("\"module\":{},", json_escape(&p.module)));
            s.push_str(&format!("\"min\":{},", json_f64(p.min_value)));
            s.push_str(&format!("\"max\":{},", json_f64(p.max_value)));
            s.push_str(&format!("\"default\":{},", json_f64(p.default_value)));
            s.push_str(&format!("\"flags\":{}", p.flags));
            s.push('}');
        }
        s.push_str("]}");
        s
    }

    fn make_transport(&self) -> ClapEventTransport {
        let secs = (self.steady_time as f64) / self.sr.max(8_000.0);
        let beats = secs * (self.bpm / 60.0);
        let bar_num = (beats / 4.0).floor() as i32;
        let bar_beats = (bar_num as f64) * 4.0;
        ClapEventTransport {
            header: ClapEventHeader {
                size: std::mem::size_of::<ClapEventTransport>() as u32,
                time: 0,
                space_id: CLAP_CORE_EVENT_SPACE_ID,
                type_: CLAP_EVENT_TRANSPORT,
                flags: 0,
            },
            flags: CLAP_TRANSPORT_HAS_TEMPO
                | CLAP_TRANSPORT_HAS_BEATS_TIMELINE
                | CLAP_TRANSPORT_HAS_SECONDS_TIMELINE
                | CLAP_TRANSPORT_HAS_TIME_SIGNATURE
                | CLAP_TRANSPORT_IS_PLAYING,
            song_pos_beats: (beats * (CLAP_BEATTIME_FACTOR as f64)).round() as i64,
            song_pos_seconds: (secs * (CLAP_SECTIME_FACTOR as f64)).round() as i64,
            tempo: self.bpm,
            tempo_inc: 0.0,
            loop_start_beats: 0,
            loop_end_beats: 0,
            loop_start_seconds: 0,
            loop_end_seconds: 0,
            bar_start: (bar_beats * (CLAP_BEATTIME_FACTOR as f64)).round() as i64,
            bar_number: bar_num,
            tsig_num: 4,
            tsig_denom: 4,
        }
    }

    fn push_midi_event(
        &self,
        dst: &mut Vec<ClapEventPayload>,
        time: u32,
        status: u8,
        d1: u8,
        d2: u8,
    ) {
        let msg = status & 0xF0;
        let ch = (status & 0x0F) as i16;
        if self.prefers_clap_notes && (msg == 0x90 || msg == 0x80) {
            let is_on = msg == 0x90 && d2 > 0;
            dst.push(ClapEventPayload::from_note(ClapEventNote {
                header: ClapEventHeader {
                    size: std::mem::size_of::<ClapEventNote>() as u32,
                    time,
                    space_id: CLAP_CORE_EVENT_SPACE_ID,
                    type_: if is_on {
                        CLAP_EVENT_NOTE_ON
                    } else {
                        CLAP_EVENT_NOTE_OFF
                    },
                    flags: 0,
                },
                note_id: -1,
                port_index: 0,
                channel: ch,
                key: (d1 & 0x7F) as i16,
                velocity: (d2 as f64) / 127.0,
            }));
        } else {
            dst.push(ClapEventPayload::from_midi(ClapEventMidi {
                header: ClapEventHeader {
                    size: std::mem::size_of::<ClapEventMidi>() as u32,
                    time,
                    space_id: CLAP_CORE_EVENT_SPACE_ID,
                    type_: CLAP_EVENT_MIDI,
                    flags: 0,
                },
                port_index: 0,
                data: [status, d1 & 0x7F, d2 & 0x7F],
            }));
        }
    }

    pub fn settle(&mut self, n_blocks: u32, do_reset: bool) {
        let _guard = DenormalGuard::new();
        let blocks = n_blocks.max(1) as usize;
        let bs = self.block_size;

        // Send All Notes Off + All Sound Off + Center Pitch Bend if MIDI-capable
        let mut midi_panic: Vec<(u32, u8, u8, u8)> = Vec::new();
        if self.note_in_ports > 0 {
            for ch in 0..16_u8 {
                midi_panic.push((0, 0xB0 | ch, 123, 0));
                midi_panic.push((0, 0xB0 | ch, 120, 0));
                midi_panic.push((0, 0xE0 | ch, 0x00, 0x40));
            }
        }
        let mut dummy_l = vec![0.0_f32; bs];
        let mut dummy_r = vec![0.0_f32; bs];

        for b in 0..blocks {
            if b == 0 && !midi_panic.is_empty() {
                let offs: Vec<u32> = midi_panic.iter().map(|e| e.0).collect();
                let sts: Vec<u8> = midi_panic.iter().map(|e| e.1).collect();
                let d1s: Vec<u8> = midi_panic.iter().map(|e| e.2).collect();
                let d2s: Vec<u8> = midi_panic.iter().map(|e| e.3).collect();
                let _ = self.render(
                    None,
                    None,
                    bs,
                    &offs,
                    &sts,
                    &d1s,
                    &d2s,
                    &mut dummy_l,
                    &mut dummy_r,
                );
            } else {
                let _ = self.render(
                    None,
                    None,
                    bs,
                    &[],
                    &[],
                    &[],
                    &[],
                    &mut dummy_l,
                    &mut dummy_r,
                );
            }
            self.pump_main_thread();
        }

        if do_reset {
            self.host_state
                .in_audio_thread
                .store(true, Ordering::Release);
            if let Some(reset_fn) = unsafe { (*self.plugin).reset } {
                unsafe { reset_fn(self.plugin) };
            }
            self.host_state
                .in_audio_thread
                .store(false, Ordering::Release);
            self.pump_main_thread();
            // Flush 4 aligned silent blocks after reset so internal sub-block FIFOs / smoothers align to sample 0
            for _ in 0..4 {
                let _ = self.render(
                    None,
                    None,
                    bs,
                    &[],
                    &[],
                    &[],
                    &[],
                    &mut dummy_l,
                    &mut dummy_r,
                );
                self.pump_main_thread();
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        in_l: Option<&[f32]>,
        in_r: Option<&[f32]>,
        n_samples: usize,
        ev_offsets: &[u32],
        ev_status: &[u8],
        ev_d1: &[u8],
        ev_d2: &[u8],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> Result<(), String> {
        let _guard = DenormalGuard::new();
        let n = n_samples.min(out_l.len()).min(out_r.len());
        if n == 0 {
            return Ok(());
        }

        // Build chronologically sorted index order for incoming MIDI events
        let n_ev = ev_offsets
            .len()
            .min(ev_status.len())
            .min(ev_d1.len())
            .min(ev_d2.len());
        let mut ev_order: Vec<usize> = (0..n_ev).collect();
        ev_order.sort_by_key(|&i| ev_offsets[i]);
        let mut ev_cursor = 0_usize;

        // Collect queued param changes to inject at time = 0 of block 0
        let mut param_events_block0: Vec<ClapEventPayload> =
            std::mem::take(&mut self.pending_params)
                .into_iter()
                .map(|(pid, val)| self.build_param_event(pid, val))
                .collect();

        let process_fn = unsafe { (*self.plugin).process }
            .ok_or_else(|| "CLAP plugin missing process()".to_string())?;

        self.host_state
            .in_audio_thread
            .store(true, Ordering::Release);
        if let Some(start_fn) = unsafe { (*self.plugin).start_processing } {
            let _ = unsafe { start_fn(self.plugin) };
        }

        let bs = self.block_size;
        let mut pos = 0_usize;
        let mut in_buf_descs: Vec<ClapAudioBuffer> = Vec::with_capacity(self.in_ports.len());
        let mut out_buf_descs: Vec<ClapAudioBuffer> = Vec::with_capacity(self.out_ports.len());

        while pos < n {
            let take = bs.min(n - pos);
            let block_end = pos + take;

            // Always render full power-of-2 `bs` frames (matching DAW audio callbacks & preventing
            // sub-block FIFO drift on plugins with internal fixed 32/64-sample block processing).
            for (p_idx, port) in self.in_ports.iter_mut().enumerate() {
                port.zero(bs);
                if p_idx == 0 {
                    if let Some(xl) = in_l {
                        let avail = take.min(xl.len().saturating_sub(pos));
                        if avail > 0 {
                            port.channels[0][..avail].copy_from_slice(&xl[pos..pos + avail]);
                        }
                    }
                    if port.channels.len() >= 2 {
                        let xr_opt = in_r.or(in_l);
                        if let Some(xr) = xr_opt {
                            let avail = take.min(xr.len().saturating_sub(pos));
                            if avail > 0 {
                                port.channels[1][..avail].copy_from_slice(&xr[pos..pos + avail]);
                            }
                        }
                    }
                }
            }
            for port in &mut self.out_ports {
                port.zero(bs);
            }

            in_buf_descs.clear();
            for port in &mut self.in_ports {
                in_buf_descs.push(port.as_clap_buffer());
            }
            out_buf_descs.clear();
            for port in &mut self.out_ports {
                out_buf_descs.push(port.as_clap_buffer());
            }

            // Build sorted per-block CLAP input event list
            let mut block_events: Vec<ClapEventPayload> = Vec::new();
            if !param_events_block0.is_empty() {
                block_events.append(&mut param_events_block0);
            }
            while ev_cursor < n_ev {
                let idx = ev_order[ev_cursor];
                let off = ev_offsets[idx] as usize;
                if off >= block_end {
                    break;
                }
                let local_t = off.saturating_sub(pos).min(bs.saturating_sub(1)) as u32;
                self.push_midi_event(
                    &mut block_events,
                    local_t,
                    ev_status[idx],
                    ev_d1[idx],
                    ev_d2[idx],
                );
                ev_cursor += 1;
            }
            block_events.sort_by_key(ClapEventPayload::time);

            let mut in_ctx = EventListCtx {
                events: block_events,
            };
            let in_ev = ClapInputEvents {
                ctx: (&mut in_ctx as *mut EventListCtx) as *mut c_void,
                size: Some(in_events_size),
                get: Some(in_events_get),
            };
            let out_ev = ClapOutputEvents {
                ctx: ptr::null_mut(),
                try_push: Some(out_events_try_push),
            };
            let transport = self.make_transport();

            let proc_data = ClapProcess {
                steady_time: self.steady_time,
                frames_count: bs as u32,
                transport: &transport,
                audio_inputs: if in_buf_descs.is_empty() {
                    ptr::null()
                } else {
                    in_buf_descs.as_ptr()
                },
                audio_outputs: if out_buf_descs.is_empty() {
                    ptr::null_mut()
                } else {
                    out_buf_descs.as_mut_ptr()
                },
                audio_inputs_count: in_buf_descs.len() as u32,
                audio_outputs_count: out_buf_descs.len() as u32,
                in_events: &in_ev,
                out_events: &out_ev,
            };

            let _status = unsafe { process_fn(self.plugin, &proc_data) };
            self.steady_time += bs as i64;

            if let Some(main_out) = self.out_ports.first() {
                out_l[pos..pos + take].copy_from_slice(&main_out.channels[0][..take]);
                if main_out.channels.len() >= 2 {
                    out_r[pos..pos + take].copy_from_slice(&main_out.channels[1][..take]);
                } else {
                    out_r[pos..pos + take].copy_from_slice(&main_out.channels[0][..take]);
                }
            }
            pos += take;
        }

        if let Some(stop_fn) = unsafe { (*self.plugin).stop_processing } {
            unsafe { stop_fn(self.plugin) };
        }
        self.host_state
            .in_audio_thread
            .store(false, Ordering::Release);
        self.pump_main_thread();
        Ok(())
    }
}

impl Drop for ClapHostInstance {
    fn drop(&mut self) {
        self.host_state
            .in_audio_thread
            .store(false, Ordering::Release);
        if !self.plugin.is_null() {
            if self.activated {
                if let Some(deact) = unsafe { (*self.plugin).deactivate } {
                    unsafe { deact(self.plugin) };
                }
                self.activated = false;
            }
            if let Some(dest) = unsafe { (*self.plugin).destroy } {
                unsafe { dest(self.plugin) };
            }
            self.plugin = ptr::null();
        }
        if !self.entry.is_null() {
            if let Some(deinit_fn) = unsafe { (*self.entry).deinit } {
                unsafe { deinit_fn() };
            }
            self.entry = ptr::null();
        }
    }
}

pub fn inspect_clap_bundle_json(bundle_path: &Path) -> Result<String, String> {
    let bin_path = resolve_clap_binary_path(bundle_path);
    let lib = DynLib::open(&bin_path)?;
    let entry_ptr = unsafe { lib.symbol(c"clap_entry") as *const ClapPluginEntry };
    if entry_ptr.is_null() {
        return Err("Missing `clap_entry` symbol".to_string());
    }
    let entry = unsafe { *entry_ptr };
    let bundle_cstr = CString::new(bundle_path.to_string_lossy().as_bytes())
        .map_err(|_| "Invalid NUL in bundle path".to_string())?;
    if let Some(init_fn) = entry.init {
        if !unsafe { init_fn(bundle_cstr.as_ptr()) } {
            return Err("clap_entry.init() returned false".to_string());
        }
    }

    let mut out = String::from("[");
    let factory_ptr = entry.get_factory.map_or(ptr::null(), |f| unsafe {
        f(c"clap.plugin-factory".as_ptr())
    }) as *const ClapPluginFactory;
    if !factory_ptr.is_null() {
        let factory = unsafe { *factory_ptr };
        let count = factory
            .get_plugin_count
            .map_or(0, |f| unsafe { f(factory_ptr) });
        if let Some(get_desc) = factory.get_plugin_descriptor {
            for i in 0..count {
                let d_ptr = unsafe { get_desc(factory_ptr, i) };
                if d_ptr.is_null() {
                    continue;
                }
                let d = unsafe { *d_ptr };
                if out.len() > 1 {
                    out.push(',');
                }
                out.push('{');
                out.push_str(&format!("\"index\":{i},"));
                out.push_str(&format!(
                    "\"id\":{},",
                    json_escape(&unsafe { cstr_to_string(d.id) })
                ));
                out.push_str(&format!(
                    "\"name\":{},",
                    json_escape(&unsafe { cstr_to_string(d.name) })
                ));
                out.push_str(&format!(
                    "\"vendor\":{},",
                    json_escape(&unsafe { cstr_to_string(d.vendor) })
                ));
                out.push_str(&format!(
                    "\"version\":{},",
                    json_escape(&unsafe { cstr_to_string(d.version) })
                ));
                out.push_str(&format!(
                    "\"description\":{},",
                    json_escape(&unsafe { cstr_to_string(d.description) })
                ));
                out.push_str("\"features\":[");
                if !d.features.is_null() {
                    let mut fi = 0_usize;
                    loop {
                        let fptr = unsafe { *d.features.add(fi) };
                        if fptr.is_null() {
                            break;
                        }
                        if fi > 0 {
                            out.push(',');
                        }
                        out.push_str(&json_escape(&unsafe { cstr_to_string(fptr) }));
                        fi += 1;
                    }
                }
                out.push_str("]}");
            }
        }
    }
    out.push(']');

    if let Some(deinit_fn) = entry.deinit {
        unsafe { deinit_fn() };
    }
    Ok(out)
}

// ============================================================================
// 5. Public C ABI Exports for Python `ClapHostBackend`
// ============================================================================

/// Inspects a `.clap` bundle/file and writes a JSON array of plugin descriptors into `out_json`.
///
/// # Safety
/// - `path_utf8` must be a valid NUL-terminated UTF-8 C string.
/// - `out_json` must point to at least `out_cap` writable bytes (or be null to query length).
#[no_mangle]
pub unsafe extern "C" fn cleanroom_clap_inspect_bundle(
    path_utf8: *const c_char,
    out_json: *mut u8,
    out_cap: usize,
) -> i32 {
    if path_utf8.is_null() {
        return -1;
    }
    let path_s = cstr_to_string(path_utf8);
    match inspect_clap_bundle_json(Path::new(&path_s)) {
        Ok(json) => write_json_to_buf(&json, out_json, out_cap),
        Err(_) => -2,
    }
}

/// Loads, initializes, and activates a CLAP plugin instance; returns opaque handle or null.
///
/// # Safety
/// - `path_utf8` must be a valid NUL-terminated UTF-8 C string.
/// - `plugin_id_utf8` may be null or a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_clap_open(
    path_utf8: *const c_char,
    plugin_index: u32,
    plugin_id_utf8: *const c_char,
    sr: f64,
    block_size: u32,
) -> *mut c_void {
    if path_utf8.is_null() {
        return ptr::null_mut();
    }
    let path_s = cstr_to_string(path_utf8);
    let pid_opt = if plugin_id_utf8.is_null() {
        None
    } else {
        let s = cstr_to_string(plugin_id_utf8);
        if s.is_empty() {
            None
        } else {
            Some(s)
        }
    };
    match ClapHostInstance::open(
        Path::new(&path_s),
        plugin_index,
        pid_opt.as_deref(),
        sr,
        block_size,
    ) {
        Ok(inst) => Box::into_raw(Box::new(inst)) as *mut c_void,
        Err(_) => ptr::null_mut(),
    }
}

/// Deactivates, destroys, and frees a CLAP host handle returned by [`cleanroom_clap_open`].
///
/// # Safety
/// - `handle` must be null or a live pointer previously returned by `cleanroom_clap_open`.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_clap_close(handle: *mut c_void) {
    if !handle.is_null() {
        drop(Box::from_raw(handle as *mut ClapHostInstance));
    }
}

/// Writes full plugin metadata, port counts, latency, and parameter table as JSON into `out_json`.
///
/// # Safety
/// - `handle` must be a valid live `cleanroom_clap_open` handle.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_clap_get_info_json(
    handle: *mut c_void,
    out_json: *mut u8,
    out_cap: usize,
) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let inst = &mut *(handle as *mut ClapHostInstance);
    let json = inst.info_json();
    write_json_to_buf(&json, out_json, out_cap)
}

/// Queues a CLAP parameter change (`param_id = value`).
///
/// # Safety
/// - `handle` must be a valid live `cleanroom_clap_open` handle.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_clap_set_param(
    handle: *mut c_void,
    param_id: u32,
    value: f64,
) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let inst = &mut *(handle as *mut ClapHostInstance);
    inst.set_param(param_id, value);
    0
}

/// Flushes pending parameter changes and reads back a CLAP parameter value.
///
/// # Safety
/// - `handle` must be a valid live `cleanroom_clap_open` handle; `out_val` non-null.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_clap_get_param(
    handle: *mut c_void,
    param_id: u32,
    out_val: *mut f64,
) -> i32 {
    if handle.is_null() || out_val.is_null() {
        return -1;
    }
    let inst = &mut *(handle as *mut ClapHostInstance);
    match inst.get_param(param_id) {
        Ok(v) => {
            *out_val = v;
            0
        }
        Err(_) => -2,
    }
}

/// Sets the deterministic CLAP transport tempo (BPM) for tempo-synced FX and synths.
///
/// # Safety
/// - `handle` must be a valid live `cleanroom_clap_open` handle.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_clap_set_bpm(handle: *mut c_void, bpm: f64) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let inst = &mut *(handle as *mut ClapHostInstance);
    inst.bpm = bpm.clamp(20.0, 300.0);
    0
}

/// Pumps `on_main_thread()`, renders silent settling blocks, and optionally resets plugin state.
///
/// # Safety
/// - `handle` must be a valid live `cleanroom_clap_open` handle.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_clap_settle(
    handle: *mut c_void,
    n_blocks: u32,
    do_reset: i32,
) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let inst = &mut *(handle as *mut ClapHostInstance);
    inst.settle(n_blocks, do_reset != 0);
    0
}

/// Renders stereo audio and/or sample-accurate MIDI/CLAP note events through the hosted CLAP plugin.
///
/// # Safety
/// - `handle` must be a valid live `cleanroom_clap_open` handle.
/// - `out_l`, `out_r` must point to at least `n_samples` `f32` values.
/// - `in_l`, `in_r` may be null (for pure instruments) or point to `n_samples` `f32` values.
/// - If `n_events > 0`, `ev_offsets`, `ev_status`, `ev_d1`, `ev_d2` must each point to `n_events` items.
#[no_mangle]
pub unsafe extern "C" fn cleanroom_clap_render(
    handle: *mut c_void,
    in_l: *const f32,
    in_r: *const f32,
    n_samples: usize,
    ev_offsets: *const u32,
    ev_status: *const u8,
    ev_d1: *const u8,
    ev_d2: *const u8,
    n_events: usize,
    out_l: *mut f32,
    out_r: *mut f32,
) -> i32 {
    if handle.is_null() || out_l.is_null() || out_r.is_null() || n_samples == 0 {
        return -1;
    }
    let inst = &mut *(handle as *mut ClapHostInstance);
    let xl = if in_l.is_null() {
        None
    } else {
        Some(std::slice::from_raw_parts(in_l, n_samples))
    };
    let xr = if in_r.is_null() {
        None
    } else {
        Some(std::slice::from_raw_parts(in_r, n_samples))
    };
    let (offs, sts, d1s, d2s) = if n_events > 0
        && !ev_offsets.is_null()
        && !ev_status.is_null()
        && !ev_d1.is_null()
        && !ev_d2.is_null()
    {
        (
            std::slice::from_raw_parts(ev_offsets, n_events),
            std::slice::from_raw_parts(ev_status, n_events),
            std::slice::from_raw_parts(ev_d1, n_events),
            std::slice::from_raw_parts(ev_d2, n_events),
        )
    } else {
        (&[][..], &[][..], &[][..], &[][..])
    };
    let ol = std::slice::from_raw_parts_mut(out_l, n_samples);
    let or_ = std::slice::from_raw_parts_mut(out_r, n_samples);
    match inst.render(xl, xr, n_samples, offs, sts, d1s, d2s, ol, or_) {
        Ok(()) => 0,
        Err(_) => -2,
    }
}

// ============================================================================
// 6. Built-In Clean-Room Self-Test CLAP 1.2 Plugin Export (`clap_entry`)
//    Enables real cross-platform OS dynamic-loader CI testing on Windows,
//    Linux, and macOS with zero third-party binaries!
// ============================================================================

struct SelfTestPluginData {
    is_synth: bool,
    gain: f64,
    cutoff_norm: f64,
    res_norm: f64,
    synth: CleanroomSynthEngine,
    plugin_struct: Box<ClapPlugin>,
}

fn copy_c_name(src: &str, dst: &mut [c_char]) {
    dst.fill(0);
    for (d, b) in dst.iter_mut().zip(src.as_bytes().iter()) {
        *d = *b as c_char;
    }
}

unsafe extern "C" fn st_init(_p: *const ClapPlugin) -> bool {
    true
}

unsafe extern "C" fn st_destroy(p: *const ClapPlugin) {
    if !p.is_null() && !(*p).plugin_data.is_null() {
        drop(Box::from_raw((*p).plugin_data as *mut SelfTestPluginData));
    }
}

unsafe extern "C" fn st_activate(p: *const ClapPlugin, sr: f64, _min: u32, _max: u32) -> bool {
    if p.is_null() || (*p).plugin_data.is_null() {
        return false;
    }
    let d = &mut *((*p).plugin_data as *mut SelfTestPluginData);
    d.synth = CleanroomSynthEngine::new(sr as f32);
    d.synth.wavetable = WavetableBank::saw();
    d.synth.params.filter.topology = SynthFilterTopology::Ladder24;
    d.synth.params.filter_cutoff_hz = 120.0 * 2.0_f32.powf((d.cutoff_norm as f32) * 7.52);
    d.synth.params.filter_resonance = d.res_norm as f32;
    d.synth.params.amp_env.attack_s = 0.005;
    d.synth.params.amp_env.decay_s = 0.120;
    d.synth.params.amp_env.sustain = 0.70;
    d.synth.params.amp_env.release_s = 0.080;
    true
}

unsafe extern "C" fn st_deactivate(_p: *const ClapPlugin) {}
unsafe extern "C" fn st_start_processing(_p: *const ClapPlugin) -> bool {
    true
}
unsafe extern "C" fn st_stop_processing(_p: *const ClapPlugin) {}

unsafe extern "C" fn st_reset(p: *const ClapPlugin) {
    if !p.is_null() && !(*p).plugin_data.is_null() {
        let d = &mut *((*p).plugin_data as *mut SelfTestPluginData);
        d.synth.reset();
    }
}

unsafe fn st_apply_events(d: &mut SelfTestPluginData, in_ev: *const ClapInputEvents) {
    if in_ev.is_null() {
        return;
    }
    let n = (*in_ev).size.map_or(0, |f| f(in_ev));
    if let Some(get_fn) = (*in_ev).get {
        for i in 0..n {
            let hdr = get_fn(in_ev, i);
            if hdr.is_null() {
                continue;
            }
            match (*hdr).type_ {
                CLAP_EVENT_PARAM_VALUE => {
                    let ev = &*(hdr as *const ClapEventParamValue);
                    if !d.is_synth && ev.param_id == 0 {
                        d.gain = ev.value.clamp(0.0, 2.0);
                    } else if d.is_synth {
                        if ev.param_id == 0 {
                            d.cutoff_norm = ev.value.clamp(0.0, 1.0);
                            d.synth.params.filter_cutoff_hz =
                                120.0 * 2.0_f32.powf((d.cutoff_norm as f32) * 7.52);
                        } else if ev.param_id == 1 {
                            d.res_norm = ev.value.clamp(0.0, 0.95);
                            d.synth.params.filter_resonance = d.res_norm as f32;
                        }
                    }
                }
                CLAP_EVENT_NOTE_ON if d.is_synth => {
                    let ev = &*(hdr as *const ClapEventNote);
                    let vel = (ev.velocity * 127.0).round().clamp(1.0, 127.0) as u8;
                    d.synth.note_on(ev.key as u8, vel);
                }
                CLAP_EVENT_NOTE_OFF if d.is_synth => {
                    let ev = &*(hdr as *const ClapEventNote);
                    d.synth.note_off(ev.key as u8);
                }
                CLAP_EVENT_MIDI if d.is_synth => {
                    let ev = &*(hdr as *const ClapEventMidi);
                    let msg = ev.data[0] & 0xF0;
                    if msg == 0x90 && ev.data[2] > 0 {
                        d.synth.note_on(ev.data[1], ev.data[2]);
                    } else if msg == 0x80 || (msg == 0x90 && ev.data[2] == 0) {
                        d.synth.note_off(ev.data[1]);
                    } else if msg == 0xB0 && (ev.data[1] == 120 || ev.data[1] == 123) {
                        d.synth.reset();
                    } else if msg == 0xE0 {
                        let v14 = ((ev.data[2] as u16) << 7) | (ev.data[1] as u16);
                        d.synth.set_pitch_bend_14bit(v14, 2.0);
                    }
                }
                _ => {}
            }
        }
    }
}

unsafe extern "C" fn st_process(p: *const ClapPlugin, proc: *const ClapProcess) -> i32 {
    if p.is_null() || (*p).plugin_data.is_null() || proc.is_null() {
        return 0;
    }
    let d = &mut *((*p).plugin_data as *mut SelfTestPluginData);
    let nf = (*proc).frames_count as usize;
    if (*proc).audio_outputs_count == 0 || (*proc).audio_outputs.is_null() {
        return CLAP_PROCESS_CONTINUE;
    }
    let out_buf = &mut *(*proc).audio_outputs;
    if out_buf.data32.is_null() || out_buf.channel_count < 2 {
        return CLAP_PROCESS_CONTINUE;
    }
    let ol = std::slice::from_raw_parts_mut(*out_buf.data32, nf);
    let or_ = std::slice::from_raw_parts_mut(*out_buf.data32.add(1), nf);

    if !d.is_synth {
        st_apply_events(d, (*proc).in_events);
        if (*proc).audio_inputs_count > 0 && !(*proc).audio_inputs.is_null() {
            let in_buf = &*(*proc).audio_inputs;
            if !in_buf.data32.is_null() && in_buf.channel_count >= 2 {
                let il = std::slice::from_raw_parts(*in_buf.data32, nf);
                let ir = std::slice::from_raw_parts(*in_buf.data32.add(1), nf);
                let g = d.gain as f32;
                for ((dst_l, dst_r), (&src_l, &src_r)) in ol
                    .iter_mut()
                    .zip(or_.iter_mut())
                    .zip(il.iter().zip(ir.iter()))
                {
                    *dst_l = src_l * g;
                    *dst_r = src_r * g;
                }
            }
        }
        return CLAP_PROCESS_CONTINUE;
    }

    // Sample-accurate synth rendering splitting on event timestamps
    let in_ev = (*proc).in_events;
    let n_ev = if in_ev.is_null() {
        0
    } else {
        (*in_ev).size.map_or(0, |f| f(in_ev))
    };
    let mut ev_idx = 0_u32;
    let mut cur = 0_usize;
    while cur < nf {
        while ev_idx < n_ev {
            let hdr = (*in_ev).get.map_or(ptr::null(), |f| f(in_ev, ev_idx));
            if hdr.is_null() || ((*hdr).time as usize) > cur {
                break;
            }
            match (*hdr).type_ {
                CLAP_EVENT_PARAM_VALUE => {
                    let ev = &*(hdr as *const ClapEventParamValue);
                    if ev.param_id == 0 {
                        d.cutoff_norm = ev.value.clamp(0.0, 1.0);
                        d.synth.params.filter_cutoff_hz =
                            120.0 * 2.0_f32.powf((d.cutoff_norm as f32) * 7.52);
                    } else if ev.param_id == 1 {
                        d.res_norm = ev.value.clamp(0.0, 0.95);
                        d.synth.params.filter_resonance = d.res_norm as f32;
                    }
                }
                CLAP_EVENT_NOTE_ON => {
                    let ev = &*(hdr as *const ClapEventNote);
                    let vel = (ev.velocity * 127.0).round().clamp(1.0, 127.0) as u8;
                    d.synth.note_on(ev.key as u8, vel);
                }
                CLAP_EVENT_NOTE_OFF => {
                    let ev = &*(hdr as *const ClapEventNote);
                    d.synth.note_off(ev.key as u8);
                }
                CLAP_EVENT_MIDI => {
                    let ev = &*(hdr as *const ClapEventMidi);
                    let msg = ev.data[0] & 0xF0;
                    if msg == 0x90 && ev.data[2] > 0 {
                        d.synth.note_on(ev.data[1], ev.data[2]);
                    } else if msg == 0x80 || (msg == 0x90 && ev.data[2] == 0) {
                        d.synth.note_off(ev.data[1]);
                    } else if msg == 0xB0 && (ev.data[1] == 120 || ev.data[1] == 123) {
                        d.synth.reset();
                    } else if msg == 0xE0 {
                        let v14 = ((ev.data[2] as u16) << 7) | (ev.data[1] as u16);
                        d.synth.set_pitch_bend_14bit(v14, 2.0);
                    }
                }
                _ => {}
            }
            ev_idx += 1;
        }
        let next_t = if ev_idx < n_ev {
            let hdr = (*in_ev).get.map_or(ptr::null(), |f| f(in_ev, ev_idx));
            if hdr.is_null() {
                nf
            } else {
                ((*hdr).time as usize).min(nf)
            }
        } else {
            nf
        };
        let end = next_t.max(cur + 1).min(nf);
        d.synth.process_block(&mut ol[cur..end], &mut or_[cur..end]);
        cur = end;
    }
    CLAP_PROCESS_CONTINUE
}

unsafe extern "C" fn st_params_count(p: *const ClapPlugin) -> u32 {
    let d = &*((*p).plugin_data as *const SelfTestPluginData);
    if d.is_synth {
        2
    } else {
        1
    }
}

unsafe extern "C" fn st_params_get_info(
    p: *const ClapPlugin,
    idx: u32,
    info: *mut ClapParamInfo,
) -> bool {
    let d = &*((*p).plugin_data as *const SelfTestPluginData);
    *info = std::mem::zeroed();
    (*info).flags = CLAP_PARAM_IS_AUTOMATABLE;
    if !d.is_synth && idx == 0 {
        (*info).id = 0;
        copy_c_name("Gain", &mut (*info).name);
        (*info).min_value = 0.0;
        (*info).max_value = 2.0;
        (*info).default_value = 1.0;
        true
    } else if d.is_synth && idx == 0 {
        (*info).id = 0;
        copy_c_name("Filter Cutoff", &mut (*info).name);
        (*info).min_value = 0.0;
        (*info).max_value = 1.0;
        (*info).default_value = 0.45;
        true
    } else if d.is_synth && idx == 1 {
        (*info).id = 1;
        copy_c_name("Filter Resonance", &mut (*info).name);
        (*info).min_value = 0.0;
        (*info).max_value = 0.95;
        (*info).default_value = 0.25;
        true
    } else {
        false
    }
}

unsafe extern "C" fn st_params_get_value(
    p: *const ClapPlugin,
    param_id: u32,
    out_val: *mut f64,
) -> bool {
    let d = &*((*p).plugin_data as *const SelfTestPluginData);
    if !d.is_synth && param_id == 0 {
        *out_val = d.gain;
        true
    } else if d.is_synth && param_id == 0 {
        *out_val = d.cutoff_norm;
        true
    } else if d.is_synth && param_id == 1 {
        *out_val = d.res_norm;
        true
    } else {
        false
    }
}

unsafe extern "C" fn st_params_flush(
    p: *const ClapPlugin,
    in_ev: *const ClapInputEvents,
    _out_ev: *const ClapOutputEvents,
) {
    let d = &mut *((*p).plugin_data as *mut SelfTestPluginData);
    st_apply_events(d, in_ev);
}

unsafe extern "C" fn st_audio_ports_count(p: *const ClapPlugin, is_input: bool) -> u32 {
    let d = &*((*p).plugin_data as *const SelfTestPluginData);
    if is_input {
        if d.is_synth {
            0
        } else {
            1
        }
    } else {
        1
    }
}

unsafe extern "C" fn st_audio_ports_get(
    p: *const ClapPlugin,
    idx: u32,
    is_input: bool,
    info: *mut ClapAudioPortInfo,
) -> bool {
    let d = &*((*p).plugin_data as *const SelfTestPluginData);
    if idx != 0 || (is_input && d.is_synth) {
        return false;
    }
    *info = std::mem::zeroed();
    (*info).id = 0;
    copy_c_name("Main", &mut (*info).name);
    (*info).flags = CLAP_AUDIO_PORT_IS_MAIN;
    (*info).channel_count = 2;
    (*info).port_type = c"stereo".as_ptr();
    (*info).in_place_pair = u32::MAX;
    true
}

unsafe extern "C" fn st_note_ports_count(p: *const ClapPlugin, is_input: bool) -> u32 {
    let d = &*((*p).plugin_data as *const SelfTestPluginData);
    if is_input && d.is_synth {
        1
    } else {
        0
    }
}

unsafe extern "C" fn st_note_ports_get(
    p: *const ClapPlugin,
    idx: u32,
    is_input: bool,
    info: *mut ClapNotePortInfo,
) -> bool {
    let d = &*((*p).plugin_data as *const SelfTestPluginData);
    if !is_input || !d.is_synth || idx != 0 {
        return false;
    }
    *info = std::mem::zeroed();
    (*info).id = 0;
    (*info).supported_dialects = CLAP_NOTE_DIALECT_CLAP | CLAP_NOTE_DIALECT_MIDI;
    (*info).preferred_dialect = CLAP_NOTE_DIALECT_CLAP;
    copy_c_name("Note In", &mut (*info).name);
    true
}

static ST_EXT_PARAMS: ClapPluginParams = ClapPluginParams {
    count: Some(st_params_count),
    get_info: Some(st_params_get_info),
    get_value: Some(st_params_get_value),
    value_to_text: None,
    text_to_value: None,
    flush: Some(st_params_flush),
};

static ST_EXT_AUDIO_PORTS: ClapPluginAudioPorts = ClapPluginAudioPorts {
    count: Some(st_audio_ports_count),
    get: Some(st_audio_ports_get),
};

static ST_EXT_NOTE_PORTS: ClapPluginNotePorts = ClapPluginNotePorts {
    count: Some(st_note_ports_count),
    get: Some(st_note_ports_get),
};

unsafe extern "C" fn st_get_extension(_p: *const ClapPlugin, id: *const c_char) -> *const c_void {
    if id.is_null() {
        return ptr::null();
    }
    match CStr::from_ptr(id).to_bytes() {
        b"clap.params" => &ST_EXT_PARAMS as *const _ as *const c_void,
        b"clap.audio-ports" => &ST_EXT_AUDIO_PORTS as *const _ as *const c_void,
        b"clap.note-ports" => &ST_EXT_NOTE_PORTS as *const _ as *const c_void,
        _ => ptr::null(),
    }
}

unsafe extern "C" fn st_on_main_thread(_p: *const ClapPlugin) {}

#[repr(transparent)]
struct SyncFeatures([*const c_char; 3]);
unsafe impl Sync for SyncFeatures {}

static ST_FX_FEATURES: SyncFeatures =
    SyncFeatures([c"audio-effect".as_ptr(), c"stereo".as_ptr(), ptr::null()]);
static ST_SYNTH_FEATURES: SyncFeatures =
    SyncFeatures([c"instrument".as_ptr(), c"synthesizer".as_ptr(), ptr::null()]);

static ST_DESC_FX: ClapPluginDescriptor = ClapPluginDescriptor {
    clap_version: CLAP_VERSION_1_2_2,
    id: c"com.cleanroom-dsp.test-gain-fx".as_ptr(),
    name: c"Clean-Room Self-Test Stereo Gain FX".as_ptr(),
    vendor: c"Clean-Room DSP Profiler".as_ptr(),
    url: c"https://github.com/colganr/cleanroom-dsp-profiler".as_ptr(),
    manual_url: c"".as_ptr(),
    support_url: c"".as_ptr(),
    version: c"2.2.0".as_ptr(),
    description: c"Built-in clean-room stereo FX for cross-platform CLAP host verification."
        .as_ptr(),
    features: ST_FX_FEATURES.0.as_ptr(),
};

static ST_DESC_SYNTH: ClapPluginDescriptor = ClapPluginDescriptor {
    clap_version: CLAP_VERSION_1_2_2,
    id: c"com.cleanroom-dsp.test-synth".as_ptr(),
    name: c"Clean-Room Self-Test Poly Synth".as_ptr(),
    vendor: c"Clean-Room DSP Profiler".as_ptr(),
    url: c"https://github.com/colganr/cleanroom-dsp-profiler".as_ptr(),
    manual_url: c"".as_ptr(),
    support_url: c"".as_ptr(),
    version: c"2.2.0".as_ptr(),
    description: c"Built-in clean-room polyphonic synth for cross-platform CLAP host verification."
        .as_ptr(),
    features: ST_SYNTH_FEATURES.0.as_ptr(),
};

unsafe extern "C" fn st_factory_count(_f: *const ClapPluginFactory) -> u32 {
    2
}

unsafe extern "C" fn st_factory_desc(
    _f: *const ClapPluginFactory,
    index: u32,
) -> *const ClapPluginDescriptor {
    match index {
        0 => &ST_DESC_FX,
        1 => &ST_DESC_SYNTH,
        _ => ptr::null(),
    }
}

unsafe extern "C" fn st_factory_create(
    _f: *const ClapPluginFactory,
    _host: *const ClapHost,
    plugin_id: *const c_char,
) -> *const ClapPlugin {
    if plugin_id.is_null() {
        return ptr::null();
    }
    let id = CStr::from_ptr(plugin_id).to_bytes();
    let (is_synth, desc_ptr): (bool, *const ClapPluginDescriptor) = match id {
        b"com.cleanroom-dsp.test-gain-fx" => (false, &ST_DESC_FX),
        b"com.cleanroom-dsp.test-synth" => (true, &ST_DESC_SYNTH),
        _ => return ptr::null(),
    };
    let mut data = Box::new(SelfTestPluginData {
        is_synth,
        gain: 1.0,
        cutoff_norm: 0.45,
        res_norm: 0.25,
        synth: CleanroomSynthEngine::new(48_000.0),
        plugin_struct: Box::new(ClapPlugin {
            desc: desc_ptr,
            plugin_data: ptr::null_mut(),
            init: Some(st_init),
            destroy: Some(st_destroy),
            activate: Some(st_activate),
            deactivate: Some(st_deactivate),
            start_processing: Some(st_start_processing),
            stop_processing: Some(st_stop_processing),
            reset: Some(st_reset),
            process: Some(st_process),
            get_extension: Some(st_get_extension),
            on_main_thread: Some(st_on_main_thread),
        }),
    });
    let data_ptr = (&mut *data as *mut SelfTestPluginData) as *mut c_void;
    data.plugin_struct.plugin_data = data_ptr;
    let p_ptr = &*data.plugin_struct as *const ClapPlugin;
    let _leaked = Box::into_raw(data); // Freed in `st_destroy`
    p_ptr
}

static ST_PLUGIN_FACTORY: ClapPluginFactory = ClapPluginFactory {
    get_plugin_count: Some(st_factory_count),
    get_plugin_descriptor: Some(st_factory_desc),
    create_plugin: Some(st_factory_create),
};

unsafe extern "C" fn st_entry_init(_path: *const c_char) -> bool {
    true
}
unsafe extern "C" fn st_entry_deinit() {}
unsafe extern "C" fn st_entry_get_factory(factory_id: *const c_char) -> *const c_void {
    if factory_id.is_null() {
        return ptr::null();
    }
    if CStr::from_ptr(factory_id).to_bytes() == b"clap.plugin-factory" {
        &ST_PLUGIN_FACTORY as *const _ as *const c_void
    } else {
        ptr::null()
    }
}

/// Built-in CLAP 1.2 entry point exported by `libcleanroom_dsp` for cross-platform CI verification.
#[no_mangle]
#[allow(non_upper_case_globals)]
pub static clap_entry: ClapPluginEntry = ClapPluginEntry {
    clap_version: CLAP_VERSION_1_2_2,
    init: Some(st_entry_init),
    deinit: Some(st_entry_deinit),
    get_factory: Some(st_entry_get_factory),
};
