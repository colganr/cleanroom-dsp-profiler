"""
Clean-Room Starter DAW Plugin Scaffolder (`v2.4`).

Generates a ready-to-compile, MIT-licensed cross-platform **VST3 + CLAP** plugin project
(`nih-plug` + themeable `egui` custom GPU faceplate) from any `capture_manifest.json`
produced by `cleanroom-dsp-profiler`.

Architecture designed specifically for AI coding agents & audio developers:
  - `src/captured_weights.rs`: Auto-generated DSP weights, knob taper LUTs & `apply_controls()`.
  - `src/lib.rs`: Zero-allocation VST3 + CLAP audio wrapper, `DenormalGuard`, PDC & TailTime,
    1->2 & 2->2 layouts with explicit `PortNames`, and live stereo peak meters.
  - `src/ui_theme.rs`: 100% decoupled visual faceplate, palette, typography, meters, and custom
    270-degree hardware rotary knobs. Restyle this single file freely without breaking DSP!
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .export_rust import export_interactive_rust_weights
from .manifest import slugify_plugin_name, validate_capture_manifest

AVAILABLE_THEMES = ("vintage-rack", "neon-pedal", "dark-studio", "tweed-combo")

_ENGINE_WRAPPER_META: dict[str, tuple[str, str, str, bool]] = {
    # engine -> (DisplayCoreLabel, clap_feature_expr, vst3_subcat, is_instrument)
    "amp": (
        "WienerHammersteinAmp",
        "ClapFeature::AudioEffect",
        "Vst3SubCategory::Distortion",
        False,
    ),
    "pedal": (
        "OverdriveEngine",
        "ClapFeature::Distortion",
        "Vst3SubCategory::Distortion",
        False,
    ),
    "delay_bbd": (
        "DelayBbdEngine",
        "ClapFeature::Delay",
        "Vst3SubCategory::Delay",
        False,
    ),
    "fdn_reverb": (
        "ModulatedFdnReverbEngine",
        "ClapFeature::Reverb",
        "Vst3SubCategory::Reverb",
        False,
    ),
    "stereo_conv_reverb": (
        "StereoConvReverbEngine",
        "ClapFeature::Reverb",
        "Vst3SubCategory::Reverb",
        False,
    ),
    "console_eq": (
        "ConsoleEqEngine",
        "ClapFeature::Equalizer",
        "Vst3SubCategory::Eq",
        False,
    ),
    "rotary_speaker": (
        "RotarySpeakerEngine",
        "ClapFeature::AudioEffect",
        "Vst3SubCategory::Modulation",
        False,
    ),
    "signal_chain": (
        "MultiStageSignalChain",
        "ClapFeature::MultiEffects",
        "Vst3SubCategory::Tools",
        False,
    ),
    "chorus_flanger": (
        "ChorusFlangerEngine",
        "ClapFeature::Chorus",
        "Vst3SubCategory::Modulation",
        False,
    ),
    "phaser": (
        "PhaserEngine",
        "ClapFeature::Phaser",
        "Vst3SubCategory::Modulation",
        False,
    ),
    "program_dynamics": (
        "ProgramDynamicsEngine",
        "ClapFeature::Compressor",
        "Vst3SubCategory::Dynamics",
        False,
    ),
    "tape_machine": (
        "TapeMachineEngine",
        "ClapFeature::Distortion",
        "Vst3SubCategory::Distortion",
        False,
    ),
    "fuzz_rectifier": (
        "FuzzRectifierEngine",
        "ClapFeature::Distortion",
        "Vst3SubCategory::Distortion",
        False,
    ),
    "synth": (
        "CleanroomSynthEngine",
        "ClapFeature::Synthesizer",
        "Vst3SubCategory::Synth",
        True,
    ),
}

_THEME_PALETTES: dict[str, dict[str, str]] = {
    "vintage-rack": {
        "title": "Vintage Brushed Rack",
        "bg_outer": "Color32::from_rgb(28, 30, 34)",
        "faceplate": "Color32::from_rgb(46, 50, 56)",
        "panel_border": "Color32::from_rgb(92, 98, 108)",
        "accent": "Color32::from_rgb(232, 168, 76)",
        "accent_soft": "Color32::from_rgb(138, 98, 44)",
        "knob_body": "Color32::from_rgb(26, 28, 32)",
        "knob_cap": "Color32::from_rgb(66, 70, 78)",
        "text_main": "Color32::from_rgb(236, 232, 224)",
        "text_muted": "Color32::from_rgb(156, 162, 170)",
        "led_on": "Color32::from_rgb(245, 130, 48)",
    },
    "neon-pedal": {
        "title": "Midnight Neon Stompbox",
        "bg_outer": "Color32::from_rgb(12, 14, 22)",
        "faceplate": "Color32::from_rgb(20, 24, 38)",
        "panel_border": "Color32::from_rgb(54, 84, 132)",
        "accent": "Color32::from_rgb(56, 228, 255)",
        "accent_soft": "Color32::from_rgb(26, 98, 130)",
        "knob_body": "Color32::from_rgb(14, 16, 26)",
        "knob_cap": "Color32::from_rgb(36, 44, 66)",
        "text_main": "Color32::from_rgb(234, 244, 255)",
        "text_muted": "Color32::from_rgb(132, 154, 184)",
        "led_on": "Color32::from_rgb(255, 72, 168)",
    },
    "dark-studio": {
        "title": "Matte Black Console",
        "bg_outer": "Color32::from_rgb(16, 16, 18)",
        "faceplate": "Color32::from_rgb(26, 27, 30)",
        "panel_border": "Color32::from_rgb(62, 64, 70)",
        "accent": "Color32::from_rgb(104, 214, 142)",
        "accent_soft": "Color32::from_rgb(46, 102, 68)",
        "knob_body": "Color32::from_rgb(18, 18, 20)",
        "knob_cap": "Color32::from_rgb(50, 52, 58)",
        "text_main": "Color32::from_rgb(238, 240, 244)",
        "text_muted": "Color32::from_rgb(142, 146, 154)",
        "led_on": "Color32::from_rgb(84, 232, 132)",
    },
    "tweed-combo": {
        "title": "Warm Lacquered Tweed",
        "bg_outer": "Color32::from_rgb(54, 38, 22)",
        "faceplate": "Color32::from_rgb(188, 152, 92)",
        "panel_border": "Color32::from_rgb(108, 76, 36)",
        "accent": "Color32::from_rgb(182, 46, 34)",
        "accent_soft": "Color32::from_rgb(122, 68, 42)",
        "knob_body": "Color32::from_rgb(38, 24, 18)",
        "knob_cap": "Color32::from_rgb(82, 52, 34)",
        "text_main": "Color32::from_rgb(32, 22, 14)",
        "text_muted": "Color32::from_rgb(76, 56, 34)",
        "led_on": "Color32::from_rgb(228, 56, 38)",
    },
}


def _fnv1a_16_bytes(seed_str: str) -> list[int]:
    """Deterministic 16-byte VST3 Class ID from a plugin slug."""
    out: list[int] = []
    for block in range(2):
        h = 0xCBF29CE484222325 ^ (block * 0x9E3779B97F4A7C15)
        for b in f"cleanroom-dsp:{seed_str}:{block}".encode("utf-8"):
            h ^= b
            h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        for sh in range(8):
            out.append((h >> (8 * sh)) & 0xFF)
    return out


def _rust_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def _render_cargo_toml(crate_name: str, dsp_crate_path: str) -> str:
    return f"""[workspace]
resolver = "2"
members = [".", "xtask"]

[package]
name = "{crate_name}"
version = "0.1.0"
edition = "2021"
license = "MIT"
description = "Clean-room VST3/CLAP audio plugin generated from a cleanroom-dsp-profiler capture manifest."

[lib]
crate-type = ["cdylib", "lib"]

[features]
default = ["gui"]
gui = ["dep:nih_plug_egui"]

[dependencies]
cleanroom-dsp = {{ path = "{_rust_escape(dsp_crate_path)}", default-features = false }}
nih_plug = {{ git = "https://github.com/robbert-vdh/nih-plug.git", default-features = false, features = ["vst3"] }}
nih_plug_egui = {{ git = "https://github.com/robbert-vdh/nih-plug.git", optional = true }}

[profile.release]
opt-level = 3
lto = "thin"
codegen-units = 1
strip = "symbols"
"""


def _render_xtask_cargo_toml() -> str:
    return """[package]
name = "xtask"
version = "0.1.0"
edition = "2021"
license = "MIT"

[dependencies]
nih_plug_xtask = { git = "https://github.com/robbert-vdh/nih-plug.git" }
"""


def _render_xtask_main() -> str:
    return """fn main() -> nih_plug_xtask::Result<()> {
    nih_plug_xtask::main()
}
"""


def _render_cargo_config() -> str:
    return """[alias]
xtask = "run --package xtask --release --"
"""


def _render_ui_theme_rs(theme: str, plugin_name: str, engine_label: str, n_controls: int) -> str:
    pal = _THEME_PALETTES[theme]
    cols = min(max(n_controls, 2), 4)
    rows = (max(n_controls, 1) + cols - 1) // cols
    win_w = max(560, 128 * cols + 110)
    win_h = max(300, 150 * rows + 150)

    return f"""//! Decoupled Visual Faceplate & Custom Rotary Knob Renderer (`{theme}` theme).
//!
//! ============================================================================
//! AI AGENT / DESIGNER STYLING ZONE
//! ============================================================================
//! Edit ONLY this file to restyle the plugin into any aesthetic (vintage studio
//! rack, boutique stompbox, neon synth, dark console, brushed metal, etc.).
//!
//! All controls in `controls` are ALREADY bound live to the captured Pure-Rust
//! DSP engine (`src/captured_weights.rs`) and DAW host automation (`src/lib.rs`).
//! Do NOT change parameter IDs or DSP math here -- just make it look great!

use nih_plug::prelude::*;
use nih_plug_egui::egui::{{
    self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Shape, Stroke, Vec2,
}};
use std::f32::consts::PI;
use std::sync::atomic::Ordering;
use std::sync::Arc;

pub const WINDOW_WIDTH: u32 = {win_w};
pub const WINDOW_HEIGHT: u32 = {win_h};

pub struct ControlMeta {{
    pub id: &'static str,
    pub label: &'static str,
    pub unit: &'static str,
    pub display_min: f32,
    pub display_max: f32,
    pub calibrated: bool,
}}

#[allow(dead_code)]
pub enum UiControl<'a> {{
    Knob(&'a FloatParam, &'a ControlMeta),
    Toggle(&'a BoolParam, &'a ControlMeta),
}}

pub struct ThemePalette {{
    pub bg_outer: Color32,
    pub faceplate: Color32,
    pub panel_border: Color32,
    pub accent: Color32,
    pub accent_soft: Color32,
    pub knob_body: Color32,
    pub knob_cap: Color32,
    pub text_main: Color32,
    pub text_muted: Color32,
    pub led_on: Color32,
}}

pub fn active_palette() -> ThemePalette {{
    // Theme preset: "{pal['title']}" (`{theme}`)
    ThemePalette {{
        bg_outer: {pal['bg_outer']},
        faceplate: {pal['faceplate']},
        panel_border: {pal['panel_border']},
        accent: {pal['accent']},
        accent_soft: {pal['accent_soft']},
        knob_body: {pal['knob_body']},
        knob_cap: {pal['knob_cap']},
        text_main: {pal['text_main']},
        text_muted: {pal['text_muted']},
        led_on: {pal['led_on']},
    }}
}}

/// Draws the entire plugin UI inside the `egui::Context`.
pub fn draw_faceplate(
    ctx: &egui::Context,
    setter: &ParamSetter,
    controls: &[UiControl<'_>],
    peak_l: &Arc<AtomicF32>,
    peak_r: &Arc<AtomicF32>,
) {{
    let pal = active_palette();
    let frame = egui::Frame::NONE.fill(pal.bg_outer).inner_margin(12.0);

    egui::CentralPanel::default().frame(frame).show(ctx, |ui| {{
        let panel_rect = ui.available_rect_before_wrap();
        let painter = ui.painter();

        // Main chassis faceplate + subtle outer bevel
        painter.rect(
            panel_rect,
            CornerRadius::same(10),
            pal.faceplate,
            Stroke::new(1.5_f32, pal.panel_border),
            egui::StrokeKind::Inside,
        );

        // Corner hardware mounting screws
        let inset = 14.0;
        for (cx, cy) in [
            (panel_rect.left() + inset, panel_rect.top() + inset),
            (panel_rect.right() - inset, panel_rect.top() + inset),
            (panel_rect.left() + inset, panel_rect.bottom() - inset),
            (panel_rect.right() - inset, panel_rect.bottom() - inset),
        ] {{
            let c = Pos2::new(cx, cy);
            painter.circle_filled(c, 5.0, pal.knob_body);
            painter.circle_stroke(c, 5.0, Stroke::new(1.0_f32, pal.panel_border));
            painter.line_segment(
                [Pos2::new(cx - 3.2, cy - 1.5), Pos2::new(cx + 3.2, cy + 1.5)],
                Stroke::new(1.2_f32, pal.panel_border),
            );
        }}

        // Top header bar
        let header_h = 54.0;
        let header_rect = Rect::from_min_max(
            Pos2::new(panel_rect.left() + 26.0, panel_rect.top() + 8.0),
            Pos2::new(panel_rect.right() - 26.0, panel_rect.top() + header_h),
        );
        // Glowing power LED
        let led_c = Pos2::new(header_rect.left() + 10.0, header_rect.center().y);
        painter.circle_filled(led_c, 7.5, pal.led_on.linear_multiply(0.28));
        painter.circle_filled(led_c, 4.2, pal.led_on);

        painter.text(
            Pos2::new(header_rect.left() + 26.0, header_rect.center().y - 7.0),
            Align2::LEFT_CENTER,
            "{_rust_escape(plugin_name)}",
            FontId::proportional(19.0),
            pal.text_main,
        );
        painter.text(
            Pos2::new(header_rect.left() + 26.0, header_rect.center().y + 10.0),
            Align2::LEFT_CENTER,
            "CLEAN-ROOM DSP  |  {_rust_escape(engine_label)}",
            FontId::monospace(10.0),
            pal.text_muted,
        );

        // Divider rule under header
        let div_y = panel_rect.top() + header_h + 4.0;
        painter.line_segment(
            [
                Pos2::new(panel_rect.left() + 22.0, div_y),
                Pos2::new(panel_rect.right() - 22.0, div_y),
            ],
            Stroke::new(1.0_f32, pal.accent_soft),
        );

        // Right-side stereo peak meter strip
        let meter_w = 56.0;
        let meter_rect = Rect::from_min_max(
            Pos2::new(panel_rect.right() - meter_w - 22.0, div_y + 14.0),
            Pos2::new(panel_rect.right() - 22.0, panel_rect.bottom() - 24.0),
        );
        let pl = peak_l.load(Ordering::Relaxed);
        let pr = peak_r.load(Ordering::Relaxed);
        draw_stereo_meter(painter, meter_rect, pl, pr, &pal);

        // Control knob grid area (left of stereo meter)
        let grid_rect = Rect::from_min_max(
            Pos2::new(panel_rect.left() + 24.0, div_y + 12.0),
            Pos2::new(meter_rect.left() - 16.0, panel_rect.bottom() - 20.0),
        );

        let n = controls.len().max(1);
        let cols = n.clamp(2, 4);
        let rows = n.div_ceil(cols);
        let cell_w = grid_rect.width() / (cols as f32);
        let cell_h = grid_rect.height() / (rows as f32);

        for (i, ctrl) in controls.iter().enumerate() {{
            let r = i / cols;
            let c = i % cols;
            let cell = Rect::from_min_size(
                Pos2::new(
                    grid_rect.left() + (c as f32) * cell_w,
                    grid_rect.top() + (r as f32) * cell_h,
                ),
                Vec2::new(cell_w, cell_h),
            );
            match *ctrl {{
                UiControl::Knob(param, meta) => draw_rotary_knob(ui, cell, param, meta, setter, &pal),
                UiControl::Toggle(param, meta) => draw_toggle_switch(ui, cell, param, meta, setter, &pal),
            }}
        }}
    }});

    // Smooth meter refresh while editor is open
    ctx.request_repaint_after(std::time::Duration::from_millis(33));
}}

/// Hardware-accurate 270-degree rotary knob (-135 deg .. +135 deg) with drag, fine Shift-drag,
/// scroll-wheel nudge, and double-click reset to captured default.
fn draw_rotary_knob(
    ui: &mut egui::Ui,
    cell: Rect,
    param: &FloatParam,
    meta: &ControlMeta,
    setter: &ParamSetter,
    pal: &ThemePalette,
) {{
    let radius = (cell.width().min(cell.height()) * 0.27).clamp(22.0, 38.0);
    let center = Pos2::new(cell.center().x, cell.center().y - 4.0);
    let hit_rect = Rect::from_center_size(center, Vec2::splat(radius * 2.4));
    let id = ui.make_persistent_id(meta.id);
    let resp = ui.interact(hit_rect, id, Sense::click_and_drag());

    let mut norm = param.modulated_normalized_value();
    if resp.drag_started() {{
        setter.begin_set_parameter(param);
    }}
    if resp.dragged() {{
        let fine = ui.input(|i| i.modifiers.shift);
        let sens = if fine {{ 0.0012 }} else {{ 0.0045 }};
        let delta = -resp.drag_delta().y * sens;
        norm = (param.unmodulated_normalized_value() + delta).clamp(0.0, 1.0);
        setter.set_parameter_normalized(param, norm);
    }}
    if resp.drag_stopped() {{
        setter.end_set_parameter(param);
    }}
    if resp.double_clicked() {{
        setter.begin_set_parameter(param);
        setter.set_parameter_normalized(param, param.default_normalized_value());
        setter.end_set_parameter(param);
        norm = param.default_normalized_value();
    }}
    if resp.hovered() {{
        let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll_y.abs() > 0.1 {{
            setter.begin_set_parameter(param);
            let next = (param.unmodulated_normalized_value() + scroll_y * 0.0008).clamp(0.0, 1.0);
            setter.set_parameter_normalized(param, next);
            setter.end_set_parameter(param);
            norm = next;
        }}
    }}

    let painter = ui.painter();

    // Label above knob
    painter.text(
        Pos2::new(center.x, center.y - radius - 16.0),
        Align2::CENTER_CENTER,
        meta.label.to_uppercase(),
        FontId::proportional(12.5),
        pal.text_main,
    );

    // 270-degree track & active value arc (7 o'clock = +135 deg math -> 5 o'clock = +405 deg)
    let start_ang = 0.75 * PI; // 7 o'clock in screen coords (+y down)
    let sweep = 1.5 * PI;      // 270 degrees clockwise
    let track_r = radius + 6.0;
    draw_arc(painter, center, track_r, start_ang, start_ang + sweep, Stroke::new(3.0_f32, pal.knob_body));
    draw_arc(
        painter,
        center,
        track_r,
        start_ang,
        start_ang + sweep * norm.clamp(0.0, 1.0),
        Stroke::new(3.2_f32, pal.accent),
    );

    // Knob skirt & metallic cap
    painter.circle_filled(center, radius, pal.knob_body);
    painter.circle_stroke(center, radius, Stroke::new(1.2_f32, pal.panel_border));
    painter.circle_filled(center, radius * 0.78, pal.knob_cap);

    // Pointer indicator line
    let ang = start_ang + sweep * norm.clamp(0.0, 1.0);
    let p_inner = Pos2::new(center.x + ang.cos() * (radius * 0.22), center.y + ang.sin() * (radius * 0.22));
    let p_outer = Pos2::new(center.x + ang.cos() * (radius * 0.86), center.y + ang.sin() * (radius * 0.86));
    painter.line_segment([p_inner, p_outer], Stroke::new(2.8_f32, pal.accent));

    // Formatted physical value pill below knob
    let disp_val = meta.display_min + norm * (meta.display_max - meta.display_min);
    let val_str = if (meta.display_max - meta.display_min).abs() >= 50.0 {{
        format!("{{disp_val:.0}} {{}}", meta.unit)
    }} else {{
        format!("{{disp_val:.2}} {{}}", meta.unit)
    }};
    let pill_rect = Rect::from_center_size(
        Pos2::new(center.x, center.y + radius + 18.0),
        Vec2::new(72.0, 18.0),
    );
    painter.rect_filled(pill_rect, CornerRadius::same(4), pal.knob_body);
    painter.text(
        pill_rect.center(),
        Align2::CENTER_CENTER,
        val_str,
        FontId::monospace(10.5),
        if meta.calibrated {{ pal.text_main }} else {{ pal.text_muted }},
    );
}}

/// Hardware metallic toggle switch with glowing LED indicator and click-to-flip interaction.
fn draw_toggle_switch(
    ui: &mut egui::Ui,
    cell: Rect,
    param: &BoolParam,
    meta: &ControlMeta,
    setter: &ParamSetter,
    pal: &ThemePalette,
) {{
    let center = Pos2::new(cell.center().x, cell.center().y - 4.0);
    let hit_rect = Rect::from_center_size(center, Vec2::new(64.0, 74.0));
    let id = ui.make_persistent_id(meta.id);
    let resp = ui.interact(hit_rect, id, Sense::click());

    let mut is_on = param.value();
    if resp.clicked() {{
        is_on = !is_on;
        setter.begin_set_parameter(param);
        setter.set_parameter(param, is_on);
        setter.end_set_parameter(param);
    }}

    let painter = ui.painter();

    // Label above switch
    painter.text(
        Pos2::new(center.x, center.y - 38.0),
        Align2::CENTER_CENTER,
        meta.label.to_uppercase(),
        FontId::proportional(12.0),
        pal.text_main,
    );

    // Status LED
    let led_pos = Pos2::new(center.x, center.y - 22.0);
    if is_on {{
        painter.circle_filled(led_pos, 6.5, pal.led_on.linear_multiply(0.32));
        painter.circle_filled(led_pos, 3.6, pal.led_on);
    }} else {{
        painter.circle_filled(led_pos, 3.6, pal.knob_body);
        painter.circle_stroke(led_pos, 3.6, Stroke::new(1.0_f32, pal.panel_border));
    }}

    // Switch hex bushing & metallic bat handle
    let bushing = Pos2::new(center.x, center.y + 4.0);
    painter.circle_filled(bushing, 13.0, pal.knob_body);
    painter.circle_stroke(bushing, 13.0, Stroke::new(1.4_f32, pal.panel_border));
    painter.circle_filled(bushing, 7.5, pal.knob_cap);

    let tip_y = if is_on {{ bushing.y - 16.0 }} else {{ bushing.y + 16.0 }};
    let tip = Pos2::new(bushing.x, tip_y);
    painter.line_segment([bushing, tip], Stroke::new(5.5_f32, pal.panel_border));
    painter.circle_filled(tip, 4.8, if is_on {{ pal.accent }} else {{ pal.knob_cap }});

    // ON / OFF status pill below switch
    let pill_rect = Rect::from_center_size(Pos2::new(center.x, center.y + 38.0), Vec2::new(56.0, 18.0));
    painter.rect_filled(pill_rect, CornerRadius::same(4), pal.knob_body);
    painter.text(
        pill_rect.center(),
        Align2::CENTER_CENTER,
        if is_on {{ "ON" }} else {{ "OFF" }},
        FontId::monospace(10.5),
        if is_on {{ pal.accent }} else {{ pal.text_muted }},
    );
}}

fn draw_arc(
    painter: &egui::Painter,
    center: Pos2,
    radius: f32,
    start_rad: f32,
    end_rad: f32,
    stroke: Stroke,
) {{
    let steps = 28usize;
    let span = end_rad - start_rad;
    if span.abs() < 1e-4 {{
        return;
    }}
    let mut pts = Vec::with_capacity(steps + 1);
    for i in 0..=steps {{
        let t = (i as f32) / (steps as f32);
        let a = start_rad + span * t;
        pts.push(Pos2::new(center.x + a.cos() * radius, center.y + a.sin() * radius));
    }}
    painter.add(Shape::line(pts, stroke));
}}

fn draw_stereo_meter(
    painter: &egui::Painter,
    rect: Rect,
    peak_l: f32,
    peak_r: f32,
    pal: &ThemePalette,
) {{
    painter.rect(
        rect,
        CornerRadius::same(6),
        pal.knob_body,
        Stroke::new(1.0_f32, pal.panel_border),
        egui::StrokeKind::Inside,
    );
    painter.text(
        Pos2::new(rect.center().x, rect.top() + 11.0),
        Align2::CENTER_CENTER,
        "OUT L/R",
        FontId::monospace(9.5),
        pal.text_muted,
    );

    let bar_top = rect.top() + 22.0;
    let bar_bot = rect.bottom() - 10.0;
    let bar_h = (bar_bot - bar_top).max(20.0);
    let bar_w = 13.0;
    let xs = [rect.center().x - bar_w - 3.0, rect.center().x + 3.0];
    let peaks = [peak_l, peak_r];

    let segments = 14usize;
    let seg_gap = 2.0;
    let seg_h = (bar_h - (segments as f32 - 1.0) * seg_gap) / (segments as f32);

    for (ch, &pk) in peaks.iter().enumerate() {{
        let db = 20.0 * pk.max(1.0e-5).log10();
        let level = ((db + 48.0) / 48.0).clamp(0.0, 1.0);
        let lit = (level * (segments as f32)).round() as usize;
        for s in 0..segments {{
            let frac = (s as f32) / ((segments - 1) as f32);
            let y1 = bar_bot - (s as f32) * (seg_h + seg_gap);
            let y0 = y1 - seg_h;
            let seg_rect = Rect::from_min_max(Pos2::new(xs[ch], y0), Pos2::new(xs[ch] + bar_w, y1));
            let base_col = if frac > 0.85 {{
                Color32::from_rgb(235, 68, 60)
            }} else if frac > 0.65 {{
                Color32::from_rgb(242, 190, 56)
            }} else {{
                Color32::from_rgb(76, 214, 128)
            }};
            let col = if s < lit {{ base_col }} else {{ pal.faceplate }};
            painter.rect_filled(seg_rect, CornerRadius::same(2), col);
        }}
    }}
}}
"""


def _render_lib_rs(manifest: dict[str, Any]) -> str:
    plugin_name = str(manifest["plugin_name"])
    slug = slugify_plugin_name(str(manifest.get("plugin_slug") or plugin_name))
    vendor = str(manifest.get("vendor") or "Clean-Room DSP User")
    engine = str(manifest["engine"])
    if engine not in _ENGINE_WRAPPER_META:
        raise ValueError(f"Unsupported engine {engine!r} for starter-plugin scaffold")
    eng_label, clap_feat, vst3_sub, is_instrument = _ENGINE_WRAPPER_META[engine]
    controls = manifest.get("controls", [])
    vst3_bytes = _fnv1a_16_bytes(slug)
    vst3_bytes_lit = ", ".join(f"0x{b:02X}" for b in vst3_bytes)
    clap_id = f"com.cleanroom-dsp.{slug.replace('_', '-')}"

    # Build Param struct fields (FloatParam for knobs, BoolParam for toggles), defaults & UI bindings
    param_fields: list[str] = []
    param_defaults: list[str] = []
    meta_entries: list[str] = []
    snap_reads: list[str] = []
    norm_reads: list[str] = []
    ui_control_items: list[str] = []

    for i, c in enumerate(controls):
        cid = str(c["id"])
        label = str(c.get("label") or cid.replace("_", " ").title())
        kind = str(c.get("kind") or "knob").lower()
        unit = str(c.get("unit") or ("%" if kind == "knob" else ""))
        d_min = float(c.get("display_min", 0.0))
        d_max = float(c.get("display_max", 100.0))
        d_norm = float(c.get("default_norm", 0.5))
        cal = "true" if bool(c.get("calibrated", True)) else "false"
        field = f"ctrl_{i}"

        meta_entries.append(
            f"""    ControlMeta {{
        id: "{_rust_escape(cid)}",
        label: "{_rust_escape(label)}",
        unit: "{_rust_escape(unit)}",
        display_min: {d_min:.4}_f32,
        display_max: {d_max:.4}_f32,
        calibrated: {cal},
    }},"""
        )

        if kind == "toggle":
            def_bool = "true" if d_norm >= 0.5 else "false"
            param_fields.append(f'    #[id = "{_rust_escape(cid)}"]\n    pub {field}: BoolParam,')
            param_defaults.append(
                f'            {field}: BoolParam::new("{_rust_escape(label)}", {def_bool}),'
            )
            snap_reads.append(f"            if params.{field}.value() {{ 1.0_f32 }} else {{ 0.0_f32 }},")
            norm_reads.append(f"            if self.params.{field}.value() {{ 1.0_f32 }} else {{ 0.0_f32 }},")
            ui_control_items.append(f"                UiControl::Toggle(&params.{field}, &CONTROL_METAS[{i}]),")
        else:
            param_fields.append(f'    #[id = "{_rust_escape(cid)}"]\n    pub {field}: FloatParam,')
            param_defaults.append(
                f"""            {field}: FloatParam::new(
                "{_rust_escape(label)}",
                {d_norm:.5}_f32,
                FloatRange::Linear {{ min: 0.0, max: 1.0 }},
            )
            .with_smoother(SmoothingStyle::Linear(15.0)),"""
            )
            snap_reads.append(f"            params.{field}.value(),")
            norm_reads.append(f"            self.params.{field}.smoothed.next(),")
            ui_control_items.append(f"                UiControl::Knob(&params.{field}, &CONTROL_METAS[{i}]),")

    n_ctrl = len(controls)
    fields_str = "\n".join(param_fields)
    defaults_str = "\n".join(param_defaults)
    metas_str = "\n".join(meta_entries)
    snaps_str = "\n".join(snap_reads)
    norms_str = "\n".join(norm_reads)
    ui_items_str = "\n".join(ui_control_items)

    if is_instrument:
        io_layouts = """    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[AudioIOLayout {
        main_input_channels: None,
        main_output_channels: NonZeroU32::new(2),
        ..AudioIOLayout::const_default()
    }];

    const MIDI_INPUT: MidiConfig = MidiConfig::Basic;"""
        process_body = f"""        let mut next_event = context.next_event();
        for (sample_id, mut channel_samples) in buffer.iter_samples().enumerate() {{
            while let Some(event) = next_event {{
                if event.timing() > sample_id as u32 {{
                    break;
                }}
                match event {{
                    NoteEvent::NoteOn {{ note, velocity, .. }} => {{
                        let vel_u7 = ((velocity * 127.0).round() as u8).clamp(1, 127);
                        self.engine.note_on(note, vel_u7);
                    }}
                    NoteEvent::NoteOff {{ note, .. }} | NoteEvent::Choke {{ note, .. }} => {{
                        self.engine.note_off(note);
                    }}
                    NoteEvent::MidiPitchBend {{ value, .. }} => {{
                        let v14 = (value.clamp(0.0, 1.0) * 16383.0).round() as u16;
                        self.engine.set_pitch_bend_14bit(v14, 2.0);
                    }}
                    _ => {{}}
                }}
                next_event = context.next_event();
            }}

            let norms: [f32; {n_ctrl}] = [
{norms_str}
            ];
            self.engine.apply_controls(&norms);

            let (out_l, out_r) = self.engine.process_sample(0.0, 0.0);
            let num_ch = channel_samples.len();
            if num_ch >= 2 {{
                *channel_samples.get_mut(0).unwrap() = out_l;
                *channel_samples.get_mut(1).unwrap() = out_r;
                blk_pk_l = blk_pk_l.max(out_l.abs());
                blk_pk_r = blk_pk_r.max(out_r.abs());
            }} else if num_ch == 1 {{
                let mono = 0.5 * (out_l + out_r);
                *channel_samples.get_mut(0).unwrap() = mono;
                blk_pk_l = blk_pk_l.max(mono.abs());
                blk_pk_r = blk_pk_r.max(mono.abs());
            }}
        }}"""
        clap_features = f"""        ClapFeature::Instrument,
        ClapFeature::Stereo,
        {clap_feat},"""
        vst3_subcats = f"""        Vst3SubCategory::Instrument,
        {vst3_sub},"""
        ctx_arg = "context: &mut impl ProcessContext<Self>,"
    else:
        io_layouts = """    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[
        AudioIOLayout {
            main_input_channels: NonZeroU32::new(2),
            main_output_channels: NonZeroU32::new(2),
            ..AudioIOLayout::const_default()
        },
        AudioIOLayout {
            main_input_channels: NonZeroU32::new(1),
            main_output_channels: NonZeroU32::new(2),
            names: PortNames {
                layout: Some("Mono -> Stereo"),
                ..PortNames::const_default()
            },
            ..AudioIOLayout::const_default()
        },
    ];

    const MIDI_INPUT: MidiConfig = MidiConfig::None;"""
        process_body = f"""        for mut channel_samples in buffer.iter_samples() {{
            let norms: [f32; {n_ctrl}] = [
{norms_str}
            ];
            self.engine.apply_controls(&norms);

            let num_ch = channel_samples.len();
            if num_ch >= 2 {{
                let in_l = *channel_samples.get_mut(0).unwrap();
                let in_r = *channel_samples.get_mut(1).unwrap();
                let (out_l, out_r) = self.engine.process_sample(in_l, in_r);
                *channel_samples.get_mut(0).unwrap() = out_l;
                *channel_samples.get_mut(1).unwrap() = out_r;
                blk_pk_l = blk_pk_l.max(out_l.abs());
                blk_pk_r = blk_pk_r.max(out_r.abs());
            }} else if num_ch == 1 {{
                let in_l = *channel_samples.get_mut(0).unwrap();
                let (out_l, out_r) = self.engine.process_sample(in_l, in_l);
                let mono = 0.5 * (out_l + out_r);
                *channel_samples.get_mut(0).unwrap() = mono;
                blk_pk_l = blk_pk_l.max(mono.abs());
                blk_pk_r = blk_pk_r.max(mono.abs());
            }}
        }}"""
        clap_features = f"""        ClapFeature::AudioEffect,
        ClapFeature::Stereo,
        {clap_feat},"""
        vst3_subcats = f"""        Vst3SubCategory::Fx,
        {vst3_sub},"""
        ctx_arg = "_context: &mut impl ProcessContext<Self>,"

    return f"""//! Clean-Room VST3 & CLAP Audio Plugin generated by `cleanroom-dsp-profiler` (`v2.5`).
//!
//! - Audio DSP core: `cleanroom-dsp` (`{eng_label}`, zero-allocation, zero-`libm`, `DenormalGuard`)
//! - Captured weights & knob LUTs: [`captured_weights::CapturedDspEngine`]
//! - Decoupled visual skin: `src/ui_theme.rs` (safe to customize freely!)

mod captured_weights;
#[cfg(feature = "gui")]
mod ui_theme;

use captured_weights::{{
    CapturedDspEngine, CAPTURED_PLUGIN_LATENCY_SAMPLES, CAPTURED_PLUGIN_TAIL_SECONDS,
}};
use cleanroom_dsp::simd_ops::DenormalGuard;
use nih_plug::prelude::*;
#[cfg(feature = "gui")]
use nih_plug_egui::{{create_egui_editor, EguiState}};
use std::sync::atomic::Ordering;
use std::sync::Arc;
#[cfg(feature = "gui")]
use ui_theme::{{draw_faceplate, ControlMeta, UiControl, WINDOW_HEIGHT, WINDOW_WIDTH}};

#[cfg(feature = "gui")]
const CONTROL_METAS: [ControlMeta; {n_ctrl}] = [
{metas_str}
];

#[derive(Params)]
struct CapturedPluginParams {{
    #[cfg(feature = "gui")]
    #[persist = "editor-state"]
    editor_state: Arc<EguiState>,

{fields_str}
}}

impl Default for CapturedPluginParams {{
    fn default() -> Self {{
        Self {{
            #[cfg(feature = "gui")]
            editor_state: EguiState::from_size(WINDOW_WIDTH, WINDOW_HEIGHT),
{defaults_str}
        }}
    }}
}}

pub struct CapturedPlugin {{
    params: Arc<CapturedPluginParams>,
    engine: CapturedDspEngine,
    sample_rate: f32,
    peak_l: Arc<AtomicF32>,
    peak_r: Arc<AtomicF32>,
}}

impl Default for CapturedPlugin {{
    fn default() -> Self {{
        let params = Arc::new(CapturedPluginParams::default());
        let mut engine = CapturedDspEngine::new(48_000.0);
        let init_norms = Self::snapshot_norms(&params);
        engine.apply_controls(&init_norms);
        Self {{
            params,
            engine,
            sample_rate: 48_000.0,
            peak_l: Arc::new(AtomicF32::new(0.0)),
            peak_r: Arc::new(AtomicF32::new(0.0)),
        }}
    }}
}}

impl CapturedPlugin {{
    fn snapshot_norms(params: &CapturedPluginParams) -> [f32; {n_ctrl}] {{
        [
{snaps_str}
        ]
    }}
}}

impl Plugin for CapturedPlugin {{
    const NAME: &'static str = "{_rust_escape(plugin_name)}";
    const VENDOR: &'static str = "{_rust_escape(vendor)}";
    const URL: &'static str = "https://github.com/colganr/cleanroom-dsp-profiler";
    const EMAIL: &'static str = "";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

{io_layouts}
    const SAMPLE_ACCURATE_AUTOMATION: bool = true;

    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {{
        self.params.clone()
    }}

    #[cfg(feature = "gui")]
    fn editor(&mut self, _async_executor: AsyncExecutor<Self>) -> Option<Box<dyn Editor>> {{
        let params = self.params.clone();
        let peak_l = self.peak_l.clone();
        let peak_r = self.peak_r.clone();
        create_egui_editor(
            self.params.editor_state.clone(),
            (),
            |_, _| {{}},
            move |ctx, setter, _state| {{
                let controls: [UiControl<'_>; {n_ctrl}] = [
{ui_items_str}
                ];
                draw_faceplate(ctx, setter, &controls, &peak_l, &peak_r);
            }},
        )
    }}

    fn initialize(
        &mut self,
        _audio_io_layout: &AudioIOLayout,
        buffer_config: &BufferConfig,
        context: &mut impl InitContext<Self>,
    ) -> bool {{
        self.sample_rate = buffer_config.sample_rate.max(8_000.0);
        self.engine = CapturedDspEngine::new(self.sample_rate);
        let init_norms = Self::snapshot_norms(&self.params);
        self.engine.apply_controls(&init_norms);
        context.set_latency_samples(CAPTURED_PLUGIN_LATENCY_SAMPLES);
        true
    }}

    fn reset(&mut self) {{
        self.engine.reset();
        self.peak_l.store(0.0, Ordering::Relaxed);
        self.peak_r.store(0.0, Ordering::Relaxed);
    }}

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        {ctx_arg}
    ) -> ProcessStatus {{
        let _denormal_guard = DenormalGuard::new();
        let mut blk_pk_l = 0.0_f32;
        let mut blk_pk_r = 0.0_f32;

{process_body}

        // Smooth decay peak meters for UI display
        let prev_l = self.peak_l.load(Ordering::Relaxed) * 0.86;
        let prev_r = self.peak_r.load(Ordering::Relaxed) * 0.86;
        self.peak_l.store(blk_pk_l.max(prev_l), Ordering::Relaxed);
        self.peak_r.store(blk_pk_r.max(prev_r), Ordering::Relaxed);

        if CAPTURED_PLUGIN_TAIL_SECONDS > 0.01 {{
            ProcessStatus::Tail((CAPTURED_PLUGIN_TAIL_SECONDS * self.sample_rate) as u32)
        }} else {{
            ProcessStatus::Normal
        }}
    }}
}}

impl ClapPlugin for CapturedPlugin {{
    const CLAP_ID: &'static str = "{clap_id}";
    const CLAP_DESCRIPTION: Option<&'static str> = Some("{_rust_escape(plugin_name)} (Clean-Room DSP)");
    const CLAP_MANUAL_URL: Option<&'static str> = Some(Self::URL);
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] = &[
{clap_features}
    ];
}}

impl Vst3Plugin for CapturedPlugin {{
    const VST3_CLASS_ID: [u8; 16] = [{vst3_bytes_lit}];
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] = &[
{vst3_subcats}
    ];
}}

nih_export_clap!(CapturedPlugin);
nih_export_vst3!(CapturedPlugin);
"""


def _render_plugin_readme(plugin_name: str, crate_name: str, theme: str, manifest: dict[str, Any]) -> str:
    ctrl_lines = "\n".join(
        f"- **`{c['label']}`** (`id = \"{c['id']}\"`, `{c.get('display_min', 0)}..{c.get('display_max', 100)} {c.get('unit', '')}`, "
        f"{'calibrated from live sweep' if c.get('calibrated', True) else 'physics default'})"
        for c in manifest.get("controls", [])
    )
    return f"""# {plugin_name} (Clean-Room VST3 & CLAP Plugin)

Generated by [`cleanroom-dsp-profiler`](https://github.com/colganr/cleanroom-dsp-profiler) from `capture_manifest.json`.

## Exposed Functional Controls
{ctrl_lines}

## Build Real VST3 & CLAP Bundles (macOS / Windows / Linux)

```bash
# Builds BOTH target/bundled/{crate_name}.clap AND target/bundled/{crate_name}.vst3
cargo xtask bundle {crate_name} --release
```

Then drop the `.clap` or `.vst3` bundle into your OS plugin folder (or inspect it headlessly with `cleanroom-profiler discover-clap --path target/bundled/{crate_name}.clap --probe-impulse`)!

## Customizing the Visual Look with an AI Coding Agent

Every visual element (theme `{theme}`, faceplate geometry, corner screws, power LED, 270-degree rotary knobs, and stereo peak meters) is isolated inside **`src/ui_theme.rs`**.

Give your AI coding agent a prompt like:
> *"Open `src/ui_theme.rs` and redesign this plugin into a 1970s brushed-aluminum studio rack plate reverb with warm amber VU meters and vintage bakelite knobs. Do not modify `src/captured_weights.rs` or `src/lib.rs`."*

Every knob remains 100% wired to the captured Pure-Rust DSP engine and DAW host automation.
"""


def scaffold_plugin_project(
    manifest_path: str | Path,
    out_dir: str | Path,
    theme: str = "vintage-rack",
    dsp_crate_path: str | Path | None = None,
    crate_name: str | None = None,
) -> dict[str, Path]:
    """
    Stamps out a complete, compilable VST3 + CLAP plugin crate from `capture_manifest.json`.
    Returns a dict of generated file paths.
    """
    if theme not in AVAILABLE_THEMES:
        raise ValueError(f"Unknown theme {theme!r}; choose from {AVAILABLE_THEMES}")

    mpath = Path(manifest_path).resolve()
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    errs = validate_capture_manifest(manifest)
    if errs:
        raise ValueError("Invalid capture_manifest.json:\n  - " + "\n  - ".join(errs))

    out = Path(out_dir).resolve()
    (out / "src").mkdir(parents=True, exist_ok=True)
    (out / "xtask" / "src").mkdir(parents=True, exist_ok=True)
    (out / ".cargo").mkdir(parents=True, exist_ok=True)

    slug = slugify_plugin_name(str(manifest.get("plugin_slug") or manifest["plugin_name"]))
    pkg_name = (crate_name or slug).replace("_", "-")

    # Resolve clean relative path to `dsp-core-rust` (falls back to absolute path across
    # distinct Windows drive mounts, e.g. repo on D:\ and output folder on C:\)
    if dsp_crate_path is None:
        repo_dsp = Path(__file__).resolve().parents[2] / "dsp-core-rust"
        try:
            rel_dsp = os.path.relpath(repo_dsp, out).replace("\\", "/")
        except ValueError:
            rel_dsp = str(repo_dsp.resolve()).replace("\\", "/")
    else:
        rel_dsp = str(dsp_crate_path).replace("\\", "/")

    # Copy manifest + regenerate interactive Rust weights module directly into `src/captured_weights.rs`
    manifest_copy = out / "capture_manifest.json"
    weights_rs = export_interactive_rust_weights(
        out / "src" / "captured_weights.rs",
        manifest,
        prefix="CAPTURED_PLUGIN",
    )
    manifest_copy.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    cargo_toml = out / "Cargo.toml"
    cargo_toml.write_text(_render_cargo_toml(pkg_name, rel_dsp), encoding="utf-8")

    xtask_toml = out / "xtask" / "Cargo.toml"
    xtask_toml.write_text(_render_xtask_cargo_toml(), encoding="utf-8")

    xtask_main = out / "xtask" / "src" / "main.rs"
    xtask_main.write_text(_render_xtask_main(), encoding="utf-8")

    cargo_cfg = out / ".cargo" / "config.toml"
    cargo_cfg.write_text(_render_cargo_config(), encoding="utf-8")

    engine_label = str(manifest["engine"]).replace("_", " ").upper()
    ui_rs = out / "src" / "ui_theme.rs"
    ui_rs.write_text(
        _render_ui_theme_rs(theme, str(manifest["plugin_name"]), engine_label, len(manifest["controls"])),
        encoding="utf-8",
    )

    lib_rs = out / "src" / "lib.rs"
    lib_rs.write_text(_render_lib_rs(manifest), encoding="utf-8")

    readme_md = out / "README.md"
    readme_md.write_text(
        _render_plugin_readme(str(manifest["plugin_name"]), pkg_name, theme, manifest),
        encoding="utf-8",
    )

    return {
        "out_dir": out,
        "cargo_toml": cargo_toml,
        "lib_rs": lib_rs,
        "ui_theme_rs": ui_rs,
        "weights_rs": weights_rs,
        "manifest": manifest_copy,
        "readme": readme_md,
    }
