//! Decoupled Visual Faceplate & Custom Rotary Knob Renderer (`vintage-rack` theme).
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
use nih_plug_egui::egui::{
    self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Shape, Stroke, Vec2,
};
use std::f32::consts::PI;
use std::sync::atomic::Ordering;
use std::sync::Arc;

pub const WINDOW_WIDTH: u32 = 622;
pub const WINDOW_HEIGHT: u32 = 450;

pub struct ControlMeta {
    pub id: &'static str,
    pub label: &'static str,
    pub unit: &'static str,
    pub display_min: f32,
    pub display_max: f32,
    pub calibrated: bool,
}

#[allow(dead_code)]
pub enum UiControl<'a> {
    Knob(&'a FloatParam, &'a ControlMeta),
    Toggle(&'a BoolParam, &'a ControlMeta),
}

pub struct ThemePalette {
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
}

pub fn active_palette() -> ThemePalette {
    // Theme preset: "Vintage Brushed Rack" (`vintage-rack`)
    ThemePalette {
        bg_outer: Color32::from_rgb(28, 30, 34),
        faceplate: Color32::from_rgb(46, 50, 56),
        panel_border: Color32::from_rgb(92, 98, 108),
        accent: Color32::from_rgb(232, 168, 76),
        accent_soft: Color32::from_rgb(138, 98, 44),
        knob_body: Color32::from_rgb(26, 28, 32),
        knob_cap: Color32::from_rgb(66, 70, 78),
        text_main: Color32::from_rgb(236, 232, 224),
        text_muted: Color32::from_rgb(156, 162, 170),
        led_on: Color32::from_rgb(245, 130, 48),
    }
}

/// Draws the entire plugin UI inside the `egui::Context`.
pub fn draw_faceplate(
    ctx: &egui::Context,
    setter: &ParamSetter,
    controls: &[UiControl<'_>],
    peak_l: &Arc<AtomicF32>,
    peak_r: &Arc<AtomicF32>,
) {
    let pal = active_palette();
    let frame = egui::Frame::NONE.fill(pal.bg_outer).inner_margin(12.0);

    egui::CentralPanel::default().frame(frame).show(ctx, |ui| {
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
        ] {
            let c = Pos2::new(cx, cy);
            painter.circle_filled(c, 5.0, pal.knob_body);
            painter.circle_stroke(c, 5.0, Stroke::new(1.0_f32, pal.panel_border));
            painter.line_segment(
                [Pos2::new(cx - 3.2, cy - 1.5), Pos2::new(cx + 3.2, cy + 1.5)],
                Stroke::new(1.2_f32, pal.panel_border),
            );
        }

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
            "Cleanroom Starter Reverb",
            FontId::proportional(19.0),
            pal.text_main,
        );
        painter.text(
            Pos2::new(header_rect.left() + 26.0, header_rect.center().y + 10.0),
            Align2::LEFT_CENTER,
            "CLEAN-ROOM DSP  |  FDN REVERB",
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

        for (i, ctrl) in controls.iter().enumerate() {
            let r = i / cols;
            let c = i % cols;
            let cell = Rect::from_min_size(
                Pos2::new(
                    grid_rect.left() + (c as f32) * cell_w,
                    grid_rect.top() + (r as f32) * cell_h,
                ),
                Vec2::new(cell_w, cell_h),
            );
            match *ctrl {
                UiControl::Knob(param, meta) => draw_rotary_knob(ui, cell, param, meta, setter, &pal),
                UiControl::Toggle(param, meta) => draw_toggle_switch(ui, cell, param, meta, setter, &pal),
            }
        }
    });

    // Smooth meter refresh while editor is open
    ctx.request_repaint_after(std::time::Duration::from_millis(33));
}

/// Hardware-accurate 270-degree rotary knob (-135 deg .. +135 deg) with drag, fine Shift-drag,
/// scroll-wheel nudge, and double-click reset to captured default.
fn draw_rotary_knob(
    ui: &mut egui::Ui,
    cell: Rect,
    param: &FloatParam,
    meta: &ControlMeta,
    setter: &ParamSetter,
    pal: &ThemePalette,
) {
    let radius = (cell.width().min(cell.height()) * 0.27).clamp(22.0, 38.0);
    let center = Pos2::new(cell.center().x, cell.center().y - 4.0);
    let hit_rect = Rect::from_center_size(center, Vec2::splat(radius * 2.4));
    let id = ui.make_persistent_id(meta.id);
    let resp = ui.interact(hit_rect, id, Sense::click_and_drag());

    let mut norm = param.modulated_normalized_value();
    if resp.drag_started() {
        setter.begin_set_parameter(param);
    }
    if resp.dragged() {
        let fine = ui.input(|i| i.modifiers.shift);
        let sens = if fine { 0.0012 } else { 0.0045 };
        let delta = -resp.drag_delta().y * sens;
        norm = (param.unmodulated_normalized_value() + delta).clamp(0.0, 1.0);
        setter.set_parameter_normalized(param, norm);
    }
    if resp.drag_stopped() {
        setter.end_set_parameter(param);
    }
    if resp.double_clicked() {
        setter.begin_set_parameter(param);
        setter.set_parameter_normalized(param, param.default_normalized_value());
        setter.end_set_parameter(param);
        norm = param.default_normalized_value();
    }
    if resp.hovered() {
        let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll_y.abs() > 0.1 {
            setter.begin_set_parameter(param);
            let next = (param.unmodulated_normalized_value() + scroll_y * 0.0008).clamp(0.0, 1.0);
            setter.set_parameter_normalized(param, next);
            setter.end_set_parameter(param);
            norm = next;
        }
    }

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
    let val_str = if (meta.display_max - meta.display_min).abs() >= 50.0 {
        format!("{disp_val:.0} {}", meta.unit)
    } else {
        format!("{disp_val:.2} {}", meta.unit)
    };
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
        if meta.calibrated { pal.text_main } else { pal.text_muted },
    );
}

/// Hardware metallic toggle switch with glowing LED indicator and click-to-flip interaction.
fn draw_toggle_switch(
    ui: &mut egui::Ui,
    cell: Rect,
    param: &BoolParam,
    meta: &ControlMeta,
    setter: &ParamSetter,
    pal: &ThemePalette,
) {
    let center = Pos2::new(cell.center().x, cell.center().y - 4.0);
    let hit_rect = Rect::from_center_size(center, Vec2::new(64.0, 74.0));
    let id = ui.make_persistent_id(meta.id);
    let resp = ui.interact(hit_rect, id, Sense::click());

    let mut is_on = param.value();
    if resp.clicked() {
        is_on = !is_on;
        setter.begin_set_parameter(param);
        setter.set_parameter(param, is_on);
        setter.end_set_parameter(param);
    }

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
    if is_on {
        painter.circle_filled(led_pos, 6.5, pal.led_on.linear_multiply(0.32));
        painter.circle_filled(led_pos, 3.6, pal.led_on);
    } else {
        painter.circle_filled(led_pos, 3.6, pal.knob_body);
        painter.circle_stroke(led_pos, 3.6, Stroke::new(1.0_f32, pal.panel_border));
    }

    // Switch hex bushing & metallic bat handle
    let bushing = Pos2::new(center.x, center.y + 4.0);
    painter.circle_filled(bushing, 13.0, pal.knob_body);
    painter.circle_stroke(bushing, 13.0, Stroke::new(1.4_f32, pal.panel_border));
    painter.circle_filled(bushing, 7.5, pal.knob_cap);

    let tip_y = if is_on { bushing.y - 16.0 } else { bushing.y + 16.0 };
    let tip = Pos2::new(bushing.x, tip_y);
    painter.line_segment([bushing, tip], Stroke::new(5.5_f32, pal.panel_border));
    painter.circle_filled(tip, 4.8, if is_on { pal.accent } else { pal.knob_cap });

    // ON / OFF status pill below switch
    let pill_rect = Rect::from_center_size(Pos2::new(center.x, center.y + 38.0), Vec2::new(56.0, 18.0));
    painter.rect_filled(pill_rect, CornerRadius::same(4), pal.knob_body);
    painter.text(
        pill_rect.center(),
        Align2::CENTER_CENTER,
        if is_on { "ON" } else { "OFF" },
        FontId::monospace(10.5),
        if is_on { pal.accent } else { pal.text_muted },
    );
}

fn draw_arc(
    painter: &egui::Painter,
    center: Pos2,
    radius: f32,
    start_rad: f32,
    end_rad: f32,
    stroke: Stroke,
) {
    let steps = 28usize;
    let span = end_rad - start_rad;
    if span.abs() < 1e-4 {
        return;
    }
    let mut pts = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = (i as f32) / (steps as f32);
        let a = start_rad + span * t;
        pts.push(Pos2::new(center.x + a.cos() * radius, center.y + a.sin() * radius));
    }
    painter.add(Shape::line(pts, stroke));
}

fn draw_stereo_meter(
    painter: &egui::Painter,
    rect: Rect,
    peak_l: f32,
    peak_r: f32,
    pal: &ThemePalette,
) {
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

    for (ch, &pk) in peaks.iter().enumerate() {
        let db = 20.0 * pk.max(1.0e-5).log10();
        let level = ((db + 48.0) / 48.0).clamp(0.0, 1.0);
        let lit = (level * (segments as f32)).round() as usize;
        for s in 0..segments {
            let frac = (s as f32) / ((segments - 1) as f32);
            let y1 = bar_bot - (s as f32) * (seg_h + seg_gap);
            let y0 = y1 - seg_h;
            let seg_rect = Rect::from_min_max(Pos2::new(xs[ch], y0), Pos2::new(xs[ch] + bar_w, y1));
            let base_col = if frac > 0.85 {
                Color32::from_rgb(235, 68, 60)
            } else if frac > 0.65 {
                Color32::from_rgb(242, 190, 56)
            } else {
                Color32::from_rgb(76, 214, 128)
            };
            let col = if s < lit { base_col } else { pal.faceplate };
            painter.rect_filled(seg_rect, CornerRadius::same(2), col);
        }
    }
}
