//! Colour tokens and egui styling: a dark, dense tool shell around white paper.

use eframe::egui::epaint::text::{FontInsert, FontPriority, InsertFontFamily};
use eframe::egui::{self, Color32, CornerRadius, FontId, Stroke, TextStyle, vec2};

pub const BG: Color32 = Color32::from_rgb(0x0F, 0x17, 0x2A);
pub const PANEL: Color32 = Color32::from_rgb(0x1B, 0x23, 0x36);
pub const CONTROL: Color32 = Color32::from_rgb(0x27, 0x2F, 0x42);
pub const HOVER: Color32 = Color32::from_rgb(0x33, 0x41, 0x55);
pub const BORDER: Color32 = Color32::from_rgb(0x47, 0x55, 0x69);
pub const TEXT: Color32 = Color32::from_rgb(0xF8, 0xFA, 0xFC);
pub const MUTED: Color32 = Color32::from_rgb(0xA3, 0xB1, 0xC6);
pub const ACCENT: Color32 = Color32::from_rgb(0x22, 0xC5, 0x5E);
pub const ON_ACCENT: Color32 = BG;
pub const DANGER: Color32 = Color32::from_rgb(0xF8, 0x71, 0x71);

pub fn apply(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Dark);
    // For letters that the built-in fonts lack.
    let families = [egui::FontFamily::Proportional, egui::FontFamily::Monospace];
    ctx.add_font(FontInsert {
        name: "Noto Naskh Arabic".into(),
        data: egui::FontData::from_static(crate::font::NASKH_DATA),
        families: families.map(|family| InsertFontFamily { family, priority: FontPriority::Lowest }).into(),
    });
    ctx.all_styles_mut(|s| {
        for (style, size) in [
            (TextStyle::Small, 12.0),
            (TextStyle::Body, 14.0),
            (TextStyle::Button, 14.0),
            (TextStyle::Heading, 16.0),
        ] {
            s.text_styles.insert(style, FontId::proportional(size));
        }
        s.text_styles.insert(TextStyle::Monospace, FontId::monospace(13.0));
        s.spacing.item_spacing = vec2(8.0, 6.0);
        s.spacing.button_padding = vec2(10.0, 5.0);
        s.spacing.interact_size.y = 28.0;
        s.spacing.slider_width = 170.0;
        s.spacing.combo_width = 160.0;
        let v = &mut s.visuals;
        v.panel_fill = PANEL;
        v.window_fill = PANEL;
        v.window_stroke = Stroke::new(1.0, BORDER);
        v.extreme_bg_color = BG;
        v.faint_bg_color = CONTROL;
        v.error_fg_color = DANGER;
        v.hyperlink_color = ACCENT;
        v.selection.bg_fill = Color32::from_rgb(0x16, 0x65, 0x34);
        v.selection.stroke = Stroke::new(1.0, TEXT);
        v.slider_trailing_fill = true;
        let w = &mut v.widgets;
        for (state, fill, edge, text) in [
            (&mut w.noninteractive, PANEL, CONTROL, TEXT),
            (&mut w.inactive, CONTROL, BORDER, TEXT),
            (&mut w.hovered, HOVER, BORDER, TEXT),
            (&mut w.active, BORDER, ACCENT, TEXT),
            (&mut w.open, HOVER, BORDER, TEXT),
        ] {
            state.bg_fill = fill;
            state.weak_bg_fill = fill;
            state.bg_stroke = Stroke::new(1.0, edge);
            state.fg_stroke = Stroke::new(1.0, text);
            state.corner_radius = CornerRadius::same(6);
            // Never change size between states: neighbouring controls must not shift.
            state.expansion = 0.0;
        }
    });
}
