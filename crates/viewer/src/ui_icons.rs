use eframe::egui::{self, Color32, Pos2, Rect, Response, Sense, Shape, Stroke, Ui, Vec2};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum IconKind {
    Play,
    Pause,
    Rematch,
    Finish,
    SpeakerOn,
    SpeakerOff,
    Back,
    Trophy,
    Dice,
    Orbit,
    Refresh,
    Swords,
}

pub fn draw_icon(painter: &egui::Painter, center: Pos2, r: f32, kind: IconKind, color: Color32) {
    let stroke = Stroke::new((r * 0.21).clamp(1.6, 2.6), color);
    match kind {
        IconKind::Play => {
            let pts = vec![
                Pos2::new(center.x - r * 0.42, center.y - r * 0.62),
                Pos2::new(center.x + r * 0.68, center.y),
                Pos2::new(center.x - r * 0.42, center.y + r * 0.62),
            ];
            painter.add(Shape::convex_polygon(pts, color, Stroke::NONE));
        }
        IconKind::Pause => {
            let bw = r * 0.30;
            let bh = r * 1.16;
            let gap = r * 0.22;
            painter.rect_filled(
                Rect::from_center_size(Pos2::new(center.x - gap - bw * 0.5, center.y), Vec2::new(bw, bh)),
                2.0,
                color,
            );
            painter.rect_filled(
                Rect::from_center_size(Pos2::new(center.x + gap + bw * 0.5, center.y), Vec2::new(bw, bh)),
                2.0,
                color,
            );
        }
        IconKind::Finish => {
            // Double fast-forward triangles + end bar
            let t1 = vec![
                Pos2::new(center.x - r * 0.72, center.y - r * 0.52),
                Pos2::new(center.x - r * 0.04, center.y),
                Pos2::new(center.x - r * 0.72, center.y + r * 0.52),
            ];
            let t2 = vec![
                Pos2::new(center.x - r * 0.02, center.y - r * 0.52),
                Pos2::new(center.x + r * 0.66, center.y),
                Pos2::new(center.x - r * 0.02, center.y + r * 0.52),
            ];
            painter.add(Shape::convex_polygon(t1, color, Stroke::NONE));
            painter.add(Shape::convex_polygon(t2, color, Stroke::NONE));
            painter.rect_filled(
                Rect::from_center_size(Pos2::new(center.x + r * 0.76, center.y), Vec2::new(r * 0.20, r * 1.02)),
                1.0,
                color,
            );
        }
        IconKind::Rematch => {
            // Clean 280-degree circular arrow
            let segs = 18;
            let a0 = -0.35f32;
            let a1 = std::f32::consts::TAU - 1.15;
            let rr = r * 0.68;
            let mut pts = Vec::with_capacity(segs + 1);
            for i in 0..=segs {
                let a = a0 + (a1 - a0) * (i as f32 / segs as f32);
                pts.push(Pos2::new(center.x + a.cos() * rr, center.y + a.sin() * rr));
            }
            painter.add(Shape::line(pts, stroke));
            let tip = Pos2::new(center.x + a0.cos() * rr, center.y + a0.sin() * rr);
            painter.line_segment([tip, tip + Vec2::new(-r * 0.36, -r * 0.08)], stroke);
            painter.line_segment([tip, tip + Vec2::new(-r * 0.04, -r * 0.38)], stroke);
        }
        IconKind::Refresh => {
            draw_icon(painter, center, r, IconKind::Rematch, color);
        }
        IconKind::SpeakerOn => {
            let body = vec![
                Pos2::new(center.x - r * 0.70, center.y - r * 0.28),
                Pos2::new(center.x - r * 0.32, center.y - r * 0.28),
                Pos2::new(center.x + r * 0.10, center.y - r * 0.64),
                Pos2::new(center.x + r * 0.10, center.y + r * 0.64),
                Pos2::new(center.x - r * 0.32, center.y + r * 0.28),
                Pos2::new(center.x - r * 0.70, center.y + r * 0.28),
            ];
            painter.add(Shape::convex_polygon(body, color, Stroke::NONE));
            for &rad in &[r * 0.42, r * 0.70] {
                let mut arc = Vec::with_capacity(9);
                for i in 0..=8 {
                    let a = -0.75 + 1.50 * (i as f32 / 8.0);
                    arc.push(Pos2::new(
                        center.x + r * 0.12 + a.cos() * rad,
                        center.y + a.sin() * rad,
                    ));
                }
                painter.add(Shape::line(arc, Stroke::new(1.7, color)));
            }
        }
        IconKind::SpeakerOff => {
            let body = vec![
                Pos2::new(center.x - r * 0.70, center.y - r * 0.28),
                Pos2::new(center.x - r * 0.32, center.y - r * 0.28),
                Pos2::new(center.x + r * 0.10, center.y - r * 0.64),
                Pos2::new(center.x + r * 0.10, center.y + r * 0.64),
                Pos2::new(center.x - r * 0.32, center.y + r * 0.28),
                Pos2::new(center.x - r * 0.70, center.y + r * 0.28),
            ];
            painter.add(Shape::convex_polygon(body, color, Stroke::NONE));
            let s = Stroke::new(1.9, color);
            painter.line_segment(
                [Pos2::new(center.x + r * 0.30, center.y - r * 0.32), Pos2::new(center.x + r * 0.78, center.y + r * 0.32)],
                s,
            );
            painter.line_segment(
                [Pos2::new(center.x + r * 0.78, center.y - r * 0.32), Pos2::new(center.x + r * 0.30, center.y + r * 0.32)],
                s,
            );
        }
        IconKind::Back => {
            painter.line_segment(
                [Pos2::new(center.x + r * 0.60, center.y), Pos2::new(center.x - r * 0.56, center.y)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(center.x - r * 0.56, center.y), Pos2::new(center.x - r * 0.04, center.y - r * 0.52)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(center.x - r * 0.56, center.y), Pos2::new(center.x - r * 0.04, center.y + r * 0.52)],
                stroke,
            );
        }
        IconKind::Trophy => {
            let cup = Rect::from_min_max(
                Pos2::new(center.x - r * 0.48, center.y - r * 0.64),
                Pos2::new(center.x + r * 0.48, center.y + r * 0.08),
            );
            painter.rect_stroke(cup, 3.0, stroke, egui::StrokeKind::Middle);
            painter.line_segment(
                [Pos2::new(center.x, center.y + r * 0.08), Pos2::new(center.x, center.y + r * 0.54)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(center.x - r * 0.42, center.y + r * 0.58), Pos2::new(center.x + r * 0.42, center.y + r * 0.58)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(center.x - r * 0.48, center.y - r * 0.42), Pos2::new(center.x - r * 0.72, center.y - r * 0.24)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(center.x + r * 0.48, center.y - r * 0.42), Pos2::new(center.x + r * 0.72, center.y - r * 0.24)],
                stroke,
            );
        }
        IconKind::Dice => {
            let box_r = Rect::from_center_size(center, Vec2::splat(r * 1.36));
            painter.rect_stroke(box_r, 3.0, stroke, egui::StrokeKind::Middle);
            let d = r * 0.32;
            let pr = (r * 0.14).max(1.4);
            for off in [(-d, -d), (d, d), (0.0, 0.0), (-d, d), (d, -d)] {
                painter.circle_filled(Pos2::new(center.x + off.0, center.y + off.1), pr, color);
            }
        }
        IconKind::Orbit => {
            painter.circle_stroke(center, r * 0.66, stroke);
            painter.circle_filled(Pos2::new(center.x + r * 0.66, center.y), r * 0.18, color);
        }
        IconKind::Swords => {
            painter.line_segment(
                [Pos2::new(center.x - r * 0.58, center.y + r * 0.58), Pos2::new(center.x + r * 0.58, center.y - r * 0.58)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(center.x + r * 0.58, center.y + r * 0.58), Pos2::new(center.x - r * 0.58, center.y - r * 0.58)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(center.x - r * 0.58, center.y + r * 0.22), Pos2::new(center.x - r * 0.22, center.y + r * 0.58)],
                stroke,
            );
            painter.line_segment(
                [Pos2::new(center.x + r * 0.58, center.y + r * 0.22), Pos2::new(center.x + r * 0.22, center.y + r * 0.58)],
                stroke,
            );
        }
    }
}

pub fn circle_icon_button(
    ui: &mut Ui,
    diameter: f32,
    icon: IconKind,
    fill: Color32,
    hover_fill: Color32,
    icon_color: Color32,
    border: Option<Color32>,
    enabled: bool,
    tooltip: &str,
) -> Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(diameter), Sense::click());
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let c = rect.center();
        let rad = diameter * 0.5;
        let bg = if !enabled {
            Color32::from_rgba_unmultiplied(24, 28, 36, 150)
        } else if resp.is_pointer_button_down_on() {
            hover_fill
        } else if resp.hovered() {
            hover_fill
        } else {
            fill
        };
        p.circle_filled(c + Vec2::new(0.0, 2.5), rad, Color32::from_black_alpha(105));
        p.circle_filled(c, rad, bg);
        if let Some(bc) = border {
            p.circle_stroke(c, rad - 0.5, Stroke::new(1.0, bc));
        }
        let ic = if enabled {
            icon_color
        } else {
            Color32::from_rgb(92, 98, 112)
        };
        draw_icon(p, c, rad * 0.46, icon, ic);
    }
    let resp = resp.on_hover_text(tooltip);
    if !enabled {
        return resp;
    }
    resp
}

pub fn draw_fighter_emblem(
    painter: &egui::Painter,
    center: Pos2,
    r: f32,
    fighter_id: &str,
    color: Color32,
) {
    let s = Stroke::new(1.7, color);
    match fighter_id {
        "wooden_table" | "picnic_table" => {
            painter.line_segment([Pos2::new(center.x - r, center.y - r * 0.25), Pos2::new(center.x + r, center.y - r * 0.25)], Stroke::new(2.4, color));
            painter.line_segment([Pos2::new(center.x - r * 0.72, center.y - r * 0.25), Pos2::new(center.x - r * 0.72, center.y + r * 0.65)], s);
            painter.line_segment([Pos2::new(center.x + r * 0.72, center.y - r * 0.25), Pos2::new(center.x + r * 0.72, center.y + r * 0.65)], s);
        }
        "monobloc_chair" | "barber_chair" => {
            painter.line_segment([Pos2::new(center.x - r * 0.55, center.y - r * 0.75), Pos2::new(center.x - r * 0.55, center.y + r * 0.68)], s);
            painter.line_segment([Pos2::new(center.x - r * 0.55, center.y + r * 0.05), Pos2::new(center.x + r * 0.58, center.y + r * 0.05)], Stroke::new(2.2, color));
            painter.line_segment([Pos2::new(center.x + r * 0.55, center.y + r * 0.05), Pos2::new(center.x + r * 0.55, center.y + r * 0.68)], s);
        }
        "rocking_chair" => {
            painter.line_segment([Pos2::new(center.x - r * 0.5, center.y - r * 0.72), Pos2::new(center.x - r * 0.35, center.y + r * 0.42)], s);
            painter.line_segment([Pos2::new(center.x - r * 0.42, center.y + r * 0.02), Pos2::new(center.x + r * 0.48, center.y + r * 0.02)], s);
            let mut arc = Vec::with_capacity(9);
            for i in 0..=8 {
                let t = (i as f32 / 8.0) * 2.0 - 1.0;
                arc.push(Pos2::new(center.x + t * r * 0.85, center.y + r * 0.68 - (1.0 - t * t) * r * 0.24));
            }
            painter.add(Shape::line(arc, Stroke::new(2.0, color)));
        }
        "velvet_sofa" | "tufted_ottoman" => {
            let rect = Rect::from_center_size(Pos2::new(center.x, center.y + r * 0.10), Vec2::new(r * 1.75, r * 0.78));
            painter.rect_stroke(rect, 4.0, s, egui::StrokeKind::Middle);
            painter.line_segment([Pos2::new(center.x - r * 0.65, center.y - r * 0.30), Pos2::new(center.x + r * 0.65, center.y - r * 0.30)], Stroke::new(2.0, color));
        }
        "bar_stool" => {
            painter.line_segment([Pos2::new(center.x - r * 0.58, center.y - r * 0.48), Pos2::new(center.x + r * 0.58, center.y - r * 0.48)], Stroke::new(2.4, color));
            painter.line_segment([Pos2::new(center.x - r * 0.35, center.y - r * 0.48), Pos2::new(center.x - r * 0.58, center.y + r * 0.70)], s);
            painter.line_segment([Pos2::new(center.x + r * 0.35, center.y - r * 0.48), Pos2::new(center.x + r * 0.58, center.y + r * 0.70)], s);
            painter.line_segment([Pos2::new(center.x - r * 0.46, center.y + r * 0.22), Pos2::new(center.x + r * 0.46, center.y + r * 0.22)], s);
        }
        "drawer_cabinet" | "gothic_commode" | "tool_cart" => {
            let rect = Rect::from_center_size(center, Vec2::new(r * 1.35, r * 1.45));
            painter.rect_stroke(rect, 2.0, s, egui::StrokeKind::Middle);
            painter.line_segment([Pos2::new(rect.min.x, center.y - r * 0.24), Pos2::new(rect.max.x, center.y - r * 0.24)], s);
            painter.line_segment([Pos2::new(rect.min.x, center.y + r * 0.24), Pos2::new(rect.max.x, center.y + r * 0.24)], s);
        }
        "office_desk" | "school_desk" => {
            painter.line_segment([Pos2::new(center.x - r, center.y - r * 0.38), Pos2::new(center.x + r, center.y - r * 0.38)], Stroke::new(2.2, color));
            painter.line_segment([Pos2::new(center.x - r * 0.80, center.y - r * 0.38), Pos2::new(center.x - r * 0.80, center.y + r * 0.66)], s);
            let ped = Rect::from_min_max(Pos2::new(center.x + r * 0.16, center.y - r * 0.38), Pos2::new(center.x + r * 0.84, center.y + r * 0.66));
            painter.rect_stroke(ped, 1.5, s, egui::StrokeKind::Middle);
        }
        _ => {
            // Cabinets (vintage_cabinet, gothic_cabinet)
            let rect = Rect::from_center_size(center, Vec2::new(r * 1.25, r * 1.55));
            painter.rect_stroke(rect, 2.0, s, egui::StrokeKind::Middle);
            painter.line_segment([Pos2::new(center.x, rect.min.y), Pos2::new(center.x, rect.max.y)], s);
            painter.line_segment([Pos2::new(rect.min.x, center.y + r * 0.10), Pos2::new(rect.max.x, center.y + r * 0.10)], s);
        }
    }
}
