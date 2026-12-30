//! V3 Connect screen (`Page::Connect`): live 3-node routing circuit, OpenCode, Local API, GPU VPN, and machine summary.
use crate::icon::{Icon, icon};
use crate::parts::{Look, button, copy_button, icon_button, link, said, scroll_area, switch};
use crate::shell::{Page, Root, Tab};
use crate::theme::*;
use gpui::{
    AnyElement, Bounds, Context, Div, InteractiveElement, IntoElement, ParentElement, PathBuilder, Pixels, Point, Role,
    SharedString, StatefulInteractiveElement, Styled, Window, canvas, div, fill, point, prelude::FluentBuilder, px, size,
};
use icepick_view::{CircuitNode, CircuitState, ConnectView, MachineView, Tone};

pub fn header_right(v: &ConnectView) -> AnyElement {
    super::dashboard::status_pill((v.badge, v.badge_tone)).into_any_element()
}

pub fn page(v: &ConnectView, root: &Root, window: &Window, cx: &mut Context<Root>) -> AnyElement {
    let narrow = window.viewport_size().width < SIDEBAR_COLLAPSE_AT;
    let content = div()
        .min_h_full()
        .flex()
        .flex_col()
        .gap(if narrow { px(12.0) } else { px(16.0) })
        .child(circuit_card(v, window.viewport_size().height <= px(600.0)))
        .child(connections_card(v, root, narrow, cx))
        .children(v.machine.as_ref().map(|m| machine_strip(m, narrow)));
    div()
        .flex()
        .flex_col()
        .flex_1()
        .min_h_0()
        .child(scroll_area("connect-scroll", content))
        .into_any_element()
}

/* ---------- 3-Node Live Routing Circuit Card ---------- */

fn circuit_card(v: &ConnectView, compact: bool) -> gpui::Stateful<Div> {
    let state = v.circuit;
    let schematic = canvas(|_, _, _| (), move |bounds, _, window, _| paint_circuit(bounds, state, window))
        .flex_1()
        .w_full()
        .min_h(if compact { px(116.0) } else { px(138.0) });

    let labels = div()
        .grid()
        .grid_cols(3)
        .flex_none()
        .px(px(16.0))
        .pb(px(14.0))
        .child(node_label("node-gpu", &v.gpu_node, true))
        .child(node_label("node-tunnel", &v.tunnel_node, false))
        .child(node_label("node-workstation", &v.workstation_node, false));

    div()
        .id("connect-circuit")
        .role(Role::Image)
        .aria_label(format!(
            "Connection route: {} ({}), {} ({}), {} ({})",
            v.gpu_node.title,
            v.gpu_node.detail,
            v.tunnel_node.title,
            v.tunnel_node.detail,
            v.workstation_node.title,
            v.workstation_node.detail
        ))
        .flex()
        .flex_col()
        .flex_1()
        .min_h(if compact { px(174.0) } else { px(195.0) })
        .rounded(px(13.0))
        .border_1()
        .border_color(LINE)
        .bg(hex(0x070b16))
        .overflow_hidden()
        .child(schematic)
        .child(labels)
}

fn node_label(id: &'static str, n: &CircuitNode, prefer_prism: bool) -> Div {
    let tint = if prefer_prism && n.tone == Tone::Ice {
        PRISM
    } else {
        color(n.tone)
    };
    div()
        .flex()
        .flex_col()
        .items_center()
        .gap(px(3.0))
        .min_w_0()
        .child(
            div()
                .flex()
                .items_center()
                .justify_center()
                .gap(px(6.0))
                .child(div().flex_none().size(px(6.5)).rounded_full().bg(tint))
                .child(
                    div()
                        .medium()
                        .text_size(px(12.5))
                        .line_height(px(17.0))
                        .text_color(PAPER)
                        .one_line()
                        .child(said(id, n.title.clone())),
                ),
        )
        .child(
            div()
                .mono()
                .text_size(px(11.0))
                .line_height(px(15.0))
                .text_color(tint)
                .one_line()
                .child(SharedString::from(n.detail.clone())),
        )
}

fn stroke_poly(pts: &[Point<Pixels>], width: f32, color: gpui::Rgba, closed: bool, window: &mut Window) {
    let mut path = PathBuilder::stroke(px(width));
    path.add_polygon(pts, closed);
    if let Ok(path) = path.build() {
        window.paint_path(path, color);
    }
}

fn fill_poly(pts: &[Point<Pixels>], color: gpui::Rgba, window: &mut Window) {
    let mut path = PathBuilder::fill();
    path.add_polygon(pts, true);
    if let Ok(path) = path.build() {
        window.paint_path(path, color);
    }
}

fn circle_pts(center: Point<Pixels>, rx: f32, ry: f32, steps: usize) -> Vec<Point<Pixels>> {
    (0..steps)
        .map(|i| {
            let a = std::f32::consts::TAU * i as f32 / steps as f32;
            point(center.x + px(rx * a.cos()), center.y + px(ry * a.sin()))
        })
        .collect()
}

fn paint_circuit(bounds: Bounds<Pixels>, state: CircuitState, window: &mut Window) {
    let w = f32::from(bounds.size.width);
    let h = f32::from(bounds.size.height);
    if w < 120.0 || h < 60.0 {
        return;
    }
    let ox = f32::from(bounds.origin.x);
    let oy = f32::from(bounds.origin.y);
    let pt = |x: f32, y: f32| point(px(ox + x), px(oy + y));

    let cy = h * 0.54;
    let gpu_x = w * 0.19;
    let mid_x = w * 0.50;
    let lap_x = w * 0.81;
    let live = matches!(state, CircuitState::Ssh | CircuitState::Vpn);
    let vpn = state == CircuitState::Vpn;
    let pending = matches!(state, CircuitState::Starting | CircuitState::Stopping);
    let lost = state == CircuitState::Lost;
    let standby = state == CircuitState::Off;

    let left_col = match state {
        CircuitState::Off => EDGE.alpha(0.55),
        CircuitState::Starting | CircuitState::Stopping => AMBER,
        CircuitState::Ssh | CircuitState::Vpn => PRISM,
        CircuitState::Lost => RED,
    };
    let mid_col = match state {
        CircuitState::Off => EDGE.alpha(0.5),
        CircuitState::Starting | CircuitState::Stopping => AMBER,
        CircuitState::Ssh => PRISM,
        CircuitState::Vpn => ICE,
        CircuitState::Lost => RED,
    };
    let right_col = match state {
        CircuitState::Off => EDGE.alpha(0.55),
        CircuitState::Starting | CircuitState::Stopping => AMBER.alpha(0.75),
        CircuitState::Ssh | CircuitState::Vpn | CircuitState::Lost => ICE,
    };

    // Subtle architectural background circuit traces.
    let trace_l = PRISM.alpha(if standby { 0.14 } else { 0.28 });
    let trace_r = ICE.alpha(if standby { 0.14 } else { 0.28 });
    stroke_poly(
        &[
            pt(0.0, cy + 20.0),
            pt(w * 0.08, cy + 20.0),
            pt(w * 0.11, cy + 44.0),
            pt(w * 0.27, cy + 44.0),
            pt(w * 0.30, cy + 24.0),
            pt(w * 0.39, cy + 24.0),
        ],
        1.0,
        trace_l,
        false,
        window,
    );
    stroke_poly(
        &[
            pt(w, cy + 20.0),
            pt(w * 0.92, cy + 20.0),
            pt(w * 0.89, cy + 44.0),
            pt(w * 0.73, cy + 44.0),
            pt(w * 0.70, cy + 24.0),
            pt(w * 0.61, cy + 24.0),
        ],
        1.0,
        trace_r,
        false,
        window,
    );
    stroke_poly(
        &[
            pt(w * 0.24, cy - 26.0),
            pt(w * 0.29, cy - 46.0),
            pt(w * 0.39, cy - 46.0),
            pt(w * 0.42, cy - 32.0),
        ],
        1.0,
        trace_l,
        false,
        window,
    );
    stroke_poly(
        &[
            pt(w * 0.76, cy - 26.0),
            pt(w * 0.71, cy - 46.0),
            pt(w * 0.61, cy - 46.0),
            pt(w * 0.58, cy - 32.0),
        ],
        1.0,
        trace_r,
        false,
        window,
    );

    // Subtle soft node auras when active.
    if !standby {
        let mut glow = |cx: f32, col: gpui::Rgba, r: f32| {
            fill_poly(&circle_pts(pt(cx, cy), r * 1.45, r * 0.72, 28), col.alpha(0.08), window);
            fill_poly(&circle_pts(pt(cx, cy), r * 0.9, r * 0.48, 24), col.alpha(0.11), window);
        };
        glow(gpu_x, left_col, 48.0);
        glow(mid_x, mid_col, if vpn { 54.0 } else { 42.0 });
        glow(lap_x, right_col, 46.0);
    }

    // Connecting bus rails & stepped lanes.
    let bus_l_start = gpu_x + 48.0;
    let bus_l_end = mid_x - 38.0;
    let bus_r_start = mid_x + 38.0;
    let bus_r_end = lap_x - 48.0;

    let rail_l = if lost {
        RED.alpha(0.45)
    } else {
        left_col.alpha(if standby { 0.35 } else { 0.8 })
    };
    let rail_r = if lost {
        RED.alpha(0.45)
    } else {
        right_col.alpha(if standby { 0.35 } else { 0.8 })
    };

    // Main horizontal conduits.
    if lost {
        // Dashed broken links.
        let mut x = bus_l_start;
        while x + 8.0 < bus_l_end {
            stroke_poly(&[pt(x, cy), pt(x + 6.0, cy)], 1.6, RED.alpha(0.65), false, window);
            x += 14.0;
        }
        let mut x = bus_r_start;
        while x + 8.0 < bus_r_end {
            stroke_poly(&[pt(x, cy), pt(x + 6.0, cy)], 1.6, RED.alpha(0.65), false, window);
            x += 14.0;
        }
    } else {
        stroke_poly(&[pt(bus_l_start, cy), pt(bus_l_end, cy)], 1.7, rail_l, false, window);
        stroke_poly(&[pt(bus_r_start, cy), pt(bus_r_end, cy)], 1.7, rail_r, false, window);
        // Stepped upper & lower telemetry lanes.
        let step_l = bus_l_start + (bus_l_end - bus_l_start) * 0.35;
        let step_r = bus_r_start + (bus_r_end - bus_r_start) * 0.65;
        stroke_poly(
            &[
                pt(bus_l_start, cy),
                pt(step_l - 12.0, cy),
                pt(step_l, cy - 11.0),
                pt(bus_l_end - 12.0, cy - 11.0),
                pt(bus_l_end, cy),
            ],
            1.0,
            rail_l.alpha(0.55),
            false,
            window,
        );
        stroke_poly(
            &[
                pt(bus_r_start, cy),
                pt(bus_r_start + 12.0, cy + 11.0),
                pt(step_r, cy + 11.0),
                pt(step_r + 12.0, cy),
                pt(bus_r_end, cy),
            ],
            1.0,
            rail_r.alpha(0.55),
            false,
            window,
        );
        // Segmented packet ticks along main bus when live or pending.
        if live || pending {
            let mut x = bus_l_start + 6.0;
            while x + 3.0 < bus_l_end - 4.0 {
                let tick = Bounds::new(pt(x, cy - 3.0), size(px(2.0), px(6.0)));
                window.paint_quad(fill(tick, rail_l.alpha(0.32)));
                x += 7.0;
            }
            let mut x = bus_r_start + 6.0;
            while x + 3.0 < bus_r_end - 4.0 {
                let tick = Bounds::new(pt(x, cy - 3.0), size(px(2.0), px(6.0)));
                window.paint_quad(fill(tick, rail_r.alpha(0.32)));
                x += 7.0;
            }
        }
        // Directional chevron arrows >> when live.
        if live {
            for ax in [
                bus_l_start + (bus_l_end - bus_l_start) * 0.46,
                bus_r_start + (bus_r_end - bus_r_start) * 0.54,
            ] {
                for dx in [-4.0_f32, 3.0] {
                    stroke_poly(
                        &[
                            pt(ax + dx - 3.0, cy - 4.5),
                            pt(ax + dx + 2.0, cy),
                            pt(ax + dx - 3.0, cy + 4.5),
                        ],
                        1.5,
                        PAPER.alpha(0.75),
                        false,
                        window,
                    );
                }
            }
        }
    }

    // Tunnel enveloping wave arcs around the center shield when live or pending.
    if live || pending {
        let wave_l = PRISM.alpha(if vpn { 0.52 } else { 0.35 });
        let wave_r = ICE.alpha(if vpn { 0.58 } else { 0.35 });
        for offset in [26.0_f32, 34.0] {
            stroke_poly(
                &[
                    pt(mid_x - 86.0, cy),
                    pt(mid_x - 56.0, cy - offset),
                    pt(mid_x, cy - offset - 4.0),
                ],
                1.0,
                wave_l,
                false,
                window,
            );
            stroke_poly(
                &[
                    pt(mid_x - 86.0, cy),
                    pt(mid_x - 56.0, cy + offset),
                    pt(mid_x, cy + offset + 4.0),
                ],
                1.0,
                wave_l,
                false,
                window,
            );
            stroke_poly(
                &[
                    pt(mid_x, cy - offset - 4.0),
                    pt(mid_x + 56.0, cy - offset),
                    pt(mid_x + 86.0, cy),
                ],
                1.0,
                wave_r,
                false,
                window,
            );
            stroke_poly(
                &[
                    pt(mid_x, cy + offset + 4.0),
                    pt(mid_x + 56.0, cy + offset),
                    pt(mid_x + 86.0, cy),
                ],
                1.0,
                wave_r,
                false,
                window,
            );
        }
    }

    // LEFT NODE: Isometric GPU processor chip.
    {
        let gx = gpu_x;
        let gy = cy;
        let outer = [pt(gx, gy - 26.0), pt(gx + 46.0, gy), pt(gx, gy + 26.0), pt(gx - 46.0, gy)];
        let base_drop = [
            pt(gx - 46.0, gy),
            pt(gx, gy + 26.0),
            pt(gx + 46.0, gy),
            pt(gx + 46.0, gy + 7.0),
            pt(gx, gy + 33.0),
            pt(gx - 46.0, gy + 7.0),
        ];
        fill_poly(&base_drop, hex(0x0c1122), window);
        stroke_poly(&base_drop, 1.1, left_col.alpha(0.55), true, window);
        fill_poly(&outer, hex(0x11172b), window);
        stroke_poly(&outer, 1.5, left_col, true, window);

        // Inner compute die & elevated core cube.
        let die = [pt(gx, gy - 14.0), pt(gx + 24.0, gy), pt(gx, gy + 14.0), pt(gx - 24.0, gy)];
        fill_poly(&die, left_col.alpha(if standby { 0.10 } else { 0.22 }), window);
        stroke_poly(&die, 1.2, left_col, true, window);

        let core_top = [
            pt(gx, gy - 22.0),
            pt(gx + 14.0, gy - 14.0),
            pt(gx, gy - 6.0),
            pt(gx - 14.0, gy - 14.0),
        ];
        fill_poly(&core_top, if standby { hex(0x1a2238) } else { left_col.alpha(0.35) }, window);
        stroke_poly(&core_top, 1.3, if standby { EDGE } else { PAPER.alpha(0.85) }, true, window);
        // Vertical core glow pillars.
        stroke_poly(
            &[pt(gx - 14.0, gy - 14.0), pt(gx - 14.0, gy - 3.0)],
            1.1,
            left_col.alpha(0.75),
            false,
            window,
        );
        stroke_poly(
            &[pt(gx + 14.0, gy - 14.0), pt(gx + 14.0, gy - 3.0)],
            1.1,
            left_col.alpha(0.75),
            false,
            window,
        );
        stroke_poly(
            &[pt(gx, gy - 6.0), pt(gx, gy + 5.0)],
            1.1,
            left_col.alpha(0.85),
            false,
            window,
        );
    }

    // CENTER NODE: Tunnel / VPN Shield.
    {
        let mx = mid_x;
        let my = cy;
        if vpn || pending || lost {
            let halo_outer = circle_pts(pt(mx, my), 39.0, 39.0, 36);
            stroke_poly(&halo_outer, 1.0, mid_col.alpha(0.35), true, window);
            let halo_ring = circle_pts(pt(mx, my), 34.0, 34.0, 36);
            stroke_poly(&halo_ring, 2.0, mid_col.alpha(if vpn { 0.92 } else { 0.72 }), true, window);
        } else {
            let subtle = circle_pts(pt(mx, my), 32.0, 32.0, 32);
            stroke_poly(&subtle, 1.0, mid_col.alpha(0.28), true, window);
        }
        // Shield polygon.
        let shield = [
            pt(mx, my - 26.0),
            pt(mx + 22.0, my - 17.0),
            pt(mx + 22.0, my + 2.0),
            pt(mx + 14.0, my + 16.0),
            pt(mx, my + 27.0),
            pt(mx - 14.0, my + 16.0),
            pt(mx - 22.0, my + 2.0),
            pt(mx - 22.0, my - 17.0),
        ];
        fill_poly(&shield, hex(0x0c1324), window);
        stroke_poly(&shield, 1.6, mid_col, true, window);

        let inner = [
            pt(mx, my - 21.0),
            pt(mx + 17.0, my - 14.0),
            pt(mx + 17.0, my + 1.0),
            pt(mx + 11.0, my + 12.0),
            pt(mx, my + 21.0),
            pt(mx - 11.0, my + 12.0),
            pt(mx - 17.0, my + 1.0),
            pt(mx - 17.0, my - 14.0),
        ];
        stroke_poly(&inner, 1.0, mid_col.alpha(0.45), true, window);

        if lost {
            stroke_poly(&[pt(mx - 7.0, my - 7.0), pt(mx + 7.0, my + 7.0)], 2.4, RED, false, window);
            stroke_poly(&[pt(mx - 7.0, my + 7.0), pt(mx + 7.0, my - 7.0)], 2.4, RED, false, window);
        } else {
            let lock_col = if live { PAPER } else { mid_col };
            // Padlock body & shackle.
            let body = [
                pt(mx - 7.5, my - 2.0),
                pt(mx + 7.5, my - 2.0),
                pt(mx + 7.5, my + 10.0),
                pt(mx - 7.5, my + 10.0),
            ];
            stroke_poly(&body, 1.7, lock_col, true, window);
            let shackle = [
                pt(mx - 4.5, my - 2.0),
                pt(mx - 4.5, my - 7.0),
                pt(mx - 2.0, my - 10.0),
                pt(mx + 2.0, my - 10.0),
                pt(mx + 4.5, my - 7.0),
                pt(mx + 4.5, my - 2.0),
            ];
            stroke_poly(&shackle, 1.7, lock_col, false, window);
            stroke_poly(&[pt(mx, my + 2.0), pt(mx, my + 6.0)], 1.7, lock_col, false, window);
        }
    }

    // RIGHT NODE: Isometric Workstation Laptop.
    {
        let lx = lap_x;
        let ly = cy;
        // Screen panel (angled upright).
        let screen = [
            pt(lx - 32.0, ly - 24.0),
            pt(lx + 10.0, ly - 38.0),
            pt(lx + 24.0, ly - 3.0),
            pt(lx - 18.0, ly + 11.0),
        ];
        fill_poly(&screen, hex(0x0d1528), window);
        stroke_poly(&screen, 1.5, right_col, true, window);

        // Code lines on screen.
        let code_col = right_col.alpha(if standby { 0.35 } else { 0.85 });
        stroke_poly(
            &[pt(lx - 20.0, ly - 17.0), pt(lx + 2.0, ly - 24.5)],
            1.2,
            code_col,
            false,
            window,
        );
        stroke_poly(
            &[pt(lx - 17.0, ly - 10.0), pt(lx + 6.0, ly - 17.5)],
            1.2,
            code_col,
            false,
            window,
        );
        stroke_poly(
            &[pt(lx - 14.0, ly - 3.0), pt(lx - 1.0, ly - 7.5)],
            1.2,
            code_col,
            false,
            window,
        );

        // Keyboard deck base.
        let deck = [
            pt(lx - 18.0, ly + 11.0),
            pt(lx + 24.0, ly - 3.0),
            pt(lx + 46.0, ly + 12.0),
            pt(lx + 4.0, ly + 28.0),
        ];
        fill_poly(&deck, hex(0x11192d), window);
        stroke_poly(&deck, 1.5, right_col, true, window);

        // Base thickness lip.
        stroke_poly(
            &[pt(lx - 18.0, ly + 14.5), pt(lx + 4.0, ly + 31.5), pt(lx + 46.0, ly + 15.5)],
            1.2,
            right_col.alpha(0.55),
            false,
            window,
        );
    }
}

/* ---------- 3-Row Connection Card ---------- */

fn connections_card(v: &ConnectView, root: &Root, narrow: bool, cx: &mut Context<Root>) -> Div {
    let label_w = if narrow { px(112.0) } else { px(138.0) };
    let pad_x = if narrow { px(14.0) } else { px(20.0) };

    // Row 1: OpenCode
    let opencode_action = match root.hooks.opencode_app().desktop {
        Some(path) => {
            let hooks = root.hooks.clone();
            let open = button("connect-open-opencode", v.opencode_actions.open_opencode)
                .look(if v.opencode_can_launch { Look::Go } else { Look::Quiet })
                .icon(Icon::Terminal)
                .trailing_icon(Icon::External)
                .disabled(!v.opencode_can_launch)
                .on_click(move |_, _, cx| hooks.open_path(&path, cx));
            let setup = button("connect-opencode-setup", v.opencode_actions.opencode_setup)
                .look(Look::Quiet)
                .on_click(cx.listener(|root, _, window, cx| root.open_opencode(window, cx)));
            div().flex().items_center().gap(px(8.0)).child(open).child(setup)
        }
        None => {
            let setup = button("connect-setup-opencode", v.opencode_actions.setup_opencode)
                .look(if v.opencode_can_launch { Look::Go } else { Look::Quiet })
                .icon(Icon::Terminal)
                .on_click(cx.listener(|root, _, window, cx| root.open_opencode(window, cx)));
            div().flex().items_center().child(setup)
        }
    };
    let opencode_row = row_frame(
        false,
        label_w,
        Icon::Terminal,
        "OpenCode",
        div()
            .text_size(px(12.5))
            .text_color(FOG)
            .one_line()
            .child(said("connect-opencode-status", v.opencode_status)),
        opencode_action,
    );

    // Row 2: Local API
    let endpoint = v.api_endpoint.clone();
    let copy_url = copy_button("connect-copy-url", "Copy Base URL", move |_| endpoint.clone()).icon_only();
    let revealed = root.local.reveal_api_key;
    let key_shown: SharedString = if revealed {
        root.backend.icepick_key().expose().to_owned().into()
    } else {
        v.api_key_masked.into()
    };
    let reveal_name = if revealed { "Hide API key" } else { "Reveal API key" };
    let reveal_btn = icon_button(
        "connect-reveal-key",
        if revealed { Icon::Hide } else { Icon::Eye },
        reveal_name,
    )
    .on_click(cx.listener(|root, _, _, cx| {
        root.local.reveal_api_key = !root.local.reveal_api_key;
        cx.notify();
    }));
    let backend = root.backend.clone();
    let copy_key = copy_button("connect-copy-key", "Copy API key", move |_| {
        backend.icepick_key().expose().to_owned()
    })
    .icon_only();

    let api_mid = div()
        .flex()
        .flex_col()
        .gap(px(4.0))
        .min_w_0()
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(6.0))
                .child(
                    div()
                        .mono()
                        .text_size(px(12.0))
                        .text_color(PAPER)
                        .one_line()
                        .child(said("connect-api-url", v.api_endpoint.clone())),
                )
                .child(copy_url),
        )
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(6.0))
                .child(
                    div()
                        .mono()
                        .text_size(px(12.0))
                        .text_color(if revealed { PAPER } else { FOG })
                        .one_line()
                        .child(key_shown),
                )
                .child(reveal_btn)
                .child(copy_key),
        );
    let api_badge = div()
        .text_size(px(12.5))
        .medium()
        .text_color(if v.api_listening { MINT } else { FOG })
        .child(said("connect-api-status", v.api_status));
    let api_row = row_frame(true, label_w, Icon::Code, "Local API", api_mid, api_badge);

    // Row 3: GPU VPN
    let next_vpn = v.vpn_toggle_settings.clone();
    let mut vpn_sw = switch("connect-vpn", "GPU VPN", v.vpn_enabled);
    if v.vpn_can_toggle {
        vpn_sw = vpn_sw.on_change(cx.processor(move |root, _: bool, _, cx| {
            root.save_settings(next_vpn.clone(), cx);
        }));
    }
    let vpn_endpoint_copy = format!("socks5h://{}", v.vpn_endpoint);
    let vpn_copy = v
        .vpn_can_copy
        .then(|| copy_button("connect-copy-vpn", "Copy proxy", move |_| vpn_endpoint_copy.clone()).icon_only());
    let vpn_err = root.settings.wrong_vpn_port.filter(|_| v.vpn_can_toggle).map(|err| {
        div()
            .id("connect-vpn-error")
            .role(Role::Alert)
            .aria_label(err)
            .flex()
            .flex_wrap()
            .items_center()
            .gap(px(8.0))
            .text_size(px(11.5))
            .line_height(px(15.5))
            .text_color(RED)
            .child(said("connect-vpn-error-text", err))
            .child(
                link("connect-change-vpn-port", "Change port")
                    .on_click(cx.listener(|root, _, _, cx| root.go(Page::Settings(Tab::General), cx))),
            )
    });
    let vpn_mid = div()
        .flex()
        .flex_col()
        .gap(px(4.0))
        .min_w_0()
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(9.0))
                .when(v.vpn_can_toggle, |d| d.child(vpn_sw))
                .child(
                    div()
                        .min_w_0()
                        .text_size(px(12.5))
                        .text_color(color(v.vpn_tone))
                        .when(v.vpn_can_copy, |d| {
                            d.px(px(8.0))
                                .py(px(2.0))
                                .rounded(px(12.0))
                                .bg(MINT.alpha(0.10))
                                .border_1()
                                .border_color(MINT.alpha(0.32))
                                .medium()
                        })
                        .child(said("connect-vpn-label", v.vpn_label.clone()).one_line()),
                )
                .when_some(v.vpn_note, |d, note| {
                    d.child(
                        div()
                            .flex_none()
                            .text_size(px(11.5))
                            .text_color(FOG)
                            .child(said("connect-vpn-note", note)),
                    )
                }),
        )
        .child(super::vpn::traffic_fees())
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(6.0))
                .child(
                    div()
                        .mono()
                        .text_size(px(12.0))
                        .text_color(if v.vpn_can_copy { PAPER } else { FOG })
                        .one_line()
                        .child(said("connect-vpn-endpoint", v.vpn_endpoint.clone())),
                )
                .children(vpn_copy),
        )
        .children(vpn_err);
    let vpn_right: AnyElement = if v.vpn_use_in_apps {
        link("connect-use-in-apps", "Use in apps")
            .trailing_icon(Icon::Forward)
            .on_click(cx.listener(|root, _, window, cx| root.open_vpn_sheet(window, cx)))
            .into_any_element()
    } else {
        div().into_any_element()
    };
    let vpn_row = row_frame(true, label_w, Icon::Shield, "GPU VPN", vpn_mid, vpn_right);

    div()
        .flex()
        .flex_col()
        .flex_none()
        .rounded(px(13.0))
        .border_1()
        .border_color(LINE)
        .bg(RAISED)
        .px(pad_x)
        .child(opencode_row)
        .child(api_row)
        .child(vpn_row)
}

fn row_frame(
    border_top: bool,
    label_w: Pixels,
    glyph: Icon,
    title: &'static str,
    middle: impl IntoElement,
    right: impl IntoElement,
) -> Div {
    div()
        .flex()
        .flex_none()
        .items_center()
        .gap(px(12.0))
        .min_h(px(66.0))
        .py(px(9.0))
        .when(border_top, |d| d.border_t_1().border_color(LINE))
        .child(
            div()
                .flex()
                .flex_none()
                .w(label_w)
                .items_center()
                .gap(px(9.0))
                .child(icon(glyph, 16.0, FOG))
                .child(div().strong().text_size(px(13.0)).text_color(PAPER).child(title)),
        )
        .child(div().flex_1().min_w_0().child(middle))
        .child(div().flex_none().child(right))
}

/* ---------- Compact Machine / Provider Info Strip ---------- */

fn machine_strip(m: &MachineView, narrow: bool) -> gpui::Stateful<Div> {
    let mut parts: Vec<String> = Vec::new();
    for (k, v) in &m.facts {
        let val = v.to_string();
        if matches!(*k, "GPU" | "Format" | "Provider") {
            parts.push(val);
        } else if *k == "Context" {
            parts.push(val.replace(" tokens", " ctx"));
        }
    }
    if parts.is_empty() {
        parts.push(m.gpu.clone());
    }
    let tile_limit = if narrow { 1 } else { 2 };
    for t in m.gpu_tiles.iter().filter(|t| t.value != "–").take(tile_limit) {
        let sep = if t.unit == "%" || t.unit.starts_with('°') { "" } else { " " };
        parts.push(format!("{}{sep}{}", t.value, t.unit));
    }
    let summary = parts.join(" · ");
    div()
        .id("connect-machine")
        .flex()
        .flex_none()
        .items_center()
        .gap(px(8.0))
        .px(px(16.0))
        .py(px(9.0))
        .rounded(px(10.0))
        .border_1()
        .border_color(LINE)
        .bg(RAISED)
        .text_size(px(11.5))
        .text_color(FOG)
        .child(icon(Icon::Gpu, 14.0, FOG))
        .child(div().one_line().child(said("connect-machine-summary", summary)))
}
