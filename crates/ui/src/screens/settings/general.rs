use super::{section, sections};
use crate::parts::{TextInput, button, copy_button, item, item_list, model_select, news, said, select, stepper, switch};
use crate::screens::copied;
use crate::shell::Root;
use crate::theme::*;
use gpui::{
    AnyElement, Context, Div, Entity, InteractiveElement, IntoElement, ParentElement, Role, SharedString,
    StatefulInteractiveElement, Styled, div, px,
};
use icepick_model::Settings;
use icepick_view::{About, GeneralView, ModelSelectorView, Selector, Stepper, Toggle, settings::Field, speed::CopyRow};

pub fn page(root: &Root, cx: &mut Context<Root>) -> Div {
    let view = GeneralView::of(&root.snapshot, root.local.choice.pick.as_ref());
    let stops = div()
        .grid()
        .grid_cols(2)
        .gap(px(10.0))
        .child(tile("idle", view.idle, ["Stop earlier", "Stop later"], cx))
        .child(tile("longest", view.longest, ["Shorter", "Longer"], cx));
    let (model, line) = view.model;
    let model_view = ModelSelectorView::of(&root.snapshot, root.local.choice.pick.as_ref());
    let models = model_select("settings-model", model_view)
        .compact()
        .on_pick(cx.processor(|root, value: Settings, _, cx| root.save_settings(value, cx)));
    let model = item(model.label, news(model.label, line)).child(div().w(FIELD).flex_none().child(models));
    let (gpu, gpu_line) = view.gpu;
    let (context, context_line) = view.context;
    let memory = &root.settings;
    let app = item_list([
        model.into_any_element(),
        item(gpu.label, news(gpu.label, gpu_line))
            .child(div().w(FIELD).flex_none().child(choose(gpu, cx)))
            .into_any_element(),
        item(context.label, news(context.label, context_line))
            .child(div().w(FIELD).flex_none().child(choose(context, cx)))
            .into_any_element(),
        item(view.effort.label, div())
            .child(div().w(FIELD).flex_none().child(choose(view.effort, cx)))
            .into_any_element(),
        field(view.port, &memory.port, memory.wrong_port),
    ]);
    let (setup_name, setup_line, setup_label) = view.opencode_setup;
    let setup = item(setup_name, said(setup_name, setup_line)).child(
        button("general-setup-opencode", setup_label).on_click(cx.listener(|root, _, window, cx| root.open_opencode(window, cx))),
    );
    let opencode_toggle = view.opencode;
    let opencode_next = opencode_toggle.next;
    let by_default = switch("opencode", opencode_toggle.label, opencode_toggle.on)
        .on_change(cx.processor(move |root, _: bool, _, cx| root.save_settings(opencode_next.clone(), cx)));
    let opencode = item_list([
        setup.into_any_element(),
        item(opencode_toggle.label, said(opencode_toggle.label, opencode_toggle.line))
            .child(by_default)
            .into_any_element(),
    ]);
    let (new_key_label, ask_new_key) = view.new_key;
    let new_key =
        button("new-key", new_key_label).on_click(cx.listener(move |root, _, window, cx| root.question(ask_new_key, window, cx)));
    let copy_row = |id, name, row: CopyRow| {
        item(row.label, said(row.label, row.shown)).child(copy_button(id, name, copied(row.copy, &root.backend)))
    };
    let api = item_list([
        copy_row("address", "Copy Base URL", view.address).into_any_element(),
        copy_row("key", "Copy API key", view.key)
            .child(div().ml(px(-6.0)).child(new_key))
            .into_any_element(),
    ]);
    let vpn_next = view.vpn.next;
    let set_vpn = cx.processor(move |root, _: bool, _, cx| root.save_settings(vpn_next.clone(), cx));
    let vpn = item_list([
        item(
            view.vpn.label,
            div()
                .child(news(view.vpn.label, view.vpn.line))
                .child(super::super::vpn::traffic_fees()),
        )
        .child(switch("gpu-vpn", view.vpn.label, view.vpn.on).on_change(set_vpn))
        .into_any_element(),
        field(view.vpn_port, &memory.vpn_port, memory.wrong_vpn_port),
    ]);
    let about = About::of(&root.hooks.build(), root.now());
    sections([
        section(view.stop_title, view.stop_note, stops),
        section(view.app_title, "", app),
        section(view.opencode_title, "", opencode),
        section(view.api_title, "", api),
        section(view.vpn_title, view.vpn_note, vpn),
        section(about.title, "", about_us(about, view.auto_update, root, cx)),
    ])
}
fn about_us(about: About, auto: Toggle<Settings>, root: &Root, cx: &mut Context<Root>) -> Div {
    let copy = copy_button("version", "Copy version", move |_| about.copy.clone());
    // Nothing of the name may be cut off: with it a person asks for help.
    let version = item(about.name.clone(), news("Commit", about.source))
        .id("version-row")
        .role(Role::Group)
        .aria_label(about.name)
        .child(copy);
    let next = auto.next;
    let set = cx.processor(move |root, _: bool, _, cx| root.save_settings(next.clone(), cx));
    let auto = item(auto.label, news(auto.label, auto.line)).child(switch("auto-update", auto.label, auto.on).on_change(set));
    let licenses = root.hooks.licenses().map(|file| {
        let hooks = root.hooks.clone();
        let open = button("licenses", about.licenses).on_click(move |_: &gpui::ClickEvent, _, cx| {
            hooks.open_path(&file, cx);
        });
        item(about.parts, div()).child(open)
    });
    item_list(
        [
            Some(version.into_any_element()),
            Some(auto.into_any_element()),
            licenses.map(IntoElement::into_any_element),
        ]
        .into_iter()
        .flatten(),
    )
}
const FIELD: gpui::Pixels = px(260.0);

/// `names` of the two buttons are for screen readers.
fn tile(
    id: &'static str,
    (step, cost): (Stepper<Settings>, String),
    names: [&'static str; 2],
    cx: &mut Context<Root>,
) -> crate::parts::Stepper {
    let set = |new: Option<Settings>| {
        new.map(|new| cx.listener(move |root, _: &gpui::ClickEvent, _, cx| root.save_settings(new.clone(), cx)))
    };
    stepper(id, step.label, step.value)
        .unit(step.unit)
        .foot(cost)
        .less(names[0], set(step.less))
        .more(names[1], set(step.more))
}
fn choose(all: Selector<Settings>, cx: &mut Context<Root>) -> crate::parts::Select {
    let (names, values): (Vec<SharedString>, Vec<Settings>) =
        all.options.into_iter().map(|(name, value)| (name.into(), value)).unzip();
    select(all.label, all.label, names, all.selected).on_pick(cx.processor(move |root, i: usize, _, cx| {
        if let Some(value) = values.get(i) {
            root.save_settings(value.clone(), cx);
        }
    }))
}
fn field(field: Field, input: &Entity<TextInput>, wrong: Option<&'static str>) -> AnyElement {
    item(field.label, news(field.label, wrong.unwrap_or_default()).text_color(RED))
        .child(div().w(FIELD).flex_none().child(input.clone()))
        .into_any_element()
}
