//! All words of the app in one file for people: `words.txt`. `UPDATE=1` writes it again. Read it after every change.
//!
//! `**strong**`, `[Provider]`, `` `id` ``, `!warning!`, `(button)`, `(-inactive button-)`.
#![allow(clippy::unwrap_used)]
use chrono::FixedOffset;
use icepick_fakes::{scenes, usual};
use icepick_model::{Build, Filter, KeyReport, OfferId, Phase, Provider, Snapshot, Stage, Stuck, Update, Usd};
use icepick_view::{
    machine::Tile,
    market::OfferView,
    rail::MainButton,
    settings::{Below, Beside, ProviderCard, Sheet, SheetOption, Test},
    speed::CopyRow,
    steps::{StepRow, Timer},
    update::{NewsView, went_back},
    *,
};
use std::fmt::Write;

/// 22:32:10 in Makassar.
fn now() -> Now {
    Now {
        at: scenes::now(),
        zone: |_| FixedOffset::east_opt(8 * 3600).unwrap(),
    }
}

#[derive(Default)]
struct Page(String);
impl Page {
    fn heading(&mut self, name: &str) {
        write!(self.0, "\n\n=== {name} ===\n").unwrap();
    }
    fn line(&mut self, name: &str, parts: &[&str]) {
        let text = parts
            .iter()
            .filter(|p| !p.is_empty())
            .copied()
            .collect::<Vec<_>>()
            .join(" | ");
        if !text.is_empty() {
            writeln!(self.0, "{name:<9} {text}").unwrap();
        }
    }
}
fn marked(t: &Text) -> String {
    let part = |p: &Part| match p.mark {
        Mark::Plain => p.text.clone(),
        Mark::Strong => format!("**{}**", p.text),
        Mark::Provider(_) => format!("[{}]", p.text),
        Mark::Id => format!("`{}`", p.text),
        Mark::Warning => format!("!{}!", p.text),
    };
    t.0.iter().map(part).collect()
}
fn status(s: &Status) -> String {
    let icon = s.icon.map(|i| format!("{i:?} ")).unwrap_or_default();
    format!("{icon}{} <{:?}>", marked(&s.text), s.tone)
}
fn button(label: &str, active: bool) -> String {
    if active {
        format!("({label})")
    } else {
        format!("(-{label}-)")
    }
}

fn rail(out: &mut Page, s: &Snapshot, pick: Option<&OfferId>) {
    column(out, &RailView::of(s, pick, now()));
    menu_bar(out, s);
    menu(out, &MenuView::of(s, pick, now()));
}
fn column(out: &mut Page, v: &RailView) {
    let m = v.mountain;
    let light = format!(
        "{:?}, {:?} to {:.2}{}",
        m.mood,
        m.lit,
        m.level,
        if m.search { ", search light" } else { "" }
    );
    let light = format!("{light}, beam {:.2}{}", m.beam, if m.glint { ", glint" } else { "" });
    out.line("word", &[v.word, if v.moving { "moving" } else { "still" }, &light]);
    out.line("place", &[&marked(&v.place)]);
    out.line("fit", &[&v.fit]);
    if let Some(m) = &v.money {
        let live = if m.live { "ice blue" } else { "" };
        out.line("money", &[&m.big, m.label, &marked(&m.line), live]);
    }
    let gauge = v.end.gauge.map(|g| format!("{g:.2?}")).unwrap_or_default();
    out.line(
        "end",
        &[&gauge, &marked(&v.end.text), &v.end.more, &format!("<{:?}>", v.end.tone)],
    );
    if let Some(tag) = v.model_tag {
        out.line("tag", &[tag]);
    }
    let act = v.button.act.as_ref().map(|a| format!("{a:?}")).unwrap_or_default();
    if let Some(budget) = &v.budget {
        out.line("budget", &[&budget.text, &format!("<{:?}>", budget.tone), &budget.spoken]);
    }
    out.line(
        "button",
        &[
            &button(v.button.label, v.button.act.is_some()),
            &format!("{:?}", v.button.look),
            &act,
        ],
    );
}
fn menu_bar(out: &mut Page, s: &Snapshot) {
    let bar = MenuBarView::of(s, now());
    out.line("menu bar", &[&bar.text, if bar.moving { "moving" } else { "" }]);
}
fn menu(out: &mut Page, v: &MenuView) {
    rows(out, "menu", &v.0);
}
fn rows(out: &mut Page, name: &str, all: &[menu::Row]) {
    use menu::Row;
    for row in all {
        match row {
            Row::Info(lines) => out.line(name, &lines.iter().map(String::as_str).collect::<Vec<_>>()),
            Row::Heading(text) => out.line(name, &[text]),
            Row::Line => {}
            Row::More(label, all) => {
                out.line(name, &[&format!("({label} >)")]);
                rows(out, "  beside", all);
            }
            Row::Item(item) => {
                let label = format!("{}{}", if item.checked { "✓ " } else { "" }, item.label);
                let key = item
                    .key
                    .map(|key| format!("Cmd+{}", key.to_ascii_uppercase()))
                    .unwrap_or_default();
                out.line(name, &[&button(&label, item.does.is_some()), &item.line, &key]);
            }
        }
    }
}
fn timer(out: &mut Page, t: &Timer) {
    out.line("timer", &[&t.big, &t.unit, &t.state, &format!("<{:?}>", t.tone)]);
}
fn steps(out: &mut Page, rows: &[StepRow]) {
    for r in rows {
        let d = r
            .download
            .as_ref()
            .map(|d| format!("{}; {}", d.got, d.left))
            .unwrap_or_default();
        out.line(&format!("  {:?}", r.state), &[&marked(&r.name), &r.right, &d]);
    }
}
fn copy(out: &mut Page, row: &CopyRow) {
    out.line("copy", &[row.label, &row.shown]);
}
fn tiles(out: &mut Page, all: &[Tile]) {
    for t in all {
        let curve = match t.curve.iter().flatten().next() {
            Some(first) => format!("curve from {} {}", first.value, first.ago),
            None => "no curve".into(),
        };
        let sep = if t.unit == "%" { "" } else { " " };
        out.line("  tile", &[t.label, &format!("{}{sep}{}", t.value, t.unit), &t.small, &curve]);
    }
}
fn offer(out: &mut Page, o: &OfferView) {
    let tags = [o.best, o.interruptible, o.fee.as_deref()]
        .into_iter()
        .flatten()
        .map(|t| format!(" <{t}>"))
        .collect::<String>();
    let title = format!("{}{}{tags}", if o.selected { "> " } else { "" }, o.title);
    let name = if o.active { "  offer" } else { "  (off)" };
    let start = if o.start_line.is_empty() {
        o.start.clone()
    } else {
        format!("{}, {}", o.start, o.start_line)
    };
    out.line(
        name,
        &[&title, &marked(&o.line), &start, &format!("{} {}", o.price, o.price_unit)],
    );
}
fn market(out: &mut Page, v: &MarketView) {
    out.line("title", &[v.title, v.locked]);
    for f in &v.filters {
        let options: Vec<_> = f.options.iter().map(|o| o.0.as_str()).collect();
        out.line("filter", &[f.label, options[f.selected], &options.join(", ")]);
    }
    out.line(
        "switch",
        &[v.interruptible.label, if v.interruptible.on { "on" } else { "off" }],
    );
    let news = v
        .news
        .as_ref()
        .map(|(t, tone)| format!("{} <{tone:?}>", marked(t)))
        .unwrap_or_default();
    out.line("count", &[&v.count, &news]);
    v.offers.iter().for_each(|o| offer(out, o));
    out.line("empty", &[&v.empty]);
    if let Some((text, link)) = &v.connect {
        out.line("connect", &[&marked(text), &button(link, true)]);
    }
}
fn cards(out: &mut Page, cards: &[ProviderCard]) {
    for c in cards {
        let payments: Vec<_> = c.payments.iter().map(|p| p.label()).collect();
        let payments = payments.join(", ");
        let offers = c.offers.as_deref().map(|o| button(o, true)).unwrap_or_default();
        out.line("card", &[c.provider.name(), &payments, &status(&c.line), &offers]);
        match &c.account {
            None => out.line("", &[&button("Connect", true)]),
            Some(a) => {
                let money = format!("{} <{:?}>", a.balance, a.tone);
                out.line(
                    "",
                    &[
                        &money,
                        &a.lasts,
                        &button("Test", a.test),
                        &button("Remove", a.locked.is_empty()),
                        a.locked,
                    ],
                );
            }
        }
    }
}
fn main_side(out: &mut Page, s: &Snapshot, choice: &Choice) {
    let v = Main::of(s, choice, now());
    match &v {
        Main::Checking(v) => {
            out.line("title", &[v.title]);
            steps(out, &v.steps);
        }
        Main::Setup(v) => {
            out.line("title", &[v.title]);
            cards(out, &v.cards);
            out.line("note", &[v.note_badge, &v.note_text]);
        }
        Main::Market(v) => market(out, v),
        Main::Starting(v) => {
            timer(out, &v.timer);
            if let Some(billing) = &v.footer_billing {
                out.line("billing", &[billing]);
            }
            out.line("note", &[&v.note]);
            steps(out, &v.steps);
        }
        Main::Ready(speed, machine) => {
            out.line("title", &[v.title()]);
            let rest = if speed.rest { "dimmed" } else { "" };
            out.line("speed", &[&speed.big, speed.unit, rest, &status(&speed.state)]);
            let c = &speed.chart;
            let filled = format!("{} of {} columns", c.columns.iter().flatten().count(), c.columns.len());
            let lines: Vec<_> = c.lines.iter().map(|l| l.1.as_str()).collect();
            let tip = c
                .columns
                .iter()
                .flatten()
                .last()
                .map(|c| format!("tip: {}", c.tip))
                .unwrap_or_default();
            out.line("chart", &[&filled, &lines.join(" "), c.from, c.to, &tip, c.empty]);
            out.line("spoken", &[&c.spoken]);
            for (number, what) in &speed.facts {
                out.line("fact", &[number, what]);
            }
            let efforts: Vec<_> = speed.effort.options.iter().map(|o| o.0.as_str()).collect();
            out.line(
                "select",
                &[speed.effort.label, efforts[speed.effort.selected], &efforts.join(", ")],
            );
            let a = &speed.actions;
            out.line(
                "actions",
                &[
                    &button(a.open_opencode, true),
                    &button(a.opencode_setup, true),
                    &button(a.setup_opencode, true),
                    if a.emphasize { "highlighted" } else { "plain" },
                ],
            );
            speed.access.iter().for_each(|row| copy(out, row));
            if let Some(vpn) = &speed.vpn {
                match vpn {
                    VpnView::Active {
                        title,
                        status,
                        socks5,
                        http_note,
                        copy_proxy,
                        use_in_apps,
                        ..
                    } => {
                        out.line(
                            "vpn",
                            &[
                                title,
                                status,
                                socks5,
                                http_note,
                                &button(copy_proxy, true),
                                &button(use_in_apps, true),
                            ],
                        );
                    }
                    VpnView::NextStart(note) => out.line("vpn", &[note]),
                }
            }
            out.line("machine", &[&speed.machine.join("  "), &button(speed.more, true)]);
            out.line("heading", &[&machine.gpu, &button(machine.back, true)]);
            tiles(out, &machine.gpu_tiles);
            out.line("heading", &[machine.computer]);
            tiles(out, &machine.computer_tiles);
            out.line("heading", &[machine.rental]);
            for (name, value) in &machine.facts {
                out.line("  fact", &[name, &marked(value)]);
            }
            out.line("", &[&button(machine.log, true)]);
        }
        Main::Stopping(v) => {
            timer(out, &v.timer);
            if !v.note.is_empty() {
                out.line("note", &[&v.note]);
            }
            steps(out, &v.steps);
        }
        Main::Failed(v) => {
            out.line("title", &[v.title]);
            out.line("text", &[&marked(&v.text)]);
            provider_help(out, v.help.as_ref());
            if let Some(terms) = &v.retry_terms {
                out.line("terms", &[&marked(terms)]);
            }
            if let Some((label, act)) = &v.choose {
                out.line("button", &[&button(label, true), &format!("{act:?}")]);
            }
            out.line("log", &[v.log_title, &button(v.open_log, true)]);
            v.log.iter().for_each(|l| out.line("", &[l]));
        }
    }
}
fn provider_help(out: &mut Page, help: Option<&failed::ProviderHelp>) {
    if let Some(help) = help {
        out.line("provider", &[&button(&format!("Open {}", help.provider), true)]);
        if let Some(id) = &help.pod {
            out.line("Pod ID", &[id, &button("Copy pod ID", true)]);
        }
    }
}
fn asks(out: &mut Page, name: &str, ask: Ask, s: &Snapshot) {
    let Some(q) = question(ask, s, now()) else { return };
    out.line("question", &[name, &q.title]);
    out.line("", &[&q.text]);
    let choices = [q.yes, q.other]
        .into_iter()
        .flatten()
        .map(|(label, act)| format!("({label}) {act:?}"));
    let choices: Vec<_> = choices.chain([format!("({}) safe", q.no)]).collect();
    out.line("", &choices.iter().map(String::as_str).collect::<Vec<_>>());
}
fn general(out: &mut Page, s: &Snapshot) {
    let v = GeneralView::of(s, None);
    out.line("heading", &[v.stop_title, v.stop_note]);
    for (stepper, line) in [&v.idle, &v.longest] {
        let value = format!("{} {}", stepper.value, stepper.unit);
        out.line(
            "tile",
            &[
                stepper.label,
                &button("−", stepper.less.is_some()),
                &value,
                &button("+", stepper.more.is_some()),
                line,
            ],
        );
    }
    out.line("heading", &[v.app_title]);
    let (models, line) = &v.model;
    let names: Vec<_> = models.options.iter().map(|o| o.0.as_str()).collect();
    out.line("select", &[models.label, line, names[models.selected], &names.join(", ")]);
    let (gpus, gpu_line) = &v.gpu;
    let gpu_names: Vec<_> = gpus.options.iter().map(|o| o.0.as_str()).collect();
    out.line(
        "select",
        &[gpus.label, gpu_line, gpu_names[gpus.selected], &gpu_names.join(", ")],
    );
    let (context, context_line) = &v.context;
    let options: Vec<_> = context.options.iter().map(|o| o.0.as_str()).collect();
    out.line(
        "select",
        &[context.label, context_line, options[context.selected], &options.join(", ")],
    );
    let efforts: Vec<_> = v.effort.options.iter().map(|o| o.0.as_str()).collect();
    out.line("select", &[v.effort.label, efforts[v.effort.selected], &efforts.join(", ")]);
    out.line(
        "field",
        &[v.port.label, &v.port.value, &format!("empty: {}", v.port.placeholder)],
    );
    out.line("heading", &[v.opencode_title]);
    out.line(
        "item",
        &[v.opencode_setup.0, &v.opencode_setup.1, &button(v.opencode_setup.2, true)],
    );
    out.line(
        "switch",
        &[v.opencode.label, v.opencode.line, if v.opencode.on { "on" } else { "off" }],
    );
    out.line("heading", &[v.api_title]);
    copy(out, &v.address);
    copy(out, &v.key);
    out.line("button", &[&button(v.new_key.0, true)]);
    out.line("heading", &[v.vpn_title, v.vpn_note]);
    out.line("switch", &[v.vpn.label, v.vpn.line, if v.vpn.on { "on" } else { "off" }]);
    out.line(
        "field",
        &[
            v.vpn_port.label,
            &v.vpn_port.value,
            &format!("empty: {}", v.vpn_port.placeholder),
        ],
    );
    let auto = &v.auto_update;
    out.line("switch", &[auto.label, auto.line, if auto.on { "on" } else { "off" }]);
}
fn about(out: &mut Page) {
    for made in [
        Some("v0.3.0-0-g2b06b1e3a 1798107600"),
        Some("v0.3.0-4-g2b06b1e3a 1798107600"),
        None,
    ] {
        let build = Build::read("0.3.0", made);
        let v = About::of(&build, now());
        out.line("heading", &[v.title]);
        out.line("item", &[&v.name, &v.source, "(Copy)"]);
        out.line("", &["--version", &version_line(&build, now())]);
        out.line("item", &[v.parts, &format!("({})", v.licenses)]);
    }
}
fn updates(out: &mut Page) {
    let ready = |after: Option<&str>| Stage::Ready {
        after: after.map(Into::into),
    };
    for (scene, stage) in [
        ("off", Stage::Found { failed: false }),
        ("off", Stage::Found { failed: true }),
        ("off", Stage::Loading),
        ("off", ready(None)),
        ("off", ready(Some("icepick mcp"))),
        ("ready", ready(None)),
        ("off", Stage::Stuck(Stuck::Hidden)),
        ("off", Stage::Stuck(Stuck::Closed)),
    ] {
        let update = Update {
            version: "0.3.1".into(),
            notes: "Faster.\n\n  Better.  \n".into(),
            page: "https://github.com/1905/icepick/releases/latest/download/icepick-0.5.2-linux-x86_64.tar.gz".into(),
            stage,
        };
        let v = UpdateView::of(&update, &scenes::get(scene).unwrap());
        let act = v
            .button
            .map(|(label, act)| format!("{} {act:?}", button(label, true)))
            .unwrap_or_default();
        let close = v.close.map(|label| button(label, true)).unwrap_or_default();
        out.line("notice", &[&v.title, &button(v.news, true), &v.line, &act, &close]);
        if scene == "ready" {
            let v = NewsView::of(&update);
            out.line("sheet", &[&v.title, &v.lines.join(" / "), &button(v.close, true)]);
        }
    }
    let (title, text) = went_back("0.3.1", "0.3.0");
    out.line("question", &[&title, &text, "(OK) safe"]);
}
fn sheet(out: &mut Page, name: &str, s: &Snapshot, sheet: &Sheet) {
    let v = SheetView::of(sheet, s);
    let beside = match &v.beside {
        Beside::Nothing => String::new(),
        Beside::Page(label, address) => format!("{} {address}", button(label, true)),
        Beside::Says(says) => status(says),
    };
    out.line("sheet", &[name, &v.title]);
    out.line("", &[v.key_label, &beside]);
    out.line("", &[&v.placeholder, if v.wrong { "red border" } else { "" }]);
    match &v.below {
        Below::Nothing => {}
        Below::Trouble(says) => out.line("", &[&status(says)]),
        Below::Found(facts) => {
            let [money, gpus] = facts.each_ref().map(|f| format!("**{}** {} <{:?}>", f.value, f.line, f.tone));
            out.line("", &[&money, &gpus]);
        }
    }
    match &v.option {
        None => {}
        Some(SheetOption::Cloud(c)) => {
            let options: Vec<_> = c.options.iter().map(|o| o.0.as_str()).collect();
            out.line("", &[c.label, options[c.selected], &options.join(", ")]);
        }
        Some(SheetOption::Price { steps, lowest }) => {
            let lowest = lowest.as_ref().map(|(t, tone)| format!("{t} <{tone:?}>")).unwrap_or_default();
            let (less, more) = (button("−", steps.less.is_some()), button("+", steps.more.is_some()));
            out.line("", &[steps.label, &less, &steps.value, &more, &lowest]);
        }
    }
    let signup = v
        .signup
        .map(|(label, address)| format!("{} {address}", button(label, true)))
        .unwrap_or_default();
    out.line("", &[&button(v.go.0, v.go.1), "(Cancel)", &signup]);
}
fn sheets(out: &mut Page) {
    let (new, old) = (scenes::get("setup").unwrap(), scenes::get("off").unwrap());
    let works = |cents, free_5090| {
        Test::Done(KeyReport::Works {
            balance: Usd::cents(cents),
            free_5090,
            cheapest: (free_5090 > 0).then_some(Usd::cents(50)),
        })
    };
    let typed = |provider, test| Sheet {
        typed: true,
        test,
        ..Sheet::open(&new, provider)
    };
    sheet(out, "new, empty", &new, &Sheet::open(&new, Provider::Lium));
    sheet(out, "new, typed", &new, &typed(Provider::Lium, Test::Not));
    sheet(out, "testing", &new, &typed(Provider::Lium, Test::Running));
    let pressed = Sheet {
        wanted: true,
        ..typed(Provider::Lium, Test::Running)
    };
    sheet(out, "testing, and Connect was pressed", &new, &pressed);
    sheet(out, "works", &new, &typed(Provider::Lium, works(1922, 8)));
    let dear = KeyReport::Works {
        balance: Usd::cents(1922),
        free_5090: 2,
        cheapest: Some(Usd::cents(135)),
    };
    sheet(
        out,
        "works, every GPU costs more than the limit",
        &new,
        &typed(Provider::Lium, Test::Done(dear)),
    );
    sheet(
        out,
        "works, no money, nothing free",
        &new,
        &typed(Provider::Vast, works(0, 0)),
    );
    sheet(out, "refused", &new, &typed(Provider::RunPod, Test::Done(KeyReport::Refused)));
    sheet(
        out,
        "silent",
        &new,
        &typed(Provider::Vast, Test::Done(KeyReport::Silent("timeout".into()))),
    );
    sheet(out, "edit", &old, &Sheet::open(&old, Provider::Lium));
    let low = Sheet {
        price_cap: Usd::cents(30),
        ..Sheet::open(&old, Provider::Vast)
    };
    sheet(out, "edit, limit too low", &old, &low);
    let on = scenes::get("ready").unwrap();
    let other = Sheet {
        typed: true,
        ..Sheet::open(&on, Provider::Lium)
    };
    sheet(out, "another key while the GPU is on", &on, &other);
    sheet(out, "edit", &old, &Sheet::open(&old, Provider::RunPod));
}

fn main_button(b: &MainButton) -> String {
    let act = b.act.as_ref().map(|a| format!(" {a:?}")).unwrap_or_default();
    format!("{}{act}", button(b.label, b.act.is_some()))
}
fn model_picker(out: &mut Page, v: &ModelSelectorView) {
    for o in &v.options {
        let sign = if o.selected { "> " } else { "" };
        out.line("model", &[&format!("{sign}{}", o.name), o.variant, o.tags, &o.fit_note]);
    }
}
fn gpu_picker(out: &mut Page, v: &GpuPickerView) {
    out.line("gpu", &[&v.title, &v.subtitle]);
    for o in &v.options {
        let sign = if o.selected { "> " } else { "" };
        let best = if o.is_best { "<best>" } else { "" };
        let name = if o.available {
            format!("{sign}{}", o.name)
        } else {
            format!("{sign}(-{}-)", o.name)
        };
        out.line("  card", &[&name, &o.vram, &o.hourly, &o.avg_tps, &o.per_million, best]);
    }
}
fn dashboard(out: &mut Page, s: &Snapshot, pick: Option<&OfferId>) {
    let v = DashboardView::of(s, pick, now());
    let badge = format!("{} <{:?}>", v.status.0, v.status.1);
    out.line("status", &[&badge]);
    if let Some(hw) = &v.hardware {
        out.line("hardware", &[&hw.gpu_name, &hw.provider_place, &hw.hourly]);
    }
    match &v.body {
        // These are the same as in the pages above.
        DashboardBody::Checking(_) => out.line("page", &["Checking"]),
        DashboardBody::Setup(_) => out.line("page", &["Setup"]),
        DashboardBody::Starting(_) => out.line("page", &["Starting"]),
        DashboardBody::Stopping(_) => out.line("page", &["Stopping"]),
        DashboardBody::Failed(_) => out.line("page", &["Failed"]),
        DashboardBody::Off(v) => {
            let reset = if v.can_reset_pick { "can be reset" } else { "" };
            out.line("page", &["Off", v.badge, &v.provider_place, reset]);
            if let Some(w) = &v.uncertain {
                out.line("warning", &[&w.text, "Check again"]);
            }
            if let Some(text) = &v.trouble {
                out.line("warning", &[text, "Providers"]);
            }
            let price = format!("{}{}", v.hourly, v.hourly_unit);
            out.line("hero", &[&v.gpu_name, &price, v.per_million.as_deref().unwrap_or_default()]);
            if v.no_offers {
                out.line("actions", &["Refresh", "Open Market"]);
            } else {
                out.line("fit", &[&v.fit_line]);
                model_picker(out, &v.model_selector);
                gpu_picker(out, &v.gpu_picker);
                out.line("button", &[&main_button(&v.start_button)]);
            }
            if let Some((text, tone)) = &v.status_note {
                out.line("note", &[&marked(text), &format!("<{tone:?}>")]);
            }
            if let Some(b) = &v.today_budget {
                let ratio = format!("{:.2} <{:?}>", b.ratio, b.tone);
                out.line("limit", &[b.label, &format!("{} / {}", b.spent, b.limit), &ratio]);
            }
        }
        DashboardBody::Ready(v) => {
            out.line("page", &["Ready", v.model_name]);
            if let Some(w) = &v.others {
                out.line("warning", &[&w.text]);
            }
            out.line("session", &[&v.spend, &v.uptime, &status(&v.state)]);
            out.line("writing", &[&v.writing_tps, &format!("{:.2}", v.writing_ratio)]);
            out.line(
                "reading",
                &[v.reading_label, &v.reading_tps, &format!("{:.2}", v.reading_ratio)],
            );
            out.line("end", &[&marked(&v.end.text), &v.end.more, &format!("<{:?}>", v.end.tone)]);
            out.line(
                "actions",
                &[v.actions.open_opencode, v.actions.opencode_setup, v.actions.setup_opencode],
            );
            out.line(
                "button",
                &[&main_button(&v.stop_button), v.vpn_link.as_deref().unwrap_or_default()],
            );
        }
    }
    if let Some(b) = &v.action {
        out.line("button", &[&main_button(b)]);
    }
}
fn connect(out: &mut Page, v: &ConnectView) {
    out.line(
        "connect",
        &[v.badge, &format!("<{:?}>", v.badge_tone), &format!("{:?}", v.circuit)],
    );
    for n in [&v.gpu_node, &v.tunnel_node, &v.workstation_node] {
        out.line("  node", &[&n.title, &n.detail, &format!("<{:?}>", n.tone)]);
    }
    let open = button(v.opencode_actions.open_opencode, v.opencode_can_launch);
    out.line("  tool", &["OpenCode", v.opencode_status, &open]);
    out.line("  tool", &["Local API", &v.api_endpoint, v.api_key_masked, v.api_status]);
    let switch = format!(
        "{}{}",
        if v.vpn_enabled { "on" } else { "off" },
        if v.vpn_can_toggle { "" } else { ", locked" }
    );
    let copy = if v.vpn_can_copy { "can be copied" } else { "" };
    let label = format!("{} <{:?}>", v.vpn_label, v.vpn_tone);
    out.line(
        "  tool",
        &[
            "GPU VPN",
            &switch,
            &label,
            v.vpn_note.unwrap_or_default(),
            &v.vpn_endpoint,
            copy,
        ],
    );
}
fn sidebar(out: &mut Page, v: &SidebarView) {
    let state = format!("{} <{:?}>", v.status_label, v.dot_tone);
    let action = v.action.as_ref().map(main_button).unwrap_or_default();
    let budget = v.budget.as_ref().map(|b| b.text.as_str()).unwrap_or_default();
    out.line(
        "sidebar",
        &[
            &state,
            v.spend_time.as_deref().unwrap_or_default(),
            v.others.as_deref().unwrap_or_default(),
            budget,
            &action,
        ],
    );
}
/// The pages of the redesigned window.
fn redesign(out: &mut Page) {
    let page = |out: &mut Page, name: &str, s: &Snapshot, pick: Option<&OfferId>| {
        out.heading(&format!("redesign: {name}"));
        sidebar(out, &SidebarView::of(s, pick, false, now()));
        dashboard(out, s, pick);
        connect(out, &ConnectView::of(s, pick, now()));
    };
    for scene in scenes::all() {
        page(out, scene.name, &scene.snapshot, None);
    }
    let mut s = scenes::get("off").unwrap();
    let own = s
        .market
        .offers
        .iter()
        .find(|o| o.place.label == "Thailand")
        .map(|o| o.id.clone());
    page(out, "off, own pick", &s, own.as_ref());
    s.settings.daily_budget = Some(Usd::cents(100));
    page(out, "off, limit reached", &s, None);
    out.heading("redesign: market");
    let v = MarketView::of(&s, &Choice::default());
    for (p, money, tone) in &v.provider_pills {
        out.line("money", &[p.name(), money, &format!("<{tone:?}>")]);
    }
    model_picker(out, &v.model_selector);
    gpu_picker(out, &v.gpu_picker);
    out.heading("redesign: nobody has the session");
    let lost = Lost {
        since: scenes::now() - chrono::TimeDelta::minutes(10),
        why: "The keychain said no.".into(),
        trying: false,
        stop_waits: false,
    };
    sidebar(out, &lost.sidebar(&scenes::get("ready").unwrap()));
}
fn all_words() -> String {
    let mut page = Page("All words of Icepick. Made by tests/words.rs, do not edit.".into());
    let out = &mut page;
    let first = Choice::default();
    for scene in scenes::all() {
        out.heading(scene.name);
        rail(out, &scene.snapshot, None);
        main_side(out, &scene.snapshot, &first);
        asks(out, "Start", Ask::Start, &scene.snapshot);
        asks(out, "Stop", Ask::Stop, &scene.snapshot);
        asks(out, "Quit", Ask::Quit, &scene.snapshot);
    }
    let off = scenes::get("off").unwrap();
    out.heading("off, also the ones that can be taken away");
    let filter = Filter {
        interruptible: true,
        ..Filter::default()
    };
    market(out, &MarketView::of(&off, &Choice { filter, pick: None }));
    out.heading("off, no offer fits");
    let filter = Filter {
        zone: Some(icepick_model::Zone::Africa),
        provider: Some(Provider::Vast),
        ..Filter::default()
    };
    market(out, &MarketView::of(&off, &Choice { filter, pick: None }));
    let offers = &off.market.offers;
    let own = |p: Provider| offers.iter().filter(|o| o.provider() == p).map(|o| o.id.clone()).next_back();
    let gone = OfferId {
        provider: Provider::Lium,
        reference: "gone".into(),
    };
    let broke = offers.iter().find(|o| o.provider() == Provider::RunPod).map(|o| o.id.clone());
    for (name, pick) in [
        ("a card that cannot start", own(Provider::Vast)),
        ("no money", broke),
        ("gone", Some(gone)),
    ] {
        out.heading(&format!("off, own pick: {name}"));
        rail(out, &off, pick.as_ref());
    }
    for name in ["checking", "setup", "off", "off-asking", "off-trouble", "ready"] {
        let s = scenes::get(name).unwrap();
        out.heading(&format!("settings, {name}"));
        general(out, &s);
        cards(out, &ProvidersView::of(&s, now()).cards);
        asks(out, "Remove Lium", Ask::Remove(Provider::Lium), &s);
    }
    out.heading("settings, about: a release, a package between two of them, no package");
    about(out);
    out.heading("a newer Icepick");
    updates(out);
    out.heading("New key");
    asks(out, "New key", Ask::NewKey, &off);
    for name in ["setup", "ready"] {
        out.heading(&format!("log, {name}"));
        let v = LogView::of(&scenes::get(name).unwrap(), now());
        out.line(
            "title",
            &[
                v.title,
                &marked(&v.pod),
                &button(v.copy_all, !v.lines.is_empty()),
                &button(v.open_folder, true),
                v.empty,
            ],
        );
        v.lines.iter().for_each(|l| out.line("", &[l]));
    }
    out.heading("market while the GPU is on");
    let mut on = MarketView::of(&scenes::get("ready").unwrap(), &first);
    on.offers.truncate(3);
    market(out, &on);
    for (name, stop_waits) in [("ready", false), ("ready", true), ("off", false)] {
        let s = scenes::get(name).unwrap();
        let since = scenes::now() - chrono::TimeDelta::minutes(10);
        let why = "The keychain said no.".into();
        let lost = Lost {
            since,
            why,
            trying: stop_waits,
            stop_waits,
        };
        out.heading(&format!(
            "nobody has the session, {name}{}",
            if stop_waits { ", stop waits" } else { "" }
        ));
        column(out, &lost.rail(&s, now()));
        menu(out, &lost.menu(&s, now()));
        let v = lost.page(&s, now());
        let again = v.again.map(|(label, _)| button(label, true)).unwrap_or_default();
        let stop = v.stop.as_ref().map(main_button).unwrap_or_default();
        out.line("title", &[v.title, &marked(&v.text), &again, &stop]);
        if let Some(warning) = &v.warning {
            out.line("warning", &[&marked(warning)]);
        }
        out.line("heading", &[&v.known_title]);
        v.known
            .iter()
            .for_each(|(name, value)| out.line("fact", &[name, &marked(value)]));
        provider_help(out, v.help.as_ref());
        for ask in [Ask::Stop, Ask::Quit] {
            if let Some(q) = lost.question(ask, &s, now()) {
                let yes = q.yes.map(|(label, _)| button(label, true)).unwrap_or_default();
                let other = q.other.map(|(label, _)| button(label, true)).unwrap_or_default();
                out.line("question", &[&q.title, &q.text, &yes, &other, &button(q.no, true)]);
            }
        }
    }
    out.heading("connect and edit");
    sheets(out);
    out.heading("opencode sheet");
    for (label, typed, desktop, saved) in [
        ("default, no desktop", "", false, false),
        ("custom, desktop, saved", "Private 5090", true, true),
    ] {
        let v = OpenCodeView::of(typed, desktop, saved);
        out.line("sheet", &[label, v.title]);
        out.line(
            "",
            &[v.name_label, &v.shown_name, v.preview_model, &button(v.save_label, true)],
        );
        let action = match v.desktop_action {
            opencode::DesktopAction::Open(btn) => button(btn, true),
            opencode::DesktopAction::Get(link, url) => format!("{} {url}", button(link, true)),
        };
        out.line("desktop", &[v.desktop_title, &marked(&v.desktop_cue), &action]);
        out.line("cli", &[v.cli_title, &v.cli_command, &marked(&v.cli_cue)]);
        out.line("", &[&button(v.close, true)]);
    }
    out.heading("vpn sheet");
    let Phase::Ready(vpn_ready) = scenes::get("ready-vpn").unwrap().phase else {
        panic!("ready-vpn")
    };
    let vpn_sheet = VpnSheetView::of(&vpn_ready).unwrap();
    out.line("sheet", &[vpn_sheet.title]);
    out.line("status", &[&vpn_sheet.status, &vpn_sheet.endpoint_note]);
    for row in &vpn_sheet.rows {
        out.line("copy", &[row.label, row.apps, &row.value, &button(row.copy_name, true)]);
    }
    out.line("setup", &[vpn_sheet.setup_title, &vpn_sheet.setup_line]);
    out.line("warning", &[vpn::TRAFFIC_FEES]);
    for caveat in vpn_sheet.caveats {
        out.line("caveat", &[caveat]);
    }
    out.line("", &[&button(vpn_sheet.close, true)]);
    stats_pages(out);
    redesign(out);
    page.0
}
fn stats_pages(out: &mut Page) {
    use icepick_model::Period;
    out.heading("stats");
    let mut normal = scenes::get("off").unwrap();
    normal.settings.daily_budget = Some(Usd::cents(500));
    normal.settings.monthly_budget = Some(Usd::cents(5_000));
    normal.settings.stop_at_budget = true;
    for (name, s, period, group) in [
        ("7d, by gpu", normal.clone(), Period::Days7, Group::Gpu),
        (
            "today, by provider",
            scenes::get("ready").unwrap(),
            Period::Today,
            Group::Provider,
        ),
        ("empty", scenes::get("off-first").unwrap(), Period::Days7, Group::Model),
    ] {
        let v = StatsView::of(&s, now(), period, group, 6);
        let live = v.live.as_ref().map_or("", |(text, _)| text.as_str());
        out.line("stats", &[name, &v.total, live, &v.range, &v.sessions_meta]);
        for f in &v.facts {
            out.line("fact", &[f.label, &f.value, f.tip.as_deref().unwrap_or("")]);
        }
        for row in [&v.limits.daily, &v.limits.monthly] {
            out.line(
                "limit",
                &[
                    row.label,
                    &format!("{}{}", row.spent, row.suffix),
                    row.percent.as_deref().unwrap_or(""),
                    &format!("<{:?}>", row.tone),
                    &row.spoken,
                ],
            );
        }
        out.line(
            "switch",
            &[
                "Auto-stop at limit",
                if v.limits.auto_stop { "on" } else { "off" },
                v.limits.auto_note.unwrap_or(""),
            ],
        );
        if let Some(rows) = &v.breakdown {
            for r in rows {
                out.line("group", &[&r.label, &r.money, &r.runtime, &r.tokens, &r.share_tip]);
            }
        }
        for s in &v.sessions {
            let tag = s.tag.map(|t| t.label()).unwrap_or("");
            out.line("session", &[&s.date, &s.time, &s.machine, s.provider.name(), tag, &s.money]);
        }
        if let Some(empty) = v.empty {
            out.line("empty", &[empty]);
        }
    }
    let q = question::stop_for_budget(normal.settings);
    out.line("question", &["Budget stop", &q.title]);
    out.line("", &[&q.text]);
    out.line("", &[&format!("({})", q.yes.unwrap().0), &format!("({}) safe", q.no)]);
}

#[test]
fn words_are_the_ones_that_a_person_has_read() {
    let file = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/words.txt");
    let new = usual(&all_words());
    if std::env::var_os("UPDATE").is_some() {
        std::fs::write(file, &new).unwrap();
    }
    let old = std::fs::read_to_string(file).unwrap_or_default();
    let differs = new.lines().zip(old.lines()).position(|(a, b)| a != b);
    let line = differs.unwrap_or_else(|| new.lines().count().min(old.lines().count()));
    assert!(
        new == old,
        "words.txt line {}:\n  now: {:?}\n  was: {:?}\nUPDATE=1 writes the new words",
        line + 1,
        new.lines().nth(line),
        old.lines().nth(line)
    );
}
#[test]
fn no_scene_shows_programmer_words() {
    let words = all_words();
    for bad in ["None", "Some(\"", "NaN", "inf ", "$-", "  |  |"] {
        let inside_acts = |l: &str| l.contains("Send(Start(");
        let found = words.lines().find(|l| l.contains(bad) && !inside_acts(l));
        assert_eq!(found, None, "{bad}");
    }
}
#[test]
fn every_state_has_a_page() {
    let kinds: std::collections::HashSet<_> = scenes::all()
        .iter()
        .map(|s| std::mem::discriminant(&s.snapshot.phase))
        .collect();
    assert_eq!(kinds.len(), 7);
    assert!(scenes::all().iter().any(|s| matches!(s.snapshot.phase, Phase::Setup)));
}
