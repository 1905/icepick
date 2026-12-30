use crate::{Ai, Cloud, EDITION, Effort, GpuPreference, Provider, Usd};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Everything the user can set, without keys. Unknown fields of newer versions are kept by the store.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub idle_minutes: u32,
    pub longest_hours: u32,
    /// The most to spend on one day of the user's calendar. `None`: no limit.
    pub daily_budget: Option<Usd>,
    /// The same for a calendar month.
    pub monthly_budget: Option<Usd>,
    /// Stop a running GPU and block new starts when a spending limit is reached. When false, limits show warnings only.
    pub stop_at_budget: bool,
    /// Files of versions with one model do not have it.
    #[serde(rename = "model")]
    pub ai: Ai,
    /// Preferred GPU family or VRAM tier for automatic selection.
    #[serde(default)]
    pub gpu: GpuPreference,
    pub context: u32,
    pub port: u16,
    /// Optional SOCKS5 + HTTP exit proxy routed through the rented GPU's encrypted SSH tunnel. Strictly off by default.
    pub vpn: bool,
    /// Local loopback port for the GPU VPN proxy when enabled.
    pub vpn_port: u16,
    /// The engine, as the checksum of its list at Hugging Face. Only for tries, and only by hand in the file. `None`: the one of this version.
    pub image: Option<String>,
    pub opencode_default: bool,
    /// Custom display name for Icepick in OpenCode. Empty uses `EDITION.name` / `"Icepick 01"`.
    pub opencode_name: String,
    /// New versions of Icepick install themselves at the next start. Files of versions without updates do not have it.
    pub auto_update: bool,
    /// Default reasoning effort per model. Missing entries use each model's usual effort.
    #[serde(default)]
    pub effort: BTreeMap<Ai, Effort>,
    pub providers: BTreeMap<Provider, ProviderSettings>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ProviderSettings {
    pub price_cap: Usd,
    pub cloud: Cloud,
}
impl Default for ProviderSettings {
    fn default() -> Self {
        Self {
            price_cap: Usd::cents(120),
            cloud: Cloud::Secure,
        }
    }
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            idle_minutes: 30,
            longest_hours: 12,
            daily_budget: None,
            monthly_budget: None,
            stop_at_budget: true,
            ai: Ai::default(),
            gpu: GpuPreference::Any,
            context: Ai::default().facts().usual_context,
            port: EDITION.port,
            vpn: false,
            vpn_port: EDITION.vpn_port,
            image: None,
            opencode_default: EDITION.opencode_default,
            opencode_name: String::new(),
            auto_update: true,
            effort: BTreeMap::new(),
            providers: BTreeMap::new(),
        }
    }
}
impl Settings {
    pub const IDLE_MINUTES: [u32; 9] = [5, 10, 15, 20, 30, 45, 60, 90, 120];
    pub const LONGEST_HOURS: [u32; 8] = [1, 2, 4, 6, 8, 12, 16, 24];
    /// Usual steps to choose from. Any other amount works too.
    pub const DAILY_BUDGETS: [Option<Usd>; 7] = Self::dollars([1, 2, 5, 10, 25, 50]);
    pub const MONTHLY_BUDGETS: [Option<Usd>; 7] = Self::dollars([10, 25, 50, 100, 250, 500]);
    /// No limit, then these.
    const fn dollars(steps: [i64; 6]) -> [Option<Usd>; 7] {
        let mut all = [None; 7];
        let mut i = 0;
        while i < steps.len() {
            all[i + 1] = Some(Usd::cents(steps[i] * 100));
            i += 1;
        }
        all
    }
    /// The same settings for this model. Its usual context comes with it, unless the user chose one that works with both.
    pub fn with_ai(&self, ai: Ai) -> Self {
        let own = self.context != self.ai.facts().usual_context && self.context <= ai.longest_context();
        let context = if ai == self.ai || own {
            self.context
        } else {
            ai.facts().usual_context
        };
        Self {
            ai,
            context,
            ..self.clone()
        }
    }
    /// A file that somebody wrote by hand can ask for more than the model can do.
    pub fn possible(self) -> Self {
        let context = self.context.min(self.ai.longest_context());
        let effort = self.effort.into_iter().map(|(ai, e)| (ai, ai.resolve_effort(e))).collect();
        let vpn_port = if self.vpn_port == 0 { EDITION.vpn_port } else { self.vpn_port };
        let limit = |budget: Option<Usd>| budget.filter(|b| *b > Usd::ZERO);
        Self {
            context,
            daily_budget: limit(self.daily_budget),
            monthly_budget: limit(self.monthly_budget),
            effort,
            vpn_port,
            ..self
        }
    }
    /// The same settings with these spending limits. The first limit also switches the stop on, the last one that goes switches it
    /// off. In between it stays as it is, and `explicit_stop` always wins.
    pub fn with_budgets(self, daily: Option<Usd>, monthly: Option<Usd>, explicit_stop: Option<bool>) -> Self {
        let any = |s: &Self| s.daily_budget.is_some() || s.monthly_budget.is_some();
        let limit = |budget: Option<Usd>| budget.filter(|b| *b > Usd::ZERO);
        let before = any(&self);
        let next = Self {
            daily_budget: limit(daily),
            monthly_budget: limit(monthly),
            ..self
        };
        let after = any(&next);
        let usual = if before == after { next.stop_at_budget } else { after };
        Self {
            stop_at_budget: explicit_stop.unwrap_or(usual),
            ..next
        }
    }
    pub fn effort(&self, ai: Ai) -> Effort {
        self.effort
            .get(&ai)
            .copied()
            .map(|e| ai.resolve_effort(e))
            .unwrap_or(ai.facts().usual_effort)
    }
    pub fn with_effort(&self, ai: Ai, effort: Effort) -> Self {
        let effort = ai.resolve_effort(effort);
        if self.effort(ai) == effort {
            return self.clone();
        }
        let mut next = self.clone();
        next.effort.insert(ai, effort);
        next
    }
    pub fn address(&self) -> String {
        format!("http://127.0.0.1:{}/v1", self.port)
    }
    pub fn vpn_socks5(port: u16) -> String {
        format!("socks5h://127.0.0.1:{port}")
    }
    pub fn vpn_http(port: u16) -> String {
        format!("http://127.0.0.1:{port}")
    }
    pub fn vpn_socks5_address(&self) -> String {
        Self::vpn_socks5(self.vpn_port)
    }
    pub fn vpn_http_address(&self) -> String {
        Self::vpn_http(self.vpn_port)
    }
    pub fn provider(&self, p: Provider) -> ProviderSettings {
        self.providers.get(&p).cloned().unwrap_or_default()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn a_file_of_a_version_with_one_model_is_for_qwen() {
        let old = r#"{"idle_minutes":45,"longest_hours":4,"context":32768,"port":9000,"image":null,"opencode_default":false,"providers":{}}"#;
        let s: Settings = serde_json::from_str(old).unwrap();
        assert_eq!((s.ai, s.context, s.port), (Ai::Qwen, 32_768, 9000));
        assert_eq!(s.gpu, GpuPreference::Any, "a file without gpu defaults to Any");
        assert!(s.auto_update, "a file of a version without updates");
        assert!(s.opencode_name.is_empty(), "a file of a version without custom OpenCode name");
        assert!(!Settings::default().opencode_default, "provider-only by default");
        let new = serde_json::to_value(s.with_ai(Ai::Muse)).unwrap();
        assert_eq!((&new["model"], &new["context"]), (&"muse-q4".into(), &32_768.into()));
        assert_eq!(serde_json::from_value::<Settings>(new).unwrap().ai, Ai::Muse);
        let named = Settings {
            opencode_name: "Private 5090".into(),
            ..Settings::default()
        };
        let round_trip: Settings = serde_json::from_value(serde_json::to_value(&named).unwrap()).unwrap();
        assert_eq!(round_trip.opencode_name, "Private 5090");
    }
    #[test]
    fn a_new_model_brings_its_usual_context_but_keeps_a_chosen_one() {
        let usual = Settings::default();
        assert_eq!((usual.ai, usual.context), (Ai::Qwen, 65_536));
        let muse = usual.with_ai(Ai::Muse);
        assert_eq!((muse.ai, muse.context), (Ai::Muse, 131_072));
        assert_eq!(muse.with_ai(Ai::Qwen), usual, "there and back");
        let with = |s: &Settings, context| Settings { context, ..s.clone() };
        assert_eq!(with(&usual, 32_768).with_ai(Ai::Muse).context, 32_768);
        assert_eq!(with(&muse, 32_768).with_ai(Ai::Qwen).context, 32_768);
        assert_eq!(with(&muse, 262_144).with_ai(Ai::Qwen).context, 65_536, "Qwen cannot do that");
        assert_eq!(
            with(&muse, 262_144).with_ai(Ai::Muse).context,
            262_144,
            "the same model changes nothing"
        );
        assert_eq!(with(&usual, 262_144).possible().context, 131_072);
        assert_eq!(with(&usual, 49_152).possible().context, 49_152);
    }
    #[test]
    fn effort_is_remembered_per_model_and_backward_compatible() {
        let usual = Settings::default();
        assert_eq!((usual.effort(Ai::Qwen), usual.effort(Ai::Muse)), (Effort::High, Effort::Low));
        assert_eq!(usual.with_effort(Ai::Qwen, Effort::High), usual);
        let edited = usual
            .with_effort(Ai::Qwen, Effort::Off)
            .with_ai(Ai::Muse)
            .with_effort(Ai::Muse, Effort::XHigh)
            .with_ai(Ai::Qwen);
        assert_eq!(
            (edited.effort(Ai::Qwen), edited.effort(Ai::Muse)),
            (Effort::Off, Effort::XHigh)
        );
        // Invalid efforts resolve cleanly when set or hand-edited.
        assert_eq!(usual.with_effort(Ai::Qwen, Effort::Medium).effort(Ai::Qwen), Effort::High);
        assert_eq!(usual.with_effort(Ai::Muse, Effort::Off).effort(Ai::Muse), Effort::Low);
        let hand: Settings = serde_json::from_str(r#"{"effort":{"qwen4-q4":"medium","muse-q4":"off"}}"#).unwrap();
        assert_eq!((hand.effort(Ai::Qwen), hand.effort(Ai::Muse)), (Effort::High, Effort::Low));
        let clean = hand.possible();
        assert_eq!(clean.effort.get(&Ai::Qwen), Some(&Effort::High));
        assert_eq!(clean.effort.get(&Ai::Muse), Some(&Effort::Low));
        let round_trip: Settings = serde_json::from_value(serde_json::to_value(&edited).unwrap()).unwrap();
        assert_eq!(round_trip, edited);
    }
    #[test]
    fn vpn_is_off_by_default_and_backward_compatible() {
        let usual = Settings::default();
        assert!(!usual.vpn);
        assert_eq!(usual.vpn_port, EDITION.vpn_port);
        assert_eq!(
            usual.vpn_socks5_address(),
            format!("socks5h://127.0.0.1:{}", EDITION.vpn_port)
        );
        assert_eq!(usual.vpn_http_address(), format!("http://127.0.0.1:{}", EDITION.vpn_port));

        let legacy = r#"{"idle_minutes":30,"longest_hours":12,"context":65536,"port":8933,"providers":{}}"#;
        let parsed: Settings = serde_json::from_str(legacy).unwrap();
        assert!(!parsed.vpn);
        assert_eq!(parsed.vpn_port, EDITION.vpn_port);

        let enabled = Settings {
            vpn: true,
            vpn_port: 10_999,
            ..usual
        };
        let round_trip: Settings = serde_json::from_value(serde_json::to_value(&enabled).unwrap()).unwrap();
        assert_eq!(round_trip, enabled);
        assert_eq!(round_trip.vpn_socks5_address(), "socks5h://127.0.0.1:10999");
        assert_eq!(round_trip.vpn_http_address(), "http://127.0.0.1:10999");

        let zero_port = Settings { vpn_port: 0, ..enabled }.possible();
        assert_eq!(zero_port.vpn_port, EDITION.vpn_port);
        assert_eq!(
            Settings {
                vpn_port: 10_999,
                ..zero_port
            }
            .possible()
            .vpn_port,
            10_999
        );
    }
    #[test]
    fn gpu_preference_persists_and_defaults_to_any() {
        assert_eq!(Settings::default().gpu, GpuPreference::Any);
        for pref in GpuPreference::ALL {
            let s = Settings {
                gpu: pref,
                ..Settings::default()
            };
            let val = serde_json::to_value(&s).unwrap();
            assert_eq!(val["gpu"], pref.as_str());
            let back: Settings = serde_json::from_value(val).unwrap();
            assert_eq!(back.gpu, pref);
        }
    }
    #[test]
    fn the_first_limit_switches_the_stop_on_and_the_last_one_off() {
        let (five, fifty) = (Some(Usd::cents(500)), Some(Usd::cents(5_000)));
        let stops = |s: &Settings| s.stop_at_budget;
        // What the window leaves behind when the last limit goes.
        let none = Settings {
            stop_at_budget: false,
            ..Settings::default()
        };
        for (daily, monthly) in [(five, None), (None, fifty), (five, fifty)] {
            let first = none.clone().with_budgets(daily, monthly, None);
            assert_eq!(
                (first.daily_budget, first.monthly_budget, stops(&first)),
                (daily, monthly, true)
            );
            assert!(!stops(&first.with_budgets(None, None, None)), "the last one is gone");
        }
        // While there is one, the choice of the user stays.
        let warns = none.clone().with_budgets(five, None, Some(false));
        assert!(!stops(&warns));
        assert!(!stops(&warns.clone().with_budgets(five, fifty, None)));
        assert!(!stops(&warns.clone().with_budgets(None, fifty, None)));
        assert!(stops(&warns.with_budgets(five, fifty, Some(true))));
        // No limit before and after changes nothing, and zero is no limit.
        assert_eq!(none.clone().with_budgets(Some(Usd::ZERO), None, None), none);
        assert_eq!(Settings::default().with_budgets(None, None, None), Settings::default());
    }
    #[test]
    fn spending_limits_are_off_until_somebody_sets_one() {
        let old: Settings = serde_json::from_str(r#"{"idle_minutes":30,"port":8933,"providers":{}}"#).unwrap();
        assert_eq!((old.daily_budget, old.monthly_budget, old.stop_at_budget), (None, None, true));
        let set = Settings {
            daily_budget: Some(Usd::cents(500)),
            monthly_budget: Some(Usd::cents(2_550)),
            stop_at_budget: false,
            ..Settings::default()
        };
        let there: Settings = serde_json::from_value(serde_json::to_value(&set).unwrap()).unwrap();
        assert_eq!(there, set);
        assert_eq!(set.clone().possible(), set);
        // Nothing and less than nothing is no limit.
        for odd in [Usd::ZERO, Usd::cents(-1)] {
            let by_hand = Settings {
                daily_budget: Some(odd),
                monthly_budget: Some(odd),
                ..Settings::default()
            };
            assert_eq!(by_hand.possible(), Settings::default());
        }
        let shown = |steps: [Option<Usd>; 7]| steps.map(|s| s.map_or("off".into(), |s| s.to_string()));
        let daily = ["off", "$1.00", "$2.00", "$5.00", "$10.00", "$25.00", "$50.00"];
        assert_eq!(shown(Settings::DAILY_BUDGETS), daily);
        let monthly = ["off", "$10.00", "$25.00", "$50.00", "$100.00", "$250.00", "$500.00"];
        assert_eq!(shown(Settings::MONTHLY_BUDGETS), monthly);
    }
}
