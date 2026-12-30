//! RunPod, Vast and Lium behind [`ProviderApi`]: what is free, what it costs, rent one, list ours, delete one.
//!
//! The rule above all others: a rented pod is never lost. [`ProviderApi::rent`] answers with the pod, with an error that proves
//! that nothing is rented, or with [`Error::MaybeRented`]. Let it run to its end: a dropped call cannot look for its pod.
#![cfg_attr(test, allow(clippy::unwrap_used))]

mod http;
mod lium;
mod names;
mod places;
mod runpod;
#[cfg(test)]
mod testing;
mod vast;

use chrono::{DateTime, NaiveDateTime, Utc};
use http::{Failure, Http};
use icepick_model::{
    EDITION, Edition, Error, Provider, Result, Secret, Time,
    ports::{Pod, ProviderApi, Providers, is_boot_id},
};
use serde_json::Value;
use std::{sync::Arc, time::Duration};

/// The real providers.
pub struct Cloud {
    client: reqwest::Client,
}
impl Cloud {
    pub fn new() -> Self {
        Self { client: http::client() }
    }
}
impl Default for Cloud {
    fn default() -> Self {
        Self::new()
    }
}
impl Providers for Cloud {
    fn open(&self, provider: Provider, key: &Secret) -> Arc<dyn ProviderApi> {
        let http = |base: &str| Http::new(self.client.clone(), provider, base, key.clone());
        match provider {
            Provider::RunPod => Arc::new(runpod::RunPod(http(&place("https://api.runpod.io/v2")))),
            Provider::Vast => Arc::new(vast::Vast(http(&place("https://console.vast.ai")))),
            Provider::Lium => Arc::new(lium::Lium::new(http(&place("https://lium.io/api")))),
        }
    }
}

#[cfg(not(feature = "try"))]
fn place(address: &str) -> String {
    address.into()
}
/// `https://lium.io/api` lies at `http://127.0.0.1:9000/lium.io/api` there.
#[cfg(feature = "try")]
fn place(address: &str) -> String {
    match std::env::var("ICEPICK_TRY_WORLD") {
        Ok(world) => address.replace("https:/", &world),
        Err(_) => address.into(),
    }
}

/// The image needs CUDA 12.8.
const MIN_CUDA: f64 = 12.8;
/// The model is 36 GB: at this speed a start takes 27 minutes, and the machine gives up after 40.
const MIN_MBPS: u32 = 200;
/// The SSH server of the image listens here.
const SSH_PORT: u16 = 2222;

/// The name of a pod carries its `boot_id`. An id that [`boot_id`] would not find again is refused before anything is rented.
/// The part before it says which Icepick has rented it.
fn pod_name(boot_id: &str) -> Result<String> {
    if is_boot_id(boot_id) {
        Ok(name_from(EDITION, boot_id))
    } else {
        Err(Error::Other(
            "the mark of this session is not valid, so nothing was done".into(),
        ))
    }
}
fn name_from(edition: &Edition, boot_id: &str) -> String {
    format!("{}-{boot_id}", edition.id)
}
/// `None`: this pod is not ours. It can be one of the other Icepick, which nobody here may count, stop or delete.
fn boot_id(name: &str) -> Option<&str> {
    boot_id_from(EDITION, name)
}
fn boot_id_from<'a>(edition: &Edition, name: &'a str) -> Option<&'a str> {
    let id = name.strip_prefix(edition.id)?.strip_prefix('-')?;
    is_boot_id(id).then_some(id)
}
/// A pod or an offer as part of an address.
fn in_address(id: &str) -> Result<&str> {
    let plain = |b: u8| b.is_ascii_alphanumeric() || b == b'-';
    if !id.is_empty() && id.bytes().all(plain) {
        Ok(id)
    } else {
        Err(Error::Other("the provider does not know such a GPU".into()))
    }
}

/// After a rent request without a clear answer: the pod can show up a little later. Finds it by its mark.
async fn find_rented(api: &impl ProviderApi, pauses: &[Duration], boot_id: &str, failure: Failure) -> Result<Pod> {
    for pause in pauses {
        tokio::time::sleep(*pause).await;
        if let Ok(pods) = api.pods().await
            && let Some(pod) = pods.into_iter().find(|p| p.boot_id == boot_id)
        {
            return Ok(pod);
        }
    }
    Err(Error::MaybeRented(failure.text))
}

/// A port of the machine: a number, or text with a number.
fn port(value: &Value) -> Option<u16> {
    match value {
        Value::String(text) => text.parse().ok(),
        _ => value.as_u64()?.try_into().ok(),
    }
}

/// Lium sends UTC without a zone. A pod without a readable time counts from now.
fn time(text: Option<&str>) -> Time {
    let text = text.unwrap_or_default();
    let zoned = DateTime::parse_from_rfc3339(text).map(|t| t.with_timezone(&Utc));
    zoned
        .or_else(|_| NaiveDateTime::parse_from_str(text, "%Y-%m-%dT%H:%M:%S%.f").map(|t| t.and_utc()))
        .unwrap_or_else(|_| Utc::now())
}

#[cfg(test)]
mod tests {
    use super::*;
    use icepick_model::edition::{DEV, ICEPICK};

    #[test]
    fn only_our_names_carry_a_boot_id() {
        const BOOT: &str = "0123456789abcdef";
        assert_eq!(boot_id(&pod_name(BOOT).unwrap()), Some(BOOT));
        for (edition, name, others) in [
            (
                &ICEPICK,
                "icepick-0123456789abcdef",
                ["icepick-dev-0123456789abcdef", "icepick-dev-"],
            ),
            (
                &DEV,
                "icepick-dev-0123456789abcdef",
                ["icepick-0123456789abcdef", "icepick-dev"],
            ),
        ] {
            assert_eq!(
                (name_from(edition, BOOT).as_str(), boot_id_from(edition, name)),
                (name, Some(BOOT))
            );
            for other in [
                "other",
                "other-0123456789abcdef",
                "icepick",
                "icepick-",
                "icepick-mine",
                "my-icepick-0123456789abcdef",
            ]
            .into_iter()
            .chain(others)
            {
                assert_eq!(boot_id_from(edition, other), None, "{}: {other}", edition.name);
            }
        }
        for bad in ["", "0123", "0123456789ABCDEF", "0123456789abcde/"] {
            assert!(pod_name(bad).is_err(), "{bad}");
        }
    }
    #[test]
    fn an_address_takes_no_foreign_parts() {
        assert_eq!(in_address("7h9k2m4n6p").unwrap(), "7h9k2m4n6p");
        for bad in ["", "a/b", "a?b", "..", "a b", "a%2fb"] {
            assert!(in_address(bad).is_err(), "{bad}");
        }
    }
    #[test]
    fn times_with_and_without_a_zone() {
        let want: Time = "2026-12-20T08:00:00.5Z".parse().unwrap();
        assert_eq!(time(Some("2026-12-20T08:00:00.500")), want);
        assert_eq!(time(Some("2026-12-20T16:00:00.5+08:00")), want);
        assert!((Utc::now() - time(None)).num_seconds() < 5);
        assert!((Utc::now() - time(Some("soon"))).num_seconds() < 5);
    }
}
