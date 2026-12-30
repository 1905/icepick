//! Reads model chunks from private R2 buckets with temporary credentials.
//!
//! The pod gets one signed token (JWT) per bucket in `ICEPICK_MODEL_R2`. The S3 secret
//! and session token are derived from it, as Cloudflare documents:
//! <https://developers.cloudflare.com/r2/api/s3/temporary-credentials/>
//! Nothing here puts a token, a key or a full URL into an error or a log line.
use crate::{
    Error, Result,
    download::tuning,
    source::{BoxRead, Source, body, range_total},
};
use async_trait::async_trait;
use base64::Engine;
use chrono::{DateTime, Utc};
use ring::hmac;
use sha2::{Digest, Sha256};
use std::{fmt, sync::Arc, time::Duration};

pub const ENV: &str = "ICEPICK_MODEL_R2";
/// A request signed this close to the expiry could arrive too late.
const EXPIRY_MARGIN: Duration = Duration::from_secs(30);
const MAX_REGIONS: usize = 8;

/// Credentials for one region. `Debug` shows no secret.
#[derive(Clone)]
pub struct Region {
    pub label: String,
    bucket: String,
    endpoint: String,
    access_key: String,
    secret_key: String,
    session: String,
    expires: DateTime<Utc>,
}
impl fmt::Debug for Region {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Region")
            .field("label", &self.label)
            .field("bucket", &self.bucket)
            .field("expires", &self.expires)
            .finish_non_exhaustive()
    }
}

/// Parses `region:jwt,...`. Errors name the region or the position, never the value.
pub fn parse(text: &str) -> Result<Vec<Region>> {
    let mut out: Vec<Region> = Vec::new();
    for (i, item) in text.split(',').filter(|t| !t.trim().is_empty()).enumerate() {
        let bad = |what: &str| Error::msg(format!("config: {ENV}: entry {}: {what}", i + 1));
        let (label, token) = item.trim().split_once(':').ok_or_else(|| bad("want region:token"))?;
        if label.is_empty() || label.len() > 16 || !label.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
            return Err(bad("invalid region name"));
        }
        if out.iter().any(|r| r.label == label) || out.len() == MAX_REGIONS {
            return Err(bad("too many regions or a repeated one"));
        }
        out.push(region(label, token).ok_or_else(|| bad("invalid token"))?);
    }
    Ok(out)
}
fn region(label: &str, token: &str) -> Option<Region> {
    #[derive(serde::Deserialize)]
    struct Claims {
        bucket: String,
        iss: String,
        aud: String,
        exp: i64,
    }
    let part = token.split('.').nth(1)?;
    let claims = base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(part).ok()?;
    let c: Claims = serde_json::from_slice(&claims).ok()?;
    // The host comes from our own signed token. Plain HTTP is for local tests only.
    let loopback = c.aud.starts_with("127.0.0.1:");
    let endpoint = format!("{}://{}", if loopback { "http" } else { "https" }, c.aud);
    let url = url::Url::parse(&endpoint).ok()?;
    if url.path() != "/" || url.query().is_some() || !url.username().is_empty() {
        return None;
    }
    let plain = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"-._".contains(&b));
    if !plain(&c.bucket) || !plain(&c.iss) {
        return None;
    }
    Some(Region {
        label: label.into(),
        bucket: c.bucket,
        endpoint,
        access_key: c.iss,
        secret_key: hex::encode(Sha256::digest(token.as_bytes())),
        session: base64::engine::general_purpose::STANDARD.encode(format!("jwt/{token}")),
        expires: DateTime::from_timestamp(c.exp, 0)?,
    })
}

fn mac(key: &[u8], data: &str) -> hmac::Tag {
    hmac::sign(&hmac::Key::new(hmac::HMAC_SHA256, key), data.as_bytes())
}
/// What a Signature Version 4 `Authorization` header covers for one GET.
pub(crate) struct Signing<'a> {
    pub access_key: &'a str,
    pub secret_key: &'a str,
    pub region: &'a str,
    pub service: &'a str,
    pub path: &'a str,
    /// Lowercase names, sorted. Must contain `host` and `x-amz-date`.
    pub headers: &'a [(&'a str, &'a str)],
    pub payload_hash: &'a str,
    /// `YYYYMMDDTHHMMSSZ`
    pub date: &'a str,
}
impl Signing<'_> {
    /// AWS Signature Version 4 for a request without a query string.
    pub(crate) fn authorization(&self) -> String {
        let headers: String = self.headers.iter().map(|(k, v)| format!("{k}:{}\n", v.trim())).collect();
        let names: Vec<_> = self.headers.iter().map(|(k, _)| *k).collect();
        let names = names.join(";");
        let request = format!("GET\n{}\n\n{headers}\n{names}\n{}", self.path, self.payload_hash);
        let day = &self.date[..8];
        let scope = format!("{day}/{}/{}/aws4_request", self.region, self.service);
        let to_sign = format!(
            "AWS4-HMAC-SHA256\n{}\n{scope}\n{}",
            self.date,
            hex::encode(Sha256::digest(request.as_bytes()))
        );
        let key = [day, self.region, self.service, "aws4_request"]
            .iter()
            .fold(format!("AWS4{}", self.secret_key).into_bytes(), |key, part| {
                mac(&key, part).as_ref().to_vec()
            });
        format!(
            "AWS4-HMAC-SHA256 Credential={}/{scope}, SignedHeaders={names}, Signature={}",
            self.access_key,
            hex::encode(mac(&key, &to_sign))
        )
    }
}

/// One model file in one region: `models/{sha256}/{nnn}`, one object per chunk.
pub struct R2Source {
    region: Arc<Region>,
    http: reqwest::Client,
    sha: String,
    size: i64,
}
impl R2Source {
    pub fn new(region: Arc<Region>, http: reqwest::Client, sha: &str, size: i64) -> Self {
        Self {
            region,
            http,
            sha: sha.into(),
            size,
        }
    }
    /// A signed request must never follow a redirect: it would carry the token along.
    pub fn client() -> reqwest::Client {
        crate::http::builder()
            .http1_only()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .expect("R2 HTTP client")
    }
}
impl fmt::Display for R2Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "r2 {}", self.region.label)
    }
}
#[async_trait]
impl Source for R2Source {
    async fn open(&self, offset: i64, len: i64) -> Result<(BoxRead, i64)> {
        let chunk = tuning().chunk;
        let n = offset / chunk;
        let object = (self.size - n * chunk).min(chunk);
        let from = offset - n * chunk;
        if offset < 0 || len <= 0 || from + len > object {
            return Err(Error::Permanent(format!(
                "{self}: range {offset}+{len} is not inside one {chunk}-byte chunk"
            )));
        }
        let now = Utc::now();
        if now + EXPIRY_MARGIN >= self.region.expires {
            return Err(Error::Denied(format!("{self}: credentials expired")));
        }
        let r = &self.region;
        let path = format!("/{}/models/{}/{n:03}", r.bucket, self.sha);
        let url = url::Url::parse(&format!("{}{path}", r.endpoint))
            .map_err(|_| Error::Permanent(format!("{self}: invalid object path")))?;
        let host = &url[url::Position::BeforeHost..url::Position::AfterPort];
        let date = now.format("%Y%m%dT%H%M%SZ").to_string();
        let range = format!("bytes={from}-{}", from + len - 1);
        const UNSIGNED: &str = "UNSIGNED-PAYLOAD";
        let authorization = Signing {
            access_key: &r.access_key,
            secret_key: &r.secret_key,
            region: "auto",
            service: "s3",
            path: &path,
            headers: &[
                ("host", host),
                ("range", &range),
                ("x-amz-content-sha256", UNSIGNED),
                ("x-amz-date", &date),
                ("x-amz-security-token", &r.session),
            ],
            payload_hash: UNSIGNED,
            date: &date,
        }
        .authorization();
        let secret = |v: &str| {
            let mut v = reqwest::header::HeaderValue::from_str(v)
                .map_err(|_| Error::Permanent(format!("{self}: invalid credentials")))?;
            v.set_sensitive(true);
            Ok::<_, Error>(v)
        };
        let request = self
            .http
            .get(url)
            .header("range", &range)
            .header("x-amz-content-sha256", UNSIGNED)
            .header("x-amz-date", &date)
            .header("x-amz-security-token", secret(&r.session)?)
            .header("authorization", secret(&authorization)?);
        let stall = tuning().stall;
        let response = tokio::time::timeout(stall, request.send())
            .await
            .map_err(|_| Error::msg(format!("{self}: no response headers after {stall:?}")))?
            .map_err(|e| Error::msg(format!("{self}: {}", e.without_url())))?;
        match response.status().as_u16() {
            206 => {
                let total = range_total(
                    response
                        .headers()
                        .get("content-range")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or_default(),
                );
                if total != object {
                    return Err(Error::Permanent(format!(
                        "{self}: chunk {n} has {total} bytes, want {object}"
                    )));
                }
                Ok((body(response), self.size))
            }
            // R2 answers 400 for a malformed or expired session token, else 401 or 403.
            status @ (400 | 401 | 403) => Err(Error::Denied(format!("{self}: HTTP {status}{}", error_code(response).await))),
            status @ (429 | 500..=599) => Err(Error::msg(format!("{self}: HTTP {status}"))),
            status => Err(Error::Permanent(format!("{self}: chunk {n}: HTTP {status}"))),
        }
    }
}
/// Only the S3 error code. The rest of the body can repeat the key and the signature.
async fn error_code(response: reqwest::Response) -> String {
    let text = tokio::time::timeout(Duration::from_secs(5), response.text()).await;
    let Ok(Ok(text)) = text else {
        return String::new();
    };
    text.split_once("<Code>")
        .and_then(|(_, rest)| rest.split_once("</Code>"))
        .map(|(code, _)| code)
        .filter(|c| c.len() <= 40 && c.bytes().all(|b| b.is_ascii_alphabetic()))
        .map(|c| format!(" {c}"))
        .unwrap_or_default()
}

#[cfg(test)]
pub(crate) fn mint_test_env(
    account: &str,
    access: &str,
    secret: &str,
    buckets: &[(&str, &str)],
    now: DateTime<Utc>,
    ttl: Duration,
) -> String {
    use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
    use ring::hmac;
    let key = hmac::Key::new(hmac::HMAC_SHA256, secret.as_bytes());
    let header = URL_SAFE_NO_PAD.encode(br#"{"alg":"HS256","typ":"JWT"}"#);
    buckets
        .iter()
        .map(|(label, bucket)| {
            let claims = serde_json::json!({
                "bucket": bucket,
                "actions": ["GetObject"],
                "paths": {"prefixPaths": ["models/"], "objectPaths": []},
                "sub": account,
                "iss": access,
                "aud": format!("{account}.r2.cloudflarestorage.com"),
                "iat": now.timestamp() - 60,
                "exp": now.timestamp() + ttl.as_secs() as i64,
            });
            let body = format!("{header}.{}", URL_SAFE_NO_PAD.encode(claims.to_string().as_bytes()));
            let sig = hmac::sign(&key, body.as_bytes());
            format!("{label}:{body}.{}", URL_SAFE_NO_PAD.encode(sig))
        })
        .collect::<Vec<_>>()
        .join(",")
}

#[cfg(test)]
mod tests {
    use super::*;
    const EMPTY: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

    /// awslabs/aws-c-auth, tests/aws-signing-test-suite/v4/get-vanilla{,-with-session-token}
    #[test]
    fn aws_signing_test_suite_vectors() {
        let mut s = Signing {
            access_key: "AKIDEXAMPLE",
            secret_key: "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
            region: "us-east-1",
            service: "service",
            path: "/",
            headers: &[("host", "example.amazonaws.com"), ("x-amz-date", "20150830T123600Z")],
            payload_hash: EMPTY,
            date: "20150830T123600Z",
        };
        assert_eq!(
            s.authorization(),
            "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31"
        );
        s.headers = &[
            ("host", "example.amazonaws.com"),
            ("x-amz-date", "20150830T123600Z"),
            (
                "x-amz-security-token",
                "6e86291e8372ff2a2260956d9b8aae1d763fbf315fa00fa31553b73ebf194267",
            ),
        ];
        assert_eq!(
            s.authorization(),
            "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date;x-amz-security-token, Signature=07ec1639c89043aa0e3e2de82b96708f198cceab042d4a97044c66dd9f74e7f8"
        );
    }

    /// The ranged "GET Object" example in the Amazon S3 API reference, sig-v4-header-based-auth.
    #[test]
    fn s3_ranged_get_example() {
        let s = Signing {
            access_key: "AKIAIOSFODNN7EXAMPLE",
            secret_key: "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
            region: "us-east-1",
            service: "s3",
            path: "/test.txt",
            headers: &[
                ("host", "examplebucket.s3.amazonaws.com"),
                ("range", "bytes=0-9"),
                ("x-amz-content-sha256", EMPTY),
                ("x-amz-date", "20130524T000000Z"),
            ],
            payload_hash: EMPTY,
            date: "20130524T000000Z",
        };
        assert!(s.authorization().ends_with(
            "SignedHeaders=host;range;x-amz-content-sha256;x-amz-date, Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"
        ));
    }

    #[test]
    fn parse_errors_and_debug_never_show_the_token() {
        let env = mint_test_env(
            "account",
            "parentaccess",
            "parentsecret",
            &[
                ("weur", "icepick-models-weur"),
                ("enam", "icepick-models-enam"),
                ("wnam", "icepick-models-wnam"),
                ("apac", "icepick-models-apac"),
            ],
            Utc::now(),
            Duration::from_secs(60),
        );
        let regions = parse(&env).unwrap();
        assert_eq!(regions.len(), 4);
        assert_eq!(regions[0].endpoint, "https://account.r2.cloudflarestorage.com");
        assert_eq!(regions[3].bucket, "icepick-models-apac");
        let shown = format!("{regions:?}");
        for r in &regions {
            assert!(!shown.contains(&r.secret_key) && !shown.contains(&r.session));
        }
        assert!(!shown.contains("parentaccess"));
        assert!(parse("").unwrap().is_empty());
        let twice = format!("{env},{}", env.split(',').next().unwrap());
        for bad in ["weur", "weur:SECRET", "we ur:SECRET", "weur:a.SECRET.c", &twice] {
            let e = parse(bad).unwrap_err().to_string();
            assert!(e.starts_with("config: ICEPICK_MODEL_R2: entry "), "{e}");
            assert!(!e.contains("SECRET") && !e.contains("eyJ"), "{e}");
        }
    }
}
