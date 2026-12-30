//! Where new versions come from. docs/updates.md says what leaves this computer for that.
use crate::list::Package;
use icepick_model::{EDITION, edition::FILES};
use reqwest::{Client, Response, StatusCode, redirect::Policy};
use ring::digest::{Context, SHA256};
use std::{fmt::Write, path::Path, time::Duration};
use tokio::io::AsyncWriteExt;

const LIST: &str = "latest.json";
const LONGEST_LIST: usize = 256 << 10;

/// The GitHub Releases download endpoint with `latest.json` and the packages side by side, for everybody.
pub struct Source(pub String);

impl Source {
    pub fn usual() -> Self {
        #[cfg(feature = "try")]
        if let Ok(server) = std::env::var("ICEPICK_UPDATE_TEST_SERVER") {
            return Self(server);
        }
        Self(format!("{FILES}/{}", EDITION.folder))
    }
    /// For whoever installs it by hand.
    pub fn page(&self, package: &Package) -> String {
        format!("{}/{}", self.0, package.name)
    }

    /// The list of the newest version. The error is for the log.
    pub async fn latest(&self) -> Result<Vec<u8>, String> {
        body(self.open(LIST).await?, LONGEST_LIST).await
    }
    /// Loads a package and looks at its size and its checksum. After an error nobody may use the file.
    pub async fn load(&self, package: &Package, to: &Path) -> Result<(), String> {
        let mut answer = self.open(&package.name).await?;
        let on_disk = |e: std::io::Error| format!("the file cannot be written: {e}");
        let mut file = tokio::fs::File::create(to).await.map_err(on_disk)?;
        let (mut size, mut sum) = (0, Context::new(&SHA256));
        while let Some(part) = answer.chunk().await.map_err(|e| silent(&e))? {
            size += part.len() as u64;
            if size > package.size {
                return Err("the file is larger than the list says".into());
            }
            sum.update(&part);
            file.write_all(&part).await.map_err(on_disk)?;
        }
        file.sync_all().await.map_err(on_disk)?;
        if size != package.size {
            return Err("the download broke off".into());
        }
        if hex(sum) != package.sha256 {
            return Err("the file has a wrong checksum".into());
        }
        Ok(())
    }

    async fn open(&self, name: &str) -> Result<Response, String> {
        // Only HTTPS, and redirects are allowed strictly to GitHub Releases and its asset hosts.
        let redirects = Policy::custom(|attempt| {
            if attempt.previous().len() >= 5 {
                attempt.stop()
            } else if is_allowed_redirect(attempt.url()) {
                attempt.follow()
            } else {
                attempt.stop()
            }
        });
        let web = Client::builder().user_agent("icepick").redirect(redirects);
        let web = web.https_only(!cfg!(any(test, feature = "try")));
        let web = web
            .connect_timeout(Duration::from_secs(20))
            .read_timeout(Duration::from_secs(30))
            .build()
            .map_err(|_| "the system has no usable TLS")?;
        let answer = web.get(format!("{}/{name}", self.0)).send().await.map_err(|e| silent(&e))?;
        if answer.status() == StatusCode::OK {
            Ok(answer)
        } else {
            Err(format!("the server said {}", answer.status().as_u16()))
        }
    }
}

fn is_allowed_redirect(url: &reqwest::Url) -> bool {
    url.scheme() == "https"
        && matches!(
            url.host_str(),
            Some("github.com" | "objects.githubusercontent.com" | "release-assets.githubusercontent.com")
        )
}
fn silent(e: &reqwest::Error) -> String {
    if e.is_timeout() {
        "it takes too long"
    } else {
        "no connection"
    }
    .into()
}
async fn body(mut answer: Response, limit: usize) -> Result<Vec<u8>, String> {
    let mut all = vec![];
    while let Some(part) = answer.chunk().await.map_err(|e| silent(&e))? {
        if all.len() + part.len() > limit {
            return Err("the answer is too long".into());
        }
        all.extend_from_slice(&part);
    }
    Ok(all)
}
pub fn hex(sum: Context) -> String {
    sum.finish().as_ref().iter().fold(String::new(), |mut text, b| {
        let _ = write!(text, "{b:02x}");
        text
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::list::testing::sum;
    use wiremock::{Mock, MockServer, ResponseTemplate, matchers::path};

    fn package(content: &[u8]) -> Package {
        Package {
            name: "icepick.zip".into(),
            size: content.len() as u64,
            sha256: sum(content),
        }
    }
    async fn give(server: &MockServer, at: &str, answer: ResponseTemplate) {
        Mock::given(path(at)).respond_with(answer).mount(server).await;
    }
    fn text(body: &str) -> ResponseTemplate {
        ResponseTemplate::new(200).set_body_string(body)
    }
    #[tokio::test]
    async fn a_package_counts_only_if_it_is_the_one_of_the_list() {
        let (server, dir) = (MockServer::start().await, tempfile::tempdir().unwrap());
        give(&server, "/latest.json", text("the list")).await;
        give(&server, "/icepick.zip", text("the package")).await;
        let source = Source(server.uri());
        assert_eq!(source.latest().await.unwrap(), b"the list");
        let to = dir.path().join("part");
        source.load(&package(b"the package"), &to).await.unwrap();
        assert_eq!(std::fs::read(&to).unwrap(), b"the package");
        for (other, why) in [
            (&b"the other p"[..], "wrong checksum"),
            (b"short", "larger"),
            (b"the package and more", "broke off"),
        ] {
            let error = source.load(&package(other), &to).await.unwrap_err();
            assert!(error.contains(why), "{error}");
        }
        assert_eq!(source.page(&package(b"")), format!("{}/icepick.zip", server.uri()));
        // No name of the user or the computer, only the name of the program.
        for request in server.received_requests().await.unwrap() {
            assert_eq!(request.headers["user-agent"], "icepick");
            let known = ["accept", "accept-encoding", "host", "user-agent"];
            assert!(
                request.headers.keys().all(|name| known.contains(&name.as_str())),
                "{:?}",
                request.headers
            );
        }
        let missing = Package {
            name: "other.zip".into(),
            ..package(b"")
        };
        assert_eq!(source.load(&missing, &to).await.unwrap_err(), "the server said 404");
    }
    #[tokio::test]
    async fn a_server_that_sends_us_elsewhere_or_talks_too_much_is_not_followed() {
        let server = MockServer::start().await;
        let away = ResponseTemplate::new(302).insert_header("location", "http://127.0.0.1:1/latest.json");
        give(&server, "/away/latest.json", away).await;
        give(&server, "/long/latest.json", text(&"x".repeat(LONGEST_LIST + 1))).await;
        let of = async |folder: &str| Source(server.uri() + folder).latest().await;
        assert_eq!(of("/away").await, Err("the server said 302".into()));
        assert_eq!(of("/long").await, Err("the answer is too long".into()));
        let nobody = Source("http://127.0.0.1:1".into());
        assert_eq!(nobody.latest().await.err(), Some("no connection".into()));
    }

    #[test]
    fn redirects_only_follow_https_github_release_hosts() {
        let ok = |u: &str| is_allowed_redirect(&reqwest::Url::parse(u).unwrap());
        assert!(ok("https://github.com/1905/icepick/releases/download/v0.5.1/latest.json"));
        assert!(ok(
            "https://objects.githubusercontent.com/github-production-release-asset/foo"
        ));
        assert!(ok(
            "https://release-assets.githubusercontent.com/github-production-release-asset/bar"
        ));
        assert!(!ok("http://github.com/1905/icepick/releases/download/v0.5.1/latest.json"));
        assert!(!ok("https://example.com/latest.json"));
        assert!(!ok("https://evilgithub.com/latest.json"));
        assert!(!ok("http://127.0.0.1:1/latest.json"));
    }
}
