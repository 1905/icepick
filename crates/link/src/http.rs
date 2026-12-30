use icepick_model::{Error, Result};

/// Reads an answer of at most `limit` bytes. The other side is a stranger, also on our own machine.
pub async fn body(mut response: reqwest::Response, limit: usize) -> Result<Vec<u8>> {
    let mut all = Vec::new();
    while let Some(part) = response.chunk().await.map_err(|e| silent(&e))? {
        if all.len() + part.len() > limit {
            return Err(Error::Other("an answer is too large".into()));
        }
        all.extend_from_slice(&part);
    }
    Ok(all)
}
/// Without the URL: it can be a link with a signature.
pub fn silent(e: &reqwest::Error) -> Error {
    Error::Silent(
        if e.is_timeout() {
            "it takes too long"
        } else {
            "no connection"
        }
        .into(),
    )
}
