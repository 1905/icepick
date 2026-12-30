//! The programs of this computer that we need, and what to do if one is missing.
use std::path::PathBuf;

/// Windows brings its own `ssh`. The one of Git comes first in some shells, but it looks at files in another way.
pub fn ssh(name: &str) -> PathBuf {
    // integration test harness/line.sh tries other versions.
    #[cfg(test)]
    if let Some(other) = std::env::var_os("ICEPICK_SSH") {
        return PathBuf::from(other).join(name).with_extension("exe");
    }
    let own = std::env::var_os("SystemRoot").filter(|_| cfg!(windows));
    let own = own.map(|root| PathBuf::from(root).join(r"System32\OpenSSH").join(name).with_extension("exe"));
    own.filter(|file| file.is_file()).unwrap_or_else(|| name.into())
}
/// Follows a sentence that says that OpenSSH is missing.
pub const GET_SSH: &str = if cfg!(windows) {
    " Windows has it: open Settings, search for \"optional features\" and add \"OpenSSH Client\"."
} else {
    ""
};
