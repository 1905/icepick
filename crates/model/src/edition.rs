//! Which of the two Icepicks this program is. Everything that tells them apart stands here, and nowhere else is a question about it.
//!
//! `Icepick` is for users: a tag on `main`. `Icepick Dev` is for tries: every push to the branch `dev`. Both can run at the same time on one
//! computer, also with the same accounts, and know nothing of each other. The build chooses: `ICEPICK_EDITION=dev`, or not set.
//!
//! The scripts in `packaging` read the values that they need from this file (`edition.sh`, `latest.py`), so each one stays on its own line.

/// Public GitHub Releases base for desktop packages and signed update manifests (no login required).
pub const FILES: &str = "https://github.com/1905/icepick/releases";

#[derive(Debug, PartialEq, Eq)]
pub struct Edition {
    /// For people. Also the name of the app, and of its folder on a Mac and on Windows.
    pub name: &'static str,
    /// For programs: the folder on Linux, the start of the name of each rented GPU, the entry in OpenCode, the server of
    /// `icepick mcp`, and how a shell calls the terminal program.
    pub id: &'static str,
    /// How a Mac knows the app.
    pub bundle: &'static str,
    /// Of the address on this computer, until the user takes another one.
    pub port: u16,
    /// Local loopback port of the optional GPU VPN exit proxy, until the user takes another one.
    pub vpn_port: u16,
    /// OpenCode opens with our model, until the user says something else with the switch that has these words.
    pub opencode_default: bool,
    pub opencode_words: &'static str,
    /// Looks for the keys and the settings of the programs before it, and takes them away from there.
    pub takes_over: bool,
    /// The logo has a second word and the sign in the menu bar lies on a plate, so that nobody takes one Icepick for the other.
    pub marked: bool,
    /// The folder at [`FILES`] with the newest version, its list and the packages.
    pub folder: &'static str,
    /// The fixed tag in its lists. `None`: that of each version.
    pub release: Option<&'static str>,
    /// Seconds between two looks for a new version.
    pub looks_every: i64,
    /// The first line of what is signed, so that a list for one Icepick is never one for the other.
    pub list: &'static str,
    /// The public half of the key that signs the lists. The other half is only on the build machine and in the backup of its owner.
    pub list_key: &'static str,
}

pub const ICEPICK: Edition = Edition {
    name: "Icepick",
    id: "icepick",
    bundle: "sh.icepick.app",
    port: 8933,
    vpn_port: 10808,
    opencode_default: false,
    opencode_words: "Set Icepick as default in OpenCode",
    takes_over: true,
    marked: false,
    folder: "latest/download",
    release: None,
    looks_every: 3600,
    list: "Icepick update list 1\n",
    list_key: include_str!("../../update/src/key.pub"),
};
pub const DEV: Edition = Edition {
    name: "Icepick Dev",
    id: "icepick-dev",
    bundle: "sh.icepick.app.dev",
    port: 8934,
    vpn_port: 10809,
    opencode_default: false,
    opencode_words: "Set Icepick Dev as default in OpenCode",
    takes_over: false,
    marked: true,
    folder: "download/icepick-dev",
    release: Some("icepick-dev"),
    looks_every: 300,
    list: "Icepick Dev update list 1\n",
    list_key: include_str!("../../update/src/key-dev.pub"),
};

/// The one thing that a program knows about the other Icepick: which entry in OpenCode is its own. `packaging/check.sh` looks for the rest.
pub const IDS: [&str; 2] = [ICEPICK.id, DEV.id];

/// This one.
pub const EDITION: &Edition = match option_env!("ICEPICK_EDITION") {
    None => &ICEPICK,
    Some(name) => match name.as_bytes() {
        b"" => &ICEPICK,
        b"dev" => &DEV,
        _ => panic!("ICEPICK_EDITION is dev, or not set"),
    },
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Installed programs, rented GPUs and files of users know these values. Whoever changes one of the first Icepick loses them.
    #[test]
    fn every_value_of_both() {
        let Edition {
            name,
            id,
            bundle,
            port,
            vpn_port,
            opencode_default,
            opencode_words,
            takes_over,
            marked,
            folder,
            release,
            looks_every,
            list,
            list_key,
        } = ICEPICK;
        assert_eq!(
            (name, id, bundle, port, vpn_port),
            ("Icepick", "icepick", "sh.icepick.app", 8933, 10808)
        );
        assert_eq!((opencode_default, takes_over, marked), (false, true, false));
        assert_eq!(opencode_words, "Set Icepick as default in OpenCode");
        assert_eq!((folder, release, looks_every), ("latest/download", None, 3600));
        assert_eq!((list, list_key.trim()), ("Icepick update list 1\n", KEY));

        let Edition {
            name,
            id,
            bundle,
            port,
            vpn_port,
            opencode_default,
            opencode_words,
            takes_over,
            marked,
            folder,
            release,
            looks_every,
            list,
            list_key,
        } = DEV;
        assert_eq!(
            (name, id, bundle, port, vpn_port),
            ("Icepick Dev", "icepick-dev", "sh.icepick.app.dev", 8934, 10809)
        );
        assert_eq!((opencode_default, takes_over, marked), (false, false, true));
        assert_eq!(opencode_words, "Set Icepick Dev as default in OpenCode");
        assert_eq!(
            (folder, release, looks_every),
            ("download/icepick-dev", Some("icepick-dev"), 300)
        );
        assert_eq!((list, list_key.trim()), ("Icepick Dev update list 1\n", KEY_DEV));
    }
    const KEY: &str = "yZYqR6//2q1RLhBGzvSiG/3RCc19uhFh9DvTeyINH6M=";
    const KEY_DEV: &str = "FA55IVQPknmkGq3M1Eut2d8AoHv8VnNXNKL5T4o7U2s=";

    #[test]
    fn the_build_chooses() {
        let wanted = if option_env!("ICEPICK_EDITION") == Some("dev") {
            &DEV
        } else {
            &ICEPICK
        };
        assert_eq!(EDITION, wanted);
    }
}
