//! What the versions tell each other: `update/note.json`. **A promise between versions:** an old one writes it, a new one reads it and answers in
//! it. A new version that does not understand the note of an old one counts as one that does not start.
use crate::place::Piece;
use icepick_system::{private, rename, settled};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, OpenOptions},
    io::{self, Write},
    path::Path,
};

const FILE: &str = "note.json";

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Note {
    /// The user wants this version, also without automatic updates.
    pub wanted: Option<String>,
    /// This one did not start here. It is not installed again.
    pub failed: Option<String>,
    /// The user knows that Icepick cannot install this one by itself.
    pub told: Option<String>,
    /// So many times somebody began to install `wanted` or the newest one, and did not get to the end.
    pub begun: u32,
    pub step: Step,
}
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Step {
    #[default]
    Rest,
    /// Files change their place now. Whoever finds this puts the old ones back.
    Moving(Change),
    /// The new version has to show that it starts.
    Trying(Change),
    /// It has. The old files can go.
    Works(Change),
    /// The old version is back, and the user has to know.
    Back(Change),
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Change {
    pub from: String,
    pub to: String,
    pub pieces: Vec<Piece>,
}

impl Note {
    /// A note that nobody understands is the same as none.
    pub fn read(folder: &Path) -> Self {
        Self::look(folder).unwrap_or_default()
    }
    /// `None`: it cannot be read, perhaps only at this moment.
    pub fn look(folder: &Path) -> Option<Self> {
        serde_json::from_slice(&fs::read(folder.join(FILE)).ok()?).ok()
    }
    /// Is on the disk when this comes back.
    pub fn write(&self, folder: &Path) -> io::Result<()> {
        let (path, new) = (folder.join(FILE), folder.join("note.new"));
        let mut file = private(OpenOptions::new().write(true).create(true).truncate(true)).open(&new)?;
        file.write_all(&serde_json::to_vec_pretty(self)?)?;
        file.sync_all()?;
        drop(file);
        rename(&new, &path)?;
        settled(&path)
    }
    pub fn change(folder: &Path, change: impl FnOnce(&mut Self)) -> io::Result<()> {
        let mut note = Self::read(folder);
        change(&mut note);
        note.write(folder)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_version_understands_the_note_of_each_earlier_one() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(Note::read(dir.path()), Note::default());
        // Never change these texts: they lie on the computers of users. Only add new ones.
        for (text, step) in [
            (r#"{"step":"rest"}"#, Step::Rest),
            (
                r#"{"wanted":null,"failed":null,"told":null,"begun":1,"step":{"trying":{"from":"0.3.1","to":"0.3.2","pieces":[{"at":"/a/icepick","had_old":true}]}}}"#,
                Step::Trying(Change {
                    from: "0.3.1".into(),
                    to: "0.3.2".into(),
                    pieces: vec![Piece {
                        at: "/a/icepick".into(),
                        had_old: true,
                    }],
                }),
            ),
        ] {
            fs::write(dir.path().join(FILE), text).unwrap();
            let note = Note::read(dir.path());
            assert_eq!(note.step, step);
            note.write(dir.path()).unwrap();
            assert_eq!(Note::read(dir.path()), note);
        }
        fs::write(dir.path().join(FILE), "{\"step\":").unwrap();
        assert_eq!(Note::read(dir.path()), Note::default());
    }
}
