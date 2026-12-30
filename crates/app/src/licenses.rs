//! The file with the licenses of all parts, as the packages bring it.
use icepick_model::EDITION;
use std::path::{Path, PathBuf};

/// `None`: this is not a package, for example a build for a test.
pub fn file() -> Option<PathBuf> {
    let program = std::env::current_exe().ok()?;
    // Behind a link in `bin`. On Windows this gives a path that other programs do not take.
    let program = if cfg!(windows) {
        program
    } else {
        program.canonicalize().ok()?
    };
    beside(&program).into_iter().find(|file| file.is_file())
}
fn beside(program: &Path) -> Vec<PathBuf> {
    const NAME: &str = "LICENSES.txt";
    let Some(own) = program.parent() else { return vec![] };
    // On Windows all files are side by side.
    let mut places = vec![own.join(NAME)];
    if let Some(root) = own.parent() {
        // `Contents/MacOS/icepick-app` in a bundle, `bin/icepick-app` on Linux.
        places.extend([root.join("Resources"), root.join("share/licenses").join(EDITION.id)].map(|folder| folder.join(NAME)));
    }
    places
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_package_has_its_place_for_it() {
        let paths = |program: &str| beside(Path::new(program));
        assert!(
            paths("/Applications/Icepick.app/Contents/MacOS/icepick-app")
                .contains(&"/Applications/Icepick.app/Contents/Resources/LICENSES.txt".into())
        );
        let on_linux = format!("/home/me/.local/share/licenses/{}/LICENSES.txt", EDITION.id);
        assert!(paths("/home/me/.local/bin/icepick-app").contains(&on_linux.into()));
        assert!(paths("/Tools/icepick/icepick-app.exe").contains(&"/Tools/icepick/LICENSES.txt".into()));
        assert_eq!(file(), None, "a test is no package");
    }
}
