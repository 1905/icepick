//! The files of this Icepick: where they are, and how new ones take their place and old ones come back.
use icepick_model::{EDITION, Stuck};
use icepick_system::{may_write, rename, set_mode, settled, take_place};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, ErrorKind},
    path::{Component, Path, PathBuf},
};

/// The folder that came out of the package.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Place {
    root: PathBuf,
    kind: Kind,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// `Icepick.app`. It changes as one piece, because the signature is for all of it.
    Bundle,
    /// `bin/icepick-app` and `bin/icepick`. The folder can be `~/.local`, with files of others in it, so each file changes by itself.
    Tree,
    /// `icepick-app.exe` and `icepick.exe` side by side, for the same reason one by one.
    Flat,
}
/// Something that changes at once: a file, or the bundle of a Mac.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Piece {
    pub at: PathBuf,
    /// There was one before.
    pub had_old: bool,
}

const LICENSES: &str = "LICENSES.txt";

impl Kind {
    /// The window comes last, because on Windows there is no file for an instant.
    fn programs(self) -> [&'static str; 2] {
        match self {
            Kind::Bundle => ["Contents/MacOS/icepick", "Contents/MacOS/icepick-app"],
            Kind::Tree => ["bin/icepick", "bin/icepick-app"],
            Kind::Flat => ["icepick.exe", "icepick-app.exe"],
        }
    }
}
impl Place {
    /// Of the running window. `None`: this is no folder from a package.
    pub fn of(program: &Path) -> Option<Self> {
        let up = |n: usize| program.ancestors().nth(n).map(Path::to_path_buf);
        let (root, kind) = if cfg!(windows) {
            (up(1)?, Kind::Flat)
        } else if program.ends_with(Kind::Bundle.programs()[1]) {
            (up(3)?, Kind::Bundle)
        } else {
            (up(2)?, Kind::Tree)
        };
        let place = Self { root, kind };
        kind.programs()
            .iter()
            .all(|name| place.root.join(name).is_file())
            .then_some(place)
    }
    /// The program of the window.
    pub fn window(&self) -> PathBuf {
        self.root.join(self.kind.programs()[1])
    }
    /// The folders in which files change.
    fn folders(&self) -> Vec<PathBuf> {
        let above = |path: &Path| path.parent().map(Path::to_path_buf);
        match self.kind {
            Kind::Bundle => above(&self.root).into_iter().collect(),
            _ => self
                .kind
                .programs()
                .iter()
                .filter_map(|name| above(&self.root.join(name)))
                .collect(),
        }
    }
    /// Why Icepick cannot change its files, found out with a real one.
    pub fn stuck(&self) -> Option<Stuck> {
        // macOS shows a downloaded app from there until somebody has moved it.
        if self.root.components().any(|part| part.as_os_str() == "AppTranslocation") {
            return Some(Stuck::Hidden);
        }
        let try_in = |folder: PathBuf| {
            let path = folder.join(format!(".icepick-try-{}", std::process::id()));
            File::create(&path).and_then(|file| {
                drop(file);
                fs::remove_file(&path)
            })
        };
        let works = self.folders().into_iter().all(|folder| try_in(folder).is_ok());
        // Somebody else can own the bundle in a folder that we may change. No file is put into it for that: its signature is for all of it.
        let own = self.kind != Kind::Bundle || may_write(&self.root);
        (!works || !own).then_some(Stuck::Closed)
    }

    /// Unpacks a package beside the files that run now, and changes nothing yet. After an error nothing is left of it.
    pub fn unpack(&self, package: &Path) -> io::Result<Vec<Piece>> {
        let mut pieces = vec![];
        let done = self.unpack_into(package, &mut pieces).and_then(|()| {
            let all = self.kind.programs().iter().all(|name| match self.kind {
                Kind::Bundle => beside(&self.root, NEW).join(name).is_file(),
                _ => beside(&self.root.join(name), NEW).is_file(),
            });
            if all { Ok(()) } else { Err(odd("a program is missing in it")) }
        });
        if let Err(e) = done {
            drop_new(&pieces);
            return Err(e);
        }
        // The window last.
        pieces.sort_by_key(|piece| piece.at == self.window());
        Ok(pieces)
    }
    fn unpack_into(&self, package: &Path, pieces: &mut Vec<Piece>) -> io::Result<()> {
        // Whoever took only the two programs out of the package gets only these again.
        let licenses = match self.kind {
            Kind::Tree => Path::new("share/licenses").join(EDITION.id).join(LICENSES),
            _ => LICENSES.into(),
        };
        let complete = self.kind == Kind::Bundle || self.root.join(licenses).is_file();
        if self.kind == Kind::Bundle {
            let new = beside(&self.root, NEW);
            remove(&new)?;
            pieces.push(Piece {
                at: self.root.clone(),
                had_old: true,
            });
        }
        each_file(package, &mut |path, content| {
            let inside = inside(path)?;
            let is_program = self.kind.programs().iter().any(|name| inside == Path::new(name));
            let new = match self.kind {
                Kind::Bundle => beside(&self.root, NEW).join(&inside),
                _ if !complete && !is_program => return Ok(()),
                _ => {
                    let at = self.root.join(&inside);
                    pieces.push(Piece {
                        had_old: at.is_file(),
                        at: at.clone(),
                    });
                    beside(&at, NEW)
                }
            };
            if let Some(folder) = new.parent() {
                fs::create_dir_all(folder)?;
            }
            let mut file = OpenOptions::new().write(true).create(true).truncate(true).open(&new)?;
            io::copy(content, &mut file)?;
            set_mode(&file, if is_program { 0o755 } else { 0o644 })?;
            file.sync_all()
        })
    }
}
/// Like `Icepick.app/Contents/Info.plist` or `icepick-0.3.1-linux-x86_64/bin/icepick`: without the first folder. A path that leads out of it,
/// or that only one system understands, ends the update.
fn inside(path: &str) -> io::Result<PathBuf> {
    let parts: Vec<_> = Path::new(path).components().collect();
    let plain = parts.iter().all(|part| matches!(part, Component::Normal(_))) && !path.contains(['\\', ':', '\0']);
    if !plain || parts.len() < 2 {
        return Err(odd(&format!("a file has the odd path {path:?}")));
    }
    Ok(parts[1..].iter().collect())
}
fn odd(why: &str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, format!("the package is not usable: {why}"))
}

/// Our packages have a few files. So nobody can fill a disk with a small one.
const MOST_FILES: usize = 1000;
const MOST_BYTES: u64 = 500 << 20;
/// Calls `take` with the path and the content of each file. Links and everything else that is no file end it.
fn each_file(package: &Path, take: &mut dyn FnMut(&str, &mut dyn io::Read) -> io::Result<()>) -> io::Result<()> {
    let (mut files, mut bytes) = (0, 0);
    let mut count = |size: u64| {
        files += 1;
        bytes += size;
        if files > MOST_FILES || bytes > MOST_BYTES {
            return Err(odd("it is too large"));
        }
        Ok(())
    };
    let name = package.to_string_lossy();
    #[cfg(any(test, target_os = "linux"))]
    if name.ends_with(".tar.gz") {
        let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(File::open(package)?));
        for entry in tar.entries()? {
            let mut entry = entry?;
            let kind = entry.header().entry_type();
            if kind.is_dir() {
                continue;
            }
            if !kind.is_file() {
                return Err(odd("a link is in it"));
            }
            count(entry.size())?;
            let path = String::from_utf8(entry.path_bytes().into_owned()).map_err(|_| odd("a file has an odd path"))?;
            take(&path, &mut entry)?;
        }
        return Ok(());
    }
    #[cfg(any(test, not(target_os = "linux")))]
    if name.ends_with(".zip") {
        let mut zip = zip::ZipArchive::new(File::open(package)?).map_err(io::Error::other)?;
        for i in 0..zip.len() {
            let mut entry = zip.by_index(i).map_err(io::Error::other)?;
            if entry.is_dir() {
                continue;
            }
            if entry.is_symlink() {
                return Err(odd("a link is in it"));
            }
            count(entry.size())?;
            let path = entry.name().map_err(io::Error::other)?.into_owned();
            let size = entry.size();
            // The size is what the package says. More does not come out.
            take(&path, &mut io::Read::take(&mut entry, size))?;
        }
        return Ok(());
    }
    Err(odd("it is of another kind"))
}

const NEW: &str = "icepick-new";
const OLD: &str = "icepick-old";
/// `.icepick.icepick-new` beside `icepick`.
fn beside(path: &Path, ending: &str) -> PathBuf {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    path.with_file_name(format!(".{name}.{ending}"))
}
/// A file or a whole folder. It may be gone already.
fn remove(path: &Path) -> io::Result<()> {
    let gone = match fs::symlink_metadata(path) {
        Ok(found) if found.is_dir() => fs::remove_dir_all(path),
        Ok(_) => fs::remove_file(path),
        Err(e) => Err(e),
    };
    match gone {
        Err(e) if e.kind() != ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}
/// What was unpacked is not needed.
pub fn drop_new(pieces: &[Piece]) {
    for piece in pieces {
        let _ = remove(&beside(&piece.at, NEW));
    }
}
/// The new version works. `false`: Windows still holds an old program that runs. Later, then.
pub fn drop_old(pieces: &[Piece]) -> bool {
    pieces.iter().all(|piece| remove(&beside(&piece.at, OLD)).is_ok())
}
/// All new files take the place of the old ones, which stay beside them. After an error use [`put_back`].
pub fn swap(pieces: &[Piece]) -> io::Result<()> {
    for piece in pieces {
        let (new, old) = (beside(&piece.at, NEW), beside(&piece.at, OLD));
        remove(&old)?;
        if piece.had_old {
            take_place(&new, &piece.at, &old)?;
        } else {
            rename(&new, &piece.at)?;
        }
        // Some systems cannot do this for a bundle, and it is only for a power failure.
        let _ = settled(&piece.at);
    }
    Ok(())
}
/// A power failure can come between the two steps in which a bundle changes. Then only the version that starts now says which one is where.
pub fn after_a_crash(pieces: &[Piece], new_runs: bool) {
    for piece in pieces.iter().filter(|piece| piece.at.is_dir()) {
        let (new, old) = (beside(&piece.at, NEW), beside(&piece.at, OLD));
        if !new_runs {
            let _ = (remove(&new), remove(&old));
        } else if !old.exists() {
            let _ = rename(&new, &old);
        }
    }
}
/// Everything is as before [`swap`], wherever that ended. Can be called again.
pub fn put_back(pieces: &[Piece]) -> io::Result<()> {
    // The window first, so that there is one again at once.
    for piece in pieces.iter().rev() {
        let (new, old) = (beside(&piece.at, NEW), beside(&piece.at, OLD));
        let untouched = fs::symlink_metadata(&new).is_ok();
        if !piece.had_old {
            if !untouched {
                remove(&piece.at)?;
            }
        } else if fs::symlink_metadata(&old).is_ok() {
            remove(&new)?;
            if fs::symlink_metadata(&piece.at).is_ok() {
                take_place(&old, &piece.at, &new)?;
            } else {
                rename(&old, &piece.at)?;
            }
            // Two names of the same file, if the new one had not arrived yet.
            remove(&old)?;
        }
        remove(&new)?;
    }
    Ok(())
}

#[cfg(test)]
pub mod testing {
    use super::*;
    use std::io::Write;

    pub fn tar_gz(at: &Path, files: &[(&str, &str)]) {
        let mut tar = tar::Builder::new(flate2::write::GzEncoder::new(File::create(at).unwrap(), Default::default()));
        for (path, content) in files {
            let mut header = tar::Header::new_gnu();
            header.set_size(content.len() as u64);
            header.set_mode(0o600);
            // `set_path` would refuse the tricks.
            header.as_mut_bytes()[..path.len()].copy_from_slice(path.as_bytes());
            header.set_cksum();
            tar.append(&header, content.as_bytes()).unwrap();
        }
        tar.into_inner().unwrap().finish().unwrap();
    }
    pub fn zip(at: &Path, files: &[(&str, &str)]) {
        let mut zip = zip::ZipWriter::new(File::create(at).unwrap());
        for (path, content) in files {
            zip.start_file(*path, zip::write::SimpleFileOptions::default()).unwrap();
            zip.write_all(content.as_bytes()).unwrap();
        }
        zip.finish().unwrap();
    }
    pub fn write(root: &Path, files: &[(&str, &str)]) {
        for (path, content) in files {
            let path = root.join(path);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, content).unwrap();
        }
    }
    /// All files below `root` with their content.
    pub fn all(root: &Path) -> Vec<(String, String)> {
        fn walk(root: &Path, at: &Path, out: &mut Vec<(String, String)>) {
            for entry in fs::read_dir(at).unwrap().flatten() {
                if entry.path().is_dir() {
                    walk(root, &entry.path(), out);
                } else {
                    let name = entry.path().strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/");
                    out.push((name, String::from_utf8_lossy(&fs::read(entry.path()).unwrap()).into_owned()));
                }
            }
        }
        let mut out = vec![];
        walk(root, root, &mut out);
        out.sort();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::{testing::*, *};

    fn old_tree() -> [(&'static str, &'static str); 4] {
        [
            ("bin/icepick", "old"),
            ("bin/icepick-app", "old"),
            ("bin/other", "not ours"),
            (licenses(""), "old"),
        ]
    }
    fn new_tree() -> [(&'static str, &'static str); 4] {
        [
            ("top/bin/icepick", "new"),
            ("top/bin/icepick-app", "new"),
            (licenses("top/"), "new"),
            ("top/share/new", "new"),
        ]
    }
    /// Where the package of this Icepick has them, see packaging/linux/bundle.sh.
    fn licenses(top: &str) -> &'static str {
        format!("{top}share/licenses/{}/LICENSES.txt", EDITION.id).leak()
    }
    fn tree(root: &Path) -> Place {
        Place {
            root: root.into(),
            kind: Kind::Tree,
        }
    }
    /// An installed one, and a package for it.
    fn stage(old: &[(&str, &str)], new: &[(&str, &str)]) -> (tempfile::TempDir, PathBuf, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let (root, package) = (dir.path().join("home"), dir.path().join("package.tar.gz"));
        write(&root, old);
        tar_gz(&package, new);
        (dir, root, package)
    }
    fn contents(root: &Path) -> Vec<(String, String)> {
        all(root)
    }

    #[test]
    fn all_files_change_and_those_of_others_stay() {
        let (_dir, root, package) = stage(&old_tree(), &new_tree());
        let place = tree(&root);
        let before = contents(&root);
        let pieces = place.unpack(&package).unwrap();
        assert_eq!(
            pieces.last().unwrap().at,
            root.join("bin/icepick-app"),
            "the window is the last one"
        );
        let now = |path: &str| fs::read_to_string(root.join(path)).unwrap();
        assert_eq!((now("bin/icepick"), now("bin/icepick-app")), ("old".into(), "old".into()));
        swap(&pieces).unwrap();
        for (path, content) in new_tree() {
            assert_eq!(now(path.strip_prefix("top/").unwrap()), content);
        }
        assert_eq!(now("bin/other"), "not ours");
        #[cfg(unix)]
        for (path, mode) in [("bin/icepick", 0o755), ("share/new", 0o644)] {
            assert_eq!(icepick_system::mode_of(&root.join(path)).unwrap(), mode);
        }
        // And back again, with nothing left.
        put_back(&pieces).unwrap();
        assert_eq!(contents(&root), before);
        put_back(&pieces).unwrap();
        assert_eq!(contents(&root), before, "twice does no harm");

        let pieces = place.unpack(&package).unwrap();
        swap(&pieces).unwrap();
        assert!(drop_old(&pieces) && drop_old(&pieces));
        assert_eq!(contents(&root).len(), 5, "no old file is left: {:?}", contents(&root));
    }
    #[test]
    fn a_change_that_broke_off_anywhere_is_put_back() {
        for end in 0..4 {
            let (_dir, root, package) = stage(&old_tree(), &new_tree());
            let before = contents(&root);
            let pieces = tree(&root).unpack(&package).unwrap();
            swap(&pieces[..end]).unwrap();
            // Between the two steps of Windows there is no file.
            if end < 3 && pieces[end].had_old {
                rename(&pieces[end].at, &beside(&pieces[end].at, OLD)).unwrap();
            }
            put_back(&pieces).unwrap();
            assert_eq!(contents(&root), before, "after {end} pieces");
        }
    }
    #[test]
    fn whoever_took_only_the_programs_gets_only_the_programs() {
        let (_dir, root, package) = stage(&old_tree()[..3], &new_tree());
        let pieces = tree(&root).unpack(&package).unwrap();
        swap(&pieces).unwrap();
        assert!(drop_old(&pieces));
        let names: Vec<_> = contents(&root).into_iter().map(|(name, _)| name).collect();
        assert_eq!(names, ["bin/icepick", "bin/icepick-app", "bin/other"]);
    }
    #[test]
    fn a_bundle_changes_as_one_piece() {
        let dir = tempfile::tempdir().unwrap();
        // The user has given it another name.
        let root = dir.path().join("My Icepick.app");
        write(
            &root,
            &[
                ("Contents/MacOS/icepick", "old"),
                ("Contents/MacOS/icepick-app", "old"),
                ("Contents/Resources/gone", "old"),
            ],
        );
        let package = dir.path().join("Icepick.zip");
        zip(
            &package,
            &[
                ("Icepick.app/Contents/MacOS/icepick", "new"),
                ("Icepick.app/Contents/MacOS/icepick-app", "new"),
                ("Icepick.app/Contents/Info.plist", "new"),
            ],
        );
        let place = Place {
            root: root.clone(),
            kind: Kind::Bundle,
        };
        if !cfg!(windows) {
            assert_eq!(Place::of(&root.join("Contents/MacOS/icepick-app")), Some(place.clone()));
        }
        let before = contents(dir.path());
        let pieces = place.unpack(&package).unwrap();
        assert_eq!(pieces.len(), 1);
        swap(&pieces).unwrap();
        let names: Vec<_> = contents(&root).into_iter().collect();
        assert_eq!(
            names,
            ["Contents/Info.plist", "Contents/MacOS/icepick", "Contents/MacOS/icepick-app"]
                .map(|name| (name.into(), "new".into()))
        );
        put_back(&pieces).unwrap();
        assert_eq!(contents(dir.path()), before);
        let pieces = place.unpack(&package).unwrap();
        swap(&pieces).unwrap();
        assert!(drop_old(&pieces));
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2, "the bundle and the package");
    }
    #[test]
    fn no_path_leaves_the_folder() {
        for path in [
            "../evil",
            "top/../../evil",
            "top/bin/../../../evil",
            "/tmp/evil",
            r"top\..\..\evil",
            "C:/evil",
            "top/C:evil",
            "alone",
        ] {
            let files = [new_tree()[0], new_tree()[1], (path, "evil")];
            let (dir, root, package) = stage(&old_tree(), &files);
            let zipped = dir.path().join("package.zip");
            zip(&zipped, &files);
            let before = contents(dir.path());
            for package in [&package, &zipped] {
                let error = tree(&root).unpack(package).unwrap_err().to_string();
                assert!(error.contains("odd path"), "{path}: {error}");
                assert_eq!(contents(dir.path()), before, "{path}");
            }
        }
        assert_eq!(inside("top/bin/icepick").unwrap(), Path::new("bin/icepick"));
    }
    #[test]
    fn a_link_or_half_a_package_changes_nothing() {
        let (dir, root, package) = stage(&old_tree(), &new_tree()[..1]);
        let refused = |why: &str| {
            let error = tree(&root).unpack(&package).unwrap_err().to_string();
            assert!(error.contains(why), "{error}");
            assert_eq!(contents(&root).len(), 4);
        };
        refused("a program is missing");
        let mut link = tar::Header::new_gnu();
        link.set_entry_type(tar::EntryType::Symlink);
        link.set_size(0);
        let mut tar = tar::Builder::new(flate2::write::GzEncoder::new(
            File::create(&package).unwrap(),
            Default::default(),
        ));
        tar.append_link(&mut link, "top/bin/icepick", "/etc/passwd").unwrap();
        tar.into_inner().unwrap().finish().unwrap();
        refused("a link");
        tar_gz(&package, &new_tree());
        let whole = fs::read(&package).unwrap();
        fs::write(&package, &whole[..whole.len() / 2]).unwrap();
        assert!(tree(&root).unpack(&package).is_err());
        assert_eq!(contents(&root).len(), 4);
        fs::write(dir.path().join("package.exe"), "MZ").unwrap();
        assert!(tree(&root).unpack(&dir.path().join("package.exe")).is_err());
    }
    #[test]
    fn a_place_is_where_both_programs_are() {
        let dir = tempfile::tempdir().unwrap();
        let program = dir
            .path()
            .join(if cfg!(windows) { "icepick-app.exe" } else { "bin/icepick-app" });
        assert_eq!(Place::of(&program), None);
        let names = if cfg!(windows) { Kind::Flat } else { Kind::Tree }.programs();
        write(dir.path(), &names.map(|name| (name, "")));
        let place = Place::of(&program).unwrap();
        assert_eq!((place.window(), place.stuck()), (program, None));
        assert_eq!(contents(dir.path()).len(), 2, "the try leaves nothing");
        let hidden = Place {
            root: "/private/var/folders/x/AppTranslocation/1234/d/Icepick.app".into(),
            kind: Kind::Bundle,
        };
        assert_eq!(hidden.stuck(), Some(Stuck::Hidden));
        let nowhere = Place {
            root: dir.path().join("nothing"),
            kind: Kind::Tree,
        };
        assert_eq!(nowhere.stuck(), Some(Stuck::Closed));
    }
}
