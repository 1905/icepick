//! The icon, the name and the version in the file for Windows.
#[path = "../../packaging/windows/resources.rs"]
mod resources;

fn main() {
    resources::add(false);
}
