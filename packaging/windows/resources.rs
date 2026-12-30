/// For the build scripts of both programs, the window and the one for the terminal. Does nothing for other systems.
pub fn add(window: bool) {
    println!("cargo:rerun-if-changed=../../packaging/windows");
    println!("cargo:rerun-if-changed=../../packaging/icon/icepick.ico");
    println!("cargo:rerun-if-env-changed=ICEPICK_VERSION");
    println!("cargo:rerun-if-env-changed=ICEPICK_EDITION");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let part = |name: &str| std::env::var(format!("CARGO_PKG_VERSION_{name}")).unwrap_or_default();
    let numbers = format!("NUMBERS={},{},{},0", part("MAJOR"), part("MINOR"), part("PATCH"));
    // A try of Icepick Dev has a number of its own: 0.4.0-dev.22, see packaging/version.sh. The four numbers above cannot say that.
    let version = std::env::var("ICEPICK_VERSION").unwrap_or_else(|_| env!("CARGO_PKG_VERSION").into());
    let mut values = vec![numbers, format!("VERSION={version}")];
    values.extend(window.then(|| "WINDOW".into()));
    values.extend((std::env::var("ICEPICK_EDITION").as_deref() == Ok("dev")).then(|| "DEV_EDITION".into()));
    embed_resource::compile("../../packaging/windows/icepick.rc", values)
        .manifest_required()
        .expect("windres makes the icon and the version");
}
