//! Gives the Windows program its icon.

fn main() {
    println!("cargo:rerun-if-changed=packaging/windows/plottter.res");
    if std::env::var("CARGO_CFG_TARGET_ENV").is_ok_and(|e| e == "msvc") {
        println!("cargo:rustc-link-arg-bins={}/packaging/windows/plottter.res", std::env::var("CARGO_MANIFEST_DIR").unwrap());
    }
}
