use std::{env, fs, path::PathBuf};

fn main() {
    let header =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("Cargo manifest directory"))
            .join("include/coker_runtime.h");
    let emitted = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo output directory"))
        .join("coker_runtime.h");
    fs::copy(&header, &emitted).expect("copy canonical Coker runtime header");
    println!("cargo:rerun-if-changed=include/coker_runtime.h");
    println!(
        "cargo:rustc-env=COKER_RUNTIME_TARGET={}",
        env::var("TARGET").expect("Cargo target")
    );
    println!("cargo:metadata=header={}", emitted.display());
}
