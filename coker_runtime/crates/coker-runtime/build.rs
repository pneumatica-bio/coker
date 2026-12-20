fn main() {
    println!("cargo:rustc-check-cfg=cfg(qp_embedded)");
    println!("cargo:rustc-cfg=qp_embedded");
}
