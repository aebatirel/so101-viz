use std::path::PathBuf;

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let vendor = manifest.join("../../vendor/skfmm");
    println!("cargo:rerun-if-changed={}", vendor.display());
    cc::Build::new()
        .cpp(true)
        .include(&vendor)
        .files([
            vendor.join("heap.cpp"),
            vendor.join("base_marcher.cpp"),
            vendor.join("distance_marcher.cpp"),
            vendor.join("travel_time_marcher.cpp"),
            vendor.join("shim.cpp"),
        ])
        .flag_if_supported("-O3")
        .flag_if_supported("-std=c++14")
        .compile("skfmm_core");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
