//! With `optix`: compile the device kernel to OptiX-IR (embedded with
//! `include_bytes!`) and the C++ host shim, linked against the CUDA runtime.
fn main() {
    #[cfg(feature = "optix")]
    optix::build();
}

#[cfg(feature = "optix")]
mod optix {
    use std::env;
    use std::path::PathBuf;
    use std::process::Command;

    pub fn build() {
        for f in [
            "device/kernel.cu",
            "device/shim.cpp",
            "device/shared.h",
            "device/params.h",
        ] {
            println!("cargo:rerun-if-changed={f}");
        }
        println!("cargo:rerun-if-env-changed=OPTIX_ROOT");
        println!("cargo:rerun-if-env-changed=CUDA_PATH");
        let cuda = PathBuf::from(env::var("CUDA_PATH").unwrap_or_else(|_| "/opt/cuda".into()));
        let optix = PathBuf::from(env::var("OPTIX_ROOT").expect(
            "the `optix` feature needs OPTIX_ROOT: the OptiX 9 SDK (or github.com/NVIDIA/optix-dev) root",
        ));
        let out = PathBuf::from(env::var("OUT_DIR").unwrap());
        let (cuda_inc, optix_inc) = (cuda.join("include"), optix.join("include"));

        // compute_75 (Turing): the oldest RTX; OptiX JITs it for the GPU at hand.
        let status = Command::new(cuda.join("bin/nvcc"))
            .args([
                "-optix-ir",
                "-arch=compute_75",
                "-use_fast_math",
                "-diag-suppress",
                "20044",
            ])
            .arg("-I")
            .arg(&optix_inc)
            .arg("-I")
            .arg("device")
            .arg("device/kernel.cu")
            .arg("-o")
            .arg(out.join("kernel.optixir"))
            .status()
            .expect("nvcc not found: set CUDA_PATH");
        assert!(status.success(), "nvcc failed on device/kernel.cu");

        cc::Build::new()
            .cpp(true)
            .std("c++17")
            .flag_if_supported("-Wno-format-truncation")
            .file("device/shim.cpp")
            .include(&cuda_inc)
            .include(&optix_inc)
            .include("device")
            .compile("crust_optix_shim");
        println!(
            "cargo:rustc-link-search=native={}",
            cuda.join("lib64").display()
        );
        println!("cargo:rustc-link-lib=dylib=cudart");
    }
}
