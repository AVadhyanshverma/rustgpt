use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_nvcc() -> Option<PathBuf> {
    if let Ok(path) = env::var("NVCC") {
        let p = PathBuf::from(path);
        if p.exists() {
            return Some(p);
        }
    }
    let candidates = [
        "/opt/cuda/bin/nvcc",
        "/usr/local/cuda/bin/nvcc",
        "/usr/bin/nvcc",
    ];
    for c in candidates {
        let p = Path::new(c);
        if p.exists() {
            return Some(p.to_path_buf());
        }
    }
    if let Ok(out) = Command::new("which").arg("nvcc").output() {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                return Some(PathBuf::from(s));
            }
        }
    }
    None
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_precompiled_ptx)");
    println!("cargo:rerun-if-changed=kernels/gpt_kernels.cu");
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=PATH");

    if env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let ptx_path = out_dir.join("gpt_kernels.ptx");
    let arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_75".to_string());

    if let Some(nvcc) = find_nvcc() {
        let status = Command::new(&nvcc)
            .args([
                "-ptx",
                &format!("-arch={arch}"),
                "-O3",
                "kernels/gpt_kernels.cu",
                "-o",
            ])
            .arg(&ptx_path)
            .status()
            .expect("failed to execute nvcc");
        if !status.success() {
            panic!("nvcc failed compiling kernels/gpt_kernels.cu");
        }
        println!("cargo:rustc-cfg=has_precompiled_ptx");
    } else {
        println!(
            "cargo:warning=nvcc not found; CUDA PTX will compile via NVRTC at runtime (install `cuda` package for precompiled PTX + cuBLAS)."
        );
    }
}
