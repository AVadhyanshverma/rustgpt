use std::ffi::c_int;
use std::sync::Arc;

use cudarc::cublas::sys::cublasOperation_t;
use cudarc::cublas::{CudaBlas, Gemm, GemmConfig, StridedBatchedConfig};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
#[cfg(has_precompiled_ptx)]
use cudarc::nvrtc::Ptx;

use crate::error::{Error, Result};

#[cfg(has_precompiled_ptx)]
const PRECOMPILED_PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/gpt_kernels.ptx"));

#[cfg(not(has_precompiled_ptx))]
const KERNEL_SRC: &str = include_str!("../../kernels/gpt_kernels.cu");

struct Kernels {
    embedding_forward: CudaFunction,
    embedding_backward: CudaFunction,
    layernorm_forward: CudaFunction,
    layernorm_backward_dx: CudaFunction,
    layernorm_backward_dgamma_dbeta: CudaFunction,
    gelu_forward: CudaFunction,
    gelu_backward: CudaFunction,
    split_qkv_forward: CudaFunction,
    split_qkv_backward: CudaFunction,
    merge_heads_forward: CudaFunction,
    merge_heads_backward: CudaFunction,
    causal_softmax_forward: CudaFunction,
    causal_softmax_backward: CudaFunction,
    cross_entropy_forward_backward: CudaFunction,
    add_forward: CudaFunction,
    add_inplace: CudaFunction,
    bias_add_forward: CudaFunction,
    bias_add_backward: CudaFunction,
    dropout_forward: CudaFunction,
    dropout_backward: CudaFunction,
    sum_squares_partial: CudaFunction,
    scale_buffer: CudaFunction,
    adamw_step: CudaFunction,
    // V2 Modern SLM Kernels
    rmsnorm_forward: CudaFunction,
    rmsnorm_backward_dx: CudaFunction,
    rmsnorm_backward_dgamma: CudaFunction,
    swiglu_forward: CudaFunction,
    swiglu_backward: CudaFunction,
    rope_forward: CudaFunction,
    rope_backward: CudaFunction,
    repeat_kv_forward: CudaFunction,
    repeat_kv_backward: CudaFunction,
    kv_cache_write: CudaFunction,
    gqa_decode_attention: CudaFunction,
    token_embedding_forward: CudaFunction,
    token_embedding_backward: CudaFunction,
    cross_entropy_masked_forward_backward: CudaFunction,
}

pub struct CudaBackend {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    kernels: Kernels,
    device_name: String,
}

fn cu_err<E: std::fmt::Display>(e: E) -> Error {
    Error::Backend(format!("CUDA error: {e}"))
}

/// Checks whether libcublas is discoverable before calling cudarc's panicking lazy loader.
pub fn is_cublas_available() -> bool {
    let candidates = [
        "/opt/cuda/lib64/libcublas.so",
        "/opt/cuda/lib64/libcublas.so.13",
        "/usr/local/cuda/lib64/libcublas.so",
        "/usr/lib/libcublas.so",
        "/usr/lib/libcublas.so.13",
    ];
    if candidates.iter().any(|p| std::path::Path::new(p).exists()) {
        return true;
    }
    if let Ok(ld) = std::env::var("LD_LIBRARY_PATH") {
        for dir in ld.split(':') {
            let p = std::path::Path::new(dir);
            if p.join("libcublas.so").exists() || p.join("libcublas.so.13").exists() {
                return true;
            }
        }
    }
    false
}

pub fn device_count() -> usize {
    if !is_cublas_available() {
        return 0;
    }
    CudaContext::device_count().unwrap_or(0).max(0) as usize
}

impl CudaBackend {
    pub fn new(ordinal: usize) -> Result<Self> {
        if !is_cublas_available() {
            return Err(Error::Backend(
                "libcublas.so not found. Install the CUDA toolkit (e.g. `sudo pacman -S cuda`) to enable GPU execution."
                    .into(),
            ));
        }
        let ctx = CudaContext::new(ordinal).map_err(cu_err)?;
        let device_name = ctx.name().unwrap_or_else(|_| format!("CUDA Device {ordinal}"));
        let stream = ctx.default_stream();
        let blas = CudaBlas::new(stream.clone()).map_err(cu_err)?;

        #[cfg(has_precompiled_ptx)]
        let ptx = Ptx::from_src(PRECOMPILED_PTX);
        #[cfg(not(has_precompiled_ptx))]
        let ptx = cudarc::nvrtc::compile_ptx(KERNEL_SRC).map_err(cu_err)?;

        let module = ctx.load_module(ptx).map_err(cu_err)?;
        let load = |name: &str| module.load_function(name).map_err(cu_err);

        let kernels = Kernels {
            embedding_forward: load("embedding_forward")?,
            embedding_backward: load("embedding_backward")?,
            layernorm_forward: load("layernorm_forward")?,
            layernorm_backward_dx: load("layernorm_backward_dx")?,
            layernorm_backward_dgamma_dbeta: load("layernorm_backward_dgamma_dbeta")?,
            gelu_forward: load("gelu_forward")?,
            gelu_backward: load("gelu_backward")?,
            split_qkv_forward: load("split_qkv_forward")?,
            split_qkv_backward: load("split_qkv_backward")?,
            merge_heads_forward: load("merge_heads_forward")?,
            merge_heads_backward: load("merge_heads_backward")?,
            causal_softmax_forward: load("causal_softmax_forward")?,
            causal_softmax_backward: load("causal_softmax_backward")?,
            cross_entropy_forward_backward: load("cross_entropy_forward_backward")?,
            add_forward: load("add_forward")?,
            add_inplace: load("add_inplace")?,
            bias_add_forward: load("bias_add_forward")?,
            bias_add_backward: load("bias_add_backward")?,
            dropout_forward: load("dropout_forward")?,
            dropout_backward: load("dropout_backward")?,
            sum_squares_partial: load("sum_squares_partial")?,
            scale_buffer: load("scale_buffer")?,
            adamw_step: load("adamw_step")?,
            rmsnorm_forward: load("rmsnorm_forward")?,
            rmsnorm_backward_dx: load("rmsnorm_backward_dx")?,
            rmsnorm_backward_dgamma: load("rmsnorm_backward_dgamma")?,
            swiglu_forward: load("swiglu_forward")?,
            swiglu_backward: load("swiglu_backward")?,
            rope_forward: load("rope_forward")?,
            rope_backward: load("rope_backward")?,
            repeat_kv_forward: load("repeat_kv_forward")?,
            repeat_kv_backward: load("repeat_kv_backward")?,
            kv_cache_write: load("kv_cache_write")?,
            gqa_decode_attention: load("gqa_decode_attention")?,
            token_embedding_forward: load("token_embedding_forward")?,
            token_embedding_backward: load("token_embedding_backward")?,
            cross_entropy_masked_forward_backward: load("cross_entropy_masked_forward_backward")?,
        };

        Ok(Self {
            ctx,
            stream,
            blas,
            kernels,
            device_name,
        })
    }

    pub fn device_name(&self) -> String {
        self.device_name.clone()
    }

    pub fn vram_info(&self) -> Result<(usize, usize)> {
        self.ctx.bind_to_thread().map_err(cu_err)?;
        cudarc::driver::result::mem_get_info().map_err(cu_err)
    }

    pub fn synchronize(&self) -> Result<()> {
        self.stream.synchronize().map_err(cu_err)
    }

    pub fn alloc_zeros(&self, len: usize) -> Result<CudaSlice<f32>> {
        self.stream.alloc_zeros::<f32>(len).map_err(cu_err)
    }

    pub fn htod_f32(&self, data: &[f32]) -> Result<CudaSlice<f32>> {
        self.stream.clone_htod(data).map_err(cu_err)
    }

    pub fn htod_u32(&self, data: &[u32]) -> Result<CudaSlice<u32>> {
        self.stream.clone_htod(data).map_err(cu_err)
    }

    pub fn dtoh_f32(&self, slice: &CudaSlice<f32>) -> Result<Vec<f32>> {
        self.stream.clone_dtoh(slice).map_err(cu_err)
    }

    pub fn clone_slice(&self, slice: &CudaSlice<f32>) -> Result<CudaSlice<f32>> {
        self.stream.clone_dtod(slice).map_err(cu_err)
    }

    pub fn zero_slice(&self, slice: &mut CudaSlice<f32>) -> Result<()> {
        self.stream.memset_zeros(slice).map_err(cu_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn sgemm(
        &self,
        m: usize,
        n: usize,
        k: usize,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        a: &CudaSlice<f32>,
        b: &CudaSlice<f32>,
        beta: f32,
        c: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let lda = if trans_a { m } else { k };
        let ldb = if trans_b { k } else { n };
        let op_a = if trans_a {
            cublasOperation_t::CUBLAS_OP_T
        } else {
            cublasOperation_t::CUBLAS_OP_N
        };
        let op_b = if trans_b {
            cublasOperation_t::CUBLAS_OP_T
        } else {
            cublasOperation_t::CUBLAS_OP_N
        };
        let cfg = GemmConfig {
            transa: op_b,
            transb: op_a,
            m: n as c_int,
            n: m as c_int,
            k: k as c_int,
            alpha,
            lda: ldb as c_int,
            ldb: lda as c_int,
            beta,
            ldc: n as c_int,
        };
        unsafe { self.blas.gemm(cfg, b, a, c) }.map_err(cu_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn batched_sgemm(
        &self,
        batch: usize,
        m: usize,
        n: usize,
        k: usize,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        a: &CudaSlice<f32>,
        stride_a: usize,
        b: &CudaSlice<f32>,
        stride_b: usize,
        beta: f32,
        c: &mut CudaSlice<f32>,
        stride_c: usize,
    ) -> Result<()> {
        let lda = if trans_a { m } else { k };
        let ldb = if trans_b { k } else { n };
        let op_a = if trans_a {
            cublasOperation_t::CUBLAS_OP_T
        } else {
            cublasOperation_t::CUBLAS_OP_N
        };
        let op_b = if trans_b {
            cublasOperation_t::CUBLAS_OP_T
        } else {
            cublasOperation_t::CUBLAS_OP_N
        };
        let cfg = StridedBatchedConfig {
            gemm: GemmConfig {
                transa: op_b,
                transb: op_a,
                m: n as c_int,
                n: m as c_int,
                k: k as c_int,
                alpha,
                lda: ldb as c_int,
                ldb: lda as c_int,
                beta,
                ldc: n as c_int,
            },
            batch_size: batch as c_int,
            stride_a: stride_b as i64,
            stride_b: stride_a as i64,
            stride_c: stride_c as i64,
        };
        unsafe { self.blas.gemm_strided_batched(cfg, b, a, c) }.map_err(cu_err)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn embedding_fwd(
        &self,
        idx: &CudaSlice<u32>,
        wte: &CudaSlice<f32>,
        wpe: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        b: usize,
        t: usize,
        c: usize,
    ) -> Result<()> {
        let cfg = LaunchConfig::for_num_elems((b * t * c) as u32);
        let (bi, ti, ci) = (b as c_int, t as c_int, c as c_int);
        unsafe {
            self.stream
                .launch_builder(&self.kernels.embedding_forward)
                .arg(idx)
                .arg(wte)
                .arg(wpe)
                .arg(out)
                .arg(&bi)
                .arg(&ti)
                .arg(&ci)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn embedding_bwd(
        &self,
        idx: &CudaSlice<u32>,
        d_out: &CudaSlice<f32>,
        d_wte: &mut CudaSlice<f32>,
        d_wpe: &mut CudaSlice<f32>,
        b: usize,
        t: usize,
        c: usize,
    ) -> Result<()> {
        let cfg = LaunchConfig::for_num_elems((b * t * c) as u32);
        let (bi, ti, ci) = (b as c_int, t as c_int, c as c_int);
        unsafe {
            self.stream
                .launch_builder(&self.kernels.embedding_backward)
                .arg(idx)
                .arg(d_out)
                .arg(d_wte)
                .arg(d_wpe)
                .arg(&bi)
                .arg(&ti)
                .arg(&ci)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_fwd(
        &self,
        x: &CudaSlice<f32>,
        gamma: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        mean: &mut CudaSlice<f32>,
        rstd: &mut CudaSlice<f32>,
        n: usize,
        c: usize,
    ) -> Result<()> {
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ni, ci) = (n as c_int, c as c_int);
        unsafe {
            self.stream
                .launch_builder(&self.kernels.layernorm_forward)
                .arg(x)
                .arg(gamma)
                .arg(beta)
                .arg(out)
                .arg(mean)
                .arg(rstd)
                .arg(&ni)
                .arg(&ci)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_bwd(
        &self,
        d_out: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        gamma: &CudaSlice<f32>,
        mean: &CudaSlice<f32>,
        rstd: &CudaSlice<f32>,
        d_x: &mut CudaSlice<f32>,
        d_gamma: &mut CudaSlice<f32>,
        d_beta: &mut CudaSlice<f32>,
        n: usize,
        c: usize,
    ) -> Result<()> {
        let (ni, ci) = (n as c_int, c as c_int);
        let cfg_dx = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.stream
                .launch_builder(&self.kernels.layernorm_backward_dx)
                .arg(d_out)
                .arg(x)
                .arg(gamma)
                .arg(mean)
                .arg(rstd)
                .arg(d_x)
                .arg(&ni)
                .arg(&ci)
                .launch(cfg_dx)
        }
        .map_err(cu_err)?;

        let cfg_dg = LaunchConfig {
            grid_dim: (c as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.stream
                .launch_builder(&self.kernels.layernorm_backward_dgamma_dbeta)
                .arg(d_out)
                .arg(x)
                .arg(mean)
                .arg(rstd)
                .arg(d_gamma)
                .arg(d_beta)
                .arg(&ni)
                .arg(&ci)
                .launch(cfg_dg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    pub fn gelu_fwd(&self, x: &CudaSlice<f32>, out: &mut CudaSlice<f32>) -> Result<()> {
        let n = x.len() as c_int;
        let cfg = LaunchConfig::for_num_elems(x.len() as u32);
        unsafe {
            self.stream
                .launch_builder(&self.kernels.gelu_forward)
                .arg(x)
                .arg(out)
                .arg(&n)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    pub fn gelu_bwd(
        &self,
        d_out: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        d_x: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let n = x.len() as c_int;
        let cfg = LaunchConfig::for_num_elems(x.len() as u32);
        unsafe {
            self.stream
                .launch_builder(&self.kernels.gelu_backward)
                .arg(d_out)
                .arg(x)
                .arg(d_x)
                .arg(&n)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn split_qkv_fwd(
        &self,
        qkv: &CudaSlice<f32>,
        q: &mut CudaSlice<f32>,
        k: &mut CudaSlice<f32>,
        v: &mut CudaSlice<f32>,
        b: usize,
        t: usize,
        n_head: usize,
        head_dim: usize,
    ) -> Result<()> {
        let total = (b * n_head * t * head_dim) as u32;
        let cfg = LaunchConfig::for_num_elems(total);
        let (bi, ti, nhi, hdi) = (b as c_int, t as c_int, n_head as c_int, head_dim as c_int);
        unsafe {
            self.stream
                .launch_builder(&self.kernels.split_qkv_forward)
                .arg(qkv)
                .arg(q)
                .arg(k)
                .arg(v)
                .arg(&bi)
                .arg(&ti)
                .arg(&nhi)
                .arg(&hdi)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn split_qkv_bwd(
        &self,
        d_q: &CudaSlice<f32>,
        d_k: &CudaSlice<f32>,
        d_v: &CudaSlice<f32>,
        d_qkv: &mut CudaSlice<f32>,
        b: usize,
        t: usize,
        n_head: usize,
        head_dim: usize,
    ) -> Result<()> {
        let total = (b * n_head * t * head_dim) as u32;
        let cfg = LaunchConfig::for_num_elems(total);
        let (bi, ti, nhi, hdi) = (b as c_int, t as c_int, n_head as c_int, head_dim as c_int);
        unsafe {
            self.stream
                .launch_builder(&self.kernels.split_qkv_backward)
                .arg(d_q)
                .arg(d_k)
                .arg(d_v)
                .arg(d_qkv)
                .arg(&bi)
                .arg(&ti)
                .arg(&nhi)
                .arg(&hdi)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    pub fn merge_heads_fwd(
        &self,
        inp: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        b: usize,
        t: usize,
        n_head: usize,
        head_dim: usize,
    ) -> Result<()> {
        let total = (b * n_head * t * head_dim) as u32;
        let cfg = LaunchConfig::for_num_elems(total);
        let (bi, ti, nhi, hdi) = (b as c_int, t as c_int, n_head as c_int, head_dim as c_int);
        unsafe {
            self.stream
                .launch_builder(&self.kernels.merge_heads_forward)
                .arg(inp)
                .arg(out)
                .arg(&bi)
                .arg(&ti)
                .arg(&nhi)
                .arg(&hdi)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    pub fn merge_heads_bwd(
        &self,
        d_out: &CudaSlice<f32>,
        d_in: &mut CudaSlice<f32>,
        b: usize,
        t: usize,
        n_head: usize,
        head_dim: usize,
    ) -> Result<()> {
        let total = (b * n_head * t * head_dim) as u32;
        let cfg = LaunchConfig::for_num_elems(total);
        let (bi, ti, nhi, hdi) = (b as c_int, t as c_int, n_head as c_int, head_dim as c_int);
        unsafe {
            self.stream
                .launch_builder(&self.kernels.merge_heads_backward)
                .arg(d_out)
                .arg(d_in)
                .arg(&bi)
                .arg(&ti)
                .arg(&nhi)
                .arg(&hdi)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    pub fn causal_softmax_fwd(
        &self,
        scores: &CudaSlice<f32>,
        probs: &mut CudaSlice<f32>,
        bh: usize,
        t: usize,
        scale: f32,
    ) -> Result<()> {
        let cfg = LaunchConfig {
            grid_dim: ((bh * t) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bhi, ti) = (bh as c_int, t as c_int);
        unsafe {
            self.stream
                .launch_builder(&self.kernels.causal_softmax_forward)
                .arg(scores)
                .arg(probs)
                .arg(&bhi)
                .arg(&ti)
                .arg(&scale)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    pub fn causal_softmax_bwd(
        &self,
        d_probs: &CudaSlice<f32>,
        probs: &CudaSlice<f32>,
        d_scores: &mut CudaSlice<f32>,
        bh: usize,
        t: usize,
        scale: f32,
    ) -> Result<()> {
        let cfg = LaunchConfig {
            grid_dim: ((bh * t) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bhi, ti) = (bh as c_int, t as c_int);
        unsafe {
            self.stream
                .launch_builder(&self.kernels.causal_softmax_backward)
                .arg(d_probs)
                .arg(probs)
                .arg(d_scores)
                .arg(&bhi)
                .arg(&ti)
                .arg(&scale)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cross_entropy_fwd_bwd(
        &self,
        logits: &CudaSlice<f32>,
        targets: &CudaSlice<u32>,
        losses: &mut CudaSlice<f32>,
        d_logits: &mut CudaSlice<f32>,
        bt: usize,
        v: usize,
        grad_scale: f32,
        write_grad: bool,
    ) -> Result<()> {
        let cfg = LaunchConfig {
            grid_dim: (bt as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bti, vi) = (bt as c_int, v as c_int);
        let wg: c_int = if write_grad { 1 } else { 0 };
        unsafe {
            self.stream
                .launch_builder(&self.kernels.cross_entropy_forward_backward)
                .arg(logits)
                .arg(targets)
                .arg(losses)
                .arg(d_logits)
                .arg(&bti)
                .arg(&vi)
                .arg(&grad_scale)
                .arg(&wg)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    pub fn add_fwd(
        &self,
        a: &CudaSlice<f32>,
        b: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let n = a.len() as c_int;
        let cfg = LaunchConfig::for_num_elems(a.len() as u32);
        unsafe {
            self.stream
                .launch_builder(&self.kernels.add_forward)
                .arg(a)
                .arg(b)
                .arg(out)
                .arg(&n)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    pub fn add_inplace(&self, a: &mut CudaSlice<f32>, b: &CudaSlice<f32>) -> Result<()> {
        let n = a.len() as c_int;
        let cfg = LaunchConfig::for_num_elems(a.len() as u32);
        unsafe {
            self.stream
                .launch_builder(&self.kernels.add_inplace)
                .arg(a)
                .arg(b)
                .arg(&n)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    pub fn bias_add_fwd(
        &self,
        x: &CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n: usize,
        c: usize,
    ) -> Result<()> {
        let cfg = LaunchConfig::for_num_elems((n * c) as u32);
        let (ni, ci) = (n as c_int, c as c_int);
        unsafe {
            self.stream
                .launch_builder(&self.kernels.bias_add_forward)
                .arg(x)
                .arg(bias)
                .arg(out)
                .arg(&ni)
                .arg(&ci)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    pub fn bias_add_bwd(
        &self,
        d_out: &CudaSlice<f32>,
        d_bias: &mut CudaSlice<f32>,
        n: usize,
        c: usize,
    ) -> Result<()> {
        let cfg = LaunchConfig {
            grid_dim: (c as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ni, ci) = (n as c_int, c as c_int);
        unsafe {
            self.stream
                .launch_builder(&self.kernels.bias_add_backward)
                .arg(d_out)
                .arg(d_bias)
                .arg(&ni)
                .arg(&ci)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    pub fn dropout_fwd(
        &self,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        p: f32,
        seed: u64,
    ) -> Result<()> {
        let n = x.len() as c_int;
        let scale = 1.0f32 / (1.0f32 - p);
        let cfg = LaunchConfig::for_num_elems(x.len() as u32);
        unsafe {
            self.stream
                .launch_builder(&self.kernels.dropout_forward)
                .arg(x)
                .arg(out)
                .arg(&n)
                .arg(&p)
                .arg(&scale)
                .arg(&seed)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    pub fn dropout_bwd(
        &self,
        d_out: &CudaSlice<f32>,
        d_x: &mut CudaSlice<f32>,
        p: f32,
        seed: u64,
    ) -> Result<()> {
        let n = d_out.len() as c_int;
        let scale = 1.0f32 / (1.0f32 - p);
        let cfg = LaunchConfig::for_num_elems(d_out.len() as u32);
        unsafe {
            self.stream
                .launch_builder(&self.kernels.dropout_backward)
                .arg(d_out)
                .arg(d_x)
                .arg(&n)
                .arg(&p)
                .arg(&scale)
                .arg(&seed)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    pub fn sum_squares(&self, buf: &CudaSlice<f32>) -> Result<f32> {
        let n = buf.len();
        if n == 0 {
            return Ok(0.0);
        }
        let blocks = n.div_ceil(256).min(256).max(1);
        let mut partial = self.alloc_zeros(blocks)?;
        let cfg = LaunchConfig {
            grid_dim: (blocks as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ni = n as c_int;
        unsafe {
            self.stream
                .launch_builder(&self.kernels.sum_squares_partial)
                .arg(buf)
                .arg(&mut partial)
                .arg(&ni)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        let host = self.dtoh_f32(&partial)?;
        Ok(host.iter().map(|&v| v as f64).sum::<f64>() as f32)
    }

    pub fn scale(&self, buf: &mut CudaSlice<f32>, factor: f32) -> Result<()> {
        let n = buf.len() as c_int;
        let cfg = LaunchConfig::for_num_elems(buf.len() as u32);
        unsafe {
            self.stream
                .launch_builder(&self.kernels.scale_buffer)
                .arg(buf)
                .arg(&factor)
                .arg(&n)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn adamw_step(
        &self,
        param: &mut CudaSlice<f32>,
        grad: &CudaSlice<f32>,
        m: &mut CudaSlice<f32>,
        v: &mut CudaSlice<f32>,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        inv_bc1: f32,
        inv_bc2: f32,
    ) -> Result<()> {
        let n = param.len() as c_int;
        let cfg = LaunchConfig::for_num_elems(param.len() as u32);
        unsafe {
            self.stream
                .launch_builder(&self.kernels.adamw_step)
                .arg(param)
                .arg(grad)
                .arg(m)
                .arg(v)
                .arg(&lr)
                .arg(&beta1)
                .arg(&beta2)
                .arg(&eps)
                .arg(&weight_decay)
                .arg(&inv_bc1)
                .arg(&inv_bc2)
                .arg(&n)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    // ============================================================
    // V2 Modern SLM Kernel Wrappers
    // ============================================================

    pub fn rmsnorm_fwd(
        &self,
        x: &CudaSlice<f32>,
        gamma: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rstd: &mut CudaSlice<f32>,
        n: usize,
        c: usize,
    ) -> Result<()> {
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ni, ci) = (n as c_int, c as c_int);
        unsafe {
            self.stream
                .launch_builder(&self.kernels.rmsnorm_forward)
                .arg(x)
                .arg(gamma)
                .arg(out)
                .arg(rstd)
                .arg(&ni)
                .arg(&ci)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bwd(
        &self,
        d_out: &CudaSlice<f32>,
        x: &CudaSlice<f32>,
        gamma: &CudaSlice<f32>,
        rstd: &CudaSlice<f32>,
        d_x: &mut CudaSlice<f32>,
        d_gamma: &mut CudaSlice<f32>,
        n: usize,
        c: usize,
    ) -> Result<()> {
        let (ni, ci) = (n as c_int, c as c_int);
        let cfg_dx = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.stream
                .launch_builder(&self.kernels.rmsnorm_backward_dx)
                .arg(d_out)
                .arg(x)
                .arg(gamma)
                .arg(rstd)
                .arg(d_x)
                .arg(&ni)
                .arg(&ci)
                .launch(cfg_dx)
        }
        .map_err(cu_err)?;

        let cfg_dg = LaunchConfig {
            grid_dim: (c as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.stream
                .launch_builder(&self.kernels.rmsnorm_backward_dgamma)
                .arg(d_out)
                .arg(x)
                .arg(rstd)
                .arg(d_gamma)
                .arg(&ni)
                .arg(&ci)
                .launch(cfg_dg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    pub fn swiglu_fwd(
        &self,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let n = gate.len() as c_int;
        let cfg = LaunchConfig::for_num_elems(gate.len() as u32);
        unsafe {
            self.stream
                .launch_builder(&self.kernels.swiglu_forward)
                .arg(gate)
                .arg(up)
                .arg(out)
                .arg(&n)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    pub fn swiglu_bwd(
        &self,
        d_out: &CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        up: &CudaSlice<f32>,
        d_gate: &mut CudaSlice<f32>,
        d_up: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let n = d_out.len() as c_int;
        let cfg = LaunchConfig::for_num_elems(d_out.len() as u32);
        unsafe {
            self.stream
                .launch_builder(&self.kernels.swiglu_backward)
                .arg(d_out)
                .arg(gate)
                .arg(up)
                .arg(d_gate)
                .arg(d_up)
                .arg(&n)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_fwd(
        &self,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        b: usize,
        n_heads: usize,
        t: usize,
        head_dim: usize,
        pos_offset: usize,
        theta: f32,
    ) -> Result<()> {
        let half = head_dim / 2;
        let cfg = LaunchConfig::for_num_elems((b * n_heads * t * half) as u32);
        let (bi, nhi, ti, hdi, poi) = (
            b as c_int,
            n_heads as c_int,
            t as c_int,
            head_dim as c_int,
            pos_offset as c_int,
        );
        unsafe {
            self.stream
                .launch_builder(&self.kernels.rope_forward)
                .arg(x)
                .arg(out)
                .arg(&bi)
                .arg(&nhi)
                .arg(&ti)
                .arg(&hdi)
                .arg(&poi)
                .arg(&theta)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_bwd(
        &self,
        d_out: &CudaSlice<f32>,
        d_x: &mut CudaSlice<f32>,
        b: usize,
        n_heads: usize,
        t: usize,
        head_dim: usize,
        pos_offset: usize,
        theta: f32,
    ) -> Result<()> {
        let half = head_dim / 2;
        let cfg = LaunchConfig::for_num_elems((b * n_heads * t * half) as u32);
        let (bi, nhi, ti, hdi, poi) = (
            b as c_int,
            n_heads as c_int,
            t as c_int,
            head_dim as c_int,
            pos_offset as c_int,
        );
        unsafe {
            self.stream
                .launch_builder(&self.kernels.rope_backward)
                .arg(d_out)
                .arg(d_x)
                .arg(&bi)
                .arg(&nhi)
                .arg(&ti)
                .arg(&hdi)
                .arg(&poi)
                .arg(&theta)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn repeat_kv_fwd(
        &self,
        kv: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        b: usize,
        n_kv_head: usize,
        group_size: usize,
        t: usize,
        head_dim: usize,
    ) -> Result<()> {
        let total = (b * n_kv_head * group_size * t * head_dim) as u32;
        let cfg = LaunchConfig::for_num_elems(total);
        let (bi, nkvi, gi, ti, hdi) = (
            b as c_int,
            n_kv_head as c_int,
            group_size as c_int,
            t as c_int,
            head_dim as c_int,
        );
        unsafe {
            self.stream
                .launch_builder(&self.kernels.repeat_kv_forward)
                .arg(kv)
                .arg(out)
                .arg(&bi)
                .arg(&nkvi)
                .arg(&gi)
                .arg(&ti)
                .arg(&hdi)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn repeat_kv_bwd(
        &self,
        d_out: &CudaSlice<f32>,
        d_kv: &mut CudaSlice<f32>,
        b: usize,
        n_kv_head: usize,
        group_size: usize,
        t: usize,
        head_dim: usize,
    ) -> Result<()> {
        let total = (b * n_kv_head * t * head_dim) as u32;
        let cfg = LaunchConfig::for_num_elems(total);
        let (bi, nkvi, gi, ti, hdi) = (
            b as c_int,
            n_kv_head as c_int,
            group_size as c_int,
            t as c_int,
            head_dim as c_int,
        );
        unsafe {
            self.stream
                .launch_builder(&self.kernels.repeat_kv_backward)
                .arg(d_out)
                .arg(d_kv)
                .arg(&bi)
                .arg(&nkvi)
                .arg(&gi)
                .arg(&ti)
                .arg(&hdi)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_cache_write(
        &self,
        src: &CudaSlice<f32>,
        cache: &mut CudaSlice<f32>,
        n_kv_head: usize,
        max_seq: usize,
        head_dim: usize,
        pos_offset: usize,
        seq_len: usize,
    ) -> Result<()> {
        let total = (n_kv_head * seq_len * head_dim) as u32;
        let cfg = LaunchConfig::for_num_elems(total);
        let (nkvi, msi, hdi, poi, sli) = (
            n_kv_head as c_int,
            max_seq as c_int,
            head_dim as c_int,
            pos_offset as c_int,
            seq_len as c_int,
        );
        unsafe {
            self.stream
                .launch_builder(&self.kernels.kv_cache_write)
                .arg(src)
                .arg(cache)
                .arg(&nkvi)
                .arg(&msi)
                .arg(&hdi)
                .arg(&poi)
                .arg(&sli)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_attention(
        &self,
        q: &CudaSlice<f32>,
        k_cache: &CudaSlice<f32>,
        v_cache: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n_head: usize,
        n_kv_head: usize,
        max_seq: usize,
        kv_len: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        let cfg = LaunchConfig {
            grid_dim: (n_head as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (nhi, nkvi, msi, kvli, hdi) = (
            n_head as c_int,
            n_kv_head as c_int,
            max_seq as c_int,
            kv_len as c_int,
            head_dim as c_int,
        );
        unsafe {
            self.stream
                .launch_builder(&self.kernels.gqa_decode_attention)
                .arg(q)
                .arg(k_cache)
                .arg(v_cache)
                .arg(out)
                .arg(&nhi)
                .arg(&nkvi)
                .arg(&msi)
                .arg(&kvli)
                .arg(&hdi)
                .arg(&scale)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    pub fn token_embedding_fwd(
        &self,
        idx: &CudaSlice<u32>,
        wte: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        bt: usize,
        c: usize,
    ) -> Result<()> {
        let cfg = LaunchConfig::for_num_elems((bt * c) as u32);
        let (bti, ci) = (bt as c_int, c as c_int);
        unsafe {
            self.stream
                .launch_builder(&self.kernels.token_embedding_forward)
                .arg(idx)
                .arg(wte)
                .arg(out)
                .arg(&bti)
                .arg(&ci)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    pub fn token_embedding_bwd(
        &self,
        idx: &CudaSlice<u32>,
        d_out: &CudaSlice<f32>,
        d_wte: &mut CudaSlice<f32>,
        bt: usize,
        c: usize,
    ) -> Result<()> {
        let cfg = LaunchConfig::for_num_elems((bt * c) as u32);
        let (bti, ci) = (bt as c_int, c as c_int);
        unsafe {
            self.stream
                .launch_builder(&self.kernels.token_embedding_backward)
                .arg(idx)
                .arg(d_out)
                .arg(d_wte)
                .arg(&bti)
                .arg(&ci)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cross_entropy_masked_fwd_bwd(
        &self,
        logits: &CudaSlice<f32>,
        targets: &CudaSlice<u32>,
        losses: &mut CudaSlice<f32>,
        d_logits: &mut CudaSlice<f32>,
        bt: usize,
        v: usize,
        grad_scale: f32,
        write_grad: bool,
    ) -> Result<()> {
        let cfg = LaunchConfig {
            grid_dim: (bt as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bti, vi) = (bt as c_int, v as c_int);
        let wg: c_int = if write_grad { 1 } else { 0 };
        unsafe {
            self.stream
                .launch_builder(&self.kernels.cross_entropy_masked_forward_backward)
                .arg(logits)
                .arg(targets)
                .arg(losses)
                .arg(d_logits)
                .arg(&bti)
                .arg(&vi)
                .arg(&grad_scale)
                .arg(&wg)
                .launch(cfg)
        }
        .map_err(cu_err)?;
        Ok(())
    }
}
