pub mod cpu;
#[cfg(feature = "cuda")]
pub mod cuda;

use std::sync::Arc;

use crate::error::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    Cpu,
    Cuda,
}

#[derive(Debug)]
pub enum Buffer {
    Cpu(Vec<f32>),
    #[cfg(feature = "cuda")]
    Cuda(cudarc::driver::CudaSlice<f32>),
}

impl Buffer {
    pub fn len(&self) -> usize {
        match self {
            Buffer::Cpu(v) => v.len(),
            #[cfg(feature = "cuda")]
            Buffer::Cuda(s) => s.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Debug)]
pub enum U32Buffer {
    Cpu(Vec<u32>),
    #[cfg(feature = "cuda")]
    Cuda(cudarc::driver::CudaSlice<u32>),
}

impl U32Buffer {
    pub fn len(&self) -> usize {
        match self {
            U32Buffer::Cpu(v) => v.len(),
            #[cfg(feature = "cuda")]
            U32Buffer::Cuda(s) => s.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Clone)]
pub enum Backend {
    Cpu(cpu::CpuBackend),
    #[cfg(feature = "cuda")]
    Cuda(Arc<cuda::CudaBackend>),
}

impl Backend {
    pub fn cpu() -> Self {
        Backend::Cpu(cpu::CpuBackend)
    }

    pub fn new(kind: DeviceKind) -> Result<Self> {
        Self::new_on_device(kind, 0)
    }

    pub fn new_on_device(kind: DeviceKind, ordinal: usize) -> Result<Self> {
        match kind {
            DeviceKind::Cpu => Ok(Self::cpu()),
            DeviceKind::Cuda => {
                #[cfg(feature = "cuda")]
                {
                    Ok(Backend::Cuda(Arc::new(cuda::CudaBackend::new(ordinal)?)))
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = ordinal;
                    Err(Error::Backend(
                        "binary compiled without `cuda` feature".into(),
                    ))
                }
            }
        }
    }

    pub fn cuda_device_count() -> usize {
        #[cfg(feature = "cuda")]
        {
            cuda::device_count()
        }
        #[cfg(not(feature = "cuda"))]
        {
            0
        }
    }

    pub fn kind(&self) -> DeviceKind {
        match self {
            Backend::Cpu(_) => DeviceKind::Cpu,
            #[cfg(feature = "cuda")]
            Backend::Cuda(_) => DeviceKind::Cuda,
        }
    }

    pub fn device_name(&self) -> String {
        match self {
            Backend::Cpu(_) => "CPU (FP32 reference)".to_string(),
            #[cfg(feature = "cuda")]
            Backend::Cuda(c) => c.device_name(),
        }
    }

    pub fn vram_info(&self) -> Option<(usize, usize)> {
        match self {
            Backend::Cpu(_) => None,
            #[cfg(feature = "cuda")]
            Backend::Cuda(c) => c.vram_info().ok(),
        }
    }

    pub fn synchronize(&self) -> Result<()> {
        match self {
            Backend::Cpu(_) => Ok(()),
            #[cfg(feature = "cuda")]
            Backend::Cuda(c) => c.synchronize(),
        }
    }

    pub fn alloc_zeros(&self, len: usize) -> Result<Buffer> {
        match self {
            Backend::Cpu(_) => Ok(Buffer::Cpu(vec![0.0f32; len])),
            #[cfg(feature = "cuda")]
            Backend::Cuda(c) => Ok(Buffer::Cuda(c.alloc_zeros(len)?)),
        }
    }

    pub fn from_f32(&self, data: &[f32]) -> Result<Buffer> {
        match self {
            Backend::Cpu(_) => Ok(Buffer::Cpu(data.to_vec())),
            #[cfg(feature = "cuda")]
            Backend::Cuda(c) => Ok(Buffer::Cuda(c.htod_f32(data)?)),
        }
    }

    pub fn from_u32(&self, data: &[u32]) -> Result<U32Buffer> {
        match self {
            Backend::Cpu(_) => Ok(U32Buffer::Cpu(data.to_vec())),
            #[cfg(feature = "cuda")]
            Backend::Cuda(c) => Ok(U32Buffer::Cuda(c.htod_u32(data)?)),
        }
    }

    pub fn to_vec(&self, buf: &Buffer) -> Result<Vec<f32>> {
        match (self, buf) {
            (Backend::Cpu(_), Buffer::Cpu(v)) => Ok(v.clone()),
            #[cfg(feature = "cuda")]
            (Backend::Cuda(c), Buffer::Cuda(s)) => c.dtoh_f32(s),
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("buffer/backend device mismatch".into())),
        }
    }

    pub fn clone_buf(&self, buf: &Buffer) -> Result<Buffer> {
        match (self, buf) {
            (Backend::Cpu(_), Buffer::Cpu(v)) => Ok(Buffer::Cpu(v.clone())),
            #[cfg(feature = "cuda")]
            (Backend::Cuda(c), Buffer::Cuda(s)) => Ok(Buffer::Cuda(c.clone_slice(s)?)),
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("buffer/backend device mismatch".into())),
        }
    }

    pub fn zero_buf(&self, buf: &mut Buffer) -> Result<()> {
        match (self, buf) {
            (Backend::Cpu(_), Buffer::Cpu(v)) => {
                v.fill(0.0);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (Backend::Cuda(c), Buffer::Cuda(s)) => c.zero_slice(s),
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("buffer/backend device mismatch".into())),
        }
    }

    /// Row-major GEMM: C[M, N] = alpha * op(A) @ op(B) + beta * C[M, N]
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm(
        &self,
        m: usize,
        n: usize,
        k: usize,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        a: &Buffer,
        b: &Buffer,
        beta: f32,
        c: &mut Buffer,
    ) -> Result<()> {
        match (self, a, b, c) {
            (Backend::Cpu(_), Buffer::Cpu(a), Buffer::Cpu(b), Buffer::Cpu(c)) => {
                cpu::sgemm(m, n, k, trans_a, trans_b, alpha, a, b, beta, c);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (Backend::Cuda(cu), Buffer::Cuda(a), Buffer::Cuda(b), Buffer::Cuda(c)) => {
                cu.sgemm(m, n, k, trans_a, trans_b, alpha, a, b, beta, c)
            }
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("sgemm buffer/backend mismatch".into())),
        }
    }

    /// Row-major Strided Batched GEMM: C[b, M, N] = alpha * op(A[b]) @ op(B[b]) + beta * C[b, M, N]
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
        a: &Buffer,
        stride_a: usize,
        b: &Buffer,
        stride_b: usize,
        beta: f32,
        c: &mut Buffer,
        stride_c: usize,
    ) -> Result<()> {
        match (self, a, b, c) {
            (Backend::Cpu(_), Buffer::Cpu(a), Buffer::Cpu(b), Buffer::Cpu(c)) => {
                cpu::batched_sgemm(
                    batch, m, n, k, trans_a, trans_b, alpha, a, stride_a, b, stride_b, beta, c,
                    stride_c,
                );
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (Backend::Cuda(cu), Buffer::Cuda(a), Buffer::Cuda(b), Buffer::Cuda(c)) => cu
                .batched_sgemm(
                    batch, m, n, k, trans_a, trans_b, alpha, a, stride_a, b, stride_b, beta, c,
                    stride_c,
                ),
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("batched_sgemm buffer/backend mismatch".into())),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn embedding_fwd(
        &self,
        idx: &U32Buffer,
        wte: &Buffer,
        wpe: &Buffer,
        out: &mut Buffer,
        b: usize,
        t: usize,
        c: usize,
    ) -> Result<()> {
        match (self, idx, wte, wpe, out) {
            (
                Backend::Cpu(_),
                U32Buffer::Cpu(idx),
                Buffer::Cpu(wte),
                Buffer::Cpu(wpe),
                Buffer::Cpu(out),
            ) => {
                cpu::embedding_fwd(idx, wte, wpe, out, b, t, c);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (
                Backend::Cuda(cu),
                U32Buffer::Cuda(idx),
                Buffer::Cuda(wte),
                Buffer::Cuda(wpe),
                Buffer::Cuda(out),
            ) => cu.embedding_fwd(idx, wte, wpe, out, b, t, c),
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("embedding_fwd mismatch".into())),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn embedding_bwd(
        &self,
        idx: &U32Buffer,
        d_out: &Buffer,
        d_wte: &mut Buffer,
        d_wpe: &mut Buffer,
        b: usize,
        t: usize,
        c: usize,
    ) -> Result<()> {
        match (self, idx, d_out, d_wte, d_wpe) {
            (
                Backend::Cpu(_),
                U32Buffer::Cpu(idx),
                Buffer::Cpu(d_out),
                Buffer::Cpu(d_wte),
                Buffer::Cpu(d_wpe),
            ) => {
                cpu::embedding_bwd(idx, d_out, d_wte, d_wpe, b, t, c);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (
                Backend::Cuda(cu),
                U32Buffer::Cuda(idx),
                Buffer::Cuda(d_out),
                Buffer::Cuda(d_wte),
                Buffer::Cuda(d_wpe),
            ) => cu.embedding_bwd(idx, d_out, d_wte, d_wpe, b, t, c),
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("embedding_bwd mismatch".into())),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_fwd(
        &self,
        x: &Buffer,
        gamma: &Buffer,
        beta: &Buffer,
        out: &mut Buffer,
        mean: &mut Buffer,
        rstd: &mut Buffer,
        n: usize,
        c: usize,
    ) -> Result<()> {
        match (self, x, gamma, beta, out, mean, rstd) {
            (
                Backend::Cpu(_),
                Buffer::Cpu(x),
                Buffer::Cpu(gamma),
                Buffer::Cpu(beta),
                Buffer::Cpu(out),
                Buffer::Cpu(mean),
                Buffer::Cpu(rstd),
            ) => {
                cpu::layernorm_fwd(x, gamma, beta, out, mean, rstd, n, c);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (
                Backend::Cuda(cu),
                Buffer::Cuda(x),
                Buffer::Cuda(gamma),
                Buffer::Cuda(beta),
                Buffer::Cuda(out),
                Buffer::Cuda(mean),
                Buffer::Cuda(rstd),
            ) => cu.layernorm_fwd(x, gamma, beta, out, mean, rstd, n, c),
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("layernorm_fwd mismatch".into())),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layernorm_bwd(
        &self,
        d_out: &Buffer,
        x: &Buffer,
        gamma: &Buffer,
        mean: &Buffer,
        rstd: &Buffer,
        d_x: &mut Buffer,
        d_gamma: &mut Buffer,
        d_beta: &mut Buffer,
        n: usize,
        c: usize,
    ) -> Result<()> {
        match (self, d_out, x, gamma, mean, rstd, d_x, d_gamma, d_beta) {
            (
                Backend::Cpu(_),
                Buffer::Cpu(d_out),
                Buffer::Cpu(x),
                Buffer::Cpu(gamma),
                Buffer::Cpu(mean),
                Buffer::Cpu(rstd),
                Buffer::Cpu(d_x),
                Buffer::Cpu(d_gamma),
                Buffer::Cpu(d_beta),
            ) => {
                cpu::layernorm_bwd(d_out, x, gamma, mean, rstd, d_x, d_gamma, d_beta, n, c);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (
                Backend::Cuda(cu),
                Buffer::Cuda(d_out),
                Buffer::Cuda(x),
                Buffer::Cuda(gamma),
                Buffer::Cuda(mean),
                Buffer::Cuda(rstd),
                Buffer::Cuda(d_x),
                Buffer::Cuda(d_gamma),
                Buffer::Cuda(d_beta),
            ) => cu.layernorm_bwd(d_out, x, gamma, mean, rstd, d_x, d_gamma, d_beta, n, c),
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("layernorm_bwd mismatch".into())),
        }
    }

    pub fn gelu_fwd(&self, x: &Buffer, out: &mut Buffer) -> Result<()> {
        match (self, x, out) {
            (Backend::Cpu(_), Buffer::Cpu(x), Buffer::Cpu(out)) => {
                cpu::gelu_fwd(x, out);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (Backend::Cuda(cu), Buffer::Cuda(x), Buffer::Cuda(out)) => cu.gelu_fwd(x, out),
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("gelu_fwd mismatch".into())),
        }
    }

    pub fn gelu_bwd(&self, d_out: &Buffer, x: &Buffer, d_x: &mut Buffer) -> Result<()> {
        match (self, d_out, x, d_x) {
            (Backend::Cpu(_), Buffer::Cpu(d_out), Buffer::Cpu(x), Buffer::Cpu(d_x)) => {
                cpu::gelu_bwd(d_out, x, d_x);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (Backend::Cuda(cu), Buffer::Cuda(d_out), Buffer::Cuda(x), Buffer::Cuda(d_x)) => {
                cu.gelu_bwd(d_out, x, d_x)
            }
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("gelu_bwd mismatch".into())),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn split_qkv_fwd(
        &self,
        qkv: &Buffer,
        q: &mut Buffer,
        k: &mut Buffer,
        v: &mut Buffer,
        b: usize,
        t: usize,
        n_head: usize,
        head_dim: usize,
    ) -> Result<()> {
        match (self, qkv, q, k, v) {
            (
                Backend::Cpu(_),
                Buffer::Cpu(qkv),
                Buffer::Cpu(q),
                Buffer::Cpu(k),
                Buffer::Cpu(v),
            ) => {
                cpu::split_qkv_fwd(qkv, q, k, v, b, t, n_head, head_dim);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (
                Backend::Cuda(cu),
                Buffer::Cuda(qkv),
                Buffer::Cuda(q),
                Buffer::Cuda(k),
                Buffer::Cuda(v),
            ) => cu.split_qkv_fwd(qkv, q, k, v, b, t, n_head, head_dim),
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("split_qkv_fwd mismatch".into())),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn split_qkv_bwd(
        &self,
        d_q: &Buffer,
        d_k: &Buffer,
        d_v: &Buffer,
        d_qkv: &mut Buffer,
        b: usize,
        t: usize,
        n_head: usize,
        head_dim: usize,
    ) -> Result<()> {
        match (self, d_q, d_k, d_v, d_qkv) {
            (
                Backend::Cpu(_),
                Buffer::Cpu(d_q),
                Buffer::Cpu(d_k),
                Buffer::Cpu(d_v),
                Buffer::Cpu(d_qkv),
            ) => {
                cpu::split_qkv_bwd(d_q, d_k, d_v, d_qkv, b, t, n_head, head_dim);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (
                Backend::Cuda(cu),
                Buffer::Cuda(d_q),
                Buffer::Cuda(d_k),
                Buffer::Cuda(d_v),
                Buffer::Cuda(d_qkv),
            ) => cu.split_qkv_bwd(d_q, d_k, d_v, d_qkv, b, t, n_head, head_dim),
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("split_qkv_bwd mismatch".into())),
        }
    }

    pub fn merge_heads_fwd(
        &self,
        inp: &Buffer,
        out: &mut Buffer,
        b: usize,
        t: usize,
        n_head: usize,
        head_dim: usize,
    ) -> Result<()> {
        match (self, inp, out) {
            (Backend::Cpu(_), Buffer::Cpu(inp), Buffer::Cpu(out)) => {
                cpu::merge_heads_fwd(inp, out, b, t, n_head, head_dim);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (Backend::Cuda(cu), Buffer::Cuda(inp), Buffer::Cuda(out)) => {
                cu.merge_heads_fwd(inp, out, b, t, n_head, head_dim)
            }
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("merge_heads_fwd mismatch".into())),
        }
    }

    pub fn merge_heads_bwd(
        &self,
        d_out: &Buffer,
        d_in: &mut Buffer,
        b: usize,
        t: usize,
        n_head: usize,
        head_dim: usize,
    ) -> Result<()> {
        match (self, d_out, d_in) {
            (Backend::Cpu(_), Buffer::Cpu(d_out), Buffer::Cpu(d_in)) => {
                cpu::merge_heads_bwd(d_out, d_in, b, t, n_head, head_dim);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (Backend::Cuda(cu), Buffer::Cuda(d_out), Buffer::Cuda(d_in)) => {
                cu.merge_heads_bwd(d_out, d_in, b, t, n_head, head_dim)
            }
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("merge_heads_bwd mismatch".into())),
        }
    }

    pub fn causal_softmax_fwd(
        &self,
        scores: &Buffer,
        probs: &mut Buffer,
        bh: usize,
        t: usize,
        scale: f32,
    ) -> Result<()> {
        match (self, scores, probs) {
            (Backend::Cpu(_), Buffer::Cpu(scores), Buffer::Cpu(probs)) => {
                cpu::causal_softmax_fwd(scores, probs, bh, t, scale);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (Backend::Cuda(cu), Buffer::Cuda(scores), Buffer::Cuda(probs)) => {
                cu.causal_softmax_fwd(scores, probs, bh, t, scale)
            }
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("causal_softmax_fwd mismatch".into())),
        }
    }

    pub fn causal_softmax_bwd(
        &self,
        d_probs: &Buffer,
        probs: &Buffer,
        d_scores: &mut Buffer,
        bh: usize,
        t: usize,
        scale: f32,
    ) -> Result<()> {
        match (self, d_probs, probs, d_scores) {
            (
                Backend::Cpu(_),
                Buffer::Cpu(d_probs),
                Buffer::Cpu(probs),
                Buffer::Cpu(d_scores),
            ) => {
                cpu::causal_softmax_bwd(d_probs, probs, d_scores, bh, t, scale);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (
                Backend::Cuda(cu),
                Buffer::Cuda(d_probs),
                Buffer::Cuda(probs),
                Buffer::Cuda(d_scores),
            ) => cu.causal_softmax_bwd(d_probs, probs, d_scores, bh, t, scale),
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("causal_softmax_bwd mismatch".into())),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cross_entropy_fwd_bwd(
        &self,
        logits: &Buffer,
        targets: &U32Buffer,
        losses: &mut Buffer,
        d_logits: &mut Buffer,
        bt: usize,
        v: usize,
        grad_scale: f32,
        write_grad: bool,
    ) -> Result<()> {
        match (self, logits, targets, losses, d_logits) {
            (
                Backend::Cpu(_),
                Buffer::Cpu(logits),
                U32Buffer::Cpu(targets),
                Buffer::Cpu(losses),
                Buffer::Cpu(d_logits),
            ) => {
                cpu::cross_entropy_fwd_bwd(
                    logits, targets, losses, d_logits, bt, v, grad_scale, write_grad,
                );
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (
                Backend::Cuda(cu),
                Buffer::Cuda(logits),
                U32Buffer::Cuda(targets),
                Buffer::Cuda(losses),
                Buffer::Cuda(d_logits),
            ) => cu.cross_entropy_fwd_bwd(
                logits, targets, losses, d_logits, bt, v, grad_scale, write_grad,
            ),
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("cross_entropy_fwd_bwd mismatch".into())),
        }
    }

    pub fn add_fwd(&self, a: &Buffer, b: &Buffer, out: &mut Buffer) -> Result<()> {
        match (self, a, b, out) {
            (Backend::Cpu(_), Buffer::Cpu(a), Buffer::Cpu(b), Buffer::Cpu(out)) => {
                cpu::add_fwd(a, b, out);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (Backend::Cuda(cu), Buffer::Cuda(a), Buffer::Cuda(b), Buffer::Cuda(out)) => {
                cu.add_fwd(a, b, out)
            }
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("add_fwd mismatch".into())),
        }
    }

    pub fn add_inplace(&self, a: &mut Buffer, b: &Buffer) -> Result<()> {
        match (self, a, b) {
            (Backend::Cpu(_), Buffer::Cpu(a), Buffer::Cpu(b)) => {
                cpu::add_inplace(a, b);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (Backend::Cuda(cu), Buffer::Cuda(a), Buffer::Cuda(b)) => cu.add_inplace(a, b),
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("add_inplace mismatch".into())),
        }
    }

    pub fn bias_add_fwd(&self, x: &Buffer, bias: &Buffer, out: &mut Buffer, n: usize, c: usize) -> Result<()> {
        match (self, x, bias, out) {
            (Backend::Cpu(_), Buffer::Cpu(x), Buffer::Cpu(bias), Buffer::Cpu(out)) => {
                cpu::bias_add_fwd(x, bias, out, n, c);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (Backend::Cuda(cu), Buffer::Cuda(x), Buffer::Cuda(bias), Buffer::Cuda(out)) => {
                cu.bias_add_fwd(x, bias, out, n, c)
            }
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("bias_add_fwd mismatch".into())),
        }
    }

    pub fn bias_add_bwd(&self, d_out: &Buffer, d_bias: &mut Buffer, n: usize, c: usize) -> Result<()> {
        match (self, d_out, d_bias) {
            (Backend::Cpu(_), Buffer::Cpu(d_out), Buffer::Cpu(d_bias)) => {
                cpu::bias_add_bwd(d_out, d_bias, n, c);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (Backend::Cuda(cu), Buffer::Cuda(d_out), Buffer::Cuda(d_bias)) => {
                cu.bias_add_bwd(d_out, d_bias, n, c)
            }
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("bias_add_bwd mismatch".into())),
        }
    }

    pub fn dropout_fwd(&self, x: &Buffer, out: &mut Buffer, p: f32, seed: u64) -> Result<()> {
        match (self, x, out) {
            (Backend::Cpu(_), Buffer::Cpu(x), Buffer::Cpu(out)) => {
                cpu::dropout_fwd(x, out, p, seed);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (Backend::Cuda(cu), Buffer::Cuda(x), Buffer::Cuda(out)) => {
                cu.dropout_fwd(x, out, p, seed)
            }
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("dropout_fwd mismatch".into())),
        }
    }

    pub fn dropout_bwd(&self, d_out: &Buffer, d_x: &mut Buffer, p: f32, seed: u64) -> Result<()> {
        match (self, d_out, d_x) {
            (Backend::Cpu(_), Buffer::Cpu(d_out), Buffer::Cpu(d_x)) => {
                cpu::dropout_bwd(d_out, d_x, p, seed);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (Backend::Cuda(cu), Buffer::Cuda(d_out), Buffer::Cuda(d_x)) => {
                cu.dropout_bwd(d_out, d_x, p, seed)
            }
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("dropout_bwd mismatch".into())),
        }
    }

    pub fn sum_squares(&self, buf: &Buffer) -> Result<f32> {
        match (self, buf) {
            (Backend::Cpu(_), Buffer::Cpu(v)) => Ok(cpu::sum_squares(v)),
            #[cfg(feature = "cuda")]
            (Backend::Cuda(cu), Buffer::Cuda(s)) => cu.sum_squares(s),
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("sum_squares mismatch".into())),
        }
    }

    pub fn scale(&self, buf: &mut Buffer, factor: f32) -> Result<()> {
        match (self, buf) {
            (Backend::Cpu(_), Buffer::Cpu(v)) => {
                cpu::scale(v, factor);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (Backend::Cuda(cu), Buffer::Cuda(s)) => cu.scale(s, factor),
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("scale mismatch".into())),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn adamw_step(
        &self,
        param: &mut Buffer,
        grad: &Buffer,
        m: &mut Buffer,
        v: &mut Buffer,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        step: usize,
    ) -> Result<()> {
        let inv_bc1 = 1.0f32 / (1.0f32 - beta1.powi(step as i32));
        let inv_bc2 = 1.0f32 / (1.0f32 - beta2.powi(step as i32));
        match (self, param, grad, m, v) {
            (
                Backend::Cpu(_),
                Buffer::Cpu(param),
                Buffer::Cpu(grad),
                Buffer::Cpu(m),
                Buffer::Cpu(v),
            ) => {
                cpu::adamw_step(
                    param, grad, m, v, lr, beta1, beta2, eps, weight_decay, inv_bc1, inv_bc2,
                );
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (
                Backend::Cuda(cu),
                Buffer::Cuda(param),
                Buffer::Cuda(grad),
                Buffer::Cuda(m),
                Buffer::Cuda(v),
            ) => cu.adamw_step(
                param, grad, m, v, lr, beta1, beta2, eps, weight_decay, inv_bc1, inv_bc2,
            ),
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("adamw_step mismatch".into())),
        }
    }

    // ============================================================
    // V2 Modern SLM Backend Methods
    // ============================================================

    pub fn rmsnorm_fwd(
        &self,
        x: &Buffer,
        gamma: &Buffer,
        out: &mut Buffer,
        rstd: &mut Buffer,
        n: usize,
        c: usize,
    ) -> Result<()> {
        match (self, x, gamma, out, rstd) {
            (
                Backend::Cpu(_),
                Buffer::Cpu(x),
                Buffer::Cpu(gamma),
                Buffer::Cpu(out),
                Buffer::Cpu(rstd),
            ) => {
                cpu::rmsnorm_fwd(x, gamma, out, rstd, n, c);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (
                Backend::Cuda(cu),
                Buffer::Cuda(x),
                Buffer::Cuda(gamma),
                Buffer::Cuda(out),
                Buffer::Cuda(rstd),
            ) => cu.rmsnorm_fwd(x, gamma, out, rstd, n, c),
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("rmsnorm_fwd mismatch".into())),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_bwd(
        &self,
        d_out: &Buffer,
        x: &Buffer,
        gamma: &Buffer,
        rstd: &Buffer,
        d_x: &mut Buffer,
        d_gamma: &mut Buffer,
        n: usize,
        c: usize,
    ) -> Result<()> {
        match (self, d_out, x, gamma, rstd, d_x, d_gamma) {
            (
                Backend::Cpu(_),
                Buffer::Cpu(d_out),
                Buffer::Cpu(x),
                Buffer::Cpu(gamma),
                Buffer::Cpu(rstd),
                Buffer::Cpu(d_x),
                Buffer::Cpu(d_gamma),
            ) => {
                cpu::rmsnorm_bwd(d_out, x, gamma, rstd, d_x, d_gamma, n, c);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (
                Backend::Cuda(cu),
                Buffer::Cuda(d_out),
                Buffer::Cuda(x),
                Buffer::Cuda(gamma),
                Buffer::Cuda(rstd),
                Buffer::Cuda(d_x),
                Buffer::Cuda(d_gamma),
            ) => cu.rmsnorm_bwd(d_out, x, gamma, rstd, d_x, d_gamma, n, c),
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("rmsnorm_bwd mismatch".into())),
        }
    }

    pub fn swiglu_fwd(&self, gate: &Buffer, up: &Buffer, out: &mut Buffer) -> Result<()> {
        match (self, gate, up, out) {
            (Backend::Cpu(_), Buffer::Cpu(g), Buffer::Cpu(u), Buffer::Cpu(o)) => {
                cpu::swiglu_fwd(g, u, o);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (Backend::Cuda(cu), Buffer::Cuda(g), Buffer::Cuda(u), Buffer::Cuda(o)) => {
                cu.swiglu_fwd(g, u, o)
            }
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("swiglu_fwd mismatch".into())),
        }
    }

    pub fn swiglu_bwd(
        &self,
        d_out: &Buffer,
        gate: &Buffer,
        up: &Buffer,
        d_gate: &mut Buffer,
        d_up: &mut Buffer,
    ) -> Result<()> {
        match (self, d_out, gate, up, d_gate, d_up) {
            (
                Backend::Cpu(_),
                Buffer::Cpu(do_),
                Buffer::Cpu(g),
                Buffer::Cpu(u),
                Buffer::Cpu(dg),
                Buffer::Cpu(du),
            ) => {
                cpu::swiglu_bwd(do_, g, u, dg, du);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (
                Backend::Cuda(cu),
                Buffer::Cuda(do_),
                Buffer::Cuda(g),
                Buffer::Cuda(u),
                Buffer::Cuda(dg),
                Buffer::Cuda(du),
            ) => cu.swiglu_bwd(do_, g, u, dg, du),
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("swiglu_bwd mismatch".into())),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_fwd(
        &self,
        x: &Buffer,
        out: &mut Buffer,
        b: usize,
        n_heads: usize,
        t: usize,
        head_dim: usize,
        pos_offset: usize,
        theta: f32,
    ) -> Result<()> {
        match (self, x, out) {
            (Backend::Cpu(_), Buffer::Cpu(x), Buffer::Cpu(out)) => {
                cpu::rope_fwd(x, out, b, n_heads, t, head_dim, pos_offset, theta);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (Backend::Cuda(cu), Buffer::Cuda(x), Buffer::Cuda(out)) => {
                cu.rope_fwd(x, out, b, n_heads, t, head_dim, pos_offset, theta)
            }
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("rope_fwd mismatch".into())),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_bwd(
        &self,
        d_out: &Buffer,
        d_x: &mut Buffer,
        b: usize,
        n_heads: usize,
        t: usize,
        head_dim: usize,
        pos_offset: usize,
        theta: f32,
    ) -> Result<()> {
        match (self, d_out, d_x) {
            (Backend::Cpu(_), Buffer::Cpu(do_), Buffer::Cpu(dx)) => {
                cpu::rope_bwd(do_, dx, b, n_heads, t, head_dim, pos_offset, theta);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (Backend::Cuda(cu), Buffer::Cuda(do_), Buffer::Cuda(dx)) => {
                cu.rope_bwd(do_, dx, b, n_heads, t, head_dim, pos_offset, theta)
            }
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("rope_bwd mismatch".into())),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn repeat_kv_fwd(
        &self,
        kv: &Buffer,
        out: &mut Buffer,
        b: usize,
        n_kv_head: usize,
        group_size: usize,
        t: usize,
        head_dim: usize,
    ) -> Result<()> {
        match (self, kv, out) {
            (Backend::Cpu(_), Buffer::Cpu(kv), Buffer::Cpu(out)) => {
                cpu::repeat_kv_fwd(kv, out, b, n_kv_head, group_size, t, head_dim);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (Backend::Cuda(cu), Buffer::Cuda(kv), Buffer::Cuda(out)) => {
                cu.repeat_kv_fwd(kv, out, b, n_kv_head, group_size, t, head_dim)
            }
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("repeat_kv_fwd mismatch".into())),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn repeat_kv_bwd(
        &self,
        d_out: &Buffer,
        d_kv: &mut Buffer,
        b: usize,
        n_kv_head: usize,
        group_size: usize,
        t: usize,
        head_dim: usize,
    ) -> Result<()> {
        match (self, d_out, d_kv) {
            (Backend::Cpu(_), Buffer::Cpu(do_), Buffer::Cpu(dkv)) => {
                cpu::repeat_kv_bwd(do_, dkv, b, n_kv_head, group_size, t, head_dim);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (Backend::Cuda(cu), Buffer::Cuda(do_), Buffer::Cuda(dkv)) => {
                cu.repeat_kv_bwd(do_, dkv, b, n_kv_head, group_size, t, head_dim)
            }
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("repeat_kv_bwd mismatch".into())),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_cache_write(
        &self,
        src: &Buffer,
        cache: &mut Buffer,
        n_kv_head: usize,
        max_seq: usize,
        head_dim: usize,
        pos_offset: usize,
        seq_len: usize,
    ) -> Result<()> {
        match (self, src, cache) {
            (Backend::Cpu(_), Buffer::Cpu(s), Buffer::Cpu(c)) => {
                cpu::kv_cache_write(s, c, n_kv_head, max_seq, head_dim, pos_offset, seq_len);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (Backend::Cuda(cu), Buffer::Cuda(s), Buffer::Cuda(c)) => {
                cu.kv_cache_write(s, c, n_kv_head, max_seq, head_dim, pos_offset, seq_len)
            }
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("kv_cache_write mismatch".into())),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_attention(
        &self,
        q: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        out: &mut Buffer,
        n_head: usize,
        n_kv_head: usize,
        max_seq: usize,
        kv_len: usize,
        head_dim: usize,
        scale: f32,
    ) -> Result<()> {
        match (self, q, k_cache, v_cache, out) {
            (
                Backend::Cpu(_),
                Buffer::Cpu(q),
                Buffer::Cpu(kc),
                Buffer::Cpu(vc),
                Buffer::Cpu(o),
            ) => {
                cpu::gqa_decode_attention(
                    q, kc, vc, o, n_head, n_kv_head, max_seq, kv_len, head_dim, scale,
                );
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (
                Backend::Cuda(cu),
                Buffer::Cuda(q),
                Buffer::Cuda(kc),
                Buffer::Cuda(vc),
                Buffer::Cuda(o),
            ) => cu.gqa_decode_attention(
                q, kc, vc, o, n_head, n_kv_head, max_seq, kv_len, head_dim, scale,
            ),
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("gqa_decode_attention mismatch".into())),
        }
    }

    pub fn token_embedding_fwd(
        &self,
        idx: &U32Buffer,
        wte: &Buffer,
        out: &mut Buffer,
        bt: usize,
        c: usize,
    ) -> Result<()> {
        match (self, idx, wte, out) {
            (Backend::Cpu(_), U32Buffer::Cpu(idx), Buffer::Cpu(wte), Buffer::Cpu(out)) => {
                cpu::token_embedding_fwd(idx, wte, out, bt, c);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (
                Backend::Cuda(cu),
                U32Buffer::Cuda(idx),
                Buffer::Cuda(wte),
                Buffer::Cuda(out),
            ) => cu.token_embedding_fwd(idx, wte, out, bt, c),
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("token_embedding_fwd mismatch".into())),
        }
    }

    pub fn token_embedding_bwd(
        &self,
        idx: &U32Buffer,
        d_out: &Buffer,
        d_wte: &mut Buffer,
        bt: usize,
        c: usize,
    ) -> Result<()> {
        match (self, idx, d_out, d_wte) {
            (
                Backend::Cpu(_),
                U32Buffer::Cpu(idx),
                Buffer::Cpu(d_out),
                Buffer::Cpu(d_wte),
            ) => {
                cpu::token_embedding_bwd(idx, d_out, d_wte, bt, c);
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (
                Backend::Cuda(cu),
                U32Buffer::Cuda(idx),
                Buffer::Cuda(d_out),
                Buffer::Cuda(d_wte),
            ) => cu.token_embedding_bwd(idx, d_out, d_wte, bt, c),
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("token_embedding_bwd mismatch".into())),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cross_entropy_masked_fwd_bwd(
        &self,
        logits: &Buffer,
        targets: &U32Buffer,
        losses: &mut Buffer,
        d_logits: &mut Buffer,
        bt: usize,
        v: usize,
        grad_scale: f32,
        write_grad: bool,
    ) -> Result<()> {
        match (self, logits, targets, losses, d_logits) {
            (
                Backend::Cpu(_),
                Buffer::Cpu(logits),
                U32Buffer::Cpu(targets),
                Buffer::Cpu(losses),
                Buffer::Cpu(d_logits),
            ) => {
                cpu::cross_entropy_masked_fwd_bwd(
                    logits, targets, losses, d_logits, bt, v, grad_scale, write_grad,
                );
                Ok(())
            }
            #[cfg(feature = "cuda")]
            (
                Backend::Cuda(cu),
                Buffer::Cuda(logits),
                U32Buffer::Cuda(targets),
                Buffer::Cuda(losses),
                Buffer::Cuda(d_logits),
            ) => cu.cross_entropy_masked_fwd_bwd(
                logits, targets, losses, d_logits, bt, v, grad_scale, write_grad,
            ),
            #[allow(unreachable_patterns)]
            _ => Err(Error::Backend("cross_entropy_masked_fwd_bwd mismatch".into())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: &[f32], b: &[f32], tol: f32, label: &str) {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                (x - y).abs() <= tol,
                "{label}[{i}]: {x} vs {y} (diff {})",
                (x - y).abs()
            );
        }
    }

    #[test]
    fn test_cpu_sgemm_and_batched_sgemm() {
        let be = Backend::cpu();
        // A[2, 3], B[3, 2] -> C[2, 2]
        let a = be.from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b = be.from_f32(&[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();
        let mut c = be.alloc_zeros(4).unwrap();
        be.sgemm(2, 2, 3, false, false, 1.0, &a, &b, 0.0, &mut c)
            .unwrap();
        assert_close(&be.to_vec(&c).unwrap(), &[58.0, 64.0, 139.0, 154.0], 1e-5, "nn");

        // trans_b: B_t[2, 3] -> A[2, 3] @ B_t^T[3, 2]
        let bt = be.from_f32(&[7.0, 9.0, 11.0, 8.0, 10.0, 12.0]).unwrap();
        be.sgemm(2, 2, 3, false, true, 1.0, &a, &bt, 0.0, &mut c)
            .unwrap();
        assert_close(&be.to_vec(&c).unwrap(), &[58.0, 64.0, 139.0, 154.0], 1e-5, "nt");

        // trans_a: A_t[3, 2] -> A_t^T[2, 3] @ B[3, 2]
        let at = be.from_f32(&[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]).unwrap();
        be.sgemm(2, 2, 3, true, false, 1.0, &at, &b, 0.0, &mut c)
            .unwrap();
        assert_close(&be.to_vec(&c).unwrap(), &[58.0, 64.0, 139.0, 154.0], 1e-5, "tn");

        // batched_sgemm batch=2
        let ba = be.from_f32(&[1.0, 2.0, 3.0, 4.0, 2.0, 0.0, 0.0, 2.0]).unwrap();
        let bb = be.from_f32(&[1.0, 0.0, 0.0, 1.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let mut bc = be.alloc_zeros(8).unwrap();
        be.batched_sgemm(2, 2, 2, 2, false, false, 1.0, &ba, 4, &bb, 4, 0.0, &mut bc, 4)
            .unwrap();
        assert_close(
            &be.to_vec(&bc).unwrap(),
            &[1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0],
            1e-5,
            "batched",
        );
    }

    #[test]
    fn test_cpu_kernels_sanity() {
        let be = Backend::cpu();
        // Causal softmax row 0 must be [1.0, 0.0, 0.0]
        let scores = be.from_f32(&[2.0, 100.0, 100.0, 1.0, 1.0, 100.0, 0.0, 0.0, 0.0]).unwrap();
        let mut probs = be.alloc_zeros(9).unwrap();
        be.causal_softmax_fwd(&scores, &mut probs, 1, 3, 1.0).unwrap();
        let p = be.to_vec(&probs).unwrap();
        assert_close(&p[0..3], &[1.0, 0.0, 0.0], 1e-6, "causal_r0");
        assert_close(&p[3..6], &[0.5, 0.5, 0.0], 1e-6, "causal_r1");
        assert_close(&p[6..9], &[1.0 / 3.0; 3], 1e-6, "causal_r2");

        // Cross entropy on uniform logits [0, 0, 0, 0] -> ln(4)
        let logits = be.from_f32(&[0.0; 4]).unwrap();
        let tgts = be.from_u32(&[2]).unwrap();
        let mut losses = be.alloc_zeros(1).unwrap();
        let mut dl = be.alloc_zeros(4).unwrap();
        be.cross_entropy_fwd_bwd(&logits, &tgts, &mut losses, &mut dl, 1, 4, 1.0, true)
            .unwrap();
        assert_close(&be.to_vec(&losses).unwrap(), &[4.0f32.ln()], 1e-5, "ce_loss");
        assert_close(
            &be.to_vec(&dl).unwrap(),
            &[0.25, 0.25, -0.75, 0.25],
            1e-5,
            "ce_grad",
        );
    }

    #[test]
    fn test_cuda_parity_if_available() {
        #[cfg(feature = "cuda")]
        let gpu = if cuda::is_cublas_available() {
            Backend::new(DeviceKind::Cuda).expect("CUDA toolkit found but Backend::new failed")
        } else {
            return;
        };
        #[cfg(not(feature = "cuda"))]
        return;
        let cpu = Backend::cpu();

        // 1. sgemm
        let a_h = vec![1.0, -2.0, 3.5, 0.25, -1.5, 2.0, 0.5, 1.25];
        let b_h = vec![0.5, 1.0, -0.5, 2.0, 1.5, -1.0, 0.25, 0.75];
        let mut c_cpu = cpu.alloc_zeros(4).unwrap();
        let mut c_gpu = gpu.alloc_zeros(4).unwrap();
        cpu.sgemm(2, 2, 4, false, true, 1.0, &cpu.from_f32(&a_h).unwrap(), &cpu.from_f32(&b_h).unwrap(), 0.0, &mut c_cpu).unwrap();
        gpu.sgemm(2, 2, 4, false, true, 1.0, &gpu.from_f32(&a_h).unwrap(), &gpu.from_f32(&b_h).unwrap(), 0.0, &mut c_gpu).unwrap();
        assert_close(&cpu.to_vec(&c_cpu).unwrap(), &gpu.to_vec(&c_gpu).unwrap(), 1e-4, "gpu_sgemm");

        // 2. layernorm_fwd + bwd
        let x_h = vec![0.2, -0.4, 0.7, 0.1, -0.5, 0.3, 0.8, -0.2];
        let g_h = vec![1.1, 0.9, 1.05, 0.85];
        let bt_h = vec![0.05, -0.02, 0.1, -0.05];
        let mut o_cpu = cpu.alloc_zeros(8).unwrap();
        let mut m_cpu = cpu.alloc_zeros(2).unwrap();
        let mut r_cpu = cpu.alloc_zeros(2).unwrap();
        cpu.layernorm_fwd(&cpu.from_f32(&x_h).unwrap(), &cpu.from_f32(&g_h).unwrap(), &cpu.from_f32(&bt_h).unwrap(), &mut o_cpu, &mut m_cpu, &mut r_cpu, 2, 4).unwrap();
        let mut o_gpu = gpu.alloc_zeros(8).unwrap();
        let mut m_gpu = gpu.alloc_zeros(2).unwrap();
        let mut r_gpu = gpu.alloc_zeros(2).unwrap();
        gpu.layernorm_fwd(&gpu.from_f32(&x_h).unwrap(), &gpu.from_f32(&g_h).unwrap(), &gpu.from_f32(&bt_h).unwrap(), &mut o_gpu, &mut m_gpu, &mut r_gpu, 2, 4).unwrap();
        assert_close(&cpu.to_vec(&o_cpu).unwrap(), &gpu.to_vec(&o_gpu).unwrap(), 1e-4, "gpu_ln_fwd");

        // 3. causal_softmax_fwd + bwd
        let sc_h = vec![1.0, 2.0, 3.0, -1.0, 0.5, 2.5, 0.2, -0.3, 0.8];
        let mut p_cpu = cpu.alloc_zeros(9).unwrap();
        let mut p_gpu = gpu.alloc_zeros(9).unwrap();
        cpu.causal_softmax_fwd(&cpu.from_f32(&sc_h).unwrap(), &mut p_cpu, 1, 3, 0.5).unwrap();
        gpu.causal_softmax_fwd(&gpu.from_f32(&sc_h).unwrap(), &mut p_gpu, 1, 3, 0.5).unwrap();
        assert_close(&cpu.to_vec(&p_cpu).unwrap(), &gpu.to_vec(&p_gpu).unwrap(), 1e-5, "gpu_csoftmax");

        // 4. cross_entropy_fwd_bwd
        let l_h = vec![0.4, -0.2, 1.1, 0.0, -0.5, 0.7, 0.2, 0.9];
        let t_h = vec![2u32, 1u32];
        let mut loss_cpu = cpu.alloc_zeros(2).unwrap();
        let mut dl_cpu = cpu.alloc_zeros(8).unwrap();
        let mut loss_gpu = gpu.alloc_zeros(2).unwrap();
        let mut dl_gpu = gpu.alloc_zeros(8).unwrap();
        cpu.cross_entropy_fwd_bwd(&cpu.from_f32(&l_h).unwrap(), &cpu.from_u32(&t_h).unwrap(), &mut loss_cpu, &mut dl_cpu, 2, 4, 0.5, true).unwrap();
        gpu.cross_entropy_fwd_bwd(&gpu.from_f32(&l_h).unwrap(), &gpu.from_u32(&t_h).unwrap(), &mut loss_gpu, &mut dl_gpu, 2, 4, 0.5, true).unwrap();
        assert_close(&cpu.to_vec(&loss_cpu).unwrap(), &gpu.to_vec(&loss_gpu).unwrap(), 1e-5, "gpu_ce_loss");
        assert_close(&cpu.to_vec(&dl_cpu).unwrap(), &gpu.to_vec(&dl_gpu).unwrap(), 1e-5, "gpu_ce_grad");

        // 5. V2 RMSNorm fwd + bwd
        let mut r_out_c = cpu.alloc_zeros(8).unwrap();
        let mut r_rstd_c = cpu.alloc_zeros(2).unwrap();
        let mut r_dx_c = cpu.alloc_zeros(8).unwrap();
        let mut r_dg_c = cpu.alloc_zeros(4).unwrap();
        cpu.rmsnorm_fwd(&cpu.from_f32(&x_h).unwrap(), &cpu.from_f32(&g_h).unwrap(), &mut r_out_c, &mut r_rstd_c, 2, 4).unwrap();
        cpu.rmsnorm_bwd(&cpu.from_f32(&l_h).unwrap(), &cpu.from_f32(&x_h).unwrap(), &cpu.from_f32(&g_h).unwrap(), &r_rstd_c, &mut r_dx_c, &mut r_dg_c, 2, 4).unwrap();

        let mut r_out_g = gpu.alloc_zeros(8).unwrap();
        let mut r_rstd_g = gpu.alloc_zeros(2).unwrap();
        let mut r_dx_g = gpu.alloc_zeros(8).unwrap();
        let mut r_dg_g = gpu.alloc_zeros(4).unwrap();
        gpu.rmsnorm_fwd(&gpu.from_f32(&x_h).unwrap(), &gpu.from_f32(&g_h).unwrap(), &mut r_out_g, &mut r_rstd_g, 2, 4).unwrap();
        gpu.rmsnorm_bwd(&gpu.from_f32(&l_h).unwrap(), &gpu.from_f32(&x_h).unwrap(), &gpu.from_f32(&g_h).unwrap(), &r_rstd_g, &mut r_dx_g, &mut r_dg_g, 2, 4).unwrap();
        assert_close(&cpu.to_vec(&r_out_c).unwrap(), &gpu.to_vec(&r_out_g).unwrap(), 1e-5, "gpu_rmsnorm_fwd");
        assert_close(&cpu.to_vec(&r_dx_c).unwrap(), &gpu.to_vec(&r_dx_g).unwrap(), 1e-5, "gpu_rmsnorm_dx");
        assert_close(&cpu.to_vec(&r_dg_c).unwrap(), &gpu.to_vec(&r_dg_g).unwrap(), 1e-5, "gpu_rmsnorm_dg");

        // 6. V2 SwiGLU fwd + bwd
        let mut sw_o_c = cpu.alloc_zeros(8).unwrap();
        let mut sw_dg_c = cpu.alloc_zeros(8).unwrap();
        let mut sw_du_c = cpu.alloc_zeros(8).unwrap();
        cpu.swiglu_fwd(&cpu.from_f32(&a_h).unwrap(), &cpu.from_f32(&b_h).unwrap(), &mut sw_o_c).unwrap();
        cpu.swiglu_bwd(&cpu.from_f32(&x_h).unwrap(), &cpu.from_f32(&a_h).unwrap(), &cpu.from_f32(&b_h).unwrap(), &mut sw_dg_c, &mut sw_du_c).unwrap();
        let mut sw_o_g = gpu.alloc_zeros(8).unwrap();
        let mut sw_dg_g = gpu.alloc_zeros(8).unwrap();
        let mut sw_du_g = gpu.alloc_zeros(8).unwrap();
        gpu.swiglu_fwd(&gpu.from_f32(&a_h).unwrap(), &gpu.from_f32(&b_h).unwrap(), &mut sw_o_g).unwrap();
        gpu.swiglu_bwd(&gpu.from_f32(&x_h).unwrap(), &gpu.from_f32(&a_h).unwrap(), &gpu.from_f32(&b_h).unwrap(), &mut sw_dg_g, &mut sw_du_g).unwrap();
        assert_close(&cpu.to_vec(&sw_o_c).unwrap(), &gpu.to_vec(&sw_o_g).unwrap(), 1e-5, "gpu_swiglu_fwd");
        assert_close(&cpu.to_vec(&sw_dg_c).unwrap(), &gpu.to_vec(&sw_dg_g).unwrap(), 1e-5, "gpu_swiglu_dg");
        assert_close(&cpu.to_vec(&sw_du_c).unwrap(), &gpu.to_vec(&sw_du_g).unwrap(), 1e-5, "gpu_swiglu_du");

        // 7. V2 RoPE fwd + bwd (B=1, n_heads=2, T=2, head_dim=4 -> 16 floats)
        let rp_in: Vec<f32> = (0..16).map(|i| (i as f32) * 0.1 - 0.5).collect();
        let mut rp_o_c = cpu.alloc_zeros(16).unwrap();
        let mut rp_dx_c = cpu.alloc_zeros(16).unwrap();
        cpu.rope_fwd(&cpu.from_f32(&rp_in).unwrap(), &mut rp_o_c, 1, 2, 2, 4, 3, 10000.0).unwrap();
        cpu.rope_bwd(&rp_o_c, &mut rp_dx_c, 1, 2, 2, 4, 3, 10000.0).unwrap();
        let mut rp_o_g = gpu.alloc_zeros(16).unwrap();
        let mut rp_dx_g = gpu.alloc_zeros(16).unwrap();
        gpu.rope_fwd(&gpu.from_f32(&rp_in).unwrap(), &mut rp_o_g, 1, 2, 2, 4, 3, 10000.0).unwrap();
        gpu.rope_bwd(&rp_o_g, &mut rp_dx_g, 1, 2, 2, 4, 3, 10000.0).unwrap();
        assert_close(&cpu.to_vec(&rp_o_c).unwrap(), &gpu.to_vec(&rp_o_g).unwrap(), 1e-5, "gpu_rope_fwd");
        assert_close(&rp_in, &gpu.to_vec(&rp_dx_g).unwrap(), 1e-5, "gpu_rope_inv");
        assert_close(&cpu.to_vec(&rp_dx_c).unwrap(), &gpu.to_vec(&rp_dx_g).unwrap(), 1e-5, "gpu_rope_bwd");

        // 8. V2 GQA repeat_kv + kv_cache_write + gqa_decode_attention
        let kv_in: Vec<f32> = (0..16).map(|i| (i as f32) * 0.15 - 0.8).collect(); // [1, n_kv=2, T=2, head_dim=4]
        let mut rep_c = cpu.alloc_zeros(32).unwrap();
        let mut rep_g = gpu.alloc_zeros(32).unwrap();
        cpu.repeat_kv_fwd(&cpu.from_f32(&kv_in).unwrap(), &mut rep_c, 1, 2, 2, 2, 4).unwrap();
        gpu.repeat_kv_fwd(&gpu.from_f32(&kv_in).unwrap(), &mut rep_g, 1, 2, 2, 2, 4).unwrap();
        assert_close(&cpu.to_vec(&rep_c).unwrap(), &gpu.to_vec(&rep_g).unwrap(), 1e-6, "gpu_repeat_kv");

        let mut kc_c = cpu.alloc_zeros(2 * 8 * 4).unwrap();
        let mut vc_c = cpu.alloc_zeros(2 * 8 * 4).unwrap();
        cpu.kv_cache_write(&cpu.from_f32(&kv_in).unwrap(), &mut kc_c, 2, 8, 4, 0, 2).unwrap();
        cpu.kv_cache_write(&cpu.from_f32(&kv_in).unwrap(), &mut vc_c, 2, 8, 4, 0, 2).unwrap();
        let mut kc_g = gpu.alloc_zeros(2 * 8 * 4).unwrap();
        let mut vc_g = gpu.alloc_zeros(2 * 8 * 4).unwrap();
        gpu.kv_cache_write(&gpu.from_f32(&kv_in).unwrap(), &mut kc_g, 2, 8, 4, 0, 2).unwrap();
        gpu.kv_cache_write(&gpu.from_f32(&kv_in).unwrap(), &mut vc_g, 2, 8, 4, 0, 2).unwrap();

        let q_step: Vec<f32> = (0..16).map(|i| (i as f32) * 0.05).collect(); // [n_head=4, head_dim=4]
        let mut dec_c = cpu.alloc_zeros(16).unwrap();
        let mut dec_g = gpu.alloc_zeros(16).unwrap();
        cpu.gqa_decode_attention(&cpu.from_f32(&q_step).unwrap(), &kc_c, &vc_c, &mut dec_c, 4, 2, 8, 2, 4, 0.5).unwrap();
        gpu.gqa_decode_attention(&gpu.from_f32(&q_step).unwrap(), &kc_g, &vc_g, &mut dec_g, 4, 2, 8, 2, 4, 0.5).unwrap();
        assert_close(&cpu.to_vec(&dec_c).unwrap(), &gpu.to_vec(&dec_g).unwrap(), 1e-5, "gpu_gqa_decode");

        // 9. V2 masked cross-entropy (row 0 ignored via u32::MAX)
        let t_mask = vec![u32::MAX, 1u32];
        let mut ml_c = cpu.alloc_zeros(2).unwrap();
        let mut mdl_c = cpu.alloc_zeros(8).unwrap();
        let mut ml_g = gpu.alloc_zeros(2).unwrap();
        let mut mdl_g = gpu.alloc_zeros(8).unwrap();
        cpu.cross_entropy_masked_fwd_bwd(&cpu.from_f32(&l_h).unwrap(), &cpu.from_u32(&t_mask).unwrap(), &mut ml_c, &mut mdl_c, 2, 4, 1.0, true).unwrap();
        gpu.cross_entropy_masked_fwd_bwd(&gpu.from_f32(&l_h).unwrap(), &gpu.from_u32(&t_mask).unwrap(), &mut ml_g, &mut mdl_g, 2, 4, 1.0, true).unwrap();
        assert_close(&cpu.to_vec(&ml_c).unwrap(), &gpu.to_vec(&ml_g).unwrap(), 1e-5, "gpu_ce_mask_loss");
        assert_close(&cpu.to_vec(&mdl_c).unwrap(), &gpu.to_vec(&mdl_g).unwrap(), 1e-5, "gpu_ce_mask_grad");
    }
}
