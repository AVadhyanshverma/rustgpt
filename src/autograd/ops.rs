use std::sync::Arc;

use crate::autograd::tape::Tape;
use crate::autograd::tensor::Tensor;
use crate::backend::{Buffer, U32Buffer};
use crate::error::{Error, Result};

/// Token + positional embedding: `idx` [B * T] -> out [B * T, C]
pub fn embedding(
    mut tape: Option<&mut Tape>,
    idx: &Arc<U32Buffer>,
    wte: &Tensor,
    wpe: &Tensor,
    b: usize,
    t: usize,
) -> Result<Tensor> {
    let backend = wte.backend();
    let c = wte.shape()[1];
    let mut out_buf = backend.alloc_zeros(b * t * c)?;
    backend.embedding_fwd(idx, &wte.data(), &wpe.data(), &mut out_buf, b, t, c)?;

    let req = wte.requires_grad() || wpe.requires_grad();
    let out = Tensor::from_buffer(backend, out_buf, vec![b * t, c], req, false);

    if let Some(t_ref) = tape.as_deref_mut() {
        if req {
            let idx_c = idx.clone();
            let wte_c = wte.clone();
            let wpe_c = wpe.clone();
            let v_size = wte.shape()[0];
            let block_size = wpe.shape()[0];

            t_ref.push(
                &out,
                Box::new(move |d_out, grads| {
                    let be = wte_c.backend();
                    let mut d_wte = be.alloc_zeros(v_size * c)?;
                    let mut d_wpe = be.alloc_zeros(block_size * c)?;
                    be.embedding_bwd(&idx_c, d_out, &mut d_wte, &mut d_wpe, b, t, c)?;
                    if wte_c.requires_grad() {
                        grads.accumulate(&wte_c, d_wte)?;
                    }
                    if wpe_c.requires_grad() {
                        grads.accumulate(&wpe_c, d_wpe)?;
                    }
                    Ok(())
                }),
            );
        }
    }

    Ok(out)
}

/// Linear layer: `x[M, K] @ weight[N, K]^T + bias[N]` -> `out[M, N]`
pub fn linear(
    mut tape: Option<&mut Tape>,
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
) -> Result<Tensor> {
    if x.shape().len() != 2 || weight.shape().len() != 2 {
        return Err(Error::Shape(format!(
            "linear expects 2D tensors, got x={:?}, weight={:?}",
            x.shape(),
            weight.shape()
        )));
    }
    let m = x.shape()[0];
    let k = x.shape()[1];
    let n = weight.shape()[0];
    if weight.shape()[1] != k {
        return Err(Error::Shape(format!(
            "linear inner dim mismatch: x={:?}, weight={:?}",
            x.shape(),
            weight.shape()
        )));
    }

    let backend = x.backend();
    let mut out_buf = backend.alloc_zeros(m * n)?;
    backend.sgemm(
        m,
        n,
        k,
        false,
        true,
        1.0,
        &x.data(),
        &weight.data(),
        0.0,
        &mut out_buf,
    )?;

    if let Some(b) = bias {
        if b.shape() != [n] {
            return Err(Error::Shape(format!(
                "linear bias shape {:?} != [{n}]",
                b.shape()
            )));
        }
        let mut biased = backend.alloc_zeros(m * n)?;
        backend.bias_add_fwd(&out_buf, &b.data(), &mut biased, m, n)?;
        out_buf = biased;
    }

    let req = x.requires_grad()
        || weight.requires_grad()
        || bias.is_some_and(|b| b.requires_grad());
    let out = Tensor::from_buffer(backend, out_buf, vec![m, n], req, false);

    if let Some(t_ref) = tape.as_deref_mut() {
        if req {
            let x_c = x.clone();
            let w_c = weight.clone();
            let b_c = bias.cloned();
            t_ref.push(
                &out,
                Box::new(move |d_out, grads| {
                    let be = x_c.backend();
                    if x_c.requires_grad() {
                        // d_x[M, K] = d_out[M, N] @ weight[N, K]
                        let mut d_x = be.alloc_zeros(m * k)?;
                        be.sgemm(
                            m,
                            k,
                            n,
                            false,
                            false,
                            1.0,
                            d_out,
                            &w_c.data(),
                            0.0,
                            &mut d_x,
                        )?;
                        grads.accumulate(&x_c, d_x)?;
                    }
                    if w_c.requires_grad() {
                        // d_w[N, K] = d_out^T[N, M] @ x[M, K]
                        let mut d_w = be.alloc_zeros(n * k)?;
                        be.sgemm(
                            n,
                            k,
                            m,
                            true,
                            false,
                            1.0,
                            d_out,
                            &x_c.data(),
                            0.0,
                            &mut d_w,
                        )?;
                        grads.accumulate(&w_c, d_w)?;
                    }
                    if let Some(b_t) = b_c {
                        if b_t.requires_grad() {
                            let mut d_b = be.alloc_zeros(n)?;
                            be.bias_add_bwd(d_out, &mut d_b, m, n)?;
                            grads.accumulate(&b_t, d_b)?;
                        }
                    }
                    Ok(())
                }),
            );
        }
    }

    Ok(out)
}

/// Elementwise addition: `a + b`
pub fn add(mut tape: Option<&mut Tape>, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if a.shape() != b.shape() {
        return Err(Error::Shape(format!(
            "add shape mismatch: {:?} vs {:?}",
            a.shape(),
            b.shape()
        )));
    }
    let backend = a.backend();
    let numel = a.numel();
    let mut out_buf = backend.alloc_zeros(numel)?;
    backend.add_fwd(&a.data(), &b.data(), &mut out_buf)?;

    let req = a.requires_grad() || b.requires_grad();
    let out = Tensor::from_buffer(backend, out_buf, a.shape().to_vec(), req, false);

    if let Some(t_ref) = tape.as_deref_mut() {
        if req {
            let a_c = a.clone();
            let b_c = b.clone();
            t_ref.push(
                &out,
                Box::new(move |d_out, grads| {
                    let be = a_c.backend();
                    if a_c.requires_grad() {
                        grads.accumulate(&a_c, be.clone_buf(d_out)?)?;
                    }
                    if b_c.requires_grad() {
                        grads.accumulate(&b_c, be.clone_buf(d_out)?)?;
                    }
                    Ok(())
                }),
            );
        }
    }

    Ok(out)
}

/// LayerNorm over last dim `C`: `x[N, C]`, `gamma[C]`, `beta[C]`
pub fn layer_norm(
    mut tape: Option<&mut Tape>,
    x: &Tensor,
    gamma: &Tensor,
    beta: &Tensor,
) -> Result<Tensor> {
    if x.shape().len() != 2 {
        return Err(Error::Shape(format!(
            "layer_norm expects 2D tensor, got {:?}",
            x.shape()
        )));
    }
    let n = x.shape()[0];
    let c = x.shape()[1];
    let backend = x.backend();

    let mut out_buf = backend.alloc_zeros(n * c)?;
    let mut mean_buf = backend.alloc_zeros(n)?;
    let mut rstd_buf = backend.alloc_zeros(n)?;
    backend.layernorm_fwd(
        &x.data(),
        &gamma.data(),
        &beta.data(),
        &mut out_buf,
        &mut mean_buf,
        &mut rstd_buf,
        n,
        c,
    )?;

    let req = x.requires_grad() || gamma.requires_grad() || beta.requires_grad();
    let out = Tensor::from_buffer(backend, out_buf, vec![n, c], req, false);

    if let Some(t_ref) = tape.as_deref_mut() {
        if req {
            let x_c = x.clone();
            let g_c = gamma.clone();
            let b_c = beta.clone();
            t_ref.push(
                &out,
                Box::new(move |d_out, grads| {
                    let be = x_c.backend();
                    let mut d_x = be.alloc_zeros(n * c)?;
                    let mut d_g = be.alloc_zeros(c)?;
                    let mut d_b = be.alloc_zeros(c)?;
                    be.layernorm_bwd(
                        d_out,
                        &x_c.data(),
                        &g_c.data(),
                        &mean_buf,
                        &rstd_buf,
                        &mut d_x,
                        &mut d_g,
                        &mut d_b,
                        n,
                        c,
                    )?;
                    if x_c.requires_grad() {
                        grads.accumulate(&x_c, d_x)?;
                    }
                    if g_c.requires_grad() {
                        grads.accumulate(&g_c, d_g)?;
                    }
                    if b_c.requires_grad() {
                        grads.accumulate(&b_c, d_b)?;
                    }
                    Ok(())
                }),
            );
        }
    }

    Ok(out)
}

/// GELU activation (GPT-2 tanh approximation)
pub fn gelu(mut tape: Option<&mut Tape>, x: &Tensor) -> Result<Tensor> {
    let backend = x.backend();
    let numel = x.numel();
    let mut out_buf = backend.alloc_zeros(numel)?;
    backend.gelu_fwd(&x.data(), &mut out_buf)?;

    let req = x.requires_grad();
    let out = Tensor::from_buffer(backend, out_buf, x.shape().to_vec(), req, false);

    if let Some(t_ref) = tape.as_deref_mut() {
        if req {
            let x_c = x.clone();
            t_ref.push(
                &out,
                Box::new(move |d_out, grads| {
                    let be = x_c.backend();
                    let mut d_x = be.alloc_zeros(numel)?;
                    be.gelu_bwd(d_out, &x_c.data(), &mut d_x)?;
                    grads.accumulate(&x_c, d_x)?;
                    Ok(())
                }),
            );
        }
    }

    Ok(out)
}

/// Inverted dropout active only when `tape.is_some()` and `p > 0.0`.
pub fn dropout(
    mut tape: Option<&mut Tape>,
    x: &Tensor,
    p: f32,
    seed: u64,
) -> Result<Tensor> {
    if tape.is_none() || p <= 0.0 {
        // Identity pass-through in eval or p == 0
        let be = x.backend();
        let buf = be.clone_buf(&x.data())?;
        let req = tape.is_some() && x.requires_grad();
        let out = Tensor::from_buffer(be, buf, x.shape().to_vec(), req, false);
        if let Some(t_ref) = tape.as_deref_mut() {
            if req {
                let x_c = x.clone();
                t_ref.push(
                    &out,
                    Box::new(move |d_out, grads| {
                        let be = x_c.backend();
                        grads.accumulate(&x_c, be.clone_buf(d_out)?)
                    }),
                );
            }
        }
        return Ok(out);
    }

    let backend = x.backend();
    let numel = x.numel();
    let mut out_buf = backend.alloc_zeros(numel)?;
    backend.dropout_fwd(&x.data(), &mut out_buf, p, seed)?;

    let req = x.requires_grad();
    let out = Tensor::from_buffer(backend, out_buf, x.shape().to_vec(), req, false);
    if let Some(t_ref) = tape.as_deref_mut() {
        if req {
            let x_c = x.clone();
            t_ref.push(
                &out,
                Box::new(move |d_out, grads| {
                    let be = x_c.backend();
                    let mut d_x = be.alloc_zeros(numel)?;
                    be.dropout_bwd(d_out, &mut d_x, p, seed)?;
                    grads.accumulate(&x_c, d_x)
                }),
            );
        }
    }
    Ok(out)
}

/// Fused Multi-Head Causal Self-Attention: `qkv[B*T, 3*C] -> out[B*T, C]`
#[allow(clippy::too_many_arguments)]
pub fn causal_attention(
    mut tape: Option<&mut Tape>,
    qkv: &Tensor,
    b: usize,
    t: usize,
    n_head: usize,
    head_dim: usize,
    attn_dropout_p: f32,
    seed: u64,
) -> Result<Tensor> {
    let c = n_head * head_dim;
    if qkv.shape() != [b * t, 3 * c] {
        return Err(Error::Shape(format!(
            "causal_attention expects [{}, {}], got {:?}",
            b * t,
            3 * c,
            qkv.shape()
        )));
    }
    let backend = qkv.backend();
    let bh = b * n_head;
    let qkv_elems = bh * t * head_dim;
    let att_elems = bh * t * t;

    let mut q = backend.alloc_zeros(qkv_elems)?;
    let mut k = backend.alloc_zeros(qkv_elems)?;
    let mut v = backend.alloc_zeros(qkv_elems)?;
    backend.split_qkv_fwd(&qkv.data(), &mut q, &mut k, &mut v, b, t, n_head, head_dim)?;

    let mut scores = backend.alloc_zeros(att_elems)?;
    backend.batched_sgemm(
        bh,
        t,
        t,
        head_dim,
        false,
        true,
        1.0,
        &q,
        t * head_dim,
        &k,
        t * head_dim,
        0.0,
        &mut scores,
        t * t,
    )?;

    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut probs = backend.alloc_zeros(att_elems)?;
    backend.causal_softmax_fwd(&scores, &mut probs, bh, t, scale)?;
    drop(scores);

    let active_drop = tape.is_some() && attn_dropout_p > 0.0;
    let probs_used = if active_drop {
        let mut p_drop = backend.alloc_zeros(att_elems)?;
        backend.dropout_fwd(&probs, &mut p_drop, attn_dropout_p, seed)?;
        p_drop
    } else {
        backend.clone_buf(&probs)?
    };

    let mut ctx_heads = backend.alloc_zeros(qkv_elems)?;
    backend.batched_sgemm(
        bh,
        t,
        head_dim,
        t,
        false,
        false,
        1.0,
        &probs_used,
        t * t,
        &v,
        t * head_dim,
        0.0,
        &mut ctx_heads,
        t * head_dim,
    )?;

    let mut out_buf = backend.alloc_zeros(b * t * c)?;
    backend.merge_heads_fwd(&ctx_heads, &mut out_buf, b, t, n_head, head_dim)?;
    drop(ctx_heads);

    let req = qkv.requires_grad();
    let out = Tensor::from_buffer(backend, out_buf, vec![b * t, c], req, false);

    if let Some(t_ref) = tape.as_deref_mut() {
        if req {
            let qkv_c = qkv.clone();
            t_ref.push(
                &out,
                Box::new(move |d_out, grads| {
                    let be = qkv_c.backend();
                    let mut d_ctx = be.alloc_zeros(qkv_elems)?;
                    be.merge_heads_bwd(d_out, &mut d_ctx, b, t, n_head, head_dim)?;

                    // d_probs_used = d_ctx @ V^T
                    let mut d_probs_used = be.alloc_zeros(att_elems)?;
                    be.batched_sgemm(
                        bh,
                        t,
                        t,
                        head_dim,
                        false,
                        true,
                        1.0,
                        &d_ctx,
                        t * head_dim,
                        &v,
                        t * head_dim,
                        0.0,
                        &mut d_probs_used,
                        t * t,
                    )?;

                    // d_V = probs_used^T @ d_ctx
                    let mut d_v = be.alloc_zeros(qkv_elems)?;
                    be.batched_sgemm(
                        bh,
                        t,
                        head_dim,
                        t,
                        true,
                        false,
                        1.0,
                        &probs_used,
                        t * t,
                        &d_ctx,
                        t * head_dim,
                        0.0,
                        &mut d_v,
                        t * head_dim,
                    )?;
                    drop(d_ctx);
                    drop(probs_used);
                    drop(v);

                    let d_probs = if active_drop {
                        let mut dp = be.alloc_zeros(att_elems)?;
                        be.dropout_bwd(&d_probs_used, &mut dp, attn_dropout_p, seed)?;
                        dp
                    } else {
                        d_probs_used
                    };

                    let mut d_scores = be.alloc_zeros(att_elems)?;
                    be.causal_softmax_bwd(&d_probs, &probs, &mut d_scores, bh, t, scale)?;
                    drop(d_probs);
                    drop(probs);

                    // d_Q = d_scores @ K
                    let mut d_q = be.alloc_zeros(qkv_elems)?;
                    be.batched_sgemm(
                        bh,
                        t,
                        head_dim,
                        t,
                        false,
                        false,
                        1.0,
                        &d_scores,
                        t * t,
                        &k,
                        t * head_dim,
                        0.0,
                        &mut d_q,
                        t * head_dim,
                    )?;

                    // d_K = d_scores^T @ Q
                    let mut d_k = be.alloc_zeros(qkv_elems)?;
                    be.batched_sgemm(
                        bh,
                        t,
                        head_dim,
                        t,
                        true,
                        false,
                        1.0,
                        &d_scores,
                        t * t,
                        &q,
                        t * head_dim,
                        0.0,
                        &mut d_k,
                        t * head_dim,
                    )?;
                    drop(d_scores);
                    drop(q);
                    drop(k);

                    let mut d_qkv = be.alloc_zeros(b * t * 3 * c)?;
                    be.split_qkv_bwd(&d_q, &d_k, &d_v, &mut d_qkv, b, t, n_head, head_dim)?;
                    grads.accumulate(&qkv_c, d_qkv)
                }),
            );
        }
    }

    Ok(out)
}

/// Fused Cross-Entropy Loss over `logits[BT, V]` and `targets[BT]`.
/// Returns `(mean_loss, optional_d_logits_for_backward)`.
pub fn cross_entropy_loss(
    logits: &Tensor,
    targets: &U32Buffer,
    compute_grad: bool,
    loss_scale: f32,
) -> Result<(f32, Option<Buffer>)> {
    if logits.shape().len() != 2 {
        return Err(Error::Shape(format!(
            "cross_entropy expects 2D logits, got {:?}",
            logits.shape()
        )));
    }
    let bt = logits.shape()[0];
    let v = logits.shape()[1];
    if targets.len() != bt {
        return Err(Error::Shape(format!(
            "targets len {} != logits rows {bt}",
            targets.len()
        )));
    }

    let backend = logits.backend();
    let mut losses = backend.alloc_zeros(bt)?;
    let write_grad = compute_grad && logits.requires_grad();
    let grad_scale = loss_scale / (bt as f32);
    let mut d_logits = if write_grad {
        backend.alloc_zeros(bt * v)?
    } else {
        backend.alloc_zeros(1)?
    };

    backend.cross_entropy_fwd_bwd(
        &logits.data(),
        targets,
        &mut losses,
        &mut d_logits,
        bt,
        v,
        grad_scale,
        write_grad,
    )?;

    let losses_host = backend.to_vec(&losses)?;
    let mean_loss = losses_host.iter().map(|&x| x as f64).sum::<f64>() as f32 / (bt as f32);

    Ok((mean_loss, if write_grad { Some(d_logits) } else { None }))
}

// ============================================================
// V2 Modern SLM Differentiable Ops
// ============================================================

/// Token-only embedding (no positional table, used with RoPE): `idx[BT] -> out[BT, C]`
pub fn token_embedding(
    mut tape: Option<&mut Tape>,
    idx: &Arc<U32Buffer>,
    wte: &Tensor,
) -> Result<Tensor> {
    let backend = wte.backend();
    let bt = idx.len();
    let v_size = wte.shape()[0];
    let c = wte.shape()[1];
    let mut out_buf = backend.alloc_zeros(bt * c)?;
    backend.token_embedding_fwd(idx, &wte.data(), &mut out_buf, bt, c)?;

    let req = wte.requires_grad();
    let out = Tensor::from_buffer(backend, out_buf, vec![bt, c], req, false);

    if let Some(t_ref) = tape.as_deref_mut() {
        if req {
            let idx_c = idx.clone();
            let wte_c = wte.clone();
            t_ref.push(
                &out,
                Box::new(move |d_out, grads| {
                    let be = wte_c.backend();
                    let mut d_wte = be.alloc_zeros(v_size * c)?;
                    be.token_embedding_bwd(&idx_c, d_out, &mut d_wte, bt, c)?;
                    grads.accumulate(&wte_c, d_wte)
                }),
            );
        }
    }
    Ok(out)
}

/// RMSNorm over last dim `C`: `x[N, C], gamma[C] -> out[N, C]`
pub fn rms_norm(mut tape: Option<&mut Tape>, x: &Tensor, gamma: &Tensor) -> Result<Tensor> {
    if x.shape().len() != 2 {
        return Err(Error::Shape(format!(
            "rms_norm expects 2D tensor, got {:?}",
            x.shape()
        )));
    }
    let n = x.shape()[0];
    let c = x.shape()[1];
    if gamma.shape() != [c] {
        return Err(Error::Shape(format!(
            "rms_norm gamma {:?} != [{c}]",
            gamma.shape()
        )));
    }
    let backend = x.backend();
    let mut out_buf = backend.alloc_zeros(n * c)?;
    let mut rstd_buf = backend.alloc_zeros(n)?;
    backend.rmsnorm_fwd(&x.data(), &gamma.data(), &mut out_buf, &mut rstd_buf, n, c)?;

    let req = x.requires_grad() || gamma.requires_grad();
    let out = Tensor::from_buffer(backend, out_buf, vec![n, c], req, false);

    if let Some(t_ref) = tape.as_deref_mut() {
        if req {
            let x_c = x.clone();
            let g_c = gamma.clone();
            t_ref.push(
                &out,
                Box::new(move |d_out, grads| {
                    let be = x_c.backend();
                    let mut d_x = be.alloc_zeros(n * c)?;
                    let mut d_g = be.alloc_zeros(c)?;
                    be.rmsnorm_bwd(
                        d_out,
                        &x_c.data(),
                        &g_c.data(),
                        &rstd_buf,
                        &mut d_x,
                        &mut d_g,
                        n,
                        c,
                    )?;
                    if x_c.requires_grad() {
                        grads.accumulate(&x_c, d_x)?;
                    }
                    if g_c.requires_grad() {
                        grads.accumulate(&g_c, d_g)?;
                    }
                    Ok(())
                }),
            );
        }
    }
    Ok(out)
}

/// SwiGLU elementwise gated activation: `silu(gate) * up`
pub fn swiglu(mut tape: Option<&mut Tape>, gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    if gate.shape() != up.shape() {
        return Err(Error::Shape(format!(
            "swiglu shape mismatch: {:?} vs {:?}",
            gate.shape(),
            up.shape()
        )));
    }
    let backend = gate.backend();
    let numel = gate.numel();
    let mut out_buf = backend.alloc_zeros(numel)?;
    backend.swiglu_fwd(&gate.data(), &up.data(), &mut out_buf)?;

    let req = gate.requires_grad() || up.requires_grad();
    let out = Tensor::from_buffer(backend, out_buf, gate.shape().to_vec(), req, false);

    if let Some(t_ref) = tape.as_deref_mut() {
        if req {
            let g_c = gate.clone();
            let u_c = up.clone();
            t_ref.push(
                &out,
                Box::new(move |d_out, grads| {
                    let be = g_c.backend();
                    let mut d_gate = be.alloc_zeros(numel)?;
                    let mut d_up = be.alloc_zeros(numel)?;
                    be.swiglu_bwd(d_out, &g_c.data(), &u_c.data(), &mut d_gate, &mut d_up)?;
                    if g_c.requires_grad() {
                        grads.accumulate(&g_c, d_gate)?;
                    }
                    if u_c.requires_grad() {
                        grads.accumulate(&u_c, d_up)?;
                    }
                    Ok(())
                }),
            );
        }
    }
    Ok(out)
}

/// Grouped-Query Causal Self-Attention with QK-Norm & RoPE:
/// `q_proj[B*T, n_head*head_dim]`, `k_proj/v_proj[B*T, n_kv_head*head_dim]` -> `out[B*T, n_head*head_dim]`
#[allow(clippy::too_many_arguments)]
pub fn gqa_attention(
    mut tape: Option<&mut Tape>,
    q_proj: &Tensor,
    k_proj: &Tensor,
    v_proj: &Tensor,
    q_norm_w: &Tensor,
    k_norm_w: &Tensor,
    b: usize,
    t: usize,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    rope_theta: f32,
    attn_dropout_p: f32,
    seed: u64,
) -> Result<Tensor> {
    if !n_head.is_multiple_of(n_kv_head) {
        return Err(Error::Shape(format!(
            "n_head ({n_head}) must be divisible by n_kv_head ({n_kv_head})"
        )));
    }
    let group_size = n_head / n_kv_head;
    let c_q = n_head * head_dim;
    let c_kv = n_kv_head * head_dim;
    if q_proj.shape() != [b * t, c_q]
        || k_proj.shape() != [b * t, c_kv]
        || v_proj.shape() != [b * t, c_kv]
    {
        return Err(Error::Shape("gqa_attention projection shape mismatch".into()));
    }

    let be = q_proj.backend();
    let bh_q = b * n_head;
    let bh_kv = b * n_kv_head;
    let q_elems = bh_q * t * head_dim;
    let kv_elems = bh_kv * t * head_dim;
    let att_elems = bh_q * t * t;

    // 1. Transpose projections to head-major [B, heads, T, head_dim]
    let mut q_h = be.alloc_zeros(q_elems)?;
    let mut k_h = be.alloc_zeros(kv_elems)?;
    let mut v_h = be.alloc_zeros(kv_elems)?;
    be.merge_heads_bwd(&q_proj.data(), &mut q_h, b, t, n_head, head_dim)?;
    be.merge_heads_bwd(&k_proj.data(), &mut k_h, b, t, n_kv_head, head_dim)?;
    be.merge_heads_bwd(&v_proj.data(), &mut v_h, b, t, n_kv_head, head_dim)?;

    // 2. Per-head QK-Norm (RMSNorm over head_dim)
    let q_rows = bh_q * t;
    let k_rows = bh_kv * t;
    let mut q_norm = be.alloc_zeros(q_elems)?;
    let mut q_rstd = be.alloc_zeros(q_rows)?;
    be.rmsnorm_fwd(&q_h, &q_norm_w.data(), &mut q_norm, &mut q_rstd, q_rows, head_dim)?;

    let mut k_norm = be.alloc_zeros(kv_elems)?;
    let mut k_rstd = be.alloc_zeros(k_rows)?;
    be.rmsnorm_fwd(&k_h, &k_norm_w.data(), &mut k_norm, &mut k_rstd, k_rows, head_dim)?;

    // 3. RoPE on Q_norm and K_norm
    let mut q_rot = be.alloc_zeros(q_elems)?;
    let mut k_rot = be.alloc_zeros(kv_elems)?;
    be.rope_fwd(&q_norm, &mut q_rot, b, n_head, t, head_dim, 0, rope_theta)?;
    be.rope_fwd(&k_norm, &mut k_rot, b, n_kv_head, t, head_dim, 0, rope_theta)?;
    drop(q_norm);
    drop(k_norm);

    // 4. Repeat K, V if GQA group_size > 1
    let (k_rep, v_rep) = if group_size > 1 {
        let mut kr = be.alloc_zeros(q_elems)?;
        let mut vr = be.alloc_zeros(q_elems)?;
        be.repeat_kv_fwd(&k_rot, &mut kr, b, n_kv_head, group_size, t, head_dim)?;
        be.repeat_kv_fwd(&v_h, &mut vr, b, n_kv_head, group_size, t, head_dim)?;
        (kr, vr)
    } else {
        (be.clone_buf(&k_rot)?, be.clone_buf(&v_h)?)
    };
    drop(k_rot);
    drop(v_h);

    // 5. Scores = Q_rot @ K_rep^T
    let mut scores = be.alloc_zeros(att_elems)?;
    be.batched_sgemm(
        bh_q,
        t,
        t,
        head_dim,
        false,
        true,
        1.0,
        &q_rot,
        t * head_dim,
        &k_rep,
        t * head_dim,
        0.0,
        &mut scores,
        t * t,
    )?;

    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut probs = be.alloc_zeros(att_elems)?;
    be.causal_softmax_fwd(&scores, &mut probs, bh_q, t, scale)?;
    drop(scores);

    let active_drop = tape.is_some() && attn_dropout_p > 0.0;
    let probs_used = if active_drop {
        let mut pd = be.alloc_zeros(att_elems)?;
        be.dropout_fwd(&probs, &mut pd, attn_dropout_p, seed)?;
        pd
    } else {
        be.clone_buf(&probs)?
    };

    // 6. Ctx = probs_used @ V_rep
    let mut ctx_heads = be.alloc_zeros(q_elems)?;
    be.batched_sgemm(
        bh_q,
        t,
        head_dim,
        t,
        false,
        false,
        1.0,
        &probs_used,
        t * t,
        &v_rep,
        t * head_dim,
        0.0,
        &mut ctx_heads,
        t * head_dim,
    )?;

    let mut out_buf = be.alloc_zeros(b * t * c_q)?;
    be.merge_heads_fwd(&ctx_heads, &mut out_buf, b, t, n_head, head_dim)?;
    drop(ctx_heads);

    let req = q_proj.requires_grad()
        || k_proj.requires_grad()
        || v_proj.requires_grad()
        || q_norm_w.requires_grad()
        || k_norm_w.requires_grad();
    let out = Tensor::from_buffer(be, out_buf, vec![b * t, c_q], req, false);

    if let Some(t_ref) = tape.as_deref_mut() {
        if req {
            let qp_c = q_proj.clone();
            let kp_c = k_proj.clone();
            let vp_c = v_proj.clone();
            let qnw_c = q_norm_w.clone();
            let knw_c = k_norm_w.clone();

            t_ref.push(
                &out,
                Box::new(move |d_out, grads| {
                    let be = qp_c.backend();
                    let mut d_ctx = be.alloc_zeros(q_elems)?;
                    be.merge_heads_bwd(d_out, &mut d_ctx, b, t, n_head, head_dim)?;

                    let mut d_probs_used = be.alloc_zeros(att_elems)?;
                    be.batched_sgemm(
                        bh_q,
                        t,
                        t,
                        head_dim,
                        false,
                        true,
                        1.0,
                        &d_ctx,
                        t * head_dim,
                        &v_rep,
                        t * head_dim,
                        0.0,
                        &mut d_probs_used,
                        t * t,
                    )?;

                    let mut d_v_rep = be.alloc_zeros(q_elems)?;
                    be.batched_sgemm(
                        bh_q,
                        t,
                        head_dim,
                        t,
                        true,
                        false,
                        1.0,
                        &probs_used,
                        t * t,
                        &d_ctx,
                        t * head_dim,
                        0.0,
                        &mut d_v_rep,
                        t * head_dim,
                    )?;
                    drop(d_ctx);
                    drop(probs_used);
                    drop(v_rep);

                    let d_probs = if active_drop {
                        let mut dp = be.alloc_zeros(att_elems)?;
                        be.dropout_bwd(&d_probs_used, &mut dp, attn_dropout_p, seed)?;
                        dp
                    } else {
                        d_probs_used
                    };

                    let mut d_scores = be.alloc_zeros(att_elems)?;
                    be.causal_softmax_bwd(&d_probs, &probs, &mut d_scores, bh_q, t, scale)?;
                    drop(d_probs);
                    drop(probs);

                    let mut d_q_rot = be.alloc_zeros(q_elems)?;
                    be.batched_sgemm(
                        bh_q,
                        t,
                        head_dim,
                        t,
                        false,
                        false,
                        1.0,
                        &d_scores,
                        t * t,
                        &k_rep,
                        t * head_dim,
                        0.0,
                        &mut d_q_rot,
                        t * head_dim,
                    )?;

                    let mut d_k_rep = be.alloc_zeros(q_elems)?;
                    be.batched_sgemm(
                        bh_q,
                        t,
                        head_dim,
                        t,
                        true,
                        false,
                        1.0,
                        &d_scores,
                        t * t,
                        &q_rot,
                        t * head_dim,
                        0.0,
                        &mut d_k_rep,
                        t * head_dim,
                    )?;
                    drop(d_scores);
                    drop(q_rot);
                    drop(k_rep);

                    // Reverse repeat_kv
                    let (d_k_rot, d_v_h) = if group_size > 1 {
                        let mut dk = be.alloc_zeros(kv_elems)?;
                        let mut dv = be.alloc_zeros(kv_elems)?;
                        be.repeat_kv_bwd(&d_k_rep, &mut dk, b, n_kv_head, group_size, t, head_dim)?;
                        be.repeat_kv_bwd(&d_v_rep, &mut dv, b, n_kv_head, group_size, t, head_dim)?;
                        (dk, dv)
                    } else {
                        (d_k_rep, d_v_rep)
                    };

                    // Reverse RoPE
                    let mut d_q_norm = be.alloc_zeros(q_elems)?;
                    let mut d_k_norm = be.alloc_zeros(kv_elems)?;
                    be.rope_bwd(&d_q_rot, &mut d_q_norm, b, n_head, t, head_dim, 0, rope_theta)?;
                    be.rope_bwd(&d_k_rot, &mut d_k_norm, b, n_kv_head, t, head_dim, 0, rope_theta)?;
                    drop(d_q_rot);
                    drop(d_k_rot);

                    // Reverse QK-Norm
                    let mut d_q_h = be.alloc_zeros(q_elems)?;
                    let mut d_qnw = be.alloc_zeros(head_dim)?;
                    be.rmsnorm_bwd(
                        &d_q_norm,
                        &q_h,
                        &qnw_c.data(),
                        &q_rstd,
                        &mut d_q_h,
                        &mut d_qnw,
                        q_rows,
                        head_dim,
                    )?;
                    drop(d_q_norm);
                    drop(q_h);

                    let mut d_k_h = be.alloc_zeros(kv_elems)?;
                    let mut d_knw = be.alloc_zeros(head_dim)?;
                    be.rmsnorm_bwd(
                        &d_k_norm,
                        &k_h,
                        &knw_c.data(),
                        &k_rstd,
                        &mut d_k_h,
                        &mut d_knw,
                        k_rows,
                        head_dim,
                    )?;
                    drop(d_k_norm);
                    drop(k_h);

                    if qnw_c.requires_grad() {
                        grads.accumulate(&qnw_c, d_qnw)?;
                    }
                    if knw_c.requires_grad() {
                        grads.accumulate(&knw_c, d_knw)?;
                    }
                    if qp_c.requires_grad() {
                        let mut d_qp = be.alloc_zeros(b * t * c_q)?;
                        be.merge_heads_fwd(&d_q_h, &mut d_qp, b, t, n_head, head_dim)?;
                        grads.accumulate(&qp_c, d_qp)?;
                    }
                    if kp_c.requires_grad() {
                        let mut d_kp = be.alloc_zeros(b * t * c_kv)?;
                        be.merge_heads_fwd(&d_k_h, &mut d_kp, b, t, n_kv_head, head_dim)?;
                        grads.accumulate(&kp_c, d_kp)?;
                    }
                    if vp_c.requires_grad() {
                        let mut d_vp = be.alloc_zeros(b * t * c_kv)?;
                        be.merge_heads_fwd(&d_v_h, &mut d_vp, b, t, n_kv_head, head_dim)?;
                        grads.accumulate(&vp_c, d_vp)?;
                    }
                    Ok(())
                }),
            );
        }
    }

    Ok(out)
}

/// Masked Cross-Entropy Loss (`target == u32::MAX` ignored with 0 loss & 0 grad).
/// Returns `(mean_loss_over_active, active_count, optional_d_logits)`.
pub fn cross_entropy_masked_loss(
    logits: &Tensor,
    targets: &U32Buffer,
    active_count: usize,
    compute_grad: bool,
    loss_scale: f32,
) -> Result<(f32, Option<Buffer>)> {
    if logits.shape().len() != 2 {
        return Err(Error::Shape(format!(
            "cross_entropy_masked expects 2D logits, got {:?}",
            logits.shape()
        )));
    }
    let bt = logits.shape()[0];
    let v = logits.shape()[1];
    if targets.len() != bt {
        return Err(Error::Shape(format!(
            "targets len {} != logits rows {bt}",
            targets.len()
        )));
    }
    let denom = active_count.max(1) as f32;
    let backend = logits.backend();
    let mut losses = backend.alloc_zeros(bt)?;
    let write_grad = compute_grad && logits.requires_grad() && active_count > 0;
    let grad_scale = loss_scale / denom;
    let mut d_logits = if write_grad {
        backend.alloc_zeros(bt * v)?
    } else {
        backend.alloc_zeros(1)?
    };

    backend.cross_entropy_masked_fwd_bwd(
        &logits.data(),
        targets,
        &mut losses,
        &mut d_logits,
        bt,
        v,
        grad_scale,
        write_grad,
    )?;

    let losses_host = backend.to_vec(&losses)?;
    let total_loss: f64 = losses_host.iter().map(|&x| x as f64).sum();
    let mean_loss = (total_loss / denom as f64) as f32;
    Ok((mean_loss, if write_grad { Some(d_logits) } else { None }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Backend;

    fn numerical_grad_check<F>(
        be: &Backend,
        param: &Tensor,
        eps: f32,
        tol: f32,
        label: &str,
        mut f: F,
    ) where
        F: FnMut(Option<&mut Tape>) -> Result<(f32, Option<(Tensor, Buffer)>)>,
    {
        param.zero_grad().unwrap();
        let mut tape = Tape::new();
        let (_, root) = f(Some(&mut tape)).unwrap();
        let (root_t, root_g) = root.unwrap();
        tape.backward(&root_t, root_g).unwrap();
        let analytical = param.grad_to_vec().unwrap().expect("missing analytical grad");

        let orig = param.to_vec().unwrap();
        for idx in 0..orig.len() {
            let mut plus = orig.clone();
            plus[idx] += eps;
            *param.data_mut() = be.from_f32(&plus).unwrap();
            let (lp, _) = f(None).unwrap();

            let mut minus = orig.clone();
            minus[idx] -= eps;
            *param.data_mut() = be.from_f32(&minus).unwrap();
            let (lm, _) = f(None).unwrap();

            let num = (lp - lm) / (2.0 * eps);
            let ana = analytical[idx];
            assert!(
                (num - ana).abs() <= tol,
                "{label}[{idx}]: analytical={ana} vs numerical={num} (diff={})",
                (num - ana).abs()
            );
        }
        *param.data_mut() = be.from_f32(&orig).unwrap();
    }

    #[test]
    fn test_autograd_linear_layernorm_gelu_attention_gradients() {
        let be = Backend::cpu();
        let tgts = be.from_u32(&[1, 3, 0, 2]).unwrap();

        let x = Tensor::parameter(
            &be,
            &[
                0.2, -0.4, 0.7, 0.1, -0.5, 0.3, 0.8, -0.2, 0.4, 0.6, -0.3, 0.5, -0.1, 0.2, -0.7,
                0.9,
            ],
            vec![4, 4],
            false,
        )
        .unwrap();
        let gamma = Tensor::parameter(&be, &[1.1, 0.9, 1.05, 0.85], vec![4], false).unwrap();
        let beta = Tensor::parameter(&be, &[0.05, -0.02, 0.1, -0.05], vec![4], false).unwrap();
        let w_qkv = Tensor::parameter(
            &be,
            &(0..48)
                .map(|i| ((i as f32 * 0.37).sin()) * 0.3)
                .collect::<Vec<_>>(),
            vec![12, 4],
            true,
        )
        .unwrap();
        let w_proj = Tensor::parameter(
            &be,
            &(0..16)
                .map(|i| ((i as f32 * 0.53).cos()) * 0.3)
                .collect::<Vec<_>>(),
            vec![4, 4],
            true,
        )
        .unwrap();
        let b_proj = Tensor::parameter(&be, &[0.01, -0.02, 0.03, -0.01], vec![4], false).unwrap();

        let run = |tape: Option<&mut Tape>| -> Result<(f32, Option<(Tensor, Buffer)>)> {
            match tape {
                Some(t) => {
                    let h = layer_norm(Some(t), &x, &gamma, &beta)?;
                    let qkv = linear(Some(t), &h, &w_qkv, None)?;
                    let att = causal_attention(Some(t), &qkv, 2, 2, 2, 2, 0.0, 0)?;
                    let g = gelu(Some(t), &att)?;
                    let logits = linear(Some(t), &g, &w_proj, Some(&b_proj))?;
                    let res = add(Some(t), &logits, &x)?;
                    let (loss, dl) = cross_entropy_loss(&res, &tgts, true, 1.0)?;
                    Ok((loss, dl.map(|d| (res, d))))
                }
                None => {
                    let h = layer_norm(None, &x, &gamma, &beta)?;
                    let qkv = linear(None, &h, &w_qkv, None)?;
                    let att = causal_attention(None, &qkv, 2, 2, 2, 2, 0.0, 0)?;
                    let g = gelu(None, &att)?;
                    let logits = linear(None, &g, &w_proj, Some(&b_proj))?;
                    let res = add(None, &logits, &x)?;
                    let (loss, _) = cross_entropy_loss(&res, &tgts, false, 1.0)?;
                    Ok((loss, None))
                }
            }
        };

        // Check input, layernorm params, qkv weights, proj weights, and bias against finite diffs
        numerical_grad_check(&be, &x, 1e-3, 1.5e-2, "d_x", run);
        numerical_grad_check(&be, &gamma, 1e-3, 1e-2, "d_gamma", run);
        numerical_grad_check(&be, &beta, 1e-3, 1e-2, "d_beta", run);
        numerical_grad_check(&be, &w_proj, 1e-3, 1e-2, "d_w_proj", run);
        numerical_grad_check(&be, &b_proj, 1e-3, 1e-2, "d_b_proj", run);
        numerical_grad_check(&be, &w_qkv, 1e-3, 1e-2, "d_w_qkv", run);
    }

    #[test]
    fn test_weight_tied_embedding_gradients() {
        let be = Backend::cpu();
        let idx = Arc::new(be.from_u32(&[0, 2, 1, 3]).unwrap());
        let tgts = be.from_u32(&[2, 1, 3, 0]).unwrap();
        let wte = Tensor::parameter(
            &be,
            &[
                0.2, -0.1, 0.3, -0.2, 0.4, 0.1, -0.3, 0.2, -0.1, 0.5, 0.2, -0.4,
            ],
            vec![4, 3],
            true,
        )
        .unwrap();
        let wpe = Tensor::parameter(&be, &[0.05, -0.05, 0.1, -0.05, 0.08, -0.02], vec![2, 3], false)
            .unwrap();

        let run = |tape: Option<&mut Tape>| -> Result<(f32, Option<(Tensor, Buffer)>)> {
            match tape {
                Some(t) => {
                    let h = embedding(Some(t), &idx, &wte, &wpe, 2, 2)?;
                    let logits = linear(Some(t), &h, &wte, None)?;
                    let (loss, dl) = cross_entropy_loss(&logits, &tgts, true, 1.0)?;
                    Ok((loss, dl.map(|d| (logits, d))))
                }
                None => {
                    let h = embedding(None, &idx, &wte, &wpe, 2, 2)?;
                    let logits = linear(None, &h, &wte, None)?;
                    let (loss, _) = cross_entropy_loss(&logits, &tgts, false, 1.0)?;
                    Ok((loss, None))
                }
            }
        };

        numerical_grad_check(&be, &wte, 1e-3, 1e-2, "weight_tied_wte", run);
        numerical_grad_check(&be, &wpe, 1e-3, 1e-2, "weight_tied_wpe", run);
    }

    #[test]
    fn test_v2_rmsnorm_swiglu_rope_qknorm_gqa_gradients() {
        let be = Backend::cpu();
        let idx = Arc::new(be.from_u32(&[0, 2, 1, 3]).unwrap());
        let tgts = be.from_u32(&[2, u32::MAX, 3, 0]).unwrap();

        // B=2, T=2, n_embd=8, n_head=2, n_kv_head=1, head_dim=4, d_ff=6
        let wte = Tensor::parameter(
            &be,
            &(0..32)
                .map(|i| ((i as f32 * 0.41).sin()) * 0.35)
                .collect::<Vec<_>>(),
            vec![4, 8],
            true,
        )
        .unwrap();
        let rms_w = Tensor::parameter(&be, &[1.05, 0.92, 1.1, 0.88, 0.97, 1.03, 0.9, 1.12], vec![8], false).unwrap();
        let w_q = Tensor::parameter(
            &be,
            &(0..64).map(|i| ((i as f32 * 0.31).sin()) * 0.25).collect::<Vec<_>>(),
            vec![8, 8],
            true,
        ).unwrap();
        let w_k = Tensor::parameter(
            &be,
            &(0..32).map(|i| ((i as f32 * 0.57).cos()) * 0.25).collect::<Vec<_>>(),
            vec![4, 8],
            true,
        ).unwrap();
        let w_v = Tensor::parameter(
            &be,
            &(0..32).map(|i| ((i as f32 * 0.73).sin()) * 0.25).collect::<Vec<_>>(),
            vec![4, 8],
            true,
        ).unwrap();
        let qnw = Tensor::parameter(&be, &[1.02, 0.95, 1.08, 0.91], vec![4], false).unwrap();
        let knw = Tensor::parameter(&be, &[0.96, 1.04, 0.93, 1.07], vec![4], false).unwrap();
        let w_gate = Tensor::parameter(
            &be,
            &(0..48).map(|i| ((i as f32 * 0.29).cos()) * 0.3).collect::<Vec<_>>(),
            vec![6, 8],
            true,
        ).unwrap();
        let w_up = Tensor::parameter(
            &be,
            &(0..48).map(|i| ((i as f32 * 0.47).sin()) * 0.3).collect::<Vec<_>>(),
            vec![6, 8],
            true,
        ).unwrap();
        let w_down = Tensor::parameter(
            &be,
            &(0..48).map(|i| ((i as f32 * 0.61).cos()) * 0.3).collect::<Vec<_>>(),
            vec![8, 6],
            true,
        ).unwrap();

        let run = |mut tape: Option<&mut Tape>| -> Result<(f32, Option<(Tensor, Buffer)>)> {
            let x = token_embedding(tape.as_deref_mut(), &idx, &wte)?;
            let h = rms_norm(tape.as_deref_mut(), &x, &rms_w)?;
            let qp = linear(tape.as_deref_mut(), &h, &w_q, None)?;
            let kp = linear(tape.as_deref_mut(), &h, &w_k, None)?;
            let vp = linear(tape.as_deref_mut(), &h, &w_v, None)?;
            let att = gqa_attention(
                tape.as_deref_mut(),
                &qp,
                &kp,
                &vp,
                &qnw,
                &knw,
                2,
                2,
                2,
                1,
                4,
                10000.0,
                0.0,
                0,
            )?;
            let x2 = add(tape.as_deref_mut(), &x, &att)?;
            let gate = linear(tape.as_deref_mut(), &x2, &w_gate, None)?;
            let up = linear(tape.as_deref_mut(), &x2, &w_up, None)?;
            let sw = swiglu(tape.as_deref_mut(), &gate, &up)?;
            let mlp = linear(tape.as_deref_mut(), &sw, &w_down, None)?;
            let x3 = add(tape.as_deref_mut(), &x2, &mlp)?;
            let logits = linear(tape.as_deref_mut(), &x3, &wte, None)?;
            let (loss, dl) = cross_entropy_masked_loss(&logits, &tgts, 3, tape.is_some(), 1.0)?;
            Ok((loss, dl.map(|d| (logits, d))))
        };

        numerical_grad_check(&be, &wte, 1e-3, 1.5e-2, "v2_wte", run);
        numerical_grad_check(&be, &rms_w, 1e-3, 1e-2, "v2_rms_w", run);
        numerical_grad_check(&be, &w_q, 1e-3, 1e-2, "v2_w_q", run);
        numerical_grad_check(&be, &w_k, 1e-3, 1e-2, "v2_w_k", run);
        numerical_grad_check(&be, &w_v, 1e-3, 1e-2, "v2_w_v", run);
        numerical_grad_check(&be, &qnw, 1e-3, 1e-2, "v2_qnw", run);
        numerical_grad_check(&be, &knw, 1e-3, 1e-2, "v2_knw", run);
        numerical_grad_check(&be, &w_gate, 1e-3, 1e-2, "v2_w_gate", run);
        numerical_grad_check(&be, &w_up, 1e-3, 1e-2, "v2_w_up", run);
        numerical_grad_check(&be, &w_down, 1e-3, 1e-2, "v2_w_down", run);
    }
}
