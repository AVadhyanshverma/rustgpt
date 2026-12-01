use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
pub struct CpuBackend;

#[inline]
fn hash_uniform01(seed: u64, idx: u64) -> f32 {
    let mut x = seed ^ idx.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    ((x >> 40) as f32) * (1.0 / 16777216.0)
}

#[allow(clippy::too_many_arguments)]
pub fn sgemm(
    m: usize,
    n: usize,
    k: usize,
    trans_a: bool,
    trans_b: bool,
    alpha: f32,
    a: &[f32],
    b: &[f32],
    beta: f32,
    c: &mut [f32],
) {
    c.par_chunks_mut(n).enumerate().for_each(|(i, c_row)| {
        for j in 0..n {
            let mut sum = 0.0f32;
            for p in 0..k {
                let va = if trans_a { a[p * m + i] } else { a[i * k + p] };
                let vb = if trans_b { b[j * k + p] } else { b[p * n + j] };
                sum += va * vb;
            }
            if beta == 0.0 {
                c_row[j] = alpha * sum;
            } else {
                c_row[j] = alpha * sum + beta * c_row[j];
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub fn batched_sgemm(
    batch: usize,
    m: usize,
    n: usize,
    k: usize,
    trans_a: bool,
    trans_b: bool,
    alpha: f32,
    a: &[f32],
    stride_a: usize,
    b: &[f32],
    stride_b: usize,
    beta: f32,
    c: &mut [f32],
    stride_c: usize,
) {
    c.par_chunks_mut(stride_c)
        .take(batch)
        .enumerate()
        .for_each(|(bi, c_mat)| {
            let a_mat = &a[bi * stride_a..];
            let b_mat = &b[bi * stride_b..];
            for i in 0..m {
                for j in 0..n {
                    let mut sum = 0.0f32;
                    for p in 0..k {
                        let va = if trans_a {
                            a_mat[p * m + i]
                        } else {
                            a_mat[i * k + p]
                        };
                        let vb = if trans_b {
                            b_mat[j * k + p]
                        } else {
                            b_mat[p * n + j]
                        };
                        sum += va * vb;
                    }
                    let idx = i * n + j;
                    if beta == 0.0 {
                        c_mat[idx] = alpha * sum;
                    } else {
                        c_mat[idx] = alpha * sum + beta * c_mat[idx];
                    }
                }
            }
        });
}

pub fn embedding_fwd(
    idx: &[u32],
    wte: &[f32],
    wpe: &[f32],
    out: &mut [f32],
    b: usize,
    t: usize,
    c: usize,
) {
    for bt in 0..(b * t) {
        let tok = idx[bt] as usize;
        let pos = bt % t;
        let dst = &mut out[bt * c..(bt + 1) * c];
        let te = &wte[tok * c..(tok + 1) * c];
        let pe = &wpe[pos * c..(pos + 1) * c];
        for i in 0..c {
            dst[i] = te[i] + pe[i];
        }
    }
}

pub fn embedding_bwd(
    idx: &[u32],
    d_out: &[f32],
    d_wte: &mut [f32],
    d_wpe: &mut [f32],
    b: usize,
    t: usize,
    c: usize,
) {
    for bt in 0..(b * t) {
        let tok = idx[bt] as usize;
        let pos = bt % t;
        let g = &d_out[bt * c..(bt + 1) * c];
        let dwte = &mut d_wte[tok * c..(tok + 1) * c];
        let dwpe = &mut d_wpe[pos * c..(pos + 1) * c];
        for i in 0..c {
            dwte[i] += g[i];
            dwpe[i] += g[i];
        }
    }
}

pub fn layernorm_fwd(
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    out: &mut [f32],
    mean: &mut [f32],
    rstd: &mut [f32],
    n: usize,
    c: usize,
) {
    for row in 0..n {
        let xr = &x[row * c..(row + 1) * c];
        let orow = &mut out[row * c..(row + 1) * c];
        let m = xr.iter().sum::<f32>() / (c as f32);
        let var = xr.iter().map(|&v| (v - m) * (v - m)).sum::<f32>() / (c as f32);
        let rs = 1.0f32 / (var + 1e-5f32).sqrt();
        mean[row] = m;
        rstd[row] = rs;
        for j in 0..c {
            orow[j] = ((xr[j] - m) * rs) * gamma[j] + beta[j];
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn layernorm_bwd(
    d_out: &[f32],
    x: &[f32],
    gamma: &[f32],
    mean: &[f32],
    rstd: &[f32],
    d_x: &mut [f32],
    d_gamma: &mut [f32],
    d_beta: &mut [f32],
    n: usize,
    c: usize,
) {
    for row in 0..n {
        let xr = &x[row * c..(row + 1) * c];
        let dor = &d_out[row * c..(row + 1) * c];
        let dxr = &mut d_x[row * c..(row + 1) * c];
        let m = mean[row];
        let rs = rstd[row];

        let mut sum1 = 0.0f32;
        let mut sum2 = 0.0f32;
        for j in 0..c {
            let dnorm = dor[j] * gamma[j];
            let xhat = (xr[j] - m) * rs;
            sum1 += dnorm;
            sum2 += dnorm * xhat;
            d_gamma[j] += dor[j] * xhat;
            d_beta[j] += dor[j];
        }
        let mean1 = sum1 / (c as f32);
        let mean2 = sum2 / (c as f32);
        for j in 0..c {
            let dnorm = dor[j] * gamma[j];
            let xhat = (xr[j] - m) * rs;
            dxr[j] = rs * (dnorm - mean1 - xhat * mean2);
        }
    }
}

pub fn gelu_fwd(x: &[f32], out: &mut [f32]) {
    const K0: f32 = 0.797_884_6;
    const K1: f32 = 0.044715;
    for (xi, oi) in x.iter().zip(out.iter_mut()) {
        let th = (K0 * (xi + K1 * xi * xi * xi)).tanh();
        *oi = 0.5 * xi * (1.0 + th);
    }
}

pub fn gelu_bwd(d_out: &[f32], x: &[f32], d_x: &mut [f32]) {
    const K0: f32 = 0.797_884_6;
    const K1: f32 = 0.044715;
    for ((&dout, &xi), dx) in d_out.iter().zip(x.iter()).zip(d_x.iter_mut()) {
        let x2 = xi * xi;
        let th = (K0 * (xi + K1 * xi * x2)).tanh();
        let sech2 = 1.0 - th * th;
        let d_inner = K0 * (1.0 + 3.0 * K1 * x2);
        *dx = dout * (0.5 * (1.0 + th) + 0.5 * xi * sech2 * d_inner);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn split_qkv_fwd(
    qkv: &[f32],
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    b: usize,
    t: usize,
    n_head: usize,
    head_dim: usize,
) {
    let c = n_head * head_dim;
    for bi in 0..b {
        for ti in 0..t {
            for hi in 0..n_head {
                for di in 0..head_dim {
                    let src_base = (bi * t + ti) * 3 * c + hi * head_dim + di;
                    let dst = ((bi * n_head + hi) * t + ti) * head_dim + di;
                    q[dst] = qkv[src_base];
                    k[dst] = qkv[src_base + c];
                    v[dst] = qkv[src_base + 2 * c];
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn split_qkv_bwd(
    d_q: &[f32],
    d_k: &[f32],
    d_v: &[f32],
    d_qkv: &mut [f32],
    b: usize,
    t: usize,
    n_head: usize,
    head_dim: usize,
) {
    let c = n_head * head_dim;
    for bi in 0..b {
        for ti in 0..t {
            for hi in 0..n_head {
                for di in 0..head_dim {
                    let src = ((bi * n_head + hi) * t + ti) * head_dim + di;
                    let dst_base = (bi * t + ti) * 3 * c + hi * head_dim + di;
                    d_qkv[dst_base] = d_q[src];
                    d_qkv[dst_base + c] = d_k[src];
                    d_qkv[dst_base + 2 * c] = d_v[src];
                }
            }
        }
    }
}

pub fn merge_heads_fwd(
    inp: &[f32],
    out: &mut [f32],
    b: usize,
    t: usize,
    n_head: usize,
    head_dim: usize,
) {
    let c = n_head * head_dim;
    for bi in 0..b {
        for ti in 0..t {
            for hi in 0..n_head {
                for di in 0..head_dim {
                    let src = ((bi * n_head + hi) * t + ti) * head_dim + di;
                    let dst = (bi * t + ti) * c + hi * head_dim + di;
                    out[dst] = inp[src];
                }
            }
        }
    }
}

pub fn merge_heads_bwd(
    d_out: &[f32],
    d_in: &mut [f32],
    b: usize,
    t: usize,
    n_head: usize,
    head_dim: usize,
) {
    let c = n_head * head_dim;
    for bi in 0..b {
        for ti in 0..t {
            for hi in 0..n_head {
                for di in 0..head_dim {
                    let src = (bi * t + ti) * c + hi * head_dim + di;
                    let dst = ((bi * n_head + hi) * t + ti) * head_dim + di;
                    d_in[dst] = d_out[src];
                }
            }
        }
    }
}

pub fn causal_softmax_fwd(scores: &[f32], probs: &mut [f32], bh: usize, t: usize, scale: f32) {
    for row_idx in 0..(bh * t) {
        let q_pos = row_idx % t;
        let s_row = &scores[row_idx * t..(row_idx + 1) * t];
        let p_row = &mut probs[row_idx * t..(row_idx + 1) * t];

        let mut row_max = f32::NEG_INFINITY;
        for &s in &s_row[..=q_pos] {
            row_max = row_max.max(s * scale);
        }
        let mut sum = 0.0f32;
        for j in 0..=q_pos {
            let e = (s_row[j] * scale - row_max).exp();
            p_row[j] = e;
            sum += e;
        }
        let inv = 1.0 / sum;
        for j in 0..=q_pos {
            p_row[j] *= inv;
        }
        for j in (q_pos + 1)..t {
            p_row[j] = 0.0;
        }
    }
}

pub fn causal_softmax_bwd(
    d_probs: &[f32],
    probs: &[f32],
    d_scores: &mut [f32],
    bh: usize,
    t: usize,
    scale: f32,
) {
    for row_idx in 0..(bh * t) {
        let q_pos = row_idx % t;
        let dp_row = &d_probs[row_idx * t..(row_idx + 1) * t];
        let p_row = &probs[row_idx * t..(row_idx + 1) * t];
        let ds_row = &mut d_scores[row_idx * t..(row_idx + 1) * t];

        let mut dot = 0.0f32;
        for j in 0..=q_pos {
            dot += dp_row[j] * p_row[j];
        }
        for j in 0..=q_pos {
            ds_row[j] = p_row[j] * (dp_row[j] - dot) * scale;
        }
        for j in (q_pos + 1)..t {
            ds_row[j] = 0.0;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cross_entropy_fwd_bwd(
    logits: &[f32],
    targets: &[u32],
    losses: &mut [f32],
    d_logits: &mut [f32],
    bt: usize,
    v: usize,
    grad_scale: f32,
    write_grad: bool,
) {
    for row in 0..bt {
        let l_row = &logits[row * v..(row + 1) * v];
        let tgt = targets[row] as usize;
        let row_max = l_row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = l_row.iter().map(|&x| (x - row_max).exp()).sum();
        losses[row] = -(l_row[tgt] - row_max - sum.ln());
        if write_grad {
            let inv_sum = 1.0 / sum;
            let dl_row = &mut d_logits[row * v..(row + 1) * v];
            for (j, &lv) in l_row.iter().enumerate() {
                let prob = (lv - row_max).exp() * inv_sum;
                let ind = if j == tgt { 1.0 } else { 0.0 };
                dl_row[j] = grad_scale * (prob - ind);
            }
        }
    }
}

pub fn add_fwd(a: &[f32], b: &[f32], out: &mut [f32]) {
    for ((&av, &bv), ov) in a.iter().zip(b.iter()).zip(out.iter_mut()) {
        *ov = av + bv;
    }
}

pub fn add_inplace(a: &mut [f32], b: &[f32]) {
    for (av, &bv) in a.iter_mut().zip(b.iter()) {
        *av += bv;
    }
}

pub fn bias_add_fwd(x: &[f32], bias: &[f32], out: &mut [f32], n: usize, c: usize) {
    for r in 0..n {
        let xr = &x[r * c..(r + 1) * c];
        let orow = &mut out[r * c..(r + 1) * c];
        for j in 0..c {
            orow[j] = xr[j] + bias[j];
        }
    }
}

pub fn bias_add_bwd(d_out: &[f32], d_bias: &mut [f32], n: usize, c: usize) {
    for r in 0..n {
        let dor = &d_out[r * c..(r + 1) * c];
        for j in 0..c {
            d_bias[j] += dor[j];
        }
    }
}

pub fn dropout_fwd(x: &[f32], out: &mut [f32], p: f32, seed: u64) {
    let scale = 1.0 / (1.0 - p);
    for (i, (&xi, oi)) in x.iter().zip(out.iter_mut()).enumerate() {
        let r = hash_uniform01(seed, i as u64);
        *oi = if r >= p { xi * scale } else { 0.0 };
    }
}

pub fn dropout_bwd(d_out: &[f32], d_x: &mut [f32], p: f32, seed: u64) {
    let scale = 1.0 / (1.0 - p);
    for (i, (&doi, dxi)) in d_out.iter().zip(d_x.iter_mut()).enumerate() {
        let r = hash_uniform01(seed, i as u64);
        *dxi = if r >= p { doi * scale } else { 0.0 };
    }
}

pub fn sum_squares(buf: &[f32]) -> f32 {
    buf.iter().map(|&x| x * x).sum()
}

pub fn scale(buf: &mut [f32], factor: f32) {
    for v in buf.iter_mut() {
        *v *= factor;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn adamw_step(
    param: &mut [f32],
    grad: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    inv_bc1: f32,
    inv_bc2: f32,
) {
    for i in 0..param.len() {
        let p = param[i];
        let g = grad[i];
        let mi = beta1 * m[i] + (1.0 - beta1) * g;
        let vi = beta2 * v[i] + (1.0 - beta2) * g * g;
        m[i] = mi;
        v[i] = vi;
        let m_hat = mi * inv_bc1;
        let v_hat = vi * inv_bc2;
        param[i] = p - lr * (m_hat / (v_hat.sqrt() + eps) + weight_decay * p);
    }
}

// ============================================================
// V2 Modern SLM CPU Reference Kernels
// ============================================================

pub fn rmsnorm_fwd(x: &[f32], gamma: &[f32], out: &mut [f32], rstd: &mut [f32], n: usize, c: usize) {
    for row in 0..n {
        let xr = &x[row * c..(row + 1) * c];
        let orow = &mut out[row * c..(row + 1) * c];
        let sq: f32 = xr.iter().map(|&v| v * v).sum();
        let rs = 1.0f32 / (sq / (c as f32) + 1e-5f32).sqrt();
        rstd[row] = rs;
        for j in 0..c {
            orow[j] = xr[j] * rs * gamma[j];
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_bwd(
    d_out: &[f32],
    x: &[f32],
    gamma: &[f32],
    rstd: &[f32],
    d_x: &mut [f32],
    d_gamma: &mut [f32],
    n: usize,
    c: usize,
) {
    for row in 0..n {
        let xr = &x[row * c..(row + 1) * c];
        let dor = &d_out[row * c..(row + 1) * c];
        let dxr = &mut d_x[row * c..(row + 1) * c];
        let rs = rstd[row];

        let mut dot = 0.0f32;
        for j in 0..c {
            let xhat = xr[j] * rs;
            let dnorm = dor[j] * gamma[j];
            dot += dnorm * xhat;
            d_gamma[j] += dor[j] * xhat;
        }
        let mean_dot = dot / (c as f32);
        for j in 0..c {
            let xhat = xr[j] * rs;
            let dnorm = dor[j] * gamma[j];
            dxr[j] = rs * (dnorm - xhat * mean_dot);
        }
    }
}

pub fn swiglu_fwd(gate: &[f32], up: &[f32], out: &mut [f32]) {
    for ((&g, &u), o) in gate.iter().zip(up.iter()).zip(out.iter_mut()) {
        let sig = 1.0f32 / (1.0f32 + (-g).exp());
        *o = (g * sig) * u;
    }
}

pub fn swiglu_bwd(
    d_out: &[f32],
    gate: &[f32],
    up: &[f32],
    d_gate: &mut [f32],
    d_up: &mut [f32],
) {
    for i in 0..d_out.len() {
        let g = gate[i];
        let u = up[i];
        let dout = d_out[i];
        let sig = 1.0f32 / (1.0f32 + (-g).exp());
        let silu = g * sig;
        let d_silu = sig * (1.0f32 + g * (1.0f32 - sig));
        d_up[i] = dout * silu;
        d_gate[i] = dout * u * d_silu;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn rope_fwd(
    x: &[f32],
    out: &mut [f32],
    b: usize,
    n_heads: usize,
    t: usize,
    head_dim: usize,
    pos_offset: usize,
    theta: f32,
) {
    let half = head_dim / 2;
    for bh in 0..(b * n_heads) {
        for ti in 0..t {
            let pos = (pos_offset + ti) as f32;
            let base = (bh * t + ti) * head_dim;
            for d in 0..half {
                let freq = 1.0f32 / theta.powf((2 * d) as f32 / head_dim as f32);
                let angle = pos * freq;
                let (sa, ca) = angle.sin_cos();
                let x0 = x[base + d];
                let x1 = x[base + d + half];
                out[base + d] = x0 * ca - x1 * sa;
                out[base + d + half] = x0 * sa + x1 * ca;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn rope_bwd(
    d_out: &[f32],
    d_x: &mut [f32],
    b: usize,
    n_heads: usize,
    t: usize,
    head_dim: usize,
    pos_offset: usize,
    theta: f32,
) {
    let half = head_dim / 2;
    for bh in 0..(b * n_heads) {
        for ti in 0..t {
            let pos = (pos_offset + ti) as f32;
            let base = (bh * t + ti) * head_dim;
            for d in 0..half {
                let freq = 1.0f32 / theta.powf((2 * d) as f32 / head_dim as f32);
                let angle = pos * freq;
                let (sa, ca) = angle.sin_cos();
                let g0 = d_out[base + d];
                let g1 = d_out[base + d + half];
                d_x[base + d] = g0 * ca + g1 * sa;
                d_x[base + d + half] = -g0 * sa + g1 * ca;
            }
        }
    }
}

pub fn repeat_kv_fwd(
    kv: &[f32],
    out: &mut [f32],
    b: usize,
    n_kv_head: usize,
    group_size: usize,
    t: usize,
    head_dim: usize,
) {
    let thd = t * head_dim;
    let n_head = n_kv_head * group_size;
    for bi in 0..b {
        for h in 0..n_head {
            let kv_h = h / group_size;
            let src = &kv[(bi * n_kv_head + kv_h) * thd..(bi * n_kv_head + kv_h + 1) * thd];
            let dst = &mut out[(bi * n_head + h) * thd..(bi * n_head + h + 1) * thd];
            dst.copy_from_slice(src);
        }
    }
}

pub fn repeat_kv_bwd(
    d_out: &[f32],
    d_kv: &mut [f32],
    b: usize,
    n_kv_head: usize,
    group_size: usize,
    t: usize,
    head_dim: usize,
) {
    let thd = t * head_dim;
    let n_head = n_kv_head * group_size;
    for bi in 0..b {
        for kv_h in 0..n_kv_head {
            let dst = &mut d_kv[(bi * n_kv_head + kv_h) * thd..(bi * n_kv_head + kv_h + 1) * thd];
            dst.fill(0.0);
            for g in 0..group_size {
                let h = kv_h * group_size + g;
                let src = &d_out[(bi * n_head + h) * thd..(bi * n_head + h + 1) * thd];
                for i in 0..thd {
                    dst[i] += src[i];
                }
            }
        }
    }
}

pub fn kv_cache_write(
    src: &[f32],
    cache: &mut [f32],
    n_kv_head: usize,
    max_seq: usize,
    head_dim: usize,
    pos_offset: usize,
    seq_len: usize,
) {
    for h in 0..n_kv_head {
        for t in 0..seq_len {
            let s_off = (h * seq_len + t) * head_dim;
            let d_off = (h * max_seq + (pos_offset + t)) * head_dim;
            cache[d_off..d_off + head_dim].copy_from_slice(&src[s_off..s_off + head_dim]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gqa_decode_attention(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    out: &mut [f32],
    n_head: usize,
    n_kv_head: usize,
    max_seq: usize,
    kv_len: usize,
    head_dim: usize,
    scale: f32,
) {
    let group_size = n_head / n_kv_head;
    let mut scores = vec![0.0f32; kv_len];
    for h in 0..n_head {
        let kv_h = h / group_size;
        let qv = &q[h * head_dim..(h + 1) * head_dim];
        let kc = &k_cache[kv_h * max_seq * head_dim..];
        let vc = &v_cache[kv_h * max_seq * head_dim..];
        let ov = &mut out[h * head_dim..(h + 1) * head_dim];

        let mut max_s = f32::NEG_INFINITY;
        for t in 0..kv_len {
            let kt = &kc[t * head_dim..(t + 1) * head_dim];
            let dot: f32 = qv.iter().zip(kt.iter()).map(|(&a, &b)| a * b).sum();
            let s = dot * scale;
            scores[t] = s;
            max_s = max_s.max(s);
        }
        let mut sum = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum += *s;
        }
        let inv = 1.0f32 / sum;
        ov.fill(0.0);
        for t in 0..kv_len {
            let w = scores[t] * inv;
            let vt = &vc[t * head_dim..(t + 1) * head_dim];
            for d in 0..head_dim {
                ov[d] += w * vt[d];
            }
        }
    }
}

pub fn token_embedding_fwd(idx: &[u32], wte: &[f32], out: &mut [f32], bt: usize, c: usize) {
    for i in 0..bt {
        let tok = idx[i] as usize;
        out[i * c..(i + 1) * c].copy_from_slice(&wte[tok * c..(tok + 1) * c]);
    }
}

pub fn token_embedding_bwd(idx: &[u32], d_out: &[f32], d_wte: &mut [f32], bt: usize, c: usize) {
    for i in 0..bt {
        let tok = idx[i] as usize;
        let g = &d_out[i * c..(i + 1) * c];
        let dst = &mut d_wte[tok * c..(tok + 1) * c];
        for j in 0..c {
            dst[j] += g[j];
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cross_entropy_masked_fwd_bwd(
    logits: &[f32],
    targets: &[u32],
    losses: &mut [f32],
    d_logits: &mut [f32],
    bt: usize,
    v: usize,
    grad_scale: f32,
    write_grad: bool,
) {
    for row in 0..bt {
        let tgt = targets[row];
        if tgt == u32::MAX {
            losses[row] = 0.0;
            if write_grad {
                d_logits[row * v..(row + 1) * v].fill(0.0);
            }
            continue;
        }
        let l_row = &logits[row * v..(row + 1) * v];
        let tgt_usize = tgt as usize;
        let row_max = l_row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = l_row.iter().map(|&x| (x - row_max).exp()).sum();
        losses[row] = -(l_row[tgt_usize] - row_max - sum.ln());
        if write_grad {
            let inv_sum = 1.0 / sum;
            let dl_row = &mut d_logits[row * v..(row + 1) * v];
            for (j, &lv) in l_row.iter().enumerate() {
                let prob = (lv - row_max).exp() * inv_sum;
                let ind = if j == tgt_usize { 1.0 } else { 0.0 };
                dl_row[j] = grad_scale * (prob - ind);
            }
        }
    }
}
