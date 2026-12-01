use crate::autograd::Tensor;
use crate::backend::{Backend, Buffer};
use crate::error::Result;

pub fn cosine_lr(
    step: usize,
    warmup_steps: usize,
    max_steps: usize,
    max_lr: f32,
    min_lr: f32,
) -> f32 {
    if warmup_steps > 0 && step < warmup_steps {
        return max_lr * ((step + 1) as f32) / (warmup_steps as f32);
    }
    if step >= max_steps {
        return min_lr;
    }
    let decay_steps = (max_steps - warmup_steps).max(1);
    let progress = (step - warmup_steps) as f32 / (decay_steps as f32);
    let coeff = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
    min_lr + coeff * (max_lr - min_lr)
}

/// Warmup-Stable-Decay (WSD) LR schedule:
/// - `0..warmup_steps`: linear warmup to `max_lr`
/// - `warmup_steps..stable_end`: flat plateau at `max_lr`
/// - `stable_end..max_steps`: smooth cosine decay to `min_lr`
pub fn wsd_lr(
    step: usize,
    warmup_steps: usize,
    stable_steps: usize,
    max_steps: usize,
    max_lr: f32,
    min_lr: f32,
) -> f32 {
    if warmup_steps > 0 && step < warmup_steps {
        return max_lr * ((step + 1) as f32) / (warmup_steps as f32);
    }
    let stable_end = (warmup_steps + stable_steps).min(max_steps);
    if step < stable_end {
        return max_lr;
    }
    if step >= max_steps {
        return min_lr;
    }
    let decay_steps = (max_steps - stable_end).max(1);
    let progress = (step - stable_end) as f32 / (decay_steps as f32);
    let coeff = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
    min_lr + coeff * (max_lr - min_lr)
}

pub fn schedule_lr(
    kind: &str,
    step: usize,
    warmup_steps: usize,
    stable_steps: Option<usize>,
    max_steps: usize,
    max_lr: f32,
    min_lr: f32,
) -> f32 {
    if kind.eq_ignore_ascii_case("wsd") {
        let st = stable_steps.unwrap_or_else(|| {
            // Default WSD: 75% stable plateau, ~20% final decay
            max_steps.saturating_sub(warmup_steps) * 3 / 4
        });
        wsd_lr(step, warmup_steps, st, max_steps, max_lr, min_lr)
    } else {
        cosine_lr(step, warmup_steps, max_steps, max_lr, min_lr)
    }
}

pub struct AdamW {
    backend: Backend,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step_count: usize,
    m: Vec<Buffer>,
    v: Vec<Buffer>,
}

impl AdamW {
    pub fn new(
        backend: &Backend,
        params: &[Tensor],
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
    ) -> Result<Self> {
        let mut m = Vec::with_capacity(params.len());
        let mut v = Vec::with_capacity(params.len());
        for p in params {
            m.push(backend.alloc_zeros(p.numel())?);
            v.push(backend.alloc_zeros(p.numel())?);
        }
        Ok(Self {
            backend: backend.clone(),
            beta1,
            beta2,
            eps,
            weight_decay,
            step_count: 0,
            m,
            v,
        })
    }

    pub fn step(&mut self, params: &[Tensor], lr: f32, grad_clip: f32) -> Result<f32> {
        self.step_count += 1;
        let grad_norm = clip_global_grad_norm(&self.backend, params, grad_clip)?;

        for (i, p) in params.iter().enumerate() {
            let g_ref = p.grad();
            let Some(grad) = g_ref.as_ref() else {
                continue;
            };
            let wd = if p.weight_decay() {
                self.weight_decay
            } else {
                0.0
            };
            let mut data = p.data_mut();
            self.backend.adamw_step(
                &mut data,
                grad,
                &mut self.m[i],
                &mut self.v[i],
                lr,
                self.beta1,
                self.beta2,
                self.eps,
                wd,
                self.step_count,
            )?;
        }

        Ok(grad_norm)
    }
}

/// Hybrid Muon + AdamW Optimizer:
/// - Hidden 2D weight matrices (excluding `wte` and `lm_head`) use Muon
///   (Nesterov momentum + 5-step Newton-Schulz orthogonalization via cuBLAS/CPU SGEMM).
/// - Embeddings (`wte`, `wpe`, `lm_head`) and 1D norm/bias params use AdamW.
pub struct MuonHybrid {
    backend: Backend,
    momentum: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    step_count: usize,
    use_muon: Vec<bool>,
    muon_bufs: Vec<Option<Buffer>>,
    adam_m: Vec<Option<Buffer>>,
    adam_v: Vec<Option<Buffer>>,
}

impl MuonHybrid {
    pub fn new(
        backend: &Backend,
        params: &[Tensor],
        excluded_ids: &[usize],
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
    ) -> Result<Self> {
        let mut use_muon = Vec::with_capacity(params.len());
        let mut muon_bufs = Vec::with_capacity(params.len());
        let mut adam_m = Vec::with_capacity(params.len());
        let mut adam_v = Vec::with_capacity(params.len());

        for p in params {
            let is_2d_hidden = p.shape().len() == 2 && !excluded_ids.contains(&p.id());
            use_muon.push(is_2d_hidden);
            if is_2d_hidden {
                muon_bufs.push(Some(backend.alloc_zeros(p.numel())?));
                adam_m.push(None);
                adam_v.push(None);
            } else {
                muon_bufs.push(None);
                adam_m.push(Some(backend.alloc_zeros(p.numel())?));
                adam_v.push(Some(backend.alloc_zeros(p.numel())?));
            }
        }

        Ok(Self {
            backend: backend.clone(),
            momentum: 0.95,
            beta1,
            beta2,
            eps,
            weight_decay,
            step_count: 0,
            use_muon,
            muon_bufs,
            adam_m,
            adam_v,
        })
    }

    pub fn step(&mut self, params: &[Tensor], lr: f32, grad_clip: f32) -> Result<f32> {
        self.step_count += 1;
        let grad_norm = clip_global_grad_norm(&self.backend, params, grad_clip)?;

        for (i, p) in params.iter().enumerate() {
            let g_ref = p.grad();
            let Some(grad) = g_ref.as_ref() else {
                continue;
            };
            if self.use_muon[i] {
                let rows = p.shape()[0];
                let cols = p.shape()[1];
                let mbuf = self.muon_bufs[i].as_mut().unwrap();

                // Nesterov momentum: mbuf = mu * mbuf + grad; g_eff = grad + mu * mbuf
                self.backend.scale(mbuf, self.momentum)?;
                self.backend.add_inplace(mbuf, grad)?;
                let mut g_eff = self.backend.clone_buf(mbuf)?;
                self.backend.scale(&mut g_eff, self.momentum)?;
                self.backend.add_inplace(&mut g_eff, grad)?;

                let ortho = newton_schulz_5(&self.backend, &g_eff, rows, cols)?;
                let aspect_scale = ((rows as f32) / (cols as f32)).max(1.0).sqrt();
                let eff_lr = lr * 2.5 * aspect_scale;

                let mut data = p.data_mut();
                if self.weight_decay > 0.0 {
                    self.backend
                        .scale(&mut data, 1.0 - eff_lr * self.weight_decay)?;
                }
                let mut delta = ortho;
                self.backend.scale(&mut delta, -eff_lr)?;
                self.backend.add_inplace(&mut data, &delta)?;
            } else {
                let wd = if p.weight_decay() {
                    self.weight_decay
                } else {
                    0.0
                };
                let mut data = p.data_mut();
                self.backend.adamw_step(
                    &mut data,
                    grad,
                    self.adam_m[i].as_mut().unwrap(),
                    self.adam_v[i].as_mut().unwrap(),
                    lr,
                    self.beta1,
                    self.beta2,
                    self.eps,
                    wd,
                    self.step_count,
                )?;
            }
        }

        Ok(grad_norm)
    }
}

/// 5-step Newton-Schulz orthogonalization via SGEMM (`A = X@X^T`, `X <- aX + (bA + cA^2)X`).
pub fn newton_schulz_5(be: &Backend, g: &Buffer, rows: usize, cols: usize) -> Result<Buffer> {
    const A: f32 = 3.4445;
    const B: f32 = -4.7750;
    const C: f32 = 2.0315;

    let mut x = be.clone_buf(g)?;
    let frob = be.sum_squares(&x)?.sqrt() + 1e-7;
    be.scale(&mut x, 1.0 / frob)?;

    // Use small side for X @ X^T (if rows <= cols: A is [rows, rows], else A is [cols, cols])
    let tall = rows > cols;
    let small = rows.min(cols);
    let mut gram = be.alloc_zeros(small * small)?;
    let mut b_mat = be.alloc_zeros(small * small)?;

    for _ in 0..5 {
        if !tall {
            // A = X[rows, cols] @ X^T[cols, rows]
            be.sgemm(rows, rows, cols, false, true, 1.0, &x, &x, 0.0, &mut gram)?;
            b_mat = be.clone_buf(&gram)?;
            be.sgemm(rows, rows, rows, false, false, C, &gram, &gram, B, &mut b_mat)?;
            let mut next_x = be.clone_buf(&x)?;
            be.sgemm(rows, cols, rows, false, false, 1.0, &b_mat, &x, A, &mut next_x)?;
            x = next_x;
        } else {
            // A = X^T[cols, rows] @ X[rows, cols], then X <- a*X + X @ B_mat
            be.sgemm(cols, cols, rows, true, false, 1.0, &x, &x, 0.0, &mut gram)?;
            b_mat = be.clone_buf(&gram)?;
            be.sgemm(cols, cols, cols, false, false, C, &gram, &gram, B, &mut b_mat)?;
            let mut next_x = be.clone_buf(&x)?;
            be.sgemm(rows, cols, cols, false, false, 1.0, &x, &b_mat, A, &mut next_x)?;
            x = next_x;
        }
    }
    let _ = b_mat;
    Ok(x)
}

fn clip_global_grad_norm(backend: &Backend, params: &[Tensor], grad_clip: f32) -> Result<f32> {
    let mut norm_sq = 0.0f64;
    for p in params {
        if let Some(g) = p.grad().as_ref() {
            norm_sq += backend.sum_squares(g)? as f64;
        }
    }
    let grad_norm = norm_sq.sqrt() as f32;
    if grad_clip > 0.0 && grad_norm > grad_clip {
        let scale = grad_clip / (grad_norm + 1e-6);
        for p in params {
            if let Some(g) = p.grad_mut().as_mut() {
                backend.scale(g, scale)?;
            }
        }
    }
    Ok(grad_norm)
}

pub enum Optimizer {
    AdamW(AdamW),
    Muon(MuonHybrid),
}

impl Optimizer {
    pub fn step(&mut self, params: &[Tensor], lr: f32, grad_clip: f32) -> Result<f32> {
        match self {
            Optimizer::AdamW(o) => o.step(params, lr, grad_clip),
            Optimizer::Muon(o) => o.step(params, lr, grad_clip),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cosine_and_wsd_lr_schedules() {
        assert!((cosine_lr(0, 10, 100, 1e-3, 1e-4) - 1e-4).abs() < 1e-7);
        assert!((cosine_lr(10, 10, 100, 1e-3, 1e-4) - 1e-3).abs() < 1e-7);
        assert!((cosine_lr(100, 10, 100, 1e-3, 1e-4) - 1e-4).abs() < 1e-7);

        // WSD: warmup 0..10, stable 10..70, decay 70..100
        assert!((wsd_lr(0, 10, 60, 100, 1e-3, 1e-4) - 1e-4).abs() < 1e-7);
        assert!((wsd_lr(25, 10, 60, 100, 1e-3, 1e-4) - 1e-3).abs() < 1e-7);
        assert!((wsd_lr(69, 10, 60, 100, 1e-3, 1e-4) - 1e-3).abs() < 1e-7);
        assert!((wsd_lr(85, 10, 60, 100, 1e-3, 1e-4) - 5.5e-4).abs() < 1e-6);
        assert!((wsd_lr(100, 10, 60, 100, 1e-3, 1e-4) - 1e-4).abs() < 1e-7);
    }

    #[test]
    fn test_newton_schulz_orthogonalization() {
        let be = Backend::cpu();
        let data: Vec<f32> = (0..12).map(|i| ((i as f32 * 0.7).sin()) + 0.2).collect();
        let g = be.from_f32(&data).unwrap();
        let x = newton_schulz_5(&be, &g, 3, 4).unwrap();
        let mut gram = be.alloc_zeros(9).unwrap();
        be.sgemm(3, 3, 4, false, true, 1.0, &x, &x, 0.0, &mut gram).unwrap();
        let gm = be.to_vec(&gram).unwrap();
        // Diagonal entries of X @ X^T should be ~0.75-1.15 and off-diagonals small
        for r in 0..3 {
            for c in 0..3 {
                if r == c {
                    assert!(gm[r * 3 + c] > 0.6 && gm[r * 3 + c] < 1.3, "diag={}", gm[r * 3 + c]);
                } else {
                    assert!(gm[r * 3 + c].abs() < 0.25, "offdiag={}", gm[r * 3 + c]);
                }
            }
        }
    }
}
