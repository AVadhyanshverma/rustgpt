use std::path::Path;
use std::sync::Arc;

use crate::autograd::ops;
use crate::backend::Backend;
use crate::error::{Error, Result};
use crate::model::{Model, ModernGpt};
use crate::tokenizer::BpeTokenizer;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MergeMethod {
    Linear,
    Slerp,
}

#[derive(Debug, Clone)]
pub struct TensorStat {
    pub name: String,
    pub shape: Vec<usize>,
    pub numel: usize,
    pub l2_norm: f64,
    pub rms: f64,
    pub min: f32,
    pub max: f32,
    pub zero_pct: f64,
}

#[derive(Debug, Clone)]
pub struct TensorDiff {
    pub name: String,
    pub shape: Vec<usize>,
    pub delta_l2: f64,
    pub base_l2: f64,
    pub rel_pct: f64,
    pub max_abs_diff: f32,
}

#[derive(Debug, Clone)]
pub struct LayerProbe {
    pub layer: usize,
    pub resid_rms: f32,
    pub attn_rms: f32,
    pub mlp_rms: f32,
    /// `(neuron_idx, activation_value)` sorted by `|activation|` descending
    pub top_neurons: Vec<(usize, f32)>,
}

pub fn inspect_model(model: &Model, filter: Option<&str>) -> Result<Vec<TensorStat>> {
    let mut stats = Vec::new();
    for (name, t) in model.named_parameters() {
        if let Some(f) = filter {
            if !name.contains(f) {
                continue;
            }
        }
        let data = t.to_vec()?;
        let mut sq = 0.0f64;
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        let mut zeros = 0usize;
        for &v in &data {
            sq += (v as f64) * (v as f64);
            mn = mn.min(v);
            mx = mx.max(v);
            if v.abs() < 1e-4 {
                zeros += 1;
            }
        }
        let n = data.len().max(1);
        stats.push(TensorStat {
            name,
            shape: t.shape().to_vec(),
            numel: data.len(),
            l2_norm: sq.sqrt(),
            rms: (sq / n as f64).sqrt(),
            min: mn,
            max: mx,
            zero_pct: 100.0 * (zeros as f64) / (n as f64),
        });
    }
    Ok(stats)
}

pub fn diff_models(a: &Model, b: &Model) -> Result<Vec<TensorDiff>> {
    let pa = a.named_parameters();
    let pb = b.named_parameters();
    if pa.len() != pb.len() {
        return Err(Error::Shape(format!(
            "model parameter count mismatch: {} vs {}",
            pa.len(),
            pb.len()
        )));
    }
    let mut diffs = Vec::with_capacity(pa.len());
    for ((na, ta), (nb, tb)) in pa.iter().zip(pb.iter()) {
        if na != nb || ta.shape() != tb.shape() {
            return Err(Error::Shape(format!(
                "mismatch at {na} ({:?}) vs {nb} ({:?})",
                ta.shape(),
                tb.shape()
            )));
        }
        let va = ta.to_vec()?;
        let vb = tb.to_vec()?;
        let mut base_sq = 0.0f64;
        let mut diff_sq = 0.0f64;
        let mut max_abs = 0.0f32;
        for (&x, &y) in va.iter().zip(vb.iter()) {
            let d = y - x;
            base_sq += (x as f64) * (x as f64);
            diff_sq += (d as f64) * (d as f64);
            max_abs = max_abs.max(d.abs());
        }
        let base_l2 = base_sq.sqrt();
        let delta_l2 = diff_sq.sqrt();
        let rel_pct = if base_l2 > 1e-12 {
            100.0 * delta_l2 / base_l2
        } else {
            0.0
        };
        diffs.push(TensorDiff {
            name: na.clone(),
            shape: ta.shape().to_vec(),
            delta_l2,
            base_l2,
            rel_pct,
            max_abs_diff: max_abs,
        });
    }
    Ok(diffs)
}

pub fn slerp_vec(va: &[f32], vb: &[f32], alpha: f32) -> Vec<f32> {
    let mut na_sq = 0.0f64;
    let mut nb_sq = 0.0f64;
    let mut dot = 0.0f64;
    for (&x, &y) in va.iter().zip(vb.iter()) {
        na_sq += (x as f64) * (x as f64);
        nb_sq += (y as f64) * (y as f64);
        dot += (x as f64) * (y as f64);
    }
    let na = na_sq.sqrt();
    let nb = nb_sq.sqrt();
    if na < 1e-9 || nb < 1e-9 {
        return va
            .iter()
            .zip(vb.iter())
            .map(|(&x, &y)| (1.0 - alpha) * x + alpha * y)
            .collect();
    }
    let cos_omega = (dot / (na * nb)).clamp(-1.0, 1.0);
    if cos_omega.abs() > 0.9995 {
        return va
            .iter()
            .zip(vb.iter())
            .map(|(&x, &y)| (1.0 - alpha) * x + alpha * y)
            .collect();
    }
    let omega = cos_omega.acos();
    let sin_omega = omega.sin();
    let t = alpha as f64;
    let w0 = ((1.0 - t) * omega).sin() / sin_omega;
    let w1 = (t * omega).sin() / sin_omega;
    // Also interpolate norm smoothly for exact magnitude preservation
    let target_norm = (1.0 - t) * na + t * nb;
    let scale_a = w0 * (target_norm / na);
    let scale_b = w1 * (target_norm / nb);
    va.iter()
        .zip(vb.iter())
        .map(|(&x, &y)| (scale_a * (x as f64) + scale_b * (y as f64)) as f32)
        .collect()
}

pub fn merge_checkpoints(
    backend: &Backend,
    path_a: &Path,
    path_b: &Path,
    out_path: &Path,
    alpha: f32,
    method: MergeMethod,
) -> Result<()> {
    let (ma, meta_a) = Model::load_checkpoint(backend, path_a)?;
    let (mb, meta_b) = Model::load_checkpoint(backend, path_b)?;
    let pa = ma.named_parameters();
    let pb = mb.named_parameters();
    if pa.len() != pb.len() {
        return Err(Error::Shape("cannot merge models of different architectures".into()));
    }
    for ((na, ta), (nb, tb)) in pa.iter().zip(pb.iter()) {
        if na != nb || ta.shape() != tb.shape() {
            return Err(Error::Shape(format!(
                "merge mismatch at {na} ({:?}) vs {nb} ({:?})",
                ta.shape(),
                tb.shape()
            )));
        }
        let va = ta.to_vec()?;
        let vb = tb.to_vec()?;
        let merged = match method {
            MergeMethod::Linear => va
                .iter()
                .zip(vb.iter())
                .map(|(&x, &y)| (1.0 - alpha) * x + alpha * y)
                .collect(),
            MergeMethod::Slerp => slerp_vec(&va, &vb, alpha),
        };
        *ta.data_mut() = backend.from_f32(&merged)?;
    }
    let step = meta_a.step.max(meta_b.step);
    let best_loss = meta_a.best_val_loss.min(meta_b.best_val_loss);
    ma.save_checkpoint(out_path, step, best_loss)
}

#[derive(Default, Debug, Clone)]
pub struct WeightEditSpec {
    /// `(substring_pattern, scale_factor)`
    pub scales: Vec<(String, f32)>,
    /// `(layer, head_idx, scale_factor)`
    pub head_scales: Vec<(usize, usize, f32)>,
    /// `(layer, neuron_idx, scale_factor)`
    pub neuron_scales: Vec<(usize, usize, f32)>,
    /// Zero out weights with `|w| < threshold`
    pub prune_below: Option<f32>,
    /// Simulate symmetric per-row integer quantization (`8` or `4` bits)
    pub quantize_bits: Option<u8>,
}

#[derive(Debug, Clone)]
pub struct WeightEditReport {
    pub edited_tensors: usize,
    pub total_params: usize,
    pub zero_params: usize,
}

pub fn apply_weight_edits(model: &Model, spec: &WeightEditSpec) -> Result<WeightEditReport> {
    let backend = model.backend();
    let cfg = model.config();
    let hd = cfg.head_dim();
    let mut edited = 0usize;

    for (name, t) in model.named_parameters() {
        let mut data = t.to_vec()?;
        let mut changed = false;

        for (pat, factor) in &spec.scales {
            if name.contains(pat) {
                for v in &mut data {
                    *v *= *factor;
                }
                changed = true;
            }
        }

        // Head surgery on ModernGpt (`w_q` rows `[h*hd..(h+1)*hd]`, `w_o` cols `[h*hd..(h+1)*hd]`)
        // or Gpt2 (`c_proj` cols `[h*hd..(h+1)*hd]`)
        for &(layer, head, factor) in &spec.head_scales {
            if head >= cfg.n_head {
                return Err(Error::Config(format!(
                    "head index {head} >= n_head ({})",
                    cfg.n_head
                )));
            }
            let h_start = head * hd;
            let h_end = (head + 1) * hd;
            if name == format!("blocks.{layer}.attn.w_q.weight") {
                let cols = t.shape()[1];
                for r in h_start..h_end {
                    for c in 0..cols {
                        data[r * cols + c] *= factor;
                    }
                }
                changed = true;
            } else if name == format!("blocks.{layer}.attn.w_o.weight")
                || name == format!("blocks.{layer}.attn.c_proj.weight")
            {
                let rows = t.shape()[0];
                let cols = t.shape()[1];
                for r in 0..rows {
                    for c in h_start..h_end {
                        data[r * cols + c] *= factor;
                    }
                }
                changed = true;
            }
        }

        // Neuron surgery on SwiGLU (`w_gate`, `w_up` row `n`, `w_down` col `n`) or Gpt2 MLP (`c_fc` row `n`, `c_proj` col `n`)
        for &(layer, neuron, factor) in &spec.neuron_scales {
            let ff = cfg.ff_dim();
            if neuron >= ff {
                return Err(Error::Config(format!(
                    "neuron index {neuron} >= d_ff ({ff})"
                )));
            }
            if name == format!("blocks.{layer}.mlp.w_gate.weight")
                || name == format!("blocks.{layer}.mlp.w_up.weight")
                || name == format!("blocks.{layer}.mlp.c_fc.weight")
            {
                let cols = t.shape()[1];
                for c in 0..cols {
                    data[neuron * cols + c] *= factor;
                }
                changed = true;
            } else if name == format!("blocks.{layer}.mlp.w_down.weight")
                || name == format!("blocks.{layer}.mlp.c_proj.weight")
            {
                let rows = t.shape()[0];
                let cols = t.shape()[1];
                for r in 0..rows {
                    data[r * cols + neuron] *= factor;
                }
                changed = true;
            }
        }

        if let Some(thresh) = spec.prune_below {
            if t.shape().len() == 2 && name != "wte.weight" {
                for v in &mut data {
                    if v.abs() < thresh {
                        *v = 0.0;
                    }
                }
                changed = true;
            }
        }

        if let Some(bits) = spec.quantize_bits {
            if !(2..=8).contains(&bits) {
                return Err(Error::Config(format!("quantize bits must be 2..=8, got {bits}")));
            }
            if t.shape().len() == 2 {
                let qmax = ((1i32 << (bits - 1)) - 1) as f32;
                let cols = t.shape()[1];
                for row in data.chunks_mut(cols) {
                    let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    if amax > 1e-12 {
                        let scale = amax / qmax;
                        for v in row.iter_mut() {
                            let q = (*v / scale).round().clamp(-qmax, qmax);
                            *v = q * scale;
                        }
                    }
                }
                changed = true;
            }
        }

        if changed {
            *t.data_mut() = backend.from_f32(&data)?;
            edited += 1;
        }
    }

    let mut total_params = 0usize;
    let mut zero_params = 0usize;
    for (_, t) in model.named_parameters() {
        let data = t.to_vec()?;
        total_params += data.len();
        zero_params += data.iter().filter(|&&v| v == 0.0).count();
    }

    Ok(WeightEditReport {
        edited_tensors: edited,
        total_params,
        zero_params,
    })
}

fn vec_rms(v: &[f32]) -> f32 {
    let sq: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    (sq / (v.len().max(1) as f64)).sqrt() as f32
}

/// Mechanistic forward probe on `ModernGpt`: traces per-layer residual/attn/MLP RMS
/// and top activated SwiGLU neurons on the final token of `prompt`.
pub fn probe_modern_prompt(
    model: &ModernGpt,
    tok: &BpeTokenizer,
    prompt: &str,
    top_k_neurons: usize,
) -> Result<(Vec<u32>, Vec<LayerProbe>)> {
    let mut ids = tok.encode(prompt);
    if ids.is_empty() {
        ids.push(tok.eot_id());
    }
    if ids.len() > model.config.block_size {
        ids.drain(0..(ids.len() - model.config.block_size));
    }
    let t = ids.len();
    let idx = Arc::new(model.backend.from_u32(&ids)?);
    let mut x = ops::token_embedding(None, &idx, &model.wte)?;
    let mut probes = Vec::with_capacity(model.blocks.len());

    for (li, blk) in model.blocks.iter().enumerate() {
        let h1 = ops::rms_norm(None, &x, &blk.ln_1.weight)?;
        let qp = ops::linear(None, &h1, &blk.attn.w_q, None)?;
        let kp = ops::linear(None, &h1, &blk.attn.w_k, None)?;
        let vp = ops::linear(None, &h1, &blk.attn.w_v, None)?;
        let att = ops::gqa_attention(
            None,
            &qp,
            &kp,
            &vp,
            &blk.attn.q_norm,
            &blk.attn.k_norm,
            1,
            t,
            blk.attn.n_head,
            blk.attn.n_kv_head,
            blk.attn.head_dim,
            blk.attn.rope_theta,
            0.0,
            0,
        )?;
        let att_out = ops::linear(None, &att, &blk.attn.w_o, None)?;
        let x_mid = ops::add(None, &x, &att_out)?;

        let h2 = ops::rms_norm(None, &x_mid, &blk.ln_2.weight)?;
        let g = ops::linear(None, &h2, &blk.mlp.w_gate, None)?;
        let u = ops::linear(None, &h2, &blk.mlp.w_up, None)?;
        let sw = ops::swiglu(None, &g, &u)?;
        let mlp_out = ops::linear(None, &sw, &blk.mlp.w_down, None)?;
        let x_next = ops::add(None, &x_mid, &mlp_out)?;

        // Inspect last token position
        let c = model.config.n_embd;
        let d_ff = model.config.ff_dim();
        let resid_v = x_next.to_vec()?;
        let att_v = att_out.to_vec()?;
        let mlp_v = mlp_out.to_vec()?;
        let sw_v = sw.to_vec()?;

        let sw_last = &sw_v[(t - 1) * d_ff..t * d_ff];
        let mut ranked: Vec<(usize, f32)> = sw_last.iter().copied().enumerate().collect();
        ranked.sort_unstable_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
        ranked.truncate(top_k_neurons);

        probes.push(LayerProbe {
            layer: li,
            resid_rms: vec_rms(&resid_v[(t - 1) * c..t * c]),
            attn_rms: vec_rms(&att_v[(t - 1) * c..t * c]),
            mlp_rms: vec_rms(&mlp_v[(t - 1) * c..t * c]),
            top_neurons: ranked,
        });
        x = x_next;
    }

    Ok((ids, probes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ArchKind, ModelConfig};

    fn tiny_modern_cfg() -> ModelConfig {
        ModelConfig {
            arch: ArchKind::Modern,
            vocab_size: 64,
            block_size: 16,
            n_layer: 2,
            n_head: 4,
            n_kv_head: Some(2),
            n_embd: 16,
            d_ff: Some(32),
            rope_theta: 10000.0,
            dropout: 0.0,
            tie_weights: true,
            checkpoint_activations: false,
        }
    }

    #[test]
    fn test_merge_diff_and_slerp() {
        let be = Backend::cpu();
        let cfg = tiny_modern_cfg();
        let ma = Model::new(&be, cfg.clone(), 1).unwrap();
        let mb = Model::new(&be, cfg, 2).unwrap();

        let diffs = diff_models(&ma, &mb).unwrap();
        assert_eq!(diffs.len(), ma.parameters().len());
        assert!(diffs.iter().any(|d| d.delta_l2 > 0.0));

        let tmp = std::env::temp_dir().join("rust_gpt_test_merge");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let pa = tmp.join("a.ckpt");
        let pb = tmp.join("b.ckpt");
        let pm = tmp.join("m.ckpt");
        ma.save_checkpoint(&pa, 10, 2.0).unwrap();
        mb.save_checkpoint(&pb, 20, 1.5).unwrap();

        merge_checkpoints(&be, &pa, &pb, &pm, 0.5, MergeMethod::Slerp).unwrap();
        let (mm, meta) = Model::load_checkpoint(&be, &pm).unwrap();
        assert_eq!(meta.step, 20);
        assert!((meta.best_val_loss - 1.5).abs() < 1e-6);

        let d_am = diff_models(&ma, &mm).unwrap();
        assert!(d_am.iter().any(|d| d.delta_l2 > 0.0));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_head_neuron_prune_and_quantize_surgery() {
        let be = Backend::cpu();
        let model = Model::new(&be, tiny_modern_cfg(), 7).unwrap();

        let spec = WeightEditSpec {
            scales: vec![],
            head_scales: vec![(0, 1, 0.0)],
            neuron_scales: vec![(1, 5, 0.0)],
            prune_below: Some(0.01),
            quantize_bits: Some(8),
        };
        let rep = apply_weight_edits(&model, &spec).unwrap();
        assert!(rep.edited_tensors > 0);
        assert!(rep.zero_params > 0);

        // Verify neuron 5 in block 1 w_gate row 5 is strictly 0.0
        for (name, t) in model.named_parameters() {
            if name == "blocks.1.mlp.w_gate.weight" {
                let v = t.to_vec().unwrap();
                let cols = t.shape()[1];
                assert!(v[5 * cols..(6 * cols)].iter().all(|&x| x == 0.0));
            }
        }
    }
}
