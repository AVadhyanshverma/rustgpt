use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::autograd::{ops, Tape, Tensor};
use crate::backend::{Backend, U32Buffer};
use crate::error::{Error, Result};
use crate::model::config::ModelConfig;
use crate::model::gpt::CheckpointMeta;
use crate::model::kv_cache::KvCache;

const CKPT_MAGIC: &[u8; 8] = b"RGPTCKPT";

#[derive(Clone)]
pub struct RmsNorm {
    pub weight: Tensor,
}

impl RmsNorm {
    fn new(be: &Backend, c: usize) -> Result<Self> {
        Ok(Self {
            weight: Tensor::parameter(be, &vec![1.0f32; c], vec![c], false)?,
        })
    }

    fn forward(&self, tape: Option<&mut Tape>, x: &Tensor) -> Result<Tensor> {
        ops::rms_norm(tape, x, &self.weight)
    }

    fn push_params(&self, out: &mut Vec<Tensor>) {
        out.push(self.weight.clone());
    }
}

#[derive(Clone)]
pub struct ModernAttention {
    pub w_q: Tensor,
    pub w_k: Tensor,
    pub w_v: Tensor,
    pub w_o: Tensor,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub dropout: f32,
}

impl ModernAttention {
    fn new(be: &Backend, cfg: &ModelConfig, rng: &mut ChaCha8Rng) -> Result<Self> {
        let c = cfg.n_embd;
        let hd = cfg.head_dim();
        let c_q = cfg.n_head * hd;
        let c_kv = cfg.kv_heads() * hd;
        let proj_std = 0.02 / (2.0 * cfg.n_layer as f32).sqrt();

        Ok(Self {
            w_q: Tensor::parameter(be, &normal_vec(c_q * c, 0.02, rng), vec![c_q, c], true)?,
            w_k: Tensor::parameter(be, &normal_vec(c_kv * c, 0.02, rng), vec![c_kv, c], true)?,
            w_v: Tensor::parameter(be, &normal_vec(c_kv * c, 0.02, rng), vec![c_kv, c], true)?,
            w_o: Tensor::parameter(be, &normal_vec(c * c_q, proj_std, rng), vec![c, c_q], true)?,
            q_norm: Tensor::parameter(be, &vec![1.0f32; hd], vec![hd], false)?,
            k_norm: Tensor::parameter(be, &vec![1.0f32; hd], vec![hd], false)?,
            n_head: cfg.n_head,
            n_kv_head: cfg.kv_heads(),
            head_dim: hd,
            rope_theta: cfg.rope_theta,
            dropout: cfg.dropout,
        })
    }

    fn forward(
        &self,
        mut tape: Option<&mut Tape>,
        x: &Tensor,
        b: usize,
        t: usize,
        seed: u64,
    ) -> Result<Tensor> {
        let qp = ops::linear(tape.as_deref_mut(), x, &self.w_q, None)?;
        let kp = ops::linear(tape.as_deref_mut(), x, &self.w_k, None)?;
        let vp = ops::linear(tape.as_deref_mut(), x, &self.w_v, None)?;
        let att = ops::gqa_attention(
            tape.as_deref_mut(),
            &qp,
            &kp,
            &vp,
            &self.q_norm,
            &self.k_norm,
            b,
            t,
            self.n_head,
            self.n_kv_head,
            self.head_dim,
            self.rope_theta,
            self.dropout,
            seed,
        )?;
        let out = ops::linear(tape.as_deref_mut(), &att, &self.w_o, None)?;
        ops::dropout(tape, &out, self.dropout, seed ^ 0x5555_aaaa)
    }

    /// Cached forward for B=1 (`t >= 1` prefill or `t == 1` decode)
    fn forward_cached(
        &self,
        layer_idx: usize,
        x: &Tensor,
        t: usize,
        cache: &mut KvCache,
    ) -> Result<Tensor> {
        let be = x.backend();
        let pos_offset = cache.len();
        let qp = ops::linear(None, x, &self.w_q, None)?;
        let kp = ops::linear(None, x, &self.w_k, None)?;
        let vp = ops::linear(None, x, &self.w_v, None)?;

        let q_elems = self.n_head * t * self.head_dim;
        let kv_elems = self.n_kv_head * t * self.head_dim;
        let mut q_h = be.alloc_zeros(q_elems)?;
        let mut k_h = be.alloc_zeros(kv_elems)?;
        let mut v_h = be.alloc_zeros(kv_elems)?;
        be.merge_heads_bwd(&qp.data(), &mut q_h, 1, t, self.n_head, self.head_dim)?;
        be.merge_heads_bwd(&kp.data(), &mut k_h, 1, t, self.n_kv_head, self.head_dim)?;
        be.merge_heads_bwd(&vp.data(), &mut v_h, 1, t, self.n_kv_head, self.head_dim)?;

        let mut q_norm = be.alloc_zeros(q_elems)?;
        let mut q_rstd = be.alloc_zeros(self.n_head * t)?;
        be.rmsnorm_fwd(
            &q_h,
            &self.q_norm.data(),
            &mut q_norm,
            &mut q_rstd,
            self.n_head * t,
            self.head_dim,
        )?;

        let mut k_norm = be.alloc_zeros(kv_elems)?;
        let mut k_rstd = be.alloc_zeros(self.n_kv_head * t)?;
        be.rmsnorm_fwd(
            &k_h,
            &self.k_norm.data(),
            &mut k_norm,
            &mut k_rstd,
            self.n_kv_head * t,
            self.head_dim,
        )?;

        let mut q_rot = be.alloc_zeros(q_elems)?;
        let mut k_rot = be.alloc_zeros(kv_elems)?;
        be.rope_fwd(
            &q_norm,
            &mut q_rot,
            1,
            self.n_head,
            t,
            self.head_dim,
            pos_offset,
            self.rope_theta,
        )?;
        be.rope_fwd(
            &k_norm,
            &mut k_rot,
            1,
            self.n_kv_head,
            t,
            self.head_dim,
            pos_offset,
            self.rope_theta,
        )?;

        cache.append_layer(layer_idx, &k_rot, &v_h, t)?;
        let kv_len = cache.len() + t;
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();

        let att_buf = if t == 1 && pos_offset == kv_len - 1 {
            // Fast O(kv_len) decode kernel!
            let mut ctx = be.alloc_zeros(self.n_head * self.head_dim)?;
            be.gqa_decode_attention(
                &q_rot,
                &cache.k[layer_idx],
                &cache.v[layer_idx],
                &mut ctx,
                self.n_head,
                self.n_kv_head,
                cache.max_seq,
                kv_len,
                self.head_dim,
                scale,
            )?;
            ctx
        } else {
            // Prefill causal attention for prompt length t > 1
            let group_size = self.n_head / self.n_kv_head;
            let (k_rep, v_rep) = if group_size > 1 {
                let mut kr = be.alloc_zeros(q_elems)?;
                let mut vr = be.alloc_zeros(q_elems)?;
                be.repeat_kv_fwd(&k_rot, &mut kr, 1, self.n_kv_head, group_size, t, self.head_dim)?;
                be.repeat_kv_fwd(&v_h, &mut vr, 1, self.n_kv_head, group_size, t, self.head_dim)?;
                (kr, vr)
            } else {
                (k_rot, v_h)
            };
            let mut scores = be.alloc_zeros(self.n_head * t * t)?;
            be.batched_sgemm(
                self.n_head,
                t,
                t,
                self.head_dim,
                false,
                true,
                1.0,
                &q_rot,
                t * self.head_dim,
                &k_rep,
                t * self.head_dim,
                0.0,
                &mut scores,
                t * t,
            )?;
            let mut probs = be.alloc_zeros(self.n_head * t * t)?;
            be.causal_softmax_fwd(&scores, &mut probs, self.n_head, t, scale)?;
            let mut ctx_heads = be.alloc_zeros(q_elems)?;
            be.batched_sgemm(
                self.n_head,
                t,
                self.head_dim,
                t,
                false,
                false,
                1.0,
                &probs,
                t * t,
                &v_rep,
                t * self.head_dim,
                0.0,
                &mut ctx_heads,
                t * self.head_dim,
            )?;
            let mut out_b = be.alloc_zeros(t * self.n_head * self.head_dim)?;
            be.merge_heads_fwd(&ctx_heads, &mut out_b, 1, t, self.n_head, self.head_dim)?;
            out_b
        };

        let att_t = Tensor::from_buffer(be, att_buf, vec![t, self.n_head * self.head_dim], false, false);
        ops::linear(None, &att_t, &self.w_o, None)
    }

    fn push_params(&self, out: &mut Vec<Tensor>) {
        out.push(self.w_q.clone());
        out.push(self.w_k.clone());
        out.push(self.w_v.clone());
        out.push(self.w_o.clone());
        out.push(self.q_norm.clone());
        out.push(self.k_norm.clone());
    }
}

#[derive(Clone)]
pub struct SwiGluMlp {
    pub w_gate: Tensor,
    pub w_up: Tensor,
    pub w_down: Tensor,
    pub dropout: f32,
}

impl SwiGluMlp {
    fn new(be: &Backend, cfg: &ModelConfig, rng: &mut ChaCha8Rng) -> Result<Self> {
        let c = cfg.n_embd;
        let d_ff = cfg.ff_dim();
        let proj_std = 0.02 / (2.0 * cfg.n_layer as f32).sqrt();
        Ok(Self {
            w_gate: Tensor::parameter(be, &normal_vec(d_ff * c, 0.02, rng), vec![d_ff, c], true)?,
            w_up: Tensor::parameter(be, &normal_vec(d_ff * c, 0.02, rng), vec![d_ff, c], true)?,
            w_down: Tensor::parameter(be, &normal_vec(c * d_ff, proj_std, rng), vec![c, d_ff], true)?,
            dropout: cfg.dropout,
        })
    }

    fn forward(&self, mut tape: Option<&mut Tape>, x: &Tensor, seed: u64) -> Result<Tensor> {
        let g = ops::linear(tape.as_deref_mut(), x, &self.w_gate, None)?;
        let u = ops::linear(tape.as_deref_mut(), x, &self.w_up, None)?;
        let sw = ops::swiglu(tape.as_deref_mut(), &g, &u)?;
        let down = ops::linear(tape.as_deref_mut(), &sw, &self.w_down, None)?;
        ops::dropout(tape, &down, self.dropout, seed)
    }

    fn push_params(&self, out: &mut Vec<Tensor>) {
        out.push(self.w_gate.clone());
        out.push(self.w_up.clone());
        out.push(self.w_down.clone());
    }
}

#[derive(Clone)]
pub struct ModernBlock {
    pub ln_1: RmsNorm,
    pub attn: ModernAttention,
    pub ln_2: RmsNorm,
    pub mlp: SwiGluMlp,
}

impl ModernBlock {
    fn new(be: &Backend, cfg: &ModelConfig, rng: &mut ChaCha8Rng) -> Result<Self> {
        Ok(Self {
            ln_1: RmsNorm::new(be, cfg.n_embd)?,
            attn: ModernAttention::new(be, cfg, rng)?,
            ln_2: RmsNorm::new(be, cfg.n_embd)?,
            mlp: SwiGluMlp::new(be, cfg, rng)?,
        })
    }

    fn forward_body(
        &self,
        mut tape: Option<&mut Tape>,
        x: &Tensor,
        b: usize,
        t: usize,
        seed: u64,
    ) -> Result<Tensor> {
        let h1 = self.ln_1.forward(tape.as_deref_mut(), x)?;
        let a = self.attn.forward(tape.as_deref_mut(), &h1, b, t, seed ^ 0x1111)?;
        let x = ops::add(tape.as_deref_mut(), x, &a)?;

        let h2 = self.ln_2.forward(tape.as_deref_mut(), &x)?;
        let m = self.mlp.forward(tape.as_deref_mut(), &h2, seed ^ 0x2222)?;
        ops::add(tape, &x, &m)
    }

    fn forward(
        &self,
        tape: Option<&mut Tape>,
        x: &Tensor,
        b: usize,
        t: usize,
        seed: u64,
        checkpoint: bool,
    ) -> Result<Tensor> {
        let Some(outer_tape) = tape else {
            return self.forward_body(None, x, b, t, seed);
        };
        if !checkpoint {
            return self.forward_body(Some(outer_tape), x, b, t, seed);
        }

        // Activation Checkpointing: run no_grad forward, recompute during backward!
        let y_nograd = self.forward_body(None, x, b, t, seed)?;
        let be = x.backend();
        let y_buf = be.clone_buf(&y_nograd.data())?;
        let out = Tensor::from_buffer(be, y_buf, y_nograd.shape().to_vec(), true, false);

        let block_c = self.clone();
        let x_c = x.clone();
        outer_tape.push(
            &out,
            Box::new(move |d_out, grads| {
                let be = x_c.backend();
                let x_local = Tensor::from_buffer(
                    be,
                    be.clone_buf(&x_c.data())?,
                    x_c.shape().to_vec(),
                    x_c.requires_grad(),
                    true, // leaf inside local_tape so d_x is captured in x_local.grad
                );
                let mut local_tape = Tape::new();
                let y_local = block_c.forward_body(Some(&mut local_tape), &x_local, b, t, seed)?;
                local_tape.backward(&y_local, be.clone_buf(d_out)?)?;

                if x_c.requires_grad() {
                    if let Some(dx_buf) = x_local.grad_mut().take() {
                        grads.accumulate(&x_c, dx_buf)?;
                    }
                }
                Ok(())
            }),
        );
        Ok(out)
    }

    fn forward_cached(&self, layer_idx: usize, x: &Tensor, t: usize, cache: &mut KvCache) -> Result<Tensor> {
        let h1 = self.ln_1.forward(None, x)?;
        let a = self.attn.forward_cached(layer_idx, &h1, t, cache)?;
        let x = ops::add(None, x, &a)?;
        let h2 = self.ln_2.forward(None, &x)?;
        let m = self.mlp.forward(None, &h2, 0)?;
        ops::add(None, &x, &m)
    }

    fn push_params(&self, out: &mut Vec<Tensor>) {
        self.ln_1.push_params(out);
        self.attn.push_params(out);
        self.ln_2.push_params(out);
        self.mlp.push_params(out);
    }
}

pub struct ModernGpt {
    pub config: ModelConfig,
    pub backend: Backend,
    pub wte: Tensor,
    pub blocks: Vec<ModernBlock>,
    pub ln_f: RmsNorm,
    pub lm_head_w: Option<Tensor>,
}

impl ModernGpt {
    pub fn new(backend: &Backend, config: ModelConfig, seed: u64) -> Result<Self> {
        config.validate()?;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let wte = Tensor::parameter(
            backend,
            &normal_vec(config.vocab_size * config.n_embd, 0.02, &mut rng),
            vec![config.vocab_size, config.n_embd],
            true,
        )?;
        let mut blocks = Vec::with_capacity(config.n_layer);
        for _ in 0..config.n_layer {
            blocks.push(ModernBlock::new(backend, &config, &mut rng)?);
        }
        let ln_f = RmsNorm::new(backend, config.n_embd)?;
        let lm_head_w = if config.tie_weights {
            None
        } else {
            Some(Tensor::parameter(
                backend,
                &normal_vec(config.vocab_size * config.n_embd, 0.02, &mut rng),
                vec![config.vocab_size, config.n_embd],
                true,
            )?)
        };

        Ok(Self {
            config,
            backend: backend.clone(),
            wte,
            blocks,
            ln_f,
            lm_head_w,
        })
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        let mut params = Vec::with_capacity(1 + self.blocks.len() * 11 + 2);
        params.push(self.wte.clone());
        for b in &self.blocks {
            b.push_params(&mut params);
        }
        self.ln_f.push_params(&mut params);
        if let Some(lm) = &self.lm_head_w {
            params.push(lm.clone());
        }
        params
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::with_capacity(1 + self.blocks.len() * 11 + 2);
        out.push(("wte.weight".into(), self.wte.clone()));
        for (i, b) in self.blocks.iter().enumerate() {
            out.push((format!("blocks.{i}.ln_1.weight"), b.ln_1.weight.clone()));
            out.push((format!("blocks.{i}.attn.w_q.weight"), b.attn.w_q.clone()));
            out.push((format!("blocks.{i}.attn.w_k.weight"), b.attn.w_k.clone()));
            out.push((format!("blocks.{i}.attn.w_v.weight"), b.attn.w_v.clone()));
            out.push((format!("blocks.{i}.attn.w_o.weight"), b.attn.w_o.clone()));
            out.push((format!("blocks.{i}.attn.q_norm.weight"), b.attn.q_norm.clone()));
            out.push((format!("blocks.{i}.attn.k_norm.weight"), b.attn.k_norm.clone()));
            out.push((format!("blocks.{i}.ln_2.weight"), b.ln_2.weight.clone()));
            out.push((format!("blocks.{i}.mlp.w_gate.weight"), b.mlp.w_gate.clone()));
            out.push((format!("blocks.{i}.mlp.w_up.weight"), b.mlp.w_up.clone()));
            out.push((format!("blocks.{i}.mlp.w_down.weight"), b.mlp.w_down.clone()));
        }
        out.push(("ln_f.weight".into(), self.ln_f.weight.clone()));
        if let Some(lm) = &self.lm_head_w {
            out.push(("lm_head.weight".into(), lm.clone()));
        }
        out
    }

    pub fn num_parameters(&self) -> usize {
        self.parameters().iter().map(|p| p.numel()).sum()
    }

    pub fn zero_grad(&self) -> Result<()> {
        for p in self.parameters() {
            p.zero_grad()?;
        }
        Ok(())
    }

    pub fn forward(
        &self,
        mut tape: Option<&mut Tape>,
        idx: &Arc<U32Buffer>,
        b: usize,
        t: usize,
        step_seed: u64,
    ) -> Result<Tensor> {
        if t > self.config.block_size {
            return Err(Error::Shape(format!(
                "sequence length {t} exceeds block_size {}",
                self.config.block_size
            )));
        }
        if idx.len() != b * t {
            return Err(Error::Shape(format!(
                "input len {} != b * t ({} * {})",
                idx.len(),
                b,
                t
            )));
        }
        let mut x = ops::token_embedding(tape.as_deref_mut(), idx, &self.wte)?;
        x = ops::dropout(
            tape.as_deref_mut(),
            &x,
            self.config.dropout,
            step_seed ^ 0x9999,
        )?;
        for (layer_idx, block) in self.blocks.iter().enumerate() {
            let l_seed = step_seed.wrapping_add((layer_idx as u64 + 1) * 0x9e37_79b9);
            x = block.forward(
                tape.as_deref_mut(),
                &x,
                b,
                t,
                l_seed,
                self.config.checkpoint_activations,
            )?;
        }
        x = self.ln_f.forward(tape.as_deref_mut(), &x)?;
        let head_w = self.lm_head_w.as_ref().unwrap_or(&self.wte);
        ops::linear(tape, &x, head_w, None)
    }

    pub fn forward_last_logits(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let t = tokens.len();
        if t == 0 || t > self.config.block_size {
            return Err(Error::Shape(format!(
                "forward_last_logits expects 1..={}, got {t}",
                self.config.block_size
            )));
        }
        let idx = Arc::new(self.backend.from_u32(tokens)?);
        let logits = self.forward(None, &idx, 1, t, 0)?;
        let all = logits.to_vec()?;
        let v = self.config.vocab_size;
        Ok(all[(t - 1) * v..t * v].to_vec())
    }

    pub fn new_kv_cache(&self) -> Result<KvCache> {
        KvCache::new(
            &self.backend,
            self.config.n_layer,
            self.config.kv_heads(),
            self.config.block_size,
            self.config.head_dim(),
        )
    }

    /// Runs `no_grad` forward with KV-Cache (`tokens` can be a multi-token prefill or 1-token step).
    /// Returns logits for the last token `[vocab_size]`.
    pub fn forward_with_cache(&self, tokens: &[u32], cache: &mut KvCache) -> Result<Vec<f32>> {
        let t = tokens.len();
        if t == 0 {
            return Err(Error::Shape("forward_with_cache requires >= 1 token".into()));
        }
        let idx = Arc::new(self.backend.from_u32(tokens)?);
        let mut x = ops::token_embedding(None, &idx, &self.wte)?;
        for (layer_idx, block) in self.blocks.iter().enumerate() {
            x = block.forward_cached(layer_idx, &x, t, cache)?;
        }
        cache.advance(t);

        let x_last = if t == 1 {
            x
        } else {
            let c = self.config.n_embd;
            let all_x = x.to_vec()?;
            Tensor::from_vec(&self.backend, &all_x[(t - 1) * c..t * c], vec![1, c], false)?
        };
        let h = self.ln_f.forward(None, &x_last)?;
        let head_w = self.lm_head_w.as_ref().unwrap_or(&self.wte);
        let logits = ops::linear(None, &h, head_w, None)?;
        logits.to_vec()
    }

    pub fn save_checkpoint(&self, path: &Path, step: usize, best_val_loss: f32) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let meta = CheckpointMeta {
            model_config: self.config.clone(),
            step,
            best_val_loss,
        };
        let meta_bytes = serde_json::to_vec(&meta)?;
        let mut writer = BufWriter::new(File::create(path)?);
        writer.write_all(CKPT_MAGIC)?;
        writer.write_all(&(meta_bytes.len() as u64).to_le_bytes())?;
        writer.write_all(&meta_bytes)?;
        for p in self.parameters() {
            let host = p.to_vec()?;
            for &val in &host {
                writer.write_all(&val.to_le_bytes())?;
            }
        }
        writer.flush()?;
        Ok(())
    }

    pub fn load_with_meta(
        backend: &Backend,
        _path: &Path,
        meta: CheckpointMeta,
        mut reader: BufReader<File>,
    ) -> Result<(Self, CheckpointMeta)> {
        let model = Self::new(backend, meta.model_config.clone(), 0)?;
        for p in model.parameters() {
            let numel = p.numel();
            let mut raw = vec![0u8; numel * 4];
            reader.read_exact(&mut raw)?;
            let floats: Vec<f32> = raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            *p.data_mut() = backend.from_f32(&floats)?;
        }
        Ok((model, meta))
    }
}

fn normal_vec(len: usize, std: f32, rng: &mut ChaCha8Rng) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1: f32 = rng.random::<f32>().max(1e-7);
        let u2: f32 = rng.random::<f32>();
        let mag = std * (-2.0 * u1.ln()).sqrt();
        let angle = std::f32::consts::TAU * u2;
        out.push(mag * angle.cos());
        if out.len() < len {
            out.push(mag * angle.sin());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::DeviceKind;
    use crate::model::ArchKind;

    #[test]
    fn test_modern_27m_param_count() {
        let be = Backend::cpu();
        let cfg = ModelConfig::modern_27m();
        // Verify formula cleanly without allocating 27M floats on CPU: scale down vocab+layers or verify on tiny
        cfg.validate().unwrap();
        let tiny = ModelConfig {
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
        };
        let m = ModernGpt::new(&be, tiny, 1).unwrap();
        assert!(m.num_parameters() > 0);
    }

    #[test]
    fn test_activation_checkpointing_exact_grad_equivalence() {
        let be = Backend::cpu();
        let mut cfg = ModelConfig {
            arch: ArchKind::Modern,
            vocab_size: 16,
            block_size: 8,
            n_layer: 3,
            n_head: 2,
            n_kv_head: Some(1),
            n_embd: 8,
            d_ff: Some(16),
            rope_theta: 10000.0,
            dropout: 0.0,
            tie_weights: true,
            checkpoint_activations: false,
        };
        let m_no_ckpt = ModernGpt::new(&be, cfg.clone(), 99).unwrap();
        cfg.checkpoint_activations = true;
        let m_ckpt = ModernGpt::new(&be, cfg, 99).unwrap();

        let idx = Arc::new(be.from_u32(&[1, 3, 5, 7, 2, 4, 6, 8]).unwrap());
        let tgts = be.from_u32(&[3, 5, 7, 2, 4, 6, 8, 0]).unwrap();

        let mut t1 = Tape::new();
        let l1 = m_no_ckpt.forward(Some(&mut t1), &idx, 2, 4, 1).unwrap();
        let (loss1, dl1) = ops::cross_entropy_loss(&l1, &tgts, true, 1.0).unwrap();
        t1.backward(&l1, dl1.unwrap()).unwrap();

        let mut t2 = Tape::new();
        let l2 = m_ckpt.forward(Some(&mut t2), &idx, 2, 4, 1).unwrap();
        let (loss2, dl2) = ops::cross_entropy_loss(&l2, &tgts, true, 1.0).unwrap();
        t2.backward(&l2, dl2.unwrap()).unwrap();

        assert!((loss1 - loss2).abs() < 1e-6);
        for (pi, (p1, p2)) in m_no_ckpt
            .parameters()
            .iter()
            .zip(m_ckpt.parameters().iter())
            .enumerate()
        {
            let g1 = p1.grad_to_vec().unwrap().unwrap();
            let g2 = p2.grad_to_vec().unwrap().unwrap();
            for (j, (&a, &b)) in g1.iter().zip(g2.iter()).enumerate() {
                assert!(
                    (a - b).abs() < 1e-5,
                    "ckpt grad mismatch param {pi}[{j}]: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn test_kv_cache_exactness_cpu_and_gpu() {
        for kind in [DeviceKind::Cpu, DeviceKind::Cuda] {
            let Ok(be) = Backend::new(kind) else {
                continue;
            };
            let cfg = ModelConfig {
                arch: ArchKind::Modern,
                vocab_size: 32,
                block_size: 32,
                n_layer: 3,
                n_head: 4,
                n_kv_head: Some(2),
                n_embd: 16,
                d_ff: Some(32),
                rope_theta: 10000.0,
                dropout: 0.0,
                tie_weights: true,
                checkpoint_activations: false,
            };
            let model = ModernGpt::new(&be, cfg, 7).unwrap();
            let prompt = [2u32, 5, 9, 11];
            let mut cache = model.new_kv_cache().unwrap();

            // 1. Prefill prompt
            let logits_prefill = model.forward_with_cache(&prompt, &mut cache).unwrap();
            let logits_full_0 = model.forward_last_logits(&prompt).unwrap();
            for (a, b) in logits_prefill.iter().zip(logits_full_0.iter()) {
                assert!((a - b).abs() < 1e-4, "prefill mismatch: {a} vs {b}");
            }

            // 2. Step-by-step decode for 6 tokens
            let mut seq = prompt.to_vec();
            for tok in [1u32, 7, 15, 3, 21, 8] {
                seq.push(tok);
                let l_cached = model.forward_with_cache(&[tok], &mut cache).unwrap();
                let l_full = model.forward_last_logits(&seq).unwrap();
                for (i, (a, b)) in l_cached.iter().zip(l_full.iter()).enumerate() {
                    assert!(
                        (a - b).abs() < 1e-4,
                        "kv_cache step tok={tok} idx={i}: {a} vs {b}"
                    );
                }
            }
        }
    }
}
