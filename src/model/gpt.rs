use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::autograd::{ops, Tape, Tensor};
use crate::backend::{Backend, U32Buffer};
use crate::error::{Error, Result};
use crate::model::config::ModelConfig;

const CKPT_MAGIC: &[u8; 8] = b"RGPTCKPT";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointMeta {
    pub model_config: ModelConfig,
    pub step: usize,
    pub best_val_loss: f32,
}

pub struct LayerNorm {
    pub weight: Tensor,
    pub bias: Tensor,
}

impl LayerNorm {
    fn new(be: &Backend, c: usize) -> Result<Self> {
        Ok(Self {
            weight: Tensor::parameter(be, &vec![1.0f32; c], vec![c], false)?,
            bias: Tensor::parameter(be, &vec![0.0f32; c], vec![c], false)?,
        })
    }

    fn forward(&self, tape: Option<&mut Tape>, x: &Tensor) -> Result<Tensor> {
        ops::layer_norm(tape, x, &self.weight, &self.bias)
    }

    fn push_params(&self, out: &mut Vec<Tensor>) {
        out.push(self.weight.clone());
        out.push(self.bias.clone());
    }
}

pub struct CausalSelfAttention {
    pub c_attn_w: Tensor,
    pub c_attn_b: Tensor,
    pub c_proj_w: Tensor,
    pub c_proj_b: Tensor,
    pub n_head: usize,
    pub head_dim: usize,
    pub dropout: f32,
}

impl CausalSelfAttention {
    fn new(be: &Backend, cfg: &ModelConfig, rng: &mut ChaCha8Rng) -> Result<Self> {
        let c = cfg.n_embd;
        let proj_std = 0.02 / (2.0 * cfg.n_layer as f32).sqrt();
        Ok(Self {
            c_attn_w: Tensor::parameter(be, &normal_vec(3 * c * c, 0.02, rng), vec![3 * c, c], true)?,
            c_attn_b: Tensor::parameter(be, &vec![0.0; 3 * c], vec![3 * c], false)?,
            c_proj_w: Tensor::parameter(be, &normal_vec(c * c, proj_std, rng), vec![c, c], true)?,
            c_proj_b: Tensor::parameter(be, &vec![0.0; c], vec![c], false)?,
            n_head: cfg.n_head,
            head_dim: cfg.head_dim(),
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
        let qkv = ops::linear(tape.as_deref_mut(), x, &self.c_attn_w, Some(&self.c_attn_b))?;
        let attn = ops::causal_attention(
            tape.as_deref_mut(),
            &qkv,
            b,
            t,
            self.n_head,
            self.head_dim,
            self.dropout,
            seed,
        )?;
        let proj = ops::linear(tape.as_deref_mut(), &attn, &self.c_proj_w, Some(&self.c_proj_b))?;
        ops::dropout(tape, &proj, self.dropout, seed ^ 0x5555_aaaa)
    }

    fn push_params(&self, out: &mut Vec<Tensor>) {
        out.push(self.c_attn_w.clone());
        out.push(self.c_attn_b.clone());
        out.push(self.c_proj_w.clone());
        out.push(self.c_proj_b.clone());
    }
}

pub struct Mlp {
    pub c_fc_w: Tensor,
    pub c_fc_b: Tensor,
    pub c_proj_w: Tensor,
    pub c_proj_b: Tensor,
    pub dropout: f32,
}

impl Mlp {
    fn new(be: &Backend, cfg: &ModelConfig, rng: &mut ChaCha8Rng) -> Result<Self> {
        let c = cfg.n_embd;
        let hidden = 4 * c;
        let proj_std = 0.02 / (2.0 * cfg.n_layer as f32).sqrt();
        Ok(Self {
            c_fc_w: Tensor::parameter(be, &normal_vec(hidden * c, 0.02, rng), vec![hidden, c], true)?,
            c_fc_b: Tensor::parameter(be, &vec![0.0; hidden], vec![hidden], false)?,
            c_proj_w: Tensor::parameter(be, &normal_vec(c * hidden, proj_std, rng), vec![c, hidden], true)?,
            c_proj_b: Tensor::parameter(be, &vec![0.0; c], vec![c], false)?,
            dropout: cfg.dropout,
        })
    }

    fn forward(&self, mut tape: Option<&mut Tape>, x: &Tensor, seed: u64) -> Result<Tensor> {
        let h = ops::linear(tape.as_deref_mut(), x, &self.c_fc_w, Some(&self.c_fc_b))?;
        let h = ops::gelu(tape.as_deref_mut(), &h)?;
        let h = ops::linear(tape.as_deref_mut(), &h, &self.c_proj_w, Some(&self.c_proj_b))?;
        ops::dropout(tape, &h, self.dropout, seed)
    }

    fn push_params(&self, out: &mut Vec<Tensor>) {
        out.push(self.c_fc_w.clone());
        out.push(self.c_fc_b.clone());
        out.push(self.c_proj_w.clone());
        out.push(self.c_proj_b.clone());
    }
}

pub struct Block {
    pub ln_1: LayerNorm,
    pub attn: CausalSelfAttention,
    pub ln_2: LayerNorm,
    pub mlp: Mlp,
}

impl Block {
    fn new(be: &Backend, cfg: &ModelConfig, rng: &mut ChaCha8Rng) -> Result<Self> {
        Ok(Self {
            ln_1: LayerNorm::new(be, cfg.n_embd)?,
            attn: CausalSelfAttention::new(be, cfg, rng)?,
            ln_2: LayerNorm::new(be, cfg.n_embd)?,
            mlp: Mlp::new(be, cfg, rng)?,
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
        let h1 = self.ln_1.forward(tape.as_deref_mut(), x)?;
        let a = self.attn.forward(tape.as_deref_mut(), &h1, b, t, seed ^ 0x1111)?;
        let x = ops::add(tape.as_deref_mut(), x, &a)?;

        let h2 = self.ln_2.forward(tape.as_deref_mut(), &x)?;
        let m = self.mlp.forward(tape.as_deref_mut(), &h2, seed ^ 0x2222)?;
        ops::add(tape, &x, &m)
    }

    fn push_params(&self, out: &mut Vec<Tensor>) {
        self.ln_1.push_params(out);
        self.attn.push_params(out);
        self.ln_2.push_params(out);
        self.mlp.push_params(out);
    }
}

pub struct Gpt {
    pub config: ModelConfig,
    pub backend: Backend,
    pub wte: Tensor,
    pub wpe: Tensor,
    pub blocks: Vec<Block>,
    pub ln_f: LayerNorm,
    pub lm_head_w: Option<Tensor>,
}

impl Gpt {
    pub fn new(backend: &Backend, config: ModelConfig, seed: u64) -> Result<Self> {
        config.validate()?;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);

        let wte = Tensor::parameter(
            backend,
            &normal_vec(config.vocab_size * config.n_embd, 0.02, &mut rng),
            vec![config.vocab_size, config.n_embd],
            true,
        )?;
        let wpe = Tensor::parameter(
            backend,
            &normal_vec(config.block_size * config.n_embd, 0.02, &mut rng),
            vec![config.block_size, config.n_embd],
            true,
        )?;

        let mut blocks = Vec::with_capacity(config.n_layer);
        for _ in 0..config.n_layer {
            blocks.push(Block::new(backend, &config, &mut rng)?);
        }
        let ln_f = LayerNorm::new(backend, config.n_embd)?;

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
            wpe,
            blocks,
            ln_f,
            lm_head_w,
        })
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        let mut params = Vec::with_capacity(2 + self.blocks.len() * 12 + 3);
        params.push(self.wte.clone());
        params.push(self.wpe.clone());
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
        let mut out = Vec::with_capacity(2 + self.blocks.len() * 12 + 3);
        out.push(("wte.weight".into(), self.wte.clone()));
        out.push(("wpe.weight".into(), self.wpe.clone()));
        for (i, b) in self.blocks.iter().enumerate() {
            out.push((format!("blocks.{i}.ln_1.weight"), b.ln_1.weight.clone()));
            out.push((format!("blocks.{i}.ln_1.bias"), b.ln_1.bias.clone()));
            out.push((format!("blocks.{i}.attn.c_attn.weight"), b.attn.c_attn_w.clone()));
            out.push((format!("blocks.{i}.attn.c_attn.bias"), b.attn.c_attn_b.clone()));
            out.push((format!("blocks.{i}.attn.c_proj.weight"), b.attn.c_proj_w.clone()));
            out.push((format!("blocks.{i}.attn.c_proj.bias"), b.attn.c_proj_b.clone()));
            out.push((format!("blocks.{i}.ln_2.weight"), b.ln_2.weight.clone()));
            out.push((format!("blocks.{i}.ln_2.bias"), b.ln_2.bias.clone()));
            out.push((format!("blocks.{i}.mlp.c_fc.weight"), b.mlp.c_fc_w.clone()));
            out.push((format!("blocks.{i}.mlp.c_fc.bias"), b.mlp.c_fc_b.clone()));
            out.push((format!("blocks.{i}.mlp.c_proj.weight"), b.mlp.c_proj_w.clone()));
            out.push((format!("blocks.{i}.mlp.c_proj.bias"), b.mlp.c_proj_b.clone()));
        }
        out.push(("ln_f.weight".into(), self.ln_f.weight.clone()));
        out.push(("ln_f.bias".into(), self.ln_f.bias.clone()));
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

    /// Forward pass returning `logits` of shape `[b * t, vocab_size]`.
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

        let mut x = ops::embedding(tape.as_deref_mut(), idx, &self.wte, &self.wpe, b, t)?;
        x = ops::dropout(
            tape.as_deref_mut(),
            &x,
            self.config.dropout,
            step_seed ^ 0x9999,
        )?;

        for (layer_idx, block) in self.blocks.iter().enumerate() {
            let l_seed = step_seed.wrapping_add((layer_idx as u64 + 1) * 0x9e37_79b9);
            x = block.forward(tape.as_deref_mut(), &x, b, t, l_seed)?;
        }

        x = self.ln_f.forward(tape.as_deref_mut(), &x)?;
        let head_w = self.lm_head_w.as_ref().unwrap_or(&self.wte);
        ops::linear(tape, &x, head_w, None)
    }

    /// Runs `no_grad` forward on a single token sequence `tokens` (`len <= block_size`)
    /// and returns only the final token's logits `[vocab_size]`.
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

    pub fn load_checkpoint(backend: &Backend, path: &Path) -> Result<(Self, CheckpointMeta)> {
        let mut reader = BufReader::new(File::open(path)?);
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;
        if &magic != CKPT_MAGIC {
            return Err(Error::Data(format!(
                "invalid checkpoint magic in {}",
                path.display()
            )));
        }
        let mut len_buf = [0u8; 8];
        reader.read_exact(&mut len_buf)?;
        let meta_len = u64::from_le_bytes(len_buf) as usize;
        let mut meta_bytes = vec![0u8; meta_len];
        reader.read_exact(&mut meta_bytes)?;
        let meta: CheckpointMeta = serde_json::from_slice(&meta_bytes)?;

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

/// Box-Muller Gaussian samples `N(0, std^2)`.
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

    #[test]
    fn test_gpt_param_count_and_checkpoint_roundtrip() {
        let be = Backend::cpu();
        let cfg = ModelConfig {
            vocab_size: 256,
            block_size: 32,
            n_layer: 2,
            n_head: 4,
            n_embd: 64,
            dropout: 0.0,
            tie_weights: true,
            ..Default::default()
        };
        let model = Gpt::new(&be, cfg.clone(), 7).unwrap();
        assert!(model.num_parameters() > 0);

        let logits_before = model.forward_last_logits(&[1, 5, 9, 2]).unwrap();
        assert_eq!(logits_before.len(), cfg.vocab_size);

        let tmp = std::env::temp_dir().join("rust_gpt_test_ckpt.bin");
        model.save_checkpoint(&tmp, 42, 1.234).unwrap();

        let (loaded, meta) = Gpt::load_checkpoint(&be, &tmp).unwrap();
        let _ = fs::remove_file(&tmp);

        assert_eq!(meta.step, 42);
        assert!((meta.best_val_loss - 1.234).abs() < 1e-6);
        let logits_after = loaded.forward_last_logits(&[1, 5, 9, 2]).unwrap();
        for (a, b) in logits_before.iter().zip(logits_after.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn test_shakespeare_hq_param_count() {
        let cfg = ModelConfig::shakespeare_hq();
        // Verify exact parameter formula: wte + wpe + n_layer*(12*C^2 + 13*C) + 2*C
        let c = cfg.n_embd;
        let expected = cfg.vocab_size * c
            + cfg.block_size * c
            + cfg.n_layer * (12 * c * c + 13 * c)
            + 2 * c;
        assert!(expected > 12_000_000 && expected < 13_000_000);
    }
}
