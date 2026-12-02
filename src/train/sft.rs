use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use indicatif::{ProgressBar, ProgressStyle};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::autograd::{ops, Tape};
use crate::backend::{Backend, DeviceKind};
use crate::data::SftDataset;
use crate::error::Result;
use crate::model::Model;
use crate::tokenizer::BpeTokenizer;
use crate::train::optimizer::{schedule_lr, AdamW, MuonHybrid, Optimizer};

pub struct SftConfig<'a> {
    pub checkpoint: &'a Path,
    pub tokenizer: &'a Path,
    pub sft_jsonl: &'a Path,
    pub out_dir: &'a Path,
    pub device: DeviceKind,
    pub optimizer: &'a str,
    pub lr_schedule: &'a str,
    pub batch_size: usize,
    pub grad_accum_steps: usize,
    pub max_steps: usize,
    pub learning_rate: f32,
    pub min_lr: f32,
    pub warmup_steps: usize,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub seed: u64,
}

pub fn run_sft(cfg: &SftConfig<'_>) -> Result<()> {
    std::fs::create_dir_all(cfg.out_dir)?;
    let backend = Backend::new(cfg.device)?;
    let (model, meta) = Model::load_checkpoint(&backend, cfg.checkpoint)?;
    let tok = BpeTokenizer::load(cfg.tokenizer)?;
    let sft_ds = SftDataset::load_jsonl(cfg.sft_jsonl, &tok, model.config().block_size)?;

    println!(
        "Loaded base checkpoint (step {}, {:?}) on {} | {} SFT examples",
        meta.step,
        model.config().arch,
        backend.device_name(),
        sft_ds.examples.len()
    );

    let params = model.parameters();
    let mut opt = if cfg.optimizer.eq_ignore_ascii_case("muon") {
        let mut excluded = Vec::new();
        match &model {
            Model::Gpt2(m) => {
                excluded.push(m.wte.id());
                excluded.push(m.wpe.id());
            }
            Model::Modern(m) => excluded.push(m.wte.id()),
        }
        Optimizer::Muon(MuonHybrid::new(
            &backend,
            &params,
            &excluded,
            0.9,
            0.95,
            1e-8,
            cfg.weight_decay,
        )?)
    } else {
        Optimizer::AdamW(AdamW::new(
            &backend,
            &params,
            0.9,
            0.95,
            1e-8,
            cfg.weight_decay,
        )?)
    };

    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
    let block_size = model.config().block_size;
    let pb = ProgressBar::new(cfg.max_steps as u64);
    pb.set_style(
        ProgressStyle::with_template(
            "{spinner:.green} [{elapsed_precise}] [{bar:30.magenta/blue}] {pos}/{len} ({eta}) {msg}",
        )
        .unwrap()
        .progress_chars("=> "),
    );

    let mut last_loss = 0.0f32;
    for step in 0..cfg.max_steps {
        let t0 = Instant::now();
        model.zero_grad()?;
        let mut step_loss = 0.0f32;
        let mut step_tokens = 0usize;
        let loss_scale = 1.0f32 / (cfg.grad_accum_steps as f32);

        for micro in 0..cfg.grad_accum_steps {
            let (x_host, y_host, seq_len, active) =
                sft_ds.sample_batch(cfg.batch_size, block_size, &mut rng);
            step_tokens += cfg.batch_size * seq_len;
            let x_dev = Arc::new(backend.from_u32(&x_host)?);
            let y_dev = backend.from_u32(&y_host)?;

            let mut tape = Tape::new();
            let seed = cfg.seed.wrapping_add((step as u64) * 512 + micro as u64);
            let logits = model.forward(Some(&mut tape), &x_dev, cfg.batch_size, seq_len, seed)?;
            let (loss, dl) = ops::cross_entropy_masked_loss(&logits, &y_dev, active, true, loss_scale)?;
            step_loss += loss * loss_scale;
            if let Some(d_logits) = dl {
                tape.backward(&logits, d_logits)?;
            }
        }

        let lr = schedule_lr(
            cfg.lr_schedule,
            step,
            cfg.warmup_steps,
            None,
            cfg.max_steps,
            cfg.learning_rate,
            cfg.min_lr,
        );
        let gnorm = opt.step(&params, lr, cfg.grad_clip)?;
        backend.synchronize()?;
        last_loss = step_loss;

        let dt = t0.elapsed().as_secs_f64().max(1e-6);
        let tok_s = (step_tokens as f64) / dt;
        pb.set_position((step + 1) as u64);
        pb.set_message(format!(
            "sft_loss {step_loss:.4} | lr {lr:.2e} | gn {gnorm:.2} | {tok_s:.0} tok/s"
        ));
    }

    let out_path = cfg.out_dir.join("sft_final.ckpt");
    model.save_checkpoint(&out_path, meta.step + cfg.max_steps, last_loss)?;
    pb.finish_with_message(format!("Saved SFT checkpoint to {}", out_path.display()));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ArchKind, ModelConfig};

    #[test]
    fn test_sft_masked_training_reduces_loss() {
        let base = std::env::temp_dir().join("rust_gpt_sft_test");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let text = "<|user|>\nPing?\n<|assistant|>\nPong!\n".repeat(15);
        let tok = BpeTokenizer::train(&text, 320).unwrap();
        let tok_path = base.join("tokenizer.json");
        tok.save(&tok_path).unwrap();

        let be = Backend::cpu();
        let cfg = ModelConfig {
            arch: ArchKind::Modern,
            vocab_size: 320,
            block_size: 24,
            n_layer: 2,
            n_head: 2,
            n_kv_head: Some(1),
            n_embd: 16,
            d_ff: Some(32),
            rope_theta: 10000.0,
            dropout: 0.0,
            tie_weights: true,
            checkpoint_activations: true,
        };
        let model = Model::new(&be, cfg, 7).unwrap();
        let base_ckpt = base.join("base.ckpt");
        model.save_checkpoint(&base_ckpt, 0, 5.0).unwrap();

        let sft_path = base.join("sft.jsonl");
        let rec = serde_json::json!({"prompt": "Ping?", "response": "Pong!"});
        std::fs::write(&sft_path, format!("{rec}\n")).unwrap();

        run_sft(&SftConfig {
            checkpoint: &base_ckpt,
            tokenizer: &tok_path,
            sft_jsonl: &sft_path,
            out_dir: &base.join("out"),
            device: DeviceKind::Cpu,
            optimizer: "muon",
            lr_schedule: "wsd",
            batch_size: 2,
            grad_accum_steps: 1,
            max_steps: 60,
            learning_rate: 5e-3,
            min_lr: 5e-4,
            warmup_steps: 3,
            weight_decay: 0.0,
            grad_clip: 1.0,
            seed: 42,
        })
        .unwrap();

        let (_, meta) = Model::load_checkpoint(&be, &base.join("out/sft_final.ckpt")).unwrap();
        assert!(meta.best_val_loss < 1.5, "expected SFT loss < 1.5, got {}", meta.best_val_loss);
        let _ = std::fs::remove_dir_all(&base);
    }
}
