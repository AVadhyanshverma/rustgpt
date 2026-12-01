use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::Arc;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;

use crate::autograd::ops;
use crate::data::ShardDataset;
use crate::error::{Error, Result};
use crate::model::Model;
use crate::tokenizer::BpeTokenizer;

#[derive(Debug, Clone)]
pub struct BpbMetrics {
    pub val_loss_nats: f32,
    pub val_bpb: f32,
    pub bytes_per_token: f64,
}

/// Evaluates validation loss (nats/token) and tokenizer-agnostic Bits-Per-Byte (BPB).
pub fn eval_bpb(
    model: &Model,
    val_ds: &ShardDataset,
    tok: &BpeTokenizer,
    batch_size: usize,
    eval_batches: usize,
    seed: u64,
) -> Result<BpbMetrics> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xDEAD_BEEF);
    let mut total_loss_nats = 0.0f64;
    let mut total_bytes = 0usize;
    let mut total_tokens = 0usize;
    let t = model.config().block_size;

    for _ in 0..eval_batches {
        let (x_host, y_host) = val_ds.sample_batch(batch_size, t, &mut rng)?;
        for &id in &y_host {
            if !tok.is_special(id) {
                total_bytes += tok.token_bytes(id).len();
            }
        }
        total_tokens += y_host.len();
        let x_dev = Arc::new(model.backend().from_u32(&x_host)?);
        let y_dev = model.backend().from_u32(&y_host)?;
        let logits = model.forward(None, &x_dev, batch_size, t, 0)?;
        let (loss, _) = ops::cross_entropy_loss(&logits, &y_dev, false, 1.0)?;
        total_loss_nats += (loss as f64) * (y_host.len() as f64);
    }

    let mean_nats = total_loss_nats / (total_tokens.max(1) as f64);
    let bytes_per_tok = (total_bytes as f64) / (total_tokens.max(1) as f64);
    let bpb = total_loss_nats / (std::f64::consts::LN_2 * (total_bytes.max(1) as f64));
    Ok(BpbMetrics {
        val_loss_nats: mean_nats as f32,
        val_bpb: bpb as f32,
        bytes_per_token: bytes_per_tok,
    })
}

#[derive(Debug, Deserialize)]
pub struct MultipleChoiceItem {
    pub context: String,
    pub choices: Vec<String>,
    pub label: usize,
}

#[derive(Debug, Clone)]
pub struct McEvalResult {
    pub total: usize,
    pub correct: usize,
    pub accuracy: f64,
}

/// Evaluates multiple-choice / minimal-pair JSONL benchmarks via length-normalized log-likelihood.
pub fn eval_multiple_choice(
    model: &Model,
    tok: &BpeTokenizer,
    jsonl_path: &Path,
) -> Result<McEvalResult> {
    let f = File::open(jsonl_path)?;
    let mut total = 0usize;
    let mut correct = 0usize;
    let block_size = model.config().block_size;

    for line in BufReader::new(f).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let item: MultipleChoiceItem = serde_json::from_str(&line)?;
        if item.choices.is_empty() || item.label >= item.choices.len() {
            return Err(Error::Data("invalid multiple-choice item".into()));
        }

        let ctx_ids = tok.encode(&item.context);
        let mut best_idx = 0usize;
        let mut best_score = f64::NEG_INFINITY;

        for (ci, choice) in item.choices.iter().enumerate() {
            let choice_ids = tok.encode(choice);
            if choice_ids.is_empty() {
                continue;
            }
            let mut full = ctx_ids.clone();
            full.extend_from_slice(&choice_ids);
            if full.len() > block_size {
                let trim = full.len() - block_size;
                full.drain(0..trim);
            }
            let t = full.len();
            let x_dev = Arc::new(model.backend().from_u32(&full)?);
            let logits = model.forward(None, &x_dev, 1, t, 0)?.to_vec()?;
            let v = model.config().vocab_size;

            // Score only the `choice_ids` positions
            let start_pos = t.saturating_sub(choice_ids.len());
            let mut sum_ll = 0.0f64;
            let mut count = 0usize;
            for pos in start_pos.max(1)..t {
                let row = &logits[(pos - 1) * v..pos * v];
                let tgt = full[pos] as usize;
                let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lse = max_l as f64
                    + row
                        .iter()
                        .map(|&z| ((z - max_l) as f64).exp())
                        .sum::<f64>()
                        .ln();
                sum_ll += (row[tgt] as f64) - lse;
                count += 1;
            }
            let norm_score = sum_ll / (count.max(1) as f64);
            if norm_score > best_score {
                best_score = norm_score;
                best_idx = ci;
            }
        }

        total += 1;
        if best_idx == item.label {
            correct += 1;
        }
    }

    Ok(McEvalResult {
        total,
        correct,
        accuracy: if total == 0 {
            0.0
        } else {
            correct as f64 / total as f64
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Backend;
    use crate::model::{ArchKind, ModelConfig};

    #[test]
    fn test_eval_bpb_and_multiple_choice() {
        let be = Backend::cpu();
        let corpus = "The quick brown fox jumps over the lazy dog.\n".repeat(20);
        let tok = BpeTokenizer::train(&corpus, 320).unwrap();
        let cfg = ModelConfig {
            arch: ArchKind::Modern,
            vocab_size: 320,
            block_size: 32,
            n_layer: 2,
            n_head: 2,
            n_kv_head: Some(1),
            n_embd: 16,
            d_ff: Some(32),
            rope_theta: 10000.0,
            dropout: 0.0,
            tie_weights: true,
            checkpoint_activations: false,
        };
        let model = Model::new(&be, cfg, 7).unwrap();

        let tmp = std::env::temp_dir().join("rust_gpt_test_mc.jsonl");
        let items = format!(
            "{}\n{}\n",
            serde_json::json!({"context": "The quick", "choices": [" brown fox", " purple car"], "label": 0}),
            serde_json::json!({"context": "jumps over", "choices": [" the lazy dog", " a moon"], "label": 0}),
        );
        std::fs::write(&tmp, items).unwrap();
        let res = eval_multiple_choice(&model, &tok, &tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(res.total, 2);
        assert!(res.accuracy >= 0.0 && res.accuracy <= 1.0);
    }
}
