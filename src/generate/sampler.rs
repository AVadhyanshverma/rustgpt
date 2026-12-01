use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::error::Result;
use crate::model::Model;
use crate::tokenizer::BpeTokenizer;

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub stop_on_eot: bool,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: 200,
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            repetition_penalty: 1.05,
            stop_on_eot: true,
            seed: 42,
        }
    }
}

pub fn sample_next_token<R: Rng>(
    logits: &[f32],
    history: &[u32],
    params: &SamplingParams,
    rng: &mut R,
) -> u32 {
    if params.temperature <= 0.0 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
    }

    let mut scaled: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v / params.temperature))
        .collect();

    if params.repetition_penalty > 1.0 {
        for &tok in history.iter().rev().take(64) {
            let idx = tok as usize;
            if idx < scaled.len() {
                if scaled[idx].1 > 0.0 {
                    scaled[idx].1 /= params.repetition_penalty;
                } else {
                    scaled[idx].1 *= params.repetition_penalty;
                }
            }
        }
    }

    scaled.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    if params.top_k > 0 && params.top_k < scaled.len() {
        scaled.truncate(params.top_k);
    }

    let max_logit = scaled[0].1;
    let mut probs: Vec<(usize, f32)> = scaled
        .into_iter()
        .map(|(id, l)| (id, (l - max_logit).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
    for (_, p) in &mut probs {
        *p /= sum;
    }

    if params.top_p > 0.0 && params.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut cutoff = probs.len();
        for (i, (_, p)) in probs.iter().enumerate() {
            cum += *p;
            if cum >= params.top_p {
                cutoff = i + 1;
                break;
            }
        }
        probs.truncate(cutoff.max(1));
        let renorm: f32 = probs.iter().map(|(_, p)| *p).sum();
        for (_, p) in &mut probs {
            *p /= renorm;
        }
    }

    let r: f32 = rng.random();
    let mut acc = 0.0f32;
    for &(id, p) in &probs {
        acc += p;
        if r <= acc {
            return id as u32;
        }
    }
    probs.last().map(|&(id, _)| id as u32).unwrap_or(0)
}

/// Generates text autoregressively from `prompt` and streams valid UTF-8 chunks to `on_chunk`.
/// Uses prefill + `O(1)`-per-step `KvCache` automatically when `model` is `Model::Modern`.
pub fn generate_text<F>(
    model: &Model,
    tokenizer: &BpeTokenizer,
    prompt: &str,
    params: &SamplingParams,
    mut on_chunk: F,
) -> Result<Vec<u32>>
where
    F: FnMut(&str),
{
    let mut tokens = tokenizer.encode(prompt);
    if tokens.is_empty() {
        tokens.push(tokenizer.eot_id());
    }

    let mut rng = ChaCha8Rng::seed_from_u64(params.seed);
    let mut generated = Vec::with_capacity(params.max_tokens);
    let mut byte_buf: Vec<u8> = Vec::new();
    let block_size = model.config().block_size;

    let mut kv_cache = match model {
        Model::Modern(m) => Some(m.new_kv_cache()?),
        Model::Gpt2(_) => None,
    };

    for step in 0..params.max_tokens {
        let logits = match (model, kv_cache.as_mut()) {
            (Model::Modern(m), Some(cache)) => {
                if step == 0 {
                    let start = tokens.len().saturating_sub(block_size);
                    m.forward_with_cache(&tokens[start..], cache)?
                } else if cache.len() >= block_size {
                    // Sliding window refresh if generation exceeds block_size
                    cache.reset();
                    let start = tokens.len().saturating_sub(block_size - 1);
                    m.forward_with_cache(&tokens[start..], cache)?
                } else {
                    let last = *tokens.last().unwrap();
                    m.forward_with_cache(&[last], cache)?
                }
            }
            _ => {
                let start = tokens.len().saturating_sub(block_size);
                model.forward_last_logits(&tokens[start..])?
            }
        };

        let next = sample_next_token(&logits, &tokens, params, &mut rng);

        if params.stop_on_eot && next == tokenizer.eot_id() {
            break;
        }
        tokens.push(next);
        generated.push(next);

        byte_buf.extend_from_slice(tokenizer.token_bytes(next));
        if let Ok(s) = std::str::from_utf8(&byte_buf) {
            on_chunk(s);
            byte_buf.clear();
        }
    }

    if !byte_buf.is_empty() {
        let s = String::from_utf8_lossy(&byte_buf);
        on_chunk(&s);
    }

    Ok(generated)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_greedy_and_top_k_sampling() {
        let logits = [0.1, 5.0, 0.2, -1.0];
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let greedy = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };
        assert_eq!(sample_next_token(&logits, &[], &greedy, &mut rng), 1);

        let top1 = SamplingParams {
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
            repetition_penalty: 1.0,
            ..Default::default()
        };
        assert_eq!(sample_next_token(&logits, &[], &top1, &mut rng), 1);
    }
}
