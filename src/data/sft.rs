use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use rand::Rng;
use serde::Deserialize;

use crate::error::{Error, Result};
use crate::tokenizer::BpeTokenizer;

pub const IGNORE_INDEX: u32 = u32::MAX;

#[derive(Debug, Deserialize)]
struct SftRawRecord {
    prompt: Option<String>,
    response: Option<String>,
    instruction: Option<String>,
    input: Option<String>,
    output: Option<String>,
}

#[derive(Debug, Clone)]
pub struct SftExample {
    pub tokens: Vec<u32>,
    /// Index of first response token (targets before `answer_start` are masked to `IGNORE_INDEX`)
    pub answer_start: usize,
}

pub struct SftDataset {
    pub examples: Vec<SftExample>,
    pub pad_id: u32,
}

impl SftDataset {
    pub fn load_jsonl(path: &Path, tok: &BpeTokenizer, block_size: usize) -> Result<Self> {
        let f = File::open(path)?;
        let mut examples = Vec::new();
        let pad_id = tok.eot_id();

        for line in BufReader::new(f).lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let rec: SftRawRecord = serde_json::from_str(&line)?;
            let (prompt_text, resp_text) = match (rec.prompt, rec.response) {
                (Some(p), Some(r)) => (p, r),
                _ => {
                    let instr = rec
                        .instruction
                        .ok_or_else(|| Error::Data("SFT record missing prompt/instruction".into()))?;
                    let inp = rec.input.unwrap_or_default();
                    let out = rec
                        .output
                        .ok_or_else(|| Error::Data("SFT record missing response/output".into()))?;
                    let p = if inp.trim().is_empty() {
                        instr
                    } else {
                        format!("{instr}\n{inp}")
                    };
                    (p, out)
                }
            };

            let prompt_fmt = format!("<|user|>\n{prompt_text}\n<|assistant|>\n");
            let mut prompt_ids = tok.encode(&prompt_fmt);
            let mut resp_ids = tok.encode(&resp_text);
            resp_ids.push(tok.eot_id());

            let max_total = block_size + 1;
            if prompt_ids.len() >= max_total {
                continue;
            }
            if prompt_ids.len() + resp_ids.len() > max_total {
                resp_ids.truncate(max_total - prompt_ids.len());
            }
            if resp_ids.is_empty() {
                continue;
            }
            let answer_start = prompt_ids.len();
            prompt_ids.extend_from_slice(&resp_ids);
            examples.push(SftExample {
                tokens: prompt_ids,
                answer_start,
            });
        }

        if examples.is_empty() {
            return Err(Error::Data(format!(
                "no valid SFT examples in {}",
                path.display()
            )));
        }

        Ok(Self { examples, pad_id })
    }

    /// Samples `[batch_size, block_size]` inputs and targets with `IGNORE_INDEX` on prompt & pad positions.
    /// Returns `(inputs, targets, active_target_count)`.
    pub fn sample_batch<R: Rng>(
        &self,
        batch_size: usize,
        block_size: usize,
        rng: &mut R,
    ) -> (Vec<u32>, Vec<u32>, usize) {
        let mut x = vec![self.pad_id; batch_size * block_size];
        let mut y = vec![IGNORE_INDEX; batch_size * block_size];
        let mut active = 0usize;

        for b in 0..batch_size {
            let ex = &self.examples[rng.random_range(0..self.examples.len())];
            let valid_len = (ex.tokens.len() - 1).min(block_size);
            let base = b * block_size;
            for t in 0..valid_len {
                x[base + t] = ex.tokens[t];
                let tgt_pos = t + 1;
                if tgt_pos >= ex.answer_start {
                    y[base + t] = ex.tokens[tgt_pos];
                    active += 1;
                }
            }
        }
        (x, y, active)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn test_sft_dataset_masks_prompt_and_pads() {
        let corpus = "<|user|>\nSummarize: hello world\n<|assistant|>\nHello!\n".repeat(10);
        let tok = BpeTokenizer::train(&corpus, 320).unwrap();
        let tmp = std::env::temp_dir().join("rust_gpt_test_sft.jsonl");
        let line = serde_json::json!({"prompt": "Summarize: hello world", "response": "Hello!"});
        std::fs::write(&tmp, format!("{line}\n")).unwrap();

        let ds = SftDataset::load_jsonl(&tmp, &tok, 32).unwrap();
        let _ = std::fs::remove_file(&tmp);

        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let (x, y, active) = ds.sample_batch(2, 32, &mut rng);
        assert_eq!(x.len(), 64);
        assert_eq!(y.len(), 64);
        assert!(active > 0 && active < 64);
        // First position (predicting token 1 inside prompt) MUST be masked
        assert_eq!(y[0], IGNORE_INDEX);
        assert_eq!(y[32], IGNORE_INDEX);
    }
}
