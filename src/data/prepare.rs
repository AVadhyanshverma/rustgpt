use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use crate::data::loader::write_shard;
use crate::error::{Error, Result};
use crate::tokenizer::bpe::EOT_TOKEN;
use crate::tokenizer::BpeTokenizer;

pub const TINY_SHAKESPEARE_URL: &str =
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt";

#[derive(Debug, Clone)]
pub struct PrepareStats {
    pub raw_bytes: usize,
    pub vocab_size: usize,
    pub total_tokens: usize,
    pub train_tokens: usize,
    pub val_tokens: usize,
    pub chars_per_token: f64,
}

/// Downloads TinyShakespeare if not already present, trains a custom English BPE tokenizer,
/// and writes `tokenizer.json`, `train.bin`, and `val.bin` into `out_dir`.
pub fn prepare_shakespeare(
    out_dir: &Path,
    vocab_size: usize,
    val_ratio: f64,
) -> Result<PrepareStats> {
    fs::create_dir_all(out_dir)?;
    let input_path = out_dir.join("input.txt");

    if !input_path.exists() {
        let body = ureq::get(TINY_SHAKESPEARE_URL)
            .call()
            .map_err(|e| Error::Data(format!("failed to download TinyShakespeare: {e}")))?
            .into_body()
            .read_to_string()
            .map_err(|e| Error::Data(format!("failed to read TinyShakespeare body: {e}")))?;
        fs::write(&input_path, &body)?;
    }

    prepare_corpus(&input_path, out_dir, vocab_size, None, val_ratio)
}

/// Prepares any text/code/Wikipedia corpus (single file or directory) into `train.bin` / `val.bin`.
pub fn prepare_corpus(
    input: &Path,
    out_dir: &Path,
    vocab_size: usize,
    json_field: Option<&str>,
    val_ratio: f64,
) -> Result<PrepareStats> {
    if !(0.01..0.5).contains(&val_ratio) {
        return Err(Error::Config(format!(
            "val_ratio must be in (0.01, 0.5), got {val_ratio}"
        )));
    }
    fs::create_dir_all(out_dir)?;

    let mut files = Vec::new();
    collect_files(input, &mut files)?;
    files.sort();

    if files.is_empty() {
        return Err(Error::Data(format!(
            "no supported text/code files found at {}",
            input.display()
        )));
    }

    let mut docs: Vec<String> = Vec::new();
    let mut raw_bytes = 0usize;

    for path in &files {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_lowercase();
        if ext == "jsonl" {
            let field = json_field.unwrap_or("text");
            let f = File::open(path)?;
            for line in BufReader::new(f).lines() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let val: serde_json::Value = serde_json::from_str(&line)?;
                if let Some(txt) = val.get(field).and_then(|v| v.as_str()) {
                    if !txt.is_empty() {
                        raw_bytes += txt.len();
                        docs.push(txt.to_string());
                    }
                }
            }
        } else {
            let txt = fs::read_to_string(path)?;
            if !txt.is_empty() {
                raw_bytes += txt.len();
                docs.push(txt);
            }
        }
    }

    if docs.is_empty() {
        return Err(Error::Data("loaded corpus is empty".into()));
    }

    // Cap tokenizer training sample to ~25 MB for fast BPE training on massive corpora
    let bpe_sample = build_bpe_sample(&docs, 25 * 1024 * 1024);
    let tok_path = out_dir.join("tokenizer.json");
    let tokenizer = BpeTokenizer::train(&bpe_sample, vocab_size)?;
    tokenizer.save(&tok_path)?;

    // Encode full corpus with `<|endoftext|>` separating documents
    let mut all_tokens = Vec::with_capacity(raw_bytes / 3);
    for (i, doc) in docs.iter().enumerate() {
        let mut encoded = tokenizer.encode_large(doc);
        all_tokens.append(&mut encoded);
        if i + 1 < docs.len() || docs.len() == 1 {
            all_tokens.push(tokenizer.eot_id());
        }
    }

    let total_tokens = all_tokens.len();
    if total_tokens < 100 {
        return Err(Error::Data(format!(
            "corpus produced only {total_tokens} tokens; need at least 100"
        )));
    }

    let split_idx = ((total_tokens as f64) * (1.0 - val_ratio)).round() as usize;
    let split_idx = split_idx.clamp(1, total_tokens - 1);
    let (train_slice, val_slice) = all_tokens.split_at(split_idx);

    write_shard(&out_dir.join("train.bin"), train_slice)?;
    write_shard(&out_dir.join("val.bin"), val_slice)?;

    Ok(PrepareStats {
        raw_bytes,
        vocab_size: tokenizer.vocab_size(),
        total_tokens,
        train_tokens: train_slice.len(),
        val_tokens: val_slice.len(),
        chars_per_token: raw_bytes as f64 / total_tokens as f64,
    })
}

fn build_bpe_sample(docs: &[String], max_bytes: usize) -> String {
    let mut sample = String::new();
    for doc in docs {
        if sample.len() >= max_bytes {
            break;
        }
        let remain = max_bytes - sample.len();
        if doc.len() <= remain {
            sample.push_str(doc);
            sample.push_str(EOT_TOKEN);
        } else {
            // Find valid UTF-8 boundary
            let mut end = remain;
            while end > 0 && !doc.is_char_boundary(end) {
                end -= 1;
            }
            sample.push_str(&doc[..end]);
            break;
        }
    }
    sample
}

fn collect_files(path: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if path.is_file() {
        out.push(path.to_path_buf());
        return Ok(());
    }
    if path.is_dir() {
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            let p = entry.path();
            if p.is_dir() {
                collect_files(&p, out)?;
            } else if is_supported_ext(&p) {
                out.push(p);
            }
        }
        return Ok(());
    }
    Err(Error::Data(format!(
        "input path does not exist: {}",
        path.display()
    )))
}

fn is_supported_ext(p: &Path) -> bool {
    let Some(ext) = p.extension().and_then(|s| s.to_str()) else {
        return false;
    };
    matches!(
        ext.to_lowercase().as_str(),
        "txt"
            | "md"
            | "jsonl"
            | "rs"
            | "py"
            | "c"
            | "h"
            | "cpp"
            | "hpp"
            | "js"
            | "ts"
            | "go"
            | "java"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::ShardDataset;

    #[test]
    fn test_prepare_corpus_txt_and_jsonl() {
        let base = std::env::temp_dir().join("rust_gpt_test_prepare");
        let _ = fs::remove_dir_all(&base);
        let raw_dir = base.join("raw");
        let out_dir = base.join("out");
        fs::create_dir_all(&raw_dir).unwrap();

        let shakespeare = "ROMEO:\nO Romeo, wherefore art thou Romeo?\n".repeat(40);
        fs::write(raw_dir.join("play.txt"), &shakespeare).unwrap();
        let jsonl = format!(
            "{}\n{}\n",
            serde_json::json!({"text": "Wikipedia article on Rust programming language. ".repeat(15)}),
            serde_json::json!({"text": "fn main() { println!(\"hello\"); }\n".repeat(15)})
        );
        fs::write(raw_dir.join("wiki.jsonl"), jsonl).unwrap();

        let stats = prepare_corpus(&raw_dir, &out_dir, 400, Some("text"), 0.1).unwrap();
        assert!(stats.total_tokens >= 100);
        assert_eq!(stats.train_tokens + stats.val_tokens, stats.total_tokens);
        assert!(out_dir.join("tokenizer.json").exists());

        let train_ds = ShardDataset::open(&out_dir.join("train.bin")).unwrap();
        let val_ds = ShardDataset::open(&out_dir.join("val.bin")).unwrap();
        assert_eq!(train_ds.len(), stats.train_tokens);
        assert_eq!(val_ds.len(), stats.val_tokens);

        let _ = fs::remove_dir_all(&base);
    }
}
