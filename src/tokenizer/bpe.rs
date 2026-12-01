use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs;
use std::path::Path;

use fancy_regex::Regex;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// English-tuned GPT-style pre-tokenization pattern:
/// - Case-insensitive English contractions ('s, 't, 're, 've, 'm, 'll, 'd)
/// - Leading space grouped with words (improves English token density)
/// - Numbers chunked in 1..3 digits (prevents rare number vocab bloat on Wikipedia/code)
/// - Punctuation/code symbols & preserved whitespace/indentation runs
pub const DEFAULT_PATTERN: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub const EOT_TOKEN: &str = "<|endoftext|>";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SerializedTokenizer {
    pattern: String,
    merges: Vec<(u32, u32, u32)>,
    special_tokens: HashMap<String, u32>,
}

#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    pattern: String,
    regex: Regex,
    /// Maps `(left_id, right_id) -> (merged_id, rank)`
    merges: HashMap<(u32, u32), (u32, usize)>,
    /// Ordered merges `(left_id, right_id, merged_id)`
    ordered_merges: Vec<(u32, u32, u32)>,
    /// Token ID -> raw UTF-8/byte sequence
    vocab: Vec<Vec<u8>>,
    special_tokens: HashMap<String, u32>,
    id_to_special: HashMap<u32, String>,
    eot_id: u32,
}

#[derive(Eq, PartialEq)]
struct PairScore {
    count: i64,
    pair: (u32, u32),
}

impl Ord for PairScore {
    fn cmp(&self, other: &Self) -> Ordering {
        self.count
            .cmp(&other.count)
            // Deterministic tie-breaker: smaller pair IDs first
            .then_with(|| other.pair.cmp(&self.pair))
    }
}

impl PartialOrd for PairScore {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl BpeTokenizer {
    /// Trains a custom English Byte-Level BPE tokenizer from scratch on `text`.
    /// `vocab_size` includes the 256 raw byte tokens and 1 `<|endoftext|>` special token.
    pub fn train(text: &str, vocab_size: usize) -> Result<Self> {
        Self::train_with_pattern(text, vocab_size, DEFAULT_PATTERN)
    }

    pub fn train_with_pattern(text: &str, vocab_size: usize, pattern: &str) -> Result<Self> {
        if vocab_size < 257 {
            return Err(Error::Tokenizer(format!(
                "vocab_size must be >= 257 (256 bytes + <|endoftext|>), got {vocab_size}"
            )));
        }
        let regex = Regex::new(pattern)
            .map_err(|e| Error::Tokenizer(format!("invalid tokenizer regex: {e}")))?;

        let target_merges = vocab_size - 257;

        // Pre-tokenize text in chunks (split on newlines for parallel regex matching)
        let lines: Vec<&str> = text.split_inclusive('\n').collect();
        let chunk_counts: HashMap<Vec<u32>, usize> = lines
            .par_iter()
            .fold(HashMap::new, |mut acc, &line| {
                if let Ok(re) = Regex::new(pattern) {
                    for m in re.find_iter(line).flatten() {
                        let bytes: Vec<u32> = m.as_str().as_bytes().iter().map(|&b| b as u32).collect();
                        if !bytes.is_empty() {
                            *acc.entry(bytes).or_insert(0) += 1;
                        }
                    }
                }
                acc
            })
            .reduce(HashMap::new, |mut a, b| {
                for (k, v) in b {
                    *a.entry(k).or_insert(0) += v;
                }
                a
            });

        let mut words: Vec<Vec<u32>> = Vec::with_capacity(chunk_counts.len());
        let mut counts: Vec<i64> = Vec::with_capacity(chunk_counts.len());
        for (w, c) in chunk_counts {
            words.push(w);
            counts.push(c as i64);
        }

        // Initial pair frequencies and inverted index (pair -> word indices)
        let mut pair_counts: HashMap<(u32, u32), i64> = HashMap::new();
        let mut pair_where: HashMap<(u32, u32), HashSet<usize>> = HashMap::new();

        for (wi, w) in words.iter().enumerate() {
            let c = counts[wi];
            for pair in w.windows(2) {
                let p = (pair[0], pair[1]);
                *pair_counts.entry(p).or_insert(0) += c;
                pair_where.entry(p).or_default().insert(wi);
            }
        }

        let mut heap: BinaryHeap<PairScore> = pair_counts
            .iter()
            .filter(|&(_, &c)| c > 0)
            .map(|(&pair, &count)| PairScore { count, pair })
            .collect();

        let mut ordered_merges = Vec::with_capacity(target_merges);
        let mut merges_map = HashMap::with_capacity(target_merges);
        let mut vocab: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();

        for step in 0..target_merges {
            let best_pair = loop {
                match heap.pop() {
                    Some(top) => {
                        let cur = pair_counts.get(&top.pair).copied().unwrap_or(0);
                        if cur == top.count && cur > 0 {
                            break Some(top.pair);
                        }
                    }
                    None => break None,
                }
            };

            let Some((p0, p1)) = best_pair else {
                break;
            };

            let new_id = (256 + step) as u32;
            let mut merged_bytes = vocab[p0 as usize].clone();
            merged_bytes.extend_from_slice(&vocab[p1 as usize]);
            vocab.push(merged_bytes);

            ordered_merges.push((p0, p1, new_id));
            merges_map.insert((p0, p1), (new_id, step));

            // Incrementally update only chunks containing (p0, p1)
            let affected: Vec<usize> = pair_where
                .remove(&(p0, p1))
                .map(|s| s.into_iter().collect())
                .unwrap_or_default();

            let mut touched_pairs: HashSet<(u32, u32)> = HashSet::new();

            for wi in affected {
                let word = &mut words[wi];
                if word.len() < 2 {
                    continue;
                }
                let c = counts[wi];

                // Subtract old pairs for this word
                for pair in word.windows(2) {
                    let p = (pair[0], pair[1]);
                    if let Some(val) = pair_counts.get_mut(&p) {
                        *val -= c;
                    }
                    touched_pairs.insert(p);
                }

                // Replace (p0, p1) -> new_id in-place
                let mut merged = Vec::with_capacity(word.len());
                let mut i = 0;
                while i < word.len() {
                    if i + 1 < word.len() && word[i] == p0 && word[i + 1] == p1 {
                        merged.push(new_id);
                        i += 2;
                    } else {
                        merged.push(word[i]);
                        i += 1;
                    }
                }
                *word = merged;

                // Add new pairs for this word
                for pair in word.windows(2) {
                    let p = (pair[0], pair[1]);
                    *pair_counts.entry(p).or_insert(0) += c;
                    pair_where.entry(p).or_default().insert(wi);
                    touched_pairs.insert(p);
                }
            }

            pair_counts.remove(&(p0, p1));
            for p in touched_pairs {
                if let Some(&cnt) = pair_counts.get(&p) {
                    if cnt > 0 {
                        heap.push(PairScore { count: cnt, pair: p });
                    }
                }
            }
        }

        let eot_id = vocab.len() as u32;
        vocab.push(EOT_TOKEN.as_bytes().to_vec());
        let mut special_tokens = HashMap::new();
        special_tokens.insert(EOT_TOKEN.to_string(), eot_id);
        let mut id_to_special = HashMap::new();
        id_to_special.insert(eot_id, EOT_TOKEN.to_string());

        Ok(Self {
            pattern: pattern.to_string(),
            regex,
            merges: merges_map,
            ordered_merges,
            vocab,
            special_tokens,
            id_to_special,
            eot_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn eot_id(&self) -> u32 {
        self.eot_id
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.id_to_special.contains_key(&id)
    }

    /// Encodes `text` into token IDs, preserving `<|endoftext|>` special tokens.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() / 3);
        let mut rest = text;

        while let Some(pos) = rest.find(EOT_TOKEN) {
            if pos > 0 {
                self.encode_ordinary_into(&rest[..pos], &mut ids);
            }
            ids.push(self.eot_id);
            rest = &rest[pos + EOT_TOKEN.len()..];
        }
        if !rest.is_empty() {
            self.encode_ordinary_into(rest, &mut ids);
        }
        ids
    }

    /// Encodes plain text without checking for special tokens.
    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() / 3);
        self.encode_ordinary_into(text, &mut ids);
        ids
    }

    fn encode_ordinary_into(&self, text: &str, out: &mut Vec<u32>) {
        let mut cache: HashMap<&str, Vec<u32>> = HashMap::new();
        for line in text.split_inclusive('\n') {
            for m in self.regex.find_iter(line).flatten() {
                let piece = m.as_str();
                if let Some(cached) = cache.get(piece) {
                    out.extend_from_slice(cached);
                } else {
                    let encoded = self.encode_chunk(piece.as_bytes());
                    out.extend_from_slice(&encoded);
                    if cache.len() < 16384 {
                        cache.insert(piece, encoded);
                    }
                }
            }
        }
    }

    fn encode_chunk(&self, bytes: &[u8]) -> Vec<u32> {
        let mut ids: Vec<u32> = bytes.iter().map(|&b| b as u32).collect();
        if ids.len() < 2 {
            return ids;
        }
        loop {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            let mut best_merged = 0u32;

            for i in 0..(ids.len() - 1) {
                if let Some(&(merged, rank)) = self.merges.get(&(ids[i], ids[i + 1])) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                        best_merged = merged;
                    }
                }
            }

            let Some(idx) = best_idx else {
                break;
            };
            ids[idx] = best_merged;
            ids.remove(idx + 1);
            if ids.len() < 2 {
                break;
            }
        }
        ids
    }

    /// Parallel encoding for large corpora (splits on newlines outside special tokens).
    pub fn encode_large(&self, text: &str) -> Vec<u32> {
        let lines: Vec<&str> = text.split_inclusive('\n').collect();
        let chunks: Vec<Vec<u32>> = lines
            .par_iter()
            .map(|&line| self.encode(line))
            .collect();
        let total_len: usize = chunks.iter().map(|c| c.len()).sum();
        let mut out = Vec::with_capacity(total_len);
        for c in chunks {
            out.extend_from_slice(&c);
        }
        out
    }

    /// Losslessly decodes token IDs back into UTF-8 text (lossy only on invalid partial UTF-8 slices).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 3);
        for &id in ids {
            if let Some(tok_bytes) = self.vocab.get(id as usize) {
                bytes.extend_from_slice(tok_bytes);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Decodes a single token ID for streaming generation (keeps raw bytes for buffering).
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.vocab
            .get(id as usize)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let ser = SerializedTokenizer {
            pattern: self.pattern.clone(),
            merges: self.ordered_merges.clone(),
            special_tokens: self.special_tokens.clone(),
        };
        let json = serde_json::to_string_pretty(&ser)?;
        fs::write(path, json)?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let data = fs::read_to_string(path)?;
        let ser: SerializedTokenizer = serde_json::from_str(&data)?;
        let regex = Regex::new(&ser.pattern)
            .map_err(|e| Error::Tokenizer(format!("invalid saved regex: {e}")))?;

        let mut vocab: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        let mut merges = HashMap::with_capacity(ser.merges.len());

        for (rank, &(p0, p1, merged_id)) in ser.merges.iter().enumerate() {
            if merged_id as usize != vocab.len() {
                return Err(Error::Tokenizer(format!(
                    "non-sequential merge ID {merged_id} at vocab index {}",
                    vocab.len()
                )));
            }
            let mut merged_bytes = vocab[p0 as usize].clone();
            merged_bytes.extend_from_slice(&vocab[p1 as usize]);
            vocab.push(merged_bytes);
            merges.insert((p0, p1), (merged_id, rank));
        }

        let mut max_special_id = vocab.len() as u32;
        for &id in ser.special_tokens.values() {
            if id >= max_special_id {
                max_special_id = id + 1;
            }
        }
        vocab.resize_with(max_special_id as usize, Vec::new);

        let mut id_to_special = HashMap::new();
        for (tok, &id) in &ser.special_tokens {
            vocab[id as usize] = tok.as_bytes().to_vec();
            id_to_special.insert(id, tok.clone());
        }
        let eot_id = *ser
            .special_tokens
            .get(EOT_TOKEN)
            .ok_or_else(|| Error::Tokenizer("missing <|endoftext|> special token".into()))?;

        Ok(Self {
            pattern: ser.pattern,
            regex,
            merges,
            ordered_merges: ser.merges,
            vocab,
            special_tokens: ser.special_tokens,
            id_to_special,
            eot_id,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_SHAKESPEARE: &str = r#"
ROMEO:
But, soft! what light through yonder window breaks?
It is the east, and Juliet is the sun.
Arise, fair sun, and kill the envious moon,
Who is already sick and pale with grief,
That thou her maid art far more fair than she:
JULIET:
O Romeo, Romeo! wherefore art thou Romeo?
Deny thy father and refuse thy name;
Or, if thou wilt not, be but sworn my love,
And I'll no longer be a Capulet.
"#;

    #[test]
    fn test_bpe_train_roundtrip_english_and_code() {
        let corpus = format!(
            "{SAMPLE_SHAKESPEARE}\n{SAMPLE_SHAKESPEARE}\nfn main() {{ println!(\"hello world 12345\"); }}\n"
        );
        let tok = BpeTokenizer::train(&corpus, 400).unwrap();
        assert!(tok.vocab_size() <= 400);
        assert!(tok.vocab_size() > 260);

        let test_cases = [
            "ROMEO:\nI'll not be sworn! What's in a name?",
            "fn add(a: i32, b: i32) -> i32 { a + b + 42 }",
            "Unicode & emoji check: café naïve 🚀✨",
            "   indented\n\t\tcode & trailing spaces   ",
        ];

        for case in test_cases {
            let ids = tok.encode(case);
            let decoded = tok.decode(&ids);
            assert_eq!(decoded, case, "failed roundtrip for {case:?}");
        }
    }

    #[test]
    fn test_special_token_and_compression() {
        let corpus = SAMPLE_SHAKESPEARE.repeat(20);
        let tok = BpeTokenizer::train(&corpus, 512).unwrap();

        let text = format!("ROMEO:\nIt is the east.{EOT_TOKEN}JULIET:\nO Romeo, Romeo!");
        let ids = tok.encode(&text);
        assert!(ids.contains(&tok.eot_id()));
        assert_eq!(tok.decode(&ids), text);

        let ordinary_ids = tok.encode(SAMPLE_SHAKESPEARE);
        let ratio = SAMPLE_SHAKESPEARE.len() as f64 / ordinary_ids.len() as f64;
        assert!(
            ratio > 1.8,
            "expected compression ratio > 1.8, got {ratio:.2}"
        );
    }

    #[test]
    fn test_save_and_load_identical() {
        let corpus = SAMPLE_SHAKESPEARE.repeat(10);
        let tok = BpeTokenizer::train(&corpus, 384).unwrap();
        let tmp = std::env::temp_dir().join("rust_gpt_test_tok.json");
        tok.save(&tmp).unwrap();

        let loaded = BpeTokenizer::load(&tmp).unwrap();
        let _ = fs::remove_file(&tmp);

        let s = "But, soft! I'll refuse thy name 123.";
        assert_eq!(tok.encode(s), loaded.encode(s));
        assert_eq!(loaded.decode(&loaded.encode(s)), s);
        assert_eq!(tok.vocab_size(), loaded.vocab_size());
        assert_eq!(tok.eot_id(), loaded.eot_id());
    }
}

