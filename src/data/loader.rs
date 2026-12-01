use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use rand::Rng;

use crate::error::{Error, Result};

pub const SHARD_MAGIC: &[u8; 4] = b"RGPT";
pub const SHARD_VERSION: u32 = 1;
pub const HEADER_BYTES: usize = 16;

/// Writes a little-endian `u32` token shard with a 16-byte header (`RGPT` + version + u64 count).
pub fn write_shard(path: &Path, tokens: &[u32]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut file = File::create(path)?;
    file.write_all(SHARD_MAGIC)?;
    file.write_all(&SHARD_VERSION.to_le_bytes())?;
    file.write_all(&(tokens.len() as u64).to_le_bytes())?;

    let mut buf = Vec::with_capacity(tokens.len().min(65536) * 4);
    for chunk in tokens.chunks(65536) {
        buf.clear();
        for &t in chunk {
            buf.extend_from_slice(&t.to_le_bytes());
        }
        file.write_all(&buf)?;
    }
    file.flush()?;
    Ok(())
}

/// Zero-copy memory-mapped dataset shard for arbitrarily large token streams.
pub struct ShardDataset {
    mmap: Mmap,
    num_tokens: usize,
    path: PathBuf,
}

impl ShardDataset {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < HEADER_BYTES {
            return Err(Error::Data(format!(
                "shard {} too small ({} bytes)",
                path.display(),
                mmap.len()
            )));
        }
        if &mmap[0..4] != SHARD_MAGIC {
            return Err(Error::Data(format!(
                "invalid shard magic in {}",
                path.display()
            )));
        }
        let version = u32::from_le_bytes(mmap[4..8].try_into().unwrap());
        if version != SHARD_VERSION {
            return Err(Error::Data(format!(
                "unsupported shard version {version} in {}",
                path.display()
            )));
        }
        let num_tokens = u64::from_le_bytes(mmap[8..16].try_into().unwrap()) as usize;
        let expected_bytes = HEADER_BYTES + num_tokens * 4;
        if mmap.len() < expected_bytes {
            return Err(Error::Data(format!(
                "truncated shard {}: expected {expected_bytes} bytes, got {}",
                path.display(),
                mmap.len()
            )));
        }

        Ok(Self {
            mmap,
            num_tokens,
            path: path.to_path_buf(),
        })
    }

    pub fn len(&self) -> usize {
        self.num_tokens
    }

    pub fn is_empty(&self) -> bool {
        self.num_tokens == 0
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    #[inline]
    pub fn get_token(&self, idx: usize) -> u32 {
        let offset = HEADER_BYTES + idx * 4;
        u32::from_le_bytes(self.mmap[offset..offset + 4].try_into().unwrap())
    }

    /// Reads a contiguous window `start..start + len` into `dst`.
    pub fn read_slice(&self, start: usize, len: usize, dst: &mut Vec<u32>) {
        dst.clear();
        dst.reserve(len);
        let base = HEADER_BYTES + start * 4;
        for i in 0..len {
            let off = base + i * 4;
            dst.push(u32::from_le_bytes(self.mmap[off..off + 4].try_into().unwrap()));
        }
    }

    /// Samples `batch_size` random contiguous windows of length `block_size`,
    /// returning `(inputs, targets)` each of length `batch_size * block_size`.
    pub fn sample_batch<R: Rng>(
        &self,
        batch_size: usize,
        block_size: usize,
        rng: &mut R,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        if self.num_tokens <= block_size {
            return Err(Error::Data(format!(
                "shard {} has {} tokens, need > block_size ({})",
                self.path.display(),
                self.num_tokens,
                block_size
            )));
        }
        let max_start = self.num_tokens - block_size - 1;
        let mut x = Vec::with_capacity(batch_size * block_size);
        let mut y = Vec::with_capacity(batch_size * block_size);
        let mut window = Vec::with_capacity(block_size + 1);

        for _ in 0..batch_size {
            let start = rng.random_range(0..=max_start);
            self.read_slice(start, block_size + 1, &mut window);
            x.extend_from_slice(&window[..block_size]);
            y.extend_from_slice(&window[1..block_size + 1]);
        }

        Ok((x, y))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn test_shard_write_read_and_sample_batch() {
        let tmp = std::env::temp_dir().join("rust_gpt_test_shard.bin");
        let tokens: Vec<u32> = (0..500u32).collect();
        write_shard(&tmp, &tokens).unwrap();

        let ds = ShardDataset::open(&tmp).unwrap();
        assert_eq!(ds.len(), 500);
        assert_eq!(ds.get_token(0), 0);
        assert_eq!(ds.get_token(499), 499);

        let mut rng = ChaCha8Rng::seed_from_u64(123);
        let (x, y) = ds.sample_batch(4, 32, &mut rng).unwrap();
        assert_eq!(x.len(), 4 * 32);
        assert_eq!(y.len(), 4 * 32);
        // Verify target is exactly shifted by +1 token for every position
        for i in 0..x.len() {
            assert_eq!(y[i], x[i] + 1);
        }

        let _ = fs::remove_file(&tmp);
    }
}
