pub mod config;
pub mod gpt;
pub mod kv_cache;
pub mod modern;

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::sync::Arc;

pub use config::{AppConfig, ArchKind, ModelConfig, TrainConfig};
pub use gpt::{CheckpointMeta, Gpt};
pub use kv_cache::KvCache;
pub use modern::ModernGpt;

use crate::autograd::{Tape, Tensor};
use crate::backend::{Backend, U32Buffer};
use crate::error::{Error, Result};

const CKPT_MAGIC: &[u8; 8] = b"RGPTCKPT";

pub enum Model {
    Gpt2(Gpt),
    Modern(ModernGpt),
}

impl Model {
    pub fn new(backend: &Backend, config: ModelConfig, seed: u64) -> Result<Self> {
        match config.arch {
            ArchKind::Gpt2 => Ok(Model::Gpt2(Gpt::new(backend, config, seed)?)),
            ArchKind::Modern => Ok(Model::Modern(ModernGpt::new(backend, config, seed)?)),
        }
    }

    pub fn config(&self) -> &ModelConfig {
        match self {
            Model::Gpt2(m) => &m.config,
            Model::Modern(m) => &m.config,
        }
    }

    pub fn backend(&self) -> &Backend {
        match self {
            Model::Gpt2(m) => &m.backend,
            Model::Modern(m) => &m.backend,
        }
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        match self {
            Model::Gpt2(m) => m.parameters(),
            Model::Modern(m) => m.parameters(),
        }
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        match self {
            Model::Gpt2(m) => m.named_parameters(),
            Model::Modern(m) => m.named_parameters(),
        }
    }

    pub fn num_parameters(&self) -> usize {
        match self {
            Model::Gpt2(m) => m.num_parameters(),
            Model::Modern(m) => m.num_parameters(),
        }
    }

    pub fn zero_grad(&self) -> Result<()> {
        match self {
            Model::Gpt2(m) => m.zero_grad(),
            Model::Modern(m) => m.zero_grad(),
        }
    }

    pub fn forward(
        &self,
        tape: Option<&mut Tape>,
        idx: &Arc<U32Buffer>,
        b: usize,
        t: usize,
        step_seed: u64,
    ) -> Result<Tensor> {
        match self {
            Model::Gpt2(m) => m.forward(tape, idx, b, t, step_seed),
            Model::Modern(m) => m.forward(tape, idx, b, t, step_seed),
        }
    }

    pub fn forward_last_logits(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        match self {
            Model::Gpt2(m) => m.forward_last_logits(tokens),
            Model::Modern(m) => m.forward_last_logits(tokens),
        }
    }

    pub fn save_checkpoint(&self, path: &Path, step: usize, best_val_loss: f32) -> Result<()> {
        match self {
            Model::Gpt2(m) => m.save_checkpoint(path, step, best_val_loss),
            Model::Modern(m) => m.save_checkpoint(path, step, best_val_loss),
        }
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

        match meta.model_config.arch {
            ArchKind::Gpt2 => {
                drop(reader);
                let (m, meta) = Gpt::load_checkpoint(backend, path)?;
                Ok((Model::Gpt2(m), meta))
            }
            ArchKind::Modern => {
                let (m, meta) = ModernGpt::load_with_meta(backend, path, meta, reader)?;
                Ok((Model::Modern(m), meta))
            }
        }
    }
}
