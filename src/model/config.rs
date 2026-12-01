use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::backend::DeviceKind;
use crate::error::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ArchKind {
    #[default]
    Gpt2,
    Modern,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    #[serde(default)]
    pub arch: ArchKind,
    pub vocab_size: usize,
    pub block_size: usize,
    pub n_layer: usize,
    pub n_head: usize,
    #[serde(default)]
    pub n_kv_head: Option<usize>,
    pub n_embd: usize,
    #[serde(default)]
    pub d_ff: Option<usize>,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_dropout")]
    pub dropout: f32,
    #[serde(default = "default_true")]
    pub tie_weights: bool,
    #[serde(default)]
    pub checkpoint_activations: bool,
}

fn default_rope_theta() -> f32 {
    10000.0
}
fn default_dropout() -> f32 {
    0.1
}
fn default_true() -> bool {
    true
}

impl ModelConfig {
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0 || self.block_size == 0 || self.n_layer == 0 || self.n_embd == 0 {
            return Err(Error::Config("model dimensions must be > 0".into()));
        }
        if self.n_head == 0 || !self.n_embd.is_multiple_of(self.n_head) {
            return Err(Error::Config(format!(
                "n_embd ({}) must be divisible by n_head ({})",
                self.n_embd, self.n_head
            )));
        }
        let kv_h = self.kv_heads();
        if kv_h == 0 || !self.n_head.is_multiple_of(kv_h) {
            return Err(Error::Config(format!(
                "n_head ({}) must be divisible by n_kv_head ({kv_h})",
                self.n_head
            )));
        }
        if self.head_dim() % 2 != 0 {
            return Err(Error::Config(format!(
                "head_dim ({}) must be even for RoPE",
                self.head_dim()
            )));
        }
        if !(0.0..1.0).contains(&self.dropout) {
            return Err(Error::Config(format!(
                "dropout must be in [0, 1), got {}",
                self.dropout
            )));
        }
        Ok(())
    }

    pub fn head_dim(&self) -> usize {
        self.n_embd / self.n_head
    }

    pub fn kv_heads(&self) -> usize {
        self.n_kv_head.unwrap_or(self.n_head)
    }

    pub fn ff_dim(&self) -> usize {
        self.d_ff.unwrap_or_else(|| match self.arch {
            ArchKind::Gpt2 => 4 * self.n_embd,
            ArchKind::Modern => ((8 * self.n_embd / 3 + 63) / 64) * 64,
        })
    }

    pub fn shakespeare_hq() -> Self {
        Self {
            arch: ArchKind::Gpt2,
            vocab_size: 4096,
            block_size: 256,
            n_layer: 6,
            n_head: 6,
            n_kv_head: None,
            n_embd: 384,
            d_ff: None,
            rope_theta: 10000.0,
            dropout: 0.1,
            tie_weights: true,
            checkpoint_activations: false,
        }
    }

    /// Deep-and-thin ~26.75M modern SLM preset (15L x 384D, GQA 6:2, SwiGLU 1024, RoPE, QK-Norm).
    pub fn modern_27m() -> Self {
        Self {
            arch: ArchKind::Modern,
            vocab_size: 8192,
            block_size: 512,
            n_layer: 15,
            n_head: 6,
            n_kv_head: Some(2),
            n_embd: 384,
            d_ff: Some(1024),
            rope_theta: 10000.0,
            dropout: 0.05,
            tie_weights: true,
            checkpoint_activations: true,
        }
    }
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self::shakespeare_hq()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainConfig {
    pub data_dir: String,
    pub out_dir: String,
    #[serde(default = "default_device")]
    pub device: String,
    #[serde(default = "default_one")]
    pub gpus: usize,
    #[serde(default)]
    pub resume: Option<String>,
    #[serde(default = "default_optimizer")]
    pub optimizer: String,
    #[serde(default = "default_schedule")]
    pub lr_schedule: String,
    #[serde(default)]
    pub stable_steps: Option<usize>,
    #[serde(default)]
    pub sft_mode: bool,
    pub batch_size: usize,
    #[serde(default = "default_one")]
    pub grad_accum_steps: usize,
    pub max_steps: usize,
    #[serde(default = "default_max_minutes")]
    pub max_minutes: f64,
    pub learning_rate: f32,
    pub min_lr: f32,
    pub warmup_steps: usize,
    pub weight_decay: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub grad_clip: f32,
    pub eval_interval: usize,
    pub eval_batches: usize,
    pub sample_interval: usize,
    #[serde(default = "default_prompt")]
    pub sample_prompt: String,
    #[serde(default = "default_sample_tokens")]
    pub sample_tokens: usize,
    #[serde(default = "default_seed")]
    pub seed: u64,
}

fn default_device() -> String {
    "cuda".into()
}
fn default_optimizer() -> String {
    "adamw".into()
}
fn default_schedule() -> String {
    "cosine".into()
}
fn default_one() -> usize {
    1
}
fn default_max_minutes() -> f64 {
    18.0
}
fn default_prompt() -> String {
    "ROMEO:\n".into()
}
fn default_sample_tokens() -> usize {
    200
}
fn default_seed() -> u64 {
    42
}

impl TrainConfig {
    pub fn device_kind(&self) -> Result<DeviceKind> {
        match self.device.to_lowercase().as_str() {
            "cuda" | "gpu" => Ok(DeviceKind::Cuda),
            "cpu" => Ok(DeviceKind::Cpu),
            other => Err(Error::Config(format!(
                "unsupported device '{other}', expected 'cuda' or 'cpu'"
            ))),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub model: ModelConfig,
    pub train: TrainConfig,
}

impl AppConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let s = fs::read_to_string(path)?;
        let cfg: Self = toml::from_str(&s)?;
        cfg.model.validate()?;
        Ok(cfg)
    }
}
