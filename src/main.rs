use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use clap::{Parser, Subcommand};

use rust_gpt::backend::{Backend, DeviceKind};
use rust_gpt::data::{prepare_corpus, prepare_shakespeare, ShardDataset};
use rust_gpt::eval::{eval_bpb, eval_multiple_choice};
use rust_gpt::generate::{generate_text, SamplingParams};
use rust_gpt::model::{AppConfig, Model};
use rust_gpt::tokenizer::BpeTokenizer;
use rust_gpt::train::{self, run_sft, SftConfig};

#[derive(Parser)]
#[command(name = "rust-gpt", about = "From-scratch GPT-2 in Rust + CUDA")]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Check CUDA GPU, cuBLAS, and custom PTX kernel availability
    CheckGpu,
    /// Prepare datasets and train the custom English BPE tokenizer
    Data {
        #[command(subcommand)]
        sub: DataCmd,
    },
    /// Train a GPT-2 model from a TOML config
    Train {
        #[arg(long, default_value = "configs/shakespeare.toml")]
        config: PathBuf,
        #[arg(long)]
        device: Option<String>,
        #[arg(long)]
        gpus: Option<usize>,
        #[arg(long)]
        resume: Option<PathBuf>,
        #[arg(long)]
        max_minutes: Option<f64>,
        #[arg(long)]
        max_steps: Option<usize>,
    },
    /// Generate text from a trained checkpoint
    Generate {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long, default_value = "data/shakespeare/tokenizer.json")]
        tokenizer: PathBuf,
        #[arg(long, default_value = "ROMEO:\n")]
        prompt: String,
        #[arg(long, default_value_t = 250)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.8)]
        temperature: f32,
        #[arg(long, default_value_t = 40)]
        top_k: usize,
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        #[arg(long, default_value_t = 1.05)]
        repetition_penalty: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value = "cuda")]
        device: String,
        #[arg(long)]
        interactive: bool,
    },
    /// Supervised Fine-Tuning (loss-masked on prompt) from a base checkpoint
    Sft {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        data: PathBuf,
        #[arg(long, default_value = "checkpoints/sft")]
        out_dir: PathBuf,
        #[arg(long, default_value = "cuda")]
        device: String,
        #[arg(long, default_value = "muon")]
        optimizer: String,
        #[arg(long, default_value = "wsd")]
        lr_schedule: String,
        #[arg(long, default_value_t = 8)]
        batch_size: usize,
        #[arg(long, default_value_t = 2)]
        grad_accum_steps: usize,
        #[arg(long, default_value_t = 500)]
        max_steps: usize,
        #[arg(long, default_value_t = 3e-4)]
        learning_rate: f32,
    },
    /// Evaluate Bits-Per-Byte (BPB) and/or multiple-choice JSONL accuracy
    Eval {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        val_bin: Option<PathBuf>,
        #[arg(long)]
        tasks: Option<PathBuf>,
        #[arg(long, default_value_t = 8)]
        batch_size: usize,
        #[arg(long, default_value_t = 20)]
        eval_batches: usize,
        #[arg(long, default_value = "cuda")]
        device: String,
    },
}

#[derive(Subcommand)]
enum DataCmd {
    /// Download TinyShakespeare and build BPE tokenizer + binary shards
    PrepareShakespeare {
        #[arg(long, default_value = "data/shakespeare")]
        out: PathBuf,
        #[arg(long, default_value_t = 4096)]
        vocab_size: usize,
        #[arg(long, default_value_t = 0.1)]
        val_ratio: f64,
    },
    /// Prepare any custom text, Wikipedia JSONL, or source code folder
    Prepare {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 16384)]
        vocab_size: usize,
        #[arg(long)]
        json_field: Option<String>,
        #[arg(long, default_value_t = 0.05)]
        val_ratio: f64,
    },
}

fn main() {
    if let Err(e) = run() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}

fn run() -> rust_gpt::error::Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::CheckGpu => {
            let count = Backend::cuda_device_count();
            if count == 0 {
                match Backend::new(DeviceKind::Cuda) {
                    Ok(_) => {}
                    Err(e) => {
                        println!("CUDA not ready: {e}");
                        println!("Tip: on Arch Linux run `sudo pacman -S cuda` to install nvcc & libcublas.");
                    }
                }
                return Ok(());
            }
            println!("Detected {count} CUDA GPU(s):");
            for ord in 0..count {
                let be = Backend::new_on_device(DeviceKind::Cuda, ord)?;
                print!("  GPU {ord}: {}", be.device_name());
                if let Some((free, total)) = be.vram_info() {
                    print!(
                        " | VRAM: {:.1} MiB free / {:.1} MiB total",
                        free as f64 / (1024.0 * 1024.0),
                        total as f64 / (1024.0 * 1024.0)
                    );
                }
                println!();
                if ord == 0 {
                    let a = be.from_f32(&[1.0, 2.0, 3.0, 4.0])?;
                    let b = be.from_f32(&[1.0, 0.0, 0.0, 1.0])?;
                    let mut c = be.alloc_zeros(4)?;
                    be.sgemm(2, 2, 2, false, false, 1.0, &a, &b, 0.0, &mut c)?;
                    let mut g = be.alloc_zeros(4)?;
                    be.gelu_fwd(&c, &mut g)?;
                    be.synchronize()?;
                    println!("  cuBLAS + PTX kernel smoke test: OK ({:?})", be.to_vec(&g)?);
                }
            }
        }
        Command::Data { sub } => match sub {
            DataCmd::PrepareShakespeare {
                out,
                vocab_size,
                val_ratio,
            } => {
                let stats = prepare_shakespeare(&out, vocab_size, val_ratio)?;
                println!(
                    "Prepared TinyShakespeare in {}:\n  raw_bytes: {}\n  vocab_size: {}\n  total_tokens: {} (train: {}, val: {})\n  compression: {:.2} chars/token",
                    out.display(),
                    stats.raw_bytes,
                    stats.vocab_size,
                    stats.total_tokens,
                    stats.train_tokens,
                    stats.val_tokens,
                    stats.chars_per_token
                );
            }
            DataCmd::Prepare {
                input,
                out,
                vocab_size,
                json_field,
                val_ratio,
            } => {
                let stats =
                    prepare_corpus(&input, &out, vocab_size, json_field.as_deref(), val_ratio)?;
                println!(
                    "Prepared corpus in {}:\n  raw_bytes: {}\n  vocab_size: {}\n  total_tokens: {} (train: {}, val: {})\n  compression: {:.2} chars/token",
                    out.display(),
                    stats.raw_bytes,
                    stats.vocab_size,
                    stats.total_tokens,
                    stats.train_tokens,
                    stats.val_tokens,
                    stats.chars_per_token
                );
            }
        },
        Command::Train {
            config,
            device,
            gpus,
            resume,
            max_minutes,
            max_steps,
        } => {
            let mut cfg = AppConfig::load(&config)?;
            if let Some(d) = device {
                cfg.train.device = d;
            }
            if let Some(g) = gpus {
                cfg.train.gpus = g;
            }
            if let Some(r) = resume {
                cfg.train.resume = Some(r.to_string_lossy().into_owned());
            }
            if let Some(m) = max_minutes {
                cfg.train.max_minutes = m;
            }
            if let Some(s) = max_steps {
                cfg.train.max_steps = s;
            }
            train::train(&cfg)?;
        }
        Command::Generate {
            checkpoint,
            tokenizer,
            prompt,
            max_tokens,
            temperature,
            top_k,
            top_p,
            repetition_penalty,
            seed,
            device,
            interactive,
        } => {
            let kind = match device.to_lowercase().as_str() {
                "cuda" | "gpu" => DeviceKind::Cuda,
                _ => DeviceKind::Cpu,
            };
            let backend = Backend::new(kind)?;
            let (model, meta) = Model::load_checkpoint(&backend, &checkpoint)?;
            let tok = BpeTokenizer::load(&tokenizer)?;
            println!(
                "Loaded checkpoint (step {}, best_val_loss {:.4}) on {}",
                meta.step,
                meta.best_val_loss,
                backend.device_name()
            );

            let params = SamplingParams {
                max_tokens,
                temperature,
                top_k,
                top_p,
                repetition_penalty,
                stop_on_eot: true,
                seed,
            };

            if interactive {
                let stdin = io::stdin();
                let mut stdout = io::stdout();
                loop {
                    print!("\nPrompt> ");
                    stdout.flush()?;
                    let mut line = String::new();
                    if stdin.lock().read_line(&mut line)? == 0 {
                        break;
                    }
                    let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
                    if trimmed == "/quit" || trimmed == "/exit" {
                        break;
                    }
                    print!("{trimmed}");
                    stdout.flush()?;
                    generate_text(&model, &tok, trimmed, &params, |chunk| {
                        print!("{chunk}");
                        let _ = io::stdout().flush();
                    })?;
                    println!();
                }
            } else {
                print!("{prompt}");
                io::stdout().flush()?;
                generate_text(&model, &tok, &prompt, &params, |chunk| {
                    print!("{chunk}");
                    let _ = io::stdout().flush();
                })?;
                println!();
            }
        }
        Command::Sft {
            checkpoint,
            tokenizer,
            data,
            out_dir,
            device,
            optimizer,
            lr_schedule,
            batch_size,
            grad_accum_steps,
            max_steps,
            learning_rate,
        } => {
            let kind = match device.to_lowercase().as_str() {
                "cuda" | "gpu" => DeviceKind::Cuda,
                _ => DeviceKind::Cpu,
            };
            run_sft(&SftConfig {
                checkpoint: &checkpoint,
                tokenizer: &tokenizer,
                sft_jsonl: &data,
                out_dir: &out_dir,
                device: kind,
                optimizer: &optimizer,
                lr_schedule: &lr_schedule,
                batch_size,
                grad_accum_steps,
                max_steps,
                learning_rate,
                min_lr: learning_rate * 0.1,
                warmup_steps: (max_steps / 10).max(1),
                weight_decay: 0.05,
                grad_clip: 1.0,
                seed: 42,
            })?;
        }
        Command::Eval {
            checkpoint,
            tokenizer,
            val_bin,
            tasks,
            batch_size,
            eval_batches,
            device,
        } => {
            let kind = match device.to_lowercase().as_str() {
                "cuda" | "gpu" => DeviceKind::Cuda,
                _ => DeviceKind::Cpu,
            };
            let backend = Backend::new(kind)?;
            let (model, meta) = Model::load_checkpoint(&backend, &checkpoint)?;
            let tok = BpeTokenizer::load(&tokenizer)?;
            println!(
                "Evaluating checkpoint step {} ({:?}, {:.2}M params) on {}",
                meta.step,
                model.config().arch,
                model.num_parameters() as f64 / 1e6,
                backend.device_name()
            );
            if let Some(vb) = val_bin {
                let ds = ShardDataset::open(&vb)?;
                let m = eval_bpb(&model, &ds, &tok, batch_size, eval_batches, 42)?;
                println!(
                    "Validation: loss = {:.4} nats | BPB = {:.4} | {:.2} bytes/token",
                    m.val_loss_nats, m.val_bpb, m.bytes_per_token
                );
            }
            if let Some(tp) = tasks {
                let r = eval_multiple_choice(&model, &tok, &tp)?;
                println!(
                    "Benchmark Accuracy: {}/{} ({:.2}%)",
                    r.correct,
                    r.total,
                    r.accuracy * 100.0
                );
            }
        }
    }
    Ok(())
}
