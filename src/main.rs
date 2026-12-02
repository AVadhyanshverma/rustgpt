use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use clap::{Parser, Subcommand};

use rust_gpt::backend::{Backend, DeviceKind};
use rust_gpt::data::{prepare_corpus, prepare_shakespeare, ShardDataset};
use rust_gpt::error::{Error, Result};
use rust_gpt::eval::{eval_bpb, eval_multiple_choice};
use rust_gpt::generate::{generate_text, SamplingParams};
use rust_gpt::model::{AppConfig, Model};
use rust_gpt::tokenizer::BpeTokenizer;
use rust_gpt::train::{self, run_sft, SftConfig};
use rust_gpt::weights::{
    apply_weight_edits, diff_models, inspect_model, merge_checkpoints, probe_modern_prompt,
    MergeMethod, WeightEditSpec,
};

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
        /// Wrap prompts in `<|user|>\n...\n<|assistant|>\n` chat template
        #[arg(long)]
        chat: bool,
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
    /// Inspect, diff, merge, probe, or surgically edit checkpoint weights
    Weights {
        #[command(subcommand)]
        sub: WeightsCmd,
    },
}

#[derive(Subcommand)]
enum WeightsCmd {
    /// Print tensor shapes, L2 norms, RMS, min/max, and sparsity
    Inspect {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        filter: Option<String>,
    },
    /// Compare parameter deltas between two checkpoints (e.g., base vs SFT)
    Diff {
        #[arg(long)]
        a: PathBuf,
        #[arg(long)]
        b: PathBuf,
        #[arg(long, default_value_t = 20)]
        top: usize,
    },
    /// Merge two checkpoints via Linear or SLERP interpolation
    Merge {
        #[arg(long)]
        a: PathBuf,
        #[arg(long)]
        b: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 0.5)]
        alpha: f32,
        #[arg(long, default_value = "slerp")]
        method: String,
    },
    /// Mechanistic probe: show per-layer residual/attn/MLP RMS and top active SwiGLU neurons
    Probe {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 5)]
        top_k: usize,
        #[arg(long, default_value = "cuda")]
        device: String,
    },
    /// Direct surgery on layers, attention heads, SwiGLU neurons, pruning, or quantization
    Edit {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Scale matching tensors: `<substring>=<factor>` (repeatable)
        #[arg(long = "scale")]
        scales: Vec<String>,
        /// Scale/ablate query attention head: `<layer>:<head>:<factor>` (repeatable)
        #[arg(long = "head")]
        heads: Vec<String>,
        /// Scale/ablate SwiGLU neuron: `<layer>:<neuron>:<factor>` (repeatable)
        #[arg(long = "neuron")]
        neurons: Vec<String>,
        /// Zero weights with |w| < threshold
        #[arg(long)]
        prune_below: Option<f32>,
        /// Simulate symmetric per-row integer quantization (e.g. 8 or 4 bits)
        #[arg(long)]
        quantize_bits: Option<u8>,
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
            chat,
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
                    let formatted = if chat {
                        format!("<|user|>\n{trimmed}\n<|assistant|>\n")
                    } else {
                        print!("{trimmed}");
                        stdout.flush()?;
                        trimmed.to_string()
                    };
                    generate_text(&model, &tok, &formatted, &params, |chunk| {
                        print!("{chunk}");
                        let _ = io::stdout().flush();
                    })?;
                    println!();
                }
            } else {
                let formatted = if chat {
                    format!("<|user|>\n{prompt}\n<|assistant|>\n")
                } else {
                    print!("{prompt}");
                    io::stdout().flush()?;
                    prompt.clone()
                };
                generate_text(&model, &tok, &formatted, &params, |chunk| {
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
        Command::Weights { sub } => run_weights_cmd(sub)?,
    }
    Ok(())
}

fn parse_scale_arg(s: &str) -> Result<(String, f32)> {
    let (pat, val) = s
        .split_once('=')
        .ok_or_else(|| Error::Config(format!("expected <pattern>=<factor>, got '{s}'")))?;
    let f: f32 = val
        .parse()
        .map_err(|_| Error::Config(format!("invalid factor in '{s}'")))?;
    Ok((pat.to_string(), f))
}

fn parse_triple_arg(s: &str) -> Result<(usize, usize, f32)> {
    let parts: Vec<&str> = s.split(':').collect();
    if parts.len() != 3 {
        return Err(Error::Config(format!(
            "expected <layer>:<index>:<factor>, got '{s}'"
        )));
    }
    let layer = parts[0]
        .parse()
        .map_err(|_| Error::Config(format!("invalid layer in '{s}'")))?;
    let idx = parts[1]
        .parse()
        .map_err(|_| Error::Config(format!("invalid index in '{s}'")))?;
    let factor = parts[2]
        .parse()
        .map_err(|_| Error::Config(format!("invalid factor in '{s}'")))?;
    Ok((layer, idx, factor))
}

fn run_weights_cmd(sub: WeightsCmd) -> Result<()> {
    match sub {
        WeightsCmd::Inspect { checkpoint, filter } => {
            let be = Backend::cpu();
            let (model, meta) = Model::load_checkpoint(&be, &checkpoint)?;
            println!(
                "Checkpoint step {} ({:?}, {:.2}M params, best_val_loss {:.4})",
                meta.step,
                model.config().arch,
                model.num_parameters() as f64 / 1e6,
                meta.best_val_loss
            );
            for st in inspect_model(&model, filter.as_deref())? {
                println!(
                    "  {:<34} {:<14?} | L2 {:>7.2} | rms {:.5} | [{:+.4}, {:+.4}] | zero {:.2}%",
                    st.name, st.shape, st.l2_norm, st.rms, st.min, st.max, st.zero_pct
                );
            }
        }
        WeightsCmd::Diff { a, b, top } => {
            let be = Backend::cpu();
            let (ma, _) = Model::load_checkpoint(&be, &a)?;
            let (mb, _) = Model::load_checkpoint(&be, &b)?;
            let mut diffs = diff_models(&ma, &mb)?;
            diffs.sort_unstable_by(|x, y| y.rel_pct.total_cmp(&x.rel_pct));
            println!("Top {top} changed tensors (B - A):");
            for d in diffs.into_iter().take(top) {
                println!(
                    "  {:<34} {:<14?} | rel {:>6.2}% | dL2 {:>7.3} | max|d| {:.5}",
                    d.name, d.shape, d.rel_pct, d.delta_l2, d.max_abs_diff
                );
            }
        }
        WeightsCmd::Merge {
            a,
            b,
            out,
            alpha,
            method,
        } => {
            let be = Backend::cpu();
            let m = if method.eq_ignore_ascii_case("linear") {
                MergeMethod::Linear
            } else {
                MergeMethod::Slerp
            };
            merge_checkpoints(&be, &a, &b, &out, alpha, m)?;
            println!(
                "Merged ({method}, alpha={alpha}) {} + {} -> {}",
                a.display(),
                b.display(),
                out.display()
            );
        }
        WeightsCmd::Probe {
            checkpoint,
            tokenizer,
            prompt,
            top_k,
            device,
        } => {
            let kind = match device.to_lowercase().as_str() {
                "cuda" | "gpu" => DeviceKind::Cuda,
                _ => DeviceKind::Cpu,
            };
            let be = Backend::new(kind)?;
            let (model, _) = Model::load_checkpoint(&be, &checkpoint)?;
            let tok = BpeTokenizer::load(&tokenizer)?;
            let Model::Modern(m) = &model else {
                return Err(Error::Config(
                    "weights probe currently supports Modern architecture checkpoints".into(),
                ));
            };
            let (ids, probes) = probe_modern_prompt(m, &tok, &prompt, top_k)?;
            println!(
                "Probed {} token(s) on {} (last token id={}):",
                ids.len(),
                be.device_name(),
                ids.last().copied().unwrap_or(0)
            );
            for p in probes {
                let neurons: Vec<String> = p
                    .top_neurons
                    .iter()
                    .map(|(n, v)| format!("{}:{n}({v:+.2})", p.layer))
                    .collect();
                println!(
                    "  L{:>2} | resid_rms {:.3} | attn_rms {:.3} | mlp_rms {:.3} | top SwiGLU: {}",
                    p.layer,
                    p.resid_rms,
                    p.attn_rms,
                    p.mlp_rms,
                    neurons.join(", ")
                );
            }
        }
        WeightsCmd::Edit {
            checkpoint,
            out,
            scales,
            heads,
            neurons,
            prune_below,
            quantize_bits,
        } => {
            let be = Backend::cpu();
            let (model, meta) = Model::load_checkpoint(&be, &checkpoint)?;
            let mut spec = WeightEditSpec {
                prune_below,
                quantize_bits,
                ..Default::default()
            };
            for s in scales {
                spec.scales.push(parse_scale_arg(&s)?);
            }
            for h in heads {
                spec.head_scales.push(parse_triple_arg(&h)?);
            }
            for n in neurons {
                spec.neuron_scales.push(parse_triple_arg(&n)?);
            }
            let rep = apply_weight_edits(&model, &spec)?;
            model.save_checkpoint(&out, meta.step, meta.best_val_loss)?;
            let sparsity = 100.0 * (rep.zero_params as f64) / (rep.total_params.max(1) as f64);
            println!(
                "Edited {} tensor(s) -> {} | sparsity: {}/{} ({sparsity:.2}%)",
                rep.edited_tensors,
                out.display(),
                rep.zero_params,
                rep.total_params
            );
        }
    }
    Ok(())
}
