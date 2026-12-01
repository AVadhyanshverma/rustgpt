use std::path::Path;
use std::sync::{Arc, Barrier, Mutex};
use std::time::Instant;

use indicatif::{ProgressBar, ProgressStyle};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::autograd::{ops, Tape, Tensor};
use crate::backend::{Backend, DeviceKind};
use crate::data::ShardDataset;
use crate::error::{Error, Result};
use crate::eval::eval_bpb;
use crate::generate::{generate_text, SamplingParams};
use crate::model::{AppConfig, Model};
use crate::tokenizer::BpeTokenizer;
use crate::train::optimizer::{schedule_lr, AdamW, MuonHybrid, Optimizer};

pub fn evaluate(
    model: &Model,
    val_ds: &ShardDataset,
    batch_size: usize,
    eval_batches: usize,
    seed: u64,
) -> Result<f32> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xDEAD_BEEF);
    let mut total_loss = 0.0f64;
    let t = model.config().block_size;

    for _ in 0..eval_batches {
        let (x_host, y_host) = val_ds.sample_batch(batch_size, t, &mut rng)?;
        let x_dev = Arc::new(model.backend().from_u32(&x_host)?);
        let y_dev = model.backend().from_u32(&y_host)?;
        let logits = model.forward(None, &x_dev, batch_size, t, 0)?;
        let (loss, _) = ops::cross_entropy_loss(&logits, &y_dev, false, 1.0)?;
        total_loss += loss as f64;
    }

    Ok((total_loss / eval_batches as f64) as f32)
}

fn build_optimizer(cfg: &AppConfig, backend: &Backend, model: &Model, params: &[Tensor]) -> Result<Optimizer> {
    if cfg.train.optimizer.eq_ignore_ascii_case("muon") {
        let mut excluded = Vec::new();
        match model {
            Model::Gpt2(m) => {
                excluded.push(m.wte.id());
                excluded.push(m.wpe.id());
                if let Some(lm) = &m.lm_head_w {
                    excluded.push(lm.id());
                }
            }
            Model::Modern(m) => {
                excluded.push(m.wte.id());
                if let Some(lm) = &m.lm_head_w {
                    excluded.push(lm.id());
                }
            }
        }
        Ok(Optimizer::Muon(MuonHybrid::new(
            backend,
            params,
            &excluded,
            cfg.train.beta1,
            cfg.train.beta2,
            1e-8,
            cfg.train.weight_decay,
        )?))
    } else {
        Ok(Optimizer::AdamW(AdamW::new(
            backend,
            params,
            cfg.train.beta1,
            cfg.train.beta2,
            1e-8,
            cfg.train.weight_decay,
        )?))
    }
}

struct SharedDpState {
    barrier: Barrier,
    worker_grads: Mutex<Vec<Option<Vec<Vec<f32>>>>>,
    worker_losses: Mutex<Vec<f32>>,
    avg_grads: Mutex<Vec<Vec<f32>>>,
    stop_flag: Mutex<bool>,
}

pub fn train(cfg: &AppConfig) -> Result<()> {
    cfg.model.validate()?;
    let gpus = cfg.train.gpus.max(1);
    let data_dir = Path::new(&cfg.train.data_dir);
    let out_dir = Path::new(&cfg.train.out_dir);
    std::fs::create_dir_all(out_dir)?;

    let tokenizer = BpeTokenizer::load(&data_dir.join("tokenizer.json"))?;
    if tokenizer.vocab_size() > cfg.model.vocab_size {
        return Err(Error::Config(format!(
            "tokenizer vocab_size ({}) exceeds model.vocab_size ({})",
            tokenizer.vocab_size(),
            cfg.model.vocab_size
        )));
    }

    let device_kind = cfg.train.device_kind()?;
    if device_kind == DeviceKind::Cuda && gpus > 1 {
        let avail = Backend::cuda_device_count();
        if avail < gpus {
            return Err(Error::Backend(format!(
                "requested gpus = {gpus}, but only {avail} CUDA device(s) detected"
            )));
        }
    }

    if gpus == 1 {
        return train_single(cfg, device_kind, data_dir, out_dir, &tokenizer);
    }

    train_data_parallel(cfg, device_kind, gpus, data_dir, out_dir, &tokenizer)
}

fn load_or_init_model(cfg: &AppConfig, backend: &Backend) -> Result<(Model, usize, f32)> {
    if let Some(resume_path) = &cfg.train.resume {
        let (model, meta) = Model::load_checkpoint(backend, Path::new(resume_path))?;
        Ok((model, meta.step, meta.best_val_loss))
    } else {
        Ok((
            Model::new(backend, cfg.model.clone(), cfg.train.seed)?,
            0,
            f32::INFINITY,
        ))
    }
}

fn train_single(
    cfg: &AppConfig,
    device_kind: DeviceKind,
    data_dir: &Path,
    out_dir: &Path,
    tokenizer: &BpeTokenizer,
) -> Result<()> {
    let train_ds = ShardDataset::open(&data_dir.join("train.bin"))?;
    let val_ds = ShardDataset::open(&data_dir.join("val.bin"))?;
    let backend = Backend::new_on_device(device_kind, 0)?;

    println!(
        "Device: {} | Arch: {:?} | Opt: {} | Sched: {} | Train tokens: {} | Val tokens: {}",
        backend.device_name(),
        cfg.model.arch,
        cfg.train.optimizer,
        cfg.train.lr_schedule,
        train_ds.len(),
        val_ds.len()
    );

    let (model, start_step, mut best_val_loss) = load_or_init_model(cfg, &backend)?;
    let params = model.parameters();
    println!(
        "Model parameters: {:.2}M ({} tensors, ckpt={}, start_step={start_step})",
        model.num_parameters() as f64 / 1e6,
        params.len(),
        cfg.model.checkpoint_activations
    );

    let mut opt = build_optimizer(cfg, &backend, &model, &params)?;
    let mut rng = ChaCha8Rng::seed_from_u64(cfg.train.seed.wrapping_add(start_step as u64));
    let start_time = Instant::now();
    let max_secs = cfg.train.max_minutes * 60.0;
    let tokens_per_step =
        cfg.train.batch_size * cfg.model.block_size * cfg.train.grad_accum_steps;

    let pb = ProgressBar::new(cfg.train.max_steps as u64);
    pb.set_style(
        ProgressStyle::with_template(
            "{spinner:.green} [{elapsed_precise}] [{bar:30.cyan/blue}] {pos}/{len} ({eta}) {msg}",
        )
        .unwrap()
        .progress_chars("=> "),
    );

    for step in start_step..cfg.train.max_steps {
        let elapsed_secs = start_time.elapsed().as_secs_f64();
        if max_secs > 0.0 && elapsed_secs >= max_secs {
            pb.println(format!(
                "Reached max_minutes ({:.1}m) at step {step}; saving checkpoint and stopping cleanly.",
                cfg.train.max_minutes
            ));
            model.save_checkpoint(&out_dir.join("latest.ckpt"), step, best_val_loss)?;
            break;
        }

        let step_t0 = Instant::now();
        model.zero_grad()?;
        let mut step_loss = 0.0f32;
        let loss_scale = 1.0f32 / (cfg.train.grad_accum_steps as f32);

        for micro in 0..cfg.train.grad_accum_steps {
            let (x_host, y_host) =
                train_ds.sample_batch(cfg.train.batch_size, cfg.model.block_size, &mut rng)?;
            let x_dev = Arc::new(backend.from_u32(&x_host)?);
            let y_dev = backend.from_u32(&y_host)?;

            let mut tape = Tape::new();
            let seed = cfg
                .train
                .seed
                .wrapping_add((step as u64) * 1024 + micro as u64);
            let logits = model.forward(
                Some(&mut tape),
                &x_dev,
                cfg.train.batch_size,
                cfg.model.block_size,
                seed,
            )?;
            let (loss, d_logits) = ops::cross_entropy_loss(&logits, &y_dev, true, loss_scale)?;
            step_loss += loss * loss_scale;
            if let Some(dl) = d_logits {
                tape.backward(&logits, dl)?;
            }
        }

        let lr = schedule_lr(
            &cfg.train.lr_schedule,
            step,
            cfg.train.warmup_steps,
            cfg.train.stable_steps,
            cfg.train.max_steps,
            cfg.train.learning_rate,
            cfg.train.min_lr,
        );
        let gnorm = opt.step(&params, lr, cfg.train.grad_clip)?;
        backend.synchronize()?;

        let dt = step_t0.elapsed().as_secs_f64().max(1e-6);
        let tok_s = (tokens_per_step as f64) / dt;
        let vram_str = match backend.vram_info() {
            Some((free, total)) => format!(
                " | vram {:.0}/{:.0}MB",
                (total - free) as f64 / (1024.0 * 1024.0),
                total as f64 / (1024.0 * 1024.0)
            ),
            None => String::new(),
        };

        pb.set_position((step + 1) as u64);
        pb.set_message(format!(
            "loss {step_loss:.4} | lr {lr:.2e} | gn {gnorm:.2} | {tok_s:.0} tok/s{vram_str}"
        ));

        let is_last = step + 1 == cfg.train.max_steps;
        if (cfg.train.eval_interval > 0 && (step + 1) % cfg.train.eval_interval == 0) || is_last {
            let bpb = eval_bpb(
                &model,
                &val_ds,
                tokenizer,
                cfg.train.batch_size,
                cfg.train.eval_batches,
                cfg.train.seed + step as u64,
            )?;
            let val_loss = bpb.val_loss_nats;
            let marker = if val_loss < best_val_loss {
                best_val_loss = val_loss;
                model.save_checkpoint(&out_dir.join("best.ckpt"), step + 1, best_val_loss)?;
                " [NEW BEST]"
            } else {
                ""
            };
            model.save_checkpoint(&out_dir.join("latest.ckpt"), step + 1, best_val_loss)?;
            pb.println(format!(
                "step {:>5} | train_loss {step_loss:.4} | val_loss {val_loss:.4} | val_bpb {:.4}{marker}",
                step + 1,
                bpb.val_bpb
            ));
        }

        if cfg.train.sample_interval > 0 && (step + 1) % cfg.train.sample_interval == 0 {
            let mut sampled = String::new();
            let sp = SamplingParams {
                max_tokens: cfg.train.sample_tokens,
                temperature: 0.8,
                top_k: 40,
                top_p: 0.95,
                repetition_penalty: 1.05,
                stop_on_eot: true,
                seed: cfg.train.seed + step as u64,
            };
            generate_text(&model, tokenizer, &cfg.train.sample_prompt, &sp, |chunk| {
                sampled.push_str(chunk);
            })?;
            pb.println(format!(
                "\n--- Sample @ step {} ---\n{}{}\n------------------------\n",
                step + 1,
                cfg.train.sample_prompt,
                sampled
            ));
        }
    }

    pb.finish_with_message(format!("Done! Best val_loss: {best_val_loss:.4}"));
    Ok(())
}

/// Multi-GPU synchronous data-parallel training across `gpus` devices (`gpus >= 2`).
fn train_data_parallel(
    cfg: &AppConfig,
    device_kind: DeviceKind,
    gpus: usize,
    data_dir: &Path,
    out_dir: &Path,
    tokenizer: &BpeTokenizer,
) -> Result<()> {
    let shared = Arc::new(SharedDpState {
        barrier: Barrier::new(gpus),
        worker_grads: Mutex::new((0..gpus).map(|_| None).collect()),
        worker_losses: Mutex::new(vec![0.0f32; gpus]),
        avg_grads: Mutex::new(Vec::new()),
        stop_flag: Mutex::new(false),
    });

    let results: Vec<Result<()>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(gpus);
        for rank in 0..gpus {
            let shared_c = shared.clone();
            handles.push(s.spawn(move || -> Result<()> {
                let ordinal = if device_kind == DeviceKind::Cuda { rank } else { 0 };
                let backend = Backend::new_on_device(device_kind, ordinal)?;
                let train_ds = ShardDataset::open(&data_dir.join("train.bin"))?;
                let val_ds = if rank == 0 {
                    Some(ShardDataset::open(&data_dir.join("val.bin"))?)
                } else {
                    None
                };

                let (model, start_step, mut best_val_loss) = load_or_init_model(cfg, &backend)?;
                let params = model.parameters();
                let mut opt = build_optimizer(cfg, &backend, &model, &params)?;

                if rank == 0 {
                    println!(
                        "Data-Parallel x{gpus} ({}) | Arch: {:?} | Opt: {} | Sched: {} | Params: {:.2}M | Train tokens: {}",
                        backend.device_name(),
                        cfg.model.arch,
                        cfg.train.optimizer,
                        cfg.train.lr_schedule,
                        model.num_parameters() as f64 / 1e6,
                        train_ds.len()
                    );
                }

                let mut rng = ChaCha8Rng::seed_from_u64(
                    cfg.train
                        .seed
                        .wrapping_add((rank as u64 + 1) * 0x9e37_79b9 + start_step as u64),
                );
                let start_time = Instant::now();
                let max_secs = cfg.train.max_minutes * 60.0;
                let global_tokens_per_step =
                    gpus * cfg.train.batch_size * cfg.model.block_size * cfg.train.grad_accum_steps;

                let pb = if rank == 0 {
                    let p = ProgressBar::new(cfg.train.max_steps as u64);
                    p.set_style(
                        ProgressStyle::with_template(
                            "{spinner:.green} [{elapsed_precise}] [{bar:30.cyan/blue}] {pos}/{len} ({eta}) {msg}",
                        )
                        .unwrap()
                        .progress_chars("=> "),
                    );
                    Some(p)
                } else {
                    None
                };

                for step in start_step..cfg.train.max_steps {
                    if rank == 0 && max_secs > 0.0 && start_time.elapsed().as_secs_f64() >= max_secs {
                        *shared_c.stop_flag.lock().unwrap() = true;
                        if let Some(p) = &pb {
                            p.println(format!(
                                "Reached max_minutes ({:.1}m) at step {step}; saving checkpoint.",
                                cfg.train.max_minutes
                            ));
                        }
                        model.save_checkpoint(&out_dir.join("latest.ckpt"), step, best_val_loss)?;
                    }
                    shared_c.barrier.wait();
                    if *shared_c.stop_flag.lock().unwrap() {
                        break;
                    }

                    let step_t0 = Instant::now();
                    model.zero_grad()?;
                    let mut local_loss = 0.0f32;
                    let loss_scale = 1.0f32 / (cfg.train.grad_accum_steps as f32);

                    for micro in 0..cfg.train.grad_accum_steps {
                        let (x_host, y_host) = train_ds.sample_batch(
                            cfg.train.batch_size,
                            cfg.model.block_size,
                            &mut rng,
                        )?;
                        let x_dev = Arc::new(backend.from_u32(&x_host)?);
                        let y_dev = backend.from_u32(&y_host)?;
                        let mut tape = Tape::new();
                        let seed = cfg
                            .train
                            .seed
                            .wrapping_add((step as u64) * 1024 + (rank as u64) * 128 + micro as u64);
                        let logits = model.forward(
                            Some(&mut tape),
                            &x_dev,
                            cfg.train.batch_size,
                            cfg.model.block_size,
                            seed,
                        )?;
                        let (loss, dl) = ops::cross_entropy_loss(&logits, &y_dev, true, loss_scale)?;
                        local_loss += loss * loss_scale;
                        if let Some(d_logits) = dl {
                            tape.backward(&logits, d_logits)?;
                        }
                    }

                    // Gather local parameter gradients to host
                    let mut local_grads_host = Vec::with_capacity(params.len());
                    for p in &params {
                        let g_vec = p
                            .grad_to_vec()?
                            .unwrap_or_else(|| vec![0.0f32; p.numel()]);
                        local_grads_host.push(g_vec);
                    }
                    {
                        shared_c.worker_grads.lock().unwrap()[rank] = Some(local_grads_host);
                        shared_c.worker_losses.lock().unwrap()[rank] = local_loss;
                    }
                    shared_c.barrier.wait();

                    // Rank 0 averages gradients across all GPUs
                    if rank == 0 {
                        let mut wg = shared_c.worker_grads.lock().unwrap();
                        let inv_gpus = 1.0f32 / (gpus as f32);
                        let mut avg = wg[0].take().unwrap();
                        for r in 1..gpus {
                            let other = wg[r].take().unwrap();
                            for (dst_p, src_p) in avg.iter_mut().zip(other.iter()) {
                                for (d, &s) in dst_p.iter_mut().zip(src_p.iter()) {
                                    *d += s;
                                }
                            }
                        }
                        for dst_p in &mut avg {
                            for d in dst_p.iter_mut() {
                                *d *= inv_gpus;
                            }
                        }
                        *shared_c.avg_grads.lock().unwrap() = avg;
                    }
                    shared_c.barrier.wait();

                    // Upload averaged gradients back to every device replica
                    {
                        let avg_ref = shared_c.avg_grads.lock().unwrap();
                        for (p, g_host) in params.iter().zip(avg_ref.iter()) {
                            *p.grad_mut() = Some(backend.from_f32(g_host)?);
                        }
                    }

                    let lr = schedule_lr(
                        &cfg.train.lr_schedule,
                        step,
                        cfg.train.warmup_steps,
                        cfg.train.stable_steps,
                        cfg.train.max_steps,
                        cfg.train.learning_rate,
                        cfg.train.min_lr,
                    );
                    let gnorm = opt.step(&params, lr, cfg.train.grad_clip)?;
                    backend.synchronize()?;

                    if rank == 0 {
                        let mean_loss =
                            shared_c.worker_losses.lock().unwrap().iter().sum::<f32>() / (gpus as f32);
                        let dt = step_t0.elapsed().as_secs_f64().max(1e-6);
                        let tok_s = (global_tokens_per_step as f64) / dt;
                        let vram_str = match backend.vram_info() {
                            Some((free, total)) => format!(
                                " | vram {:.0}/{:.0}MB",
                                (total - free) as f64 / (1024.0 * 1024.0),
                                total as f64 / (1024.0 * 1024.0)
                            ),
                            None => String::new(),
                        };
                        if let Some(p) = &pb {
                            p.set_position((step + 1) as u64);
                            p.set_message(format!(
                                "loss {mean_loss:.4} | lr {lr:.2e} | gn {gnorm:.2} | {tok_s:.0} tok/s{vram_str}"
                            ));
                        }

                        let is_last = step + 1 == cfg.train.max_steps;
                        if (cfg.train.eval_interval > 0 && (step + 1) % cfg.train.eval_interval == 0)
                            || is_last
                        {
                            let vds = val_ds.as_ref().unwrap();
                            let bpb = eval_bpb(
                                &model,
                                vds,
                                tokenizer,
                                cfg.train.batch_size,
                                cfg.train.eval_batches,
                                cfg.train.seed + step as u64,
                            )?;
                            let val_loss = bpb.val_loss_nats;
                            let marker = if val_loss < best_val_loss {
                                best_val_loss = val_loss;
                                model.save_checkpoint(
                                    &out_dir.join("best.ckpt"),
                                    step + 1,
                                    best_val_loss,
                                )?;
                                " [NEW BEST]"
                            } else {
                                ""
                            };
                            model.save_checkpoint(
                                &out_dir.join("latest.ckpt"),
                                step + 1,
                                best_val_loss,
                            )?;
                            if let Some(p) = &pb {
                                p.println(format!(
                                    "step {:>5} | train_loss {mean_loss:.4} | val_loss {val_loss:.4} | val_bpb {:.4}{marker}",
                                    step + 1,
                                    bpb.val_bpb
                                ));
                            }
                        }

                        if cfg.train.sample_interval > 0
                            && (step + 1) % cfg.train.sample_interval == 0
                        {
                            let mut sampled = String::new();
                            let sp = SamplingParams {
                                max_tokens: cfg.train.sample_tokens,
                                temperature: 0.8,
                                top_k: 40,
                                top_p: 0.95,
                                repetition_penalty: 1.05,
                                stop_on_eot: true,
                                seed: cfg.train.seed + step as u64,
                            };
                            generate_text(&model, tokenizer, &cfg.train.sample_prompt, &sp, |chunk| {
                                sampled.push_str(chunk);
                            })?;
                            if let Some(p) = &pb {
                                p.println(format!(
                                    "\n--- Sample @ step {} ---\n{}{}\n------------------------\n",
                                    step + 1,
                                    cfg.train.sample_prompt,
                                    sampled
                                ));
                            }
                        }
                    }
                }

                if let Some(p) = pb {
                    p.finish_with_message(format!("Done! Best val_loss: {best_val_loss:.4}"));
                }
                Ok(())
            }));
        }

        handles
            .into_iter()
            .map(|h| h.join().map_err(|_| Error::Backend("worker thread panicked".into()))?)
            .collect()
    });

    for r in results {
        r?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::loader::write_shard;
    use crate::model::{ArchKind, ModelConfig, TrainConfig};

    #[test]
    fn test_single_batch_overfit() {
        let be = Backend::cpu();
        let cfg = ModelConfig {
            vocab_size: 32,
            block_size: 16,
            n_layer: 2,
            n_head: 2,
            n_embd: 32,
            dropout: 0.0,
            tie_weights: true,
            ..Default::default()
        };
        let model = Model::new(&be, cfg, 7).unwrap();
        let params = model.parameters();
        let mut adamw = AdamW::new(&be, &params, 0.9, 0.95, 1e-8, 0.0).unwrap();

        let seq: Vec<u32> = (0..17).map(|i| (i * 3 + 1) % 32).collect();
        let x = Arc::new(be.from_u32(&seq[..16]).unwrap());
        let y = be.from_u32(&seq[1..17]).unwrap();

        let mut first_loss = 0.0;
        let mut last_loss = 0.0;
        for step in 0..80 {
            model.zero_grad().unwrap();
            let mut tape = Tape::new();
            let logits = model.forward(Some(&mut tape), &x, 1, 16, step as u64).unwrap();
            let (loss, dl) = ops::cross_entropy_loss(&logits, &y, true, 1.0).unwrap();
            if step == 0 {
                first_loss = loss;
            }
            last_loss = loss;
            tape.backward(&logits, dl.unwrap()).unwrap();
            adamw.step(&params, 5e-3, 1.0).unwrap();
        }

        assert!(
            first_loss > 2.5 && last_loss < 0.15,
            "expected overfit from >2.5 to <0.15, got {first_loss:.4} -> {last_loss:.4}"
        );
    }

    #[test]
    fn test_modern_muon_overfit() {
        let be = Backend::cpu();
        let cfg = ModelConfig {
            arch: ArchKind::Modern,
            vocab_size: 32,
            block_size: 16,
            n_layer: 2,
            n_head: 4,
            n_kv_head: Some(2),
            n_embd: 16,
            d_ff: Some(32),
            rope_theta: 10000.0,
            dropout: 0.0,
            tie_weights: true,
            checkpoint_activations: true,
        };
        let model = Model::new(&be, cfg, 11).unwrap();
        let params = model.parameters();
        let excluded = match &model {
            Model::Modern(m) => vec![m.wte.id()],
            _ => vec![],
        };
        let mut muon = MuonHybrid::new(&be, &params, &excluded, 0.9, 0.95, 1e-8, 0.0).unwrap();

        let seq: Vec<u32> = (0..17).map(|i| (i * 5 + 3) % 32).collect();
        let x = Arc::new(be.from_u32(&seq[..16]).unwrap());
        let y = be.from_u32(&seq[1..17]).unwrap();

        let mut first_loss = 0.0;
        let mut last_loss = 0.0;
        for step in 0..80 {
            model.zero_grad().unwrap();
            let mut tape = Tape::new();
            let logits = model.forward(Some(&mut tape), &x, 1, 16, step as u64).unwrap();
            let (loss, dl) = ops::cross_entropy_loss(&logits, &y, true, 1.0).unwrap();
            if step == 0 {
                first_loss = loss;
            }
            last_loss = loss;
            tape.backward(&logits, dl.unwrap()).unwrap();
            muon.step(&params, 6e-3, 1.0).unwrap();
        }

        assert!(
            first_loss > 2.5 && last_loss < 0.25,
            "expected Modern+Muon overfit from >2.5 to <0.25, got {first_loss:.4} -> {last_loss:.4}"
        );
    }

    #[test]
    fn test_data_parallel_2worker_training() {
        let base = std::env::temp_dir().join("rust_gpt_dp_test");
        let _ = std::fs::remove_dir_all(&base);
        let data_dir = base.join("data");
        let out_dir = base.join("out");
        std::fs::create_dir_all(&data_dir).unwrap();

        let corpus = "fn main() { println!(\"hello\"); }\n".repeat(40);
        let tok = BpeTokenizer::train(&corpus, 320).unwrap();
        tok.save(&data_dir.join("tokenizer.json")).unwrap();
        let ids = tok.encode(&corpus);
        write_shard(&data_dir.join("train.bin"), &ids).unwrap();
        write_shard(&data_dir.join("val.bin"), &ids).unwrap();

        let cfg = AppConfig {
            model: ModelConfig {
                arch: ArchKind::Modern,
                vocab_size: 320,
                block_size: 16,
                n_layer: 2,
                n_head: 2,
                n_kv_head: Some(1),
                n_embd: 16,
                d_ff: Some(32),
                rope_theta: 10000.0,
                dropout: 0.0,
                tie_weights: true,
                checkpoint_activations: false,
            },
            train: TrainConfig {
                data_dir: data_dir.to_string_lossy().into_owned(),
                out_dir: out_dir.to_string_lossy().into_owned(),
                device: "cpu".into(),
                gpus: 2,
                resume: None,
                optimizer: "muon".into(),
                lr_schedule: "wsd".into(),
                stable_steps: None,
                sft_mode: false,
                batch_size: 2,
                grad_accum_steps: 1,
                max_steps: 10,
                max_minutes: 5.0,
                learning_rate: 4e-3,
                min_lr: 4e-4,
                warmup_steps: 2,
                weight_decay: 0.0,
                beta1: 0.9,
                beta2: 0.95,
                grad_clip: 1.0,
                eval_interval: 10,
                eval_batches: 2,
                sample_interval: 0,
                sample_prompt: "fn".into(),
                sample_tokens: 8,
                seed: 42,
            },
        };

        train(&cfg).unwrap();
        assert!(out_dir.join("best.ckpt").exists());
        let _ = std::fs::remove_dir_all(&base);
    }
}
