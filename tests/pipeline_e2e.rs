use std::fs;

use rust_gpt::backend::Backend;
use rust_gpt::data::prepare_corpus;
use rust_gpt::generate::{generate_text, SamplingParams};
use rust_gpt::model::{AppConfig, Model, ModelConfig, TrainConfig};
use rust_gpt::tokenizer::BpeTokenizer;
use rust_gpt::train;

#[test]
fn test_end_to_end_prepare_train_checkpoint_generate() {
    let base = std::env::temp_dir().join("rust_gpt_e2e");
    let _ = fs::remove_dir_all(&base);
    let raw_file = base.join("shakespeare_mini.txt");
    let data_dir = base.join("data");
    let out_dir = base.join("ckpt");
    fs::create_dir_all(&base).unwrap();

    let snippet = "ROMEO:\nO Romeo, Romeo! wherefore art thou Romeo?\nJULIET:\nIt is the east, and Juliet is the sun.\n";
    fs::write(&raw_file, snippet.repeat(60)).unwrap();

    let stats = prepare_corpus(&raw_file, &data_dir, 320, None, 0.1).unwrap();
    assert!(stats.train_tokens > 100);

    let cfg = AppConfig {
        model: ModelConfig {
            vocab_size: 320,
            block_size: 16,
            n_layer: 2,
            n_head: 2,
            n_embd: 32,
            dropout: 0.0,
            tie_weights: true,
            ..Default::default()
        },
        train: TrainConfig {
            data_dir: data_dir.to_string_lossy().into_owned(),
            out_dir: out_dir.to_string_lossy().into_owned(),
            device: "cpu".into(),
            gpus: 1,
            resume: None,
            optimizer: "adamw".into(),
            lr_schedule: "cosine".into(),
            stable_steps: None,
            sft_mode: false,
            batch_size: 4,
            grad_accum_steps: 1,
            max_steps: 15,
            max_minutes: 5.0,
            learning_rate: 3e-3,
            min_lr: 3e-4,
            warmup_steps: 3,
            weight_decay: 0.01,
            beta1: 0.9,
            beta2: 0.95,
            grad_clip: 1.0,
            eval_interval: 15,
            eval_batches: 2,
            sample_interval: 0,
            sample_prompt: "ROMEO:".into(),
            sample_tokens: 16,
            seed: 42,
        },
    };

    train::train(&cfg).unwrap();
    let best_ckpt = out_dir.join("best.ckpt");
    assert!(best_ckpt.exists());

    let be = Backend::cpu();
    let (model, meta) = Model::load_checkpoint(&be, &best_ckpt).unwrap();
    assert_eq!(meta.step, 15);
    let tok = BpeTokenizer::load(&data_dir.join("tokenizer.json")).unwrap();
    let mut out = String::new();
    let sp = SamplingParams {
        max_tokens: 20,
        temperature: 0.8,
        top_k: 20,
        top_p: 0.95,
        repetition_penalty: 1.0,
        stop_on_eot: true,
        seed: 7,
    };
    let gen_ids = generate_text(&model, &tok, "ROMEO:", &sp, |chunk| out.push_str(chunk)).unwrap();
    assert!(!gen_ids.is_empty());
    assert!(!out.is_empty());

    let _ = fs::remove_dir_all(&base);
}
