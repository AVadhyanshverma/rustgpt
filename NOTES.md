# rust-gpt Engineering Notes

## Hardware & Environment
- **GPU**: NVIDIA GeForce GTX 1650 (Turing `sm_75`, 4,096 MiB GDDR5 VRAM)
- **CPU**: 12th Gen Intel Core i7-12700F (20 threads), 15 GiB RAM
- **CUDA**: NVIDIA driver `620.73.04` / CUDA UMD `13.5` (`cudarc 0.19` with `cuda-13040` + `dynamic-loading`).
  - **Action required for GPU runs**: install `sudo pacman -S cuda` (Arch `extra/cuda 13.5.0-1`) so `nvcc` and `libcublas.so.13` are available.

## Architecture Summary
- **`src/tokenizer/bpe.rs`**: Custom English-tuned Byte-Level BPE trainer (`DEFAULT_PATTERN` handling contractions, leading-space words, 1–3 digit numbers, punctuation/code, indentation) + `<|endoftext|>` special token + parallel encoding.
- **`src/data/`**: TinyShakespeare downloader/preparer & generic `.txt`/`.md`/`.jsonl`/code corpus preparer (`prepare.rs`) + zero-copy `memmap2` binary shard loader (`loader.rs`).
- **`kernels/gpt_kernels.cu` + `src/backend/`**: Custom FP32 CUDA kernels (`embedding`, `layernorm`, `gelu`, `split_qkv`, `merge_heads`, `causal_softmax`, `cross_entropy_forward_backward`, `dropout`, `adamw_step`, `sum_squares_partial`, `scale_buffer`) + `cuBLAS` `sgemm` / `gemm_strided_batched`, paired with an exact FP32 CPU reference backend.
- **`src/autograd/`**: Reverse-mode `Tape` + `Tensor` releasing intermediate activation buffers immediately during `backward()`.
- **`src/model/`**: Weight-tied Pre-LayerNorm GPT-2 with residual init scaling (`0.02 / sqrt(2 * n_layer)`), binary checkpoints (`RGPTCKPT`). Default `configs/shakespeare.toml` (`shakespeare-hq`): `vocab=4096, ctx=256, 6L/6H/384D` (**12.4M params**, ~520 MB VRAM, `max_minutes = 18.0`).
- **`src/train/` & `src/generate/`**: AdamW with decoupled 2D-only weight decay, cosine LR + warmup, global gradient norm clipping, gradient accumulation, Temperature / Top-K / Top-P / Repetition-Penalty streaming sampler, and interactive REPL.

## Verification Log
- [x] `cargo test --all-targets`: 15/15 unit tests + 1/1 E2E integration test passed (`tokenizer`, `data`, `backend`, `autograd` finite-difference gradient checks including weight-tied `wte`, `model` checkpoint roundtrip, `optimizer` cosine LR, `trainer` single-batch overfit, `sampler`, and full E2E `pipeline_e2e`).
- [x] `cargo run --release -- data prepare-shakespeare`: prepared `data/shakespeare/` (`1,115,394` raw bytes -> `317,607` tokens (`285,846` train / `31,761` val) at `4,096` vocab, **3.51 chars/token** compression).
- [x] `cargo run --release -- check-gpu`: verified **NVIDIA GeForce GTX 1650** (`3238.6 MiB free / 3726.4 MiB total`) and `cuBLAS + PTX` smoke test (`OK`).
- [x] Full 18-minute GPU run (`configs/shakespeare.toml`, 12.32M params, GTX 1650):
  - Speed: **~11.5k–12.6k tok/s**, **808–951 / 3,726 MB VRAM**, stopped cleanly at `max_minutes = 18.0` (step `1469`).
  - `val_loss` curve: `5.2009` (step 200) → `4.9632` (step 400) → **`4.8550` [NEW BEST]** (step 600, ~7 min), then overfits TinyShakespeare's 285k train tokens (`4.9345` → `5.2071` while `train_loss` drops to `2.64`).
  - `checkpoints/shakespeare/best.ckpt` (step 600) generates coherent multi-speaker Shakespearean verse (`ROMEO:`, `MERCUTIO:`, `BENVOLIO:`).

- [x] **V2 Modern 27M SLM Verification**:
  - `cargo test --all-targets`: **25/25 unit tests + 1/1 E2E test passed** (`RMSNorm`, `SwiGLU`, `RoPE`, `QK-Norm`, `GQA`, masked cross-entropy, CUDA parity on GTX 1650, finite-diff gradients, activation checkpointing grad equivalence, CPU+GPU KV-cache exactness, WSD LR, Newton-Schulz Muon, BPB & MC eval, masked SFT, and 2-worker data-parallel sync).
  - V1 `checkpoints/shakespeare/best.ckpt` BPB eval: `loss = 4.9287 nats | BPB = 2.0976 | 3.39 bytes/token`.
  - V2 `configs/modern_27m.toml` (`26.75M` params, `15L x 384D`, `GQA 6:2`, `SwiGLU 1024`, `RoPE`, `QK-Norm`, `Muon + WSD`, `checkpoint_activations = true`, `ctx = 512`) GTX 1650 smoke benchmark: **~3,567 tok/s**, **1,209 / 3,726 MB VRAM**.
- [x] **Multi-GPU & Kaggle 2× T4 Support**:
  - Added `Backend::new_on_device`, `Backend::cuda_device_count`, `--gpus` synchronous data-parallel gradient averaging in [src/train/trainer.rs](file:///home/adhyansh/Projects/rust-ai/src/train/trainer.rs), and `--resume` checkpoint continuation.
  - Added [configs/modern_27m_kaggle_2xt4.toml](file:///home/adhyansh/Projects/rust-ai/configs/modern_27m_kaggle_2xt4.toml), [scripts/prepare_hf_mix.py](file:///home/adhyansh/Projects/rust-ai/scripts/prepare_hf_mix.py) (streams & mixes all 8 datasets in `data_i_think.txt` + SFT pairs), and [notebooks/train_modern_27m_kaggle_2xt4.ipynb](file:///home/adhyansh/Projects/rust-ai/notebooks/train_modern_27m_kaggle_2xt4.ipynb).

- [x] **Weight Surgery & Mechanistic Probe (`src/weights/mod.rs`)**:
  - `cargo test --all-targets`: **27/27 unit tests + 1/1 E2E test passed** (`test_merge_diff_and_slerp`, `test_head_neuron_prune_and_quantize_surgery`).
  - Live `weights diff` (`best.ckpt` vs `sft_final.ckpt`): SFT shifted early attention `blocks.0.attn.w_v` (`56.64%`), `blocks.1.attn.w_v` (`46.99%`), `wte.weight` (`38.58%`), and late MLP gates `blocks.12..14.mlp.w_gate` (`~31.5%`).
  - Live `weights probe` + neuron surgery: top SwiGLU neurons (`14:222`, `8:369`, `7:944`) causally shifted generation when ablated vs. amplified (`4x`), and `INT8` per-row quantization preserved coherent prose.

## Quick Commands
```bash
# 1. Verify GPU + cuBLAS + PTX kernels
cargo run --release -- check-gpu

# 2. Prepare custom dataset (Wikipedia / code / TinyStories)
./target/release/rust-gpt data prepare --input /path/to/corpus --out data/wiki_code --vocab-size 8192

# 3. Pretrain 27M Modern SLM (Muon + WSD + Activation Checkpointing)
./target/release/rust-gpt train --config configs/modern_27m.toml

# 4. Supervised Fine-Tuning (loss-masked on prompt)
./target/release/rust-gpt sft --checkpoint checkpoints/modern_27m/best.ckpt --tokenizer data/wiki_code/tokenizer.json --data sft_tasks.jsonl --out-dir checkpoints/modern_27m_sft

# 5. Evaluate BPB & multiple-choice benchmarks
./target/release/rust-gpt eval --checkpoint checkpoints/modern_27m/best.ckpt --tokenizer data/wiki_code/tokenizer.json --val-bin data/wiki_code/val.bin --tasks bench.jsonl

# 6. KV-Cache accelerated interactive generation
./target/release/rust-gpt generate --checkpoint checkpoints/modern_27m/best.ckpt --tokenizer data/wiki_code/tokenizer.json --interactive
```
