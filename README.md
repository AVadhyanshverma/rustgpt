# rustgpt

A complete GPT-2 & Modern Small Language Model (SLM) stack built **from scratch in Rust + CUDA** (`cudarc`, `cuBLAS`, and custom `sm_75` PTX kernels).

## Highlights
- **Custom English + Code Byte-Level BPE Tokenizer** ([src/tokenizer/bpe.rs](src/tokenizer/bpe.rs))
- **Reverse-Mode Autograd Engine & Custom CUDA Kernels** ([kernels/gpt_kernels.cu](kernels/gpt_kernels.cu), [src/autograd/](src/autograd/ops.rs))
- **V1 GPT-2** (`shakespeare-hq`, 12.32M params) + **V2 Modern ~27M SLM** (`15L × 384D`, **RMSNorm**, **RoPE**, **QK-Norm**, **GQA 6:2**, **SwiGLU**, **Activation Checkpointing**, **KV-Cache** inference)
- **Muon** (5-step Newton-Schulz via SGEMM) + **AdamW**, **WSD / Cosine LR**, **BPB + Multiple-Choice Eval**, **Loss-Masked SFT**, and **Multi-GPU Data-Parallel (`--gpus`)**
- **Kaggle 2× T4 Notebook** ([notebooks/train_modern_27m_kaggle_2xt4.ipynb](notebooks/train_modern_27m_kaggle_2xt4.ipynb)) + streaming HF mixer ([scripts/prepare_hf_mix.py](scripts/prepare_hf_mix.py))

## Quick Start
```bash
cargo test --all-targets
cargo build --release
./target/release/rust-gpt check-gpu
./target/release/rust-gpt data prepare-shakespeare
./target/release/rust-gpt train --config configs/shakespeare.toml
./target/release/rust-gpt generate --checkpoint checkpoints/shakespeare/best.ckpt --interactive
```
