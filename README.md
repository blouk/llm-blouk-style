# blouk

100% local, private **SDXL QLoRA** fine-tuning and image generation studio designed for training a personal art style on ~1,000 drawings using an **8 GB VRAM** NVIDIA GPU (such as an RTX 3060 Ti) under Linux or WSL2.

## Features

- **100% Local & Private**: Auto-captioning (`Florence-2-base-ft`), two-stage pre-caching, 4-bit NF4 QLoRA training, and image generation all run locally. Once base weights are cached from Hugging Face, nothing leaves your machine.
- **Built for 8 GB VRAM / 8 GB WSL2 RAM**:
  - Two-stage disk caching (VAE latents, then dual-CLIP text embeddings) so neither VAE nor text encoders occupy VRAM during training.
  - 4-bit NF4 quantized SDXL UNet (`bitsandbytes`) + `bfloat16` compute + gradient checkpointing + `AdamW8bit`.
  - Lazy disk-backed dataset streaming and deterministic staged offload during inference.
- **Tuned for Homogeneous Black & White Drawings**:
  - Composites transparent PNGs onto clean white paper (`#FFFFFF`).
  - Strips generic style/medium boilerplate from captions (`"black and white drawing of"`, `"ink sketch of"`, etc.) so your aesthetic binds cleanly to your trigger token (`BloukStyle`).
  - Uses Min-SNR gamma (`5.0`), noise offset (`0.04` for crisp whites and deep blacks), and 10% caption dropout.
- **CLI + Local Web UI**: Full Typer CLI (`blouk`) and Gradio Web UI with **Generate**, **Gallery** (embedded PNG metadata), and **Caption Inspector / Editor**.
- **Standard LoRA Output**: Exports standard Diffusers/PEFT `pytorch_lora_weights.safetensors` files compatible with Diffusers, ComfyUI, and Forge.

## Quickstart

### 1. Install Environment

```bash
uv sync
uv run blouk doctor
```

> **WSL2 Memory Tip**: Even though `blouk` is engineered to stay under ~3.5 GB system RAM, if your Windows host has 16 GB+ RAM, increasing WSL2 memory in `C:\Users\<you>\.wslconfig` provides extra safety headroom:
>
> ```ini
> [wsl2]
> memory=12GB
> swap=8GB
> ```

### 2. Add Your Drawings

Drop your raw drawings (`.png`, `.jpg`, `.webp`, `.bmp`, `.tiff`) into `data/raw/` (nested folders are supported; original files in `data/raw/` are never modified or deleted).

### 3. Run the Pipeline

```bash
# 1. Validate, fix EXIF, composite transparent PNGs onto white, deduplicate, and assign SDXL buckets
uv run blouk prepare

# 2. Generate local content captions with Florence-2-base-ft and inject "BloukStyle"
uv run blouk caption

# (Optional) Inspect or edit generated captions in the local Web UI before caching
uv run blouk ui

# 3. Pre-encode VAE latents and dual-CLIP embeddings to disk
uv run blouk cache

# 4. Train the SDXL QLoRA (resumable with --resume if interrupted with Ctrl+C)
uv run blouk train

# 5. Compare saved checkpoints side-by-side on fixed prompts & seeds
uv run blouk eval --run blouk-sdxl-lora-v1

# 6. Generate images via CLI or launch the Web UI
uv run blouk generate "a quiet lighthouse on a rocky cliff" --lora models/blouk-sdxl-lora-v1/checkpoint-2500
uv run blouk ui
```

### Fast Smoke Test (~20 Drawings)

Before running a multi-hour full training session on 1,000 drawings, test the full pipeline with ~20 images:

```bash
uv run blouk prepare
uv run blouk caption
uv run blouk cache
uv run blouk train --epochs 1 --save-every 5
```

## Configuration

All defaults live in `configs/default.yaml`. Every CLI command accepts `--config path/to/custom.yaml` plus targeted overrides (e.g., `--epochs`, `--lr`, `--resolution`, `--lora`, `--scale`).

## Offline Mode

After the first run caches Hugging Face base models locally, you can force strict offline execution:

```bash
HF_HUB_OFFLINE=1 uv run blouk ui
```

## Development & Tests

```bash
uv run ruff check src tests
uv run pytest -v
```
