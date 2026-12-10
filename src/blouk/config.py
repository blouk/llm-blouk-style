"""Typed configuration models and local hardware diagnostics for blouk."""

from __future__ import annotations

import importlib.metadata
import platform
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


class ProjectConfig(BaseModel):
    """Top-level project identity and pretrained model references."""

    name: str = "blouk"
    trigger_token: str = "BloukStyle"
    base_model_id: str = "stabilityai/stable-diffusion-xl-base-1.0"
    vae_model_id: str = "madebyollin/sdxl-vae-fp16-fix"
    caption_model_id: str = "florence-community/Florence-2-base-ft"

    @field_validator("trigger_token")
    @classmethod
    def validate_trigger_token(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("trigger_token must not be empty")
        return cleaned


class PathsConfig(BaseModel):
    """Workspace directory layout for datasets, caches, checkpoints, and outputs."""

    raw_dir: Path = Path("data/raw")
    prepared_dir: Path = Path("data/prepared")
    duplicates_dir: Path = Path("data/duplicates")
    cache_dir: Path = Path("data/cache")
    models_dir: Path = Path("models")
    outputs_dir: Path = Path("outputs")

    @property
    def prepared_images_dir(self) -> Path:
        return self.prepared_dir / "images"

    @property
    def manifest_path(self) -> Path:
        return self.prepared_dir / "manifest.jsonl"

    @property
    def latents_dir(self) -> Path:
        return self.cache_dir / "latents"

    @property
    def embeddings_dir(self) -> Path:
        return self.cache_dir / "embeddings"

    def resolved(self, root_dir: Path) -> PathsConfig:
        """Return a copy with relative paths resolved against root_dir."""
        root = root_dir.resolve()

        def _resolve(p: Path) -> Path:
            return p if p.is_absolute() else (root / p)

        return PathsConfig(
            raw_dir=_resolve(self.raw_dir),
            prepared_dir=_resolve(self.prepared_dir),
            duplicates_dir=_resolve(self.duplicates_dir),
            cache_dir=_resolve(self.cache_dir),
            models_dir=_resolve(self.models_dir),
            outputs_dir=_resolve(self.outputs_dir),
        )


class PrepareConfig(BaseModel):
    """Dataset curation, normalization, and deduplication settings."""

    min_resolution: int = Field(default=384, ge=64)
    base_resolution: Literal[768, 1024] = 1024
    rgba_background: tuple[int, int, int] = (255, 255, 255)
    dedup_hamming_threshold: int = Field(default=4, ge=0, le=64)
    normalize_paper_white: bool = False
    paper_white_percentile: float = Field(default=95.0, ge=80.0, le=99.9)
    paper_black_percentile: float = Field(default=1.0, ge=0.0, le=10.0)
    paper_max_channel_spread: float = Field(default=28.0, ge=0.0, le=80.0)

    @field_validator("rgba_background")
    @classmethod
    def validate_rgb(cls, value: tuple[int, int, int]) -> tuple[int, int, int]:
        if len(value) != 3 or any(not (0 <= c <= 255) for c in value):
            raise ValueError("rgba_background must be an RGB tuple with values in 0..255")
        return value


class CaptionConfig(BaseModel):
    """Local VLM auto-captioning and style-stripping settings."""

    task_prompt: str = "<DETAILED_CAPTION>"
    strip_style_prefixes: bool = True
    max_new_tokens: int = Field(default=180, ge=16, le=512)
    skip_existing: bool = True


class TrainingConfig(BaseModel):
    """SDXL 4-bit QLoRA training hyperparameters."""

    run_name: str = "blouk-sdxl-lora-v1"
    quantize_unet_4bit: bool = True
    lora_rank: int = Field(default=16, ge=2, le=128)
    lora_alpha: int = Field(default=16, ge=1, le=256)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "to_q",
            "to_k",
            "to_v",
            "to_out.0",
            "ff.net.0.proj",
            "ff.net.2",
        ]
    )
    epochs: int = Field(default=12, ge=1)
    batch_size: int = Field(default=1, ge=1)
    gradient_accumulation_steps: int = Field(default=4, ge=1)
    learning_rate: float = Field(default=1e-4, gt=0.0)
    lr_scheduler: Literal["cosine", "constant", "linear"] = "cosine"
    lr_warmup_steps: int = Field(default=100, ge=0)
    snr_gamma: float | None = Field(default=5.0, ge=0.0)
    noise_offset: float = Field(default=0.04, ge=0.0, le=0.2)
    caption_dropout_prob: float = Field(default=0.10, ge=0.0, le=0.5)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    save_every_steps: int = Field(default=500, ge=1)
    seed: int = 42


class InferenceConfig(BaseModel):
    """Local SDXL + LoRA image generation defaults."""

    quantize_unet_4bit: bool = True
    scheduler: Literal["dpmpp_2m_karras", "euler_a"] = "dpmpp_2m_karras"
    default_lora_scale: float = Field(default=0.85, ge=0.0, le=2.0)
    default_steps: int = Field(default=28, ge=1, le=150)
    default_guidance_scale: float = Field(default=6.5, ge=0.0, le=30.0)
    default_width: int = Field(default=1024, ge=512, le=2048)
    default_height: int = Field(default=1024, ge=512, le=2048)
    default_negative_prompt: str = (
        "blurry, lowres, watermark, signature, text, photo, photorealistic, 3d render"
    )

    @field_validator("default_width", "default_height")
    @classmethod
    def validate_multiple_of_64(cls, value: int) -> int:
        if value % 64 != 0:
            raise ValueError("Image dimensions must be multiples of 64 for SDXL")
        return value


class BloukConfig(BaseModel):
    """Root configuration aggregating all blouk subsystems."""

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    prepare: PrepareConfig = Field(default_factory=PrepareConfig)
    caption: CaptionConfig = Field(default_factory=CaptionConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)

    def resolve_paths(self, root_dir: Path | None = None) -> BloukConfig:
        """Return a copy of the config with all filesystem paths resolved."""
        base = root_dir or Path.cwd()
        return self.model_copy(update={"paths": self.paths.resolved(base)})

    def ensure_workspace_dirs(self) -> None:
        """Create base workspace directories if they do not already exist."""
        for directory in (
            self.paths.raw_dir,
            self.paths.prepared_images_dir,
            self.paths.duplicates_dir,
            self.paths.latents_dir,
            self.paths.embeddings_dir,
            self.paths.models_dir,
            self.paths.outputs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def load_config(
    config_path: Path | str | None = None,
    root_dir: Path | None = None,
) -> BloukConfig:
    """Load YAML configuration (falling back to defaults if not present) and resolve paths."""
    base_dir = (root_dir or Path.cwd()).resolve()
    target = Path(config_path) if config_path is not None else (base_dir / DEFAULT_CONFIG_PATH)
    if not target.is_absolute():
        target = base_dir / target

    raw_data: dict = {}
    if target.exists():
        with target.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
            if isinstance(loaded, dict):
                raw_data = loaded
    elif config_path is not None:
        raise FileNotFoundError(f"Configuration file not found: {target}")

    return BloukConfig.model_validate(raw_data).resolve_paths(base_dir)


@dataclass
class HardwareReport:
    """Snapshot of local compute, memory, storage, and ML library readiness."""

    python_version: str
    os_info: str
    is_wsl2: bool
    ram_total_gb: float
    ram_available_gb: float
    swap_total_gb: float
    disk_free_gb: float
    cuda_available: bool
    gpu_name: str | None = None
    vram_total_gb: float = 0.0
    vram_free_gb: float = 0.0
    bf16_supported: bool = False
    packages: dict[str, str | None] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _read_linux_meminfo() -> tuple[float, float, float]:
    """Return (ram_total_gb, ram_available_gb, swap_total_gb) from /proc/meminfo."""
    meminfo_path = Path("/proc/meminfo")
    if not meminfo_path.exists():
        return 0.0, 0.0, 0.0

    values_kb: dict[str, int] = {}
    for line in meminfo_path.read_text(encoding="utf-8").splitlines():
        parts = line.split(":")
        if len(parts) != 2:
            continue
        key = parts[0].strip()
        num_str = parts[1].strip().split()[0]
        if num_str.isdigit():
            values_kb[key] = int(num_str)

    gb = 1024 * 1024
    return (
        values_kb.get("MemTotal", 0) / gb,
        values_kb.get("MemAvailable", 0) / gb,
        values_kb.get("SwapTotal", 0) / gb,
    )


def _detect_wsl2() -> bool:
    proc_version = Path("/proc/version")
    if proc_version.exists():
        content = proc_version.read_text(encoding="utf-8", errors="ignore").lower()
        return "microsoft" in content or "wsl" in content
    return False


def _package_version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def diagnose_hardware(workspace_path: Path | None = None) -> HardwareReport:
    """Inspect local GPU, VRAM, RAM, WSL2 state, disk space, and ML library versions."""
    target = (workspace_path or Path.cwd()).resolve()
    ram_total, ram_avail, swap_total = _read_linux_meminfo()
    is_wsl2 = _detect_wsl2()
    disk_free_gb = shutil.disk_usage(target).free / (1024**3)

    tracked_pkgs = [
        "torch",
        "diffusers",
        "transformers",
        "peft",
        "bitsandbytes",
        "accelerate",
        "safetensors",
        "gradio",
    ]
    packages = {name: _package_version(name) for name in tracked_pkgs}

    cuda_available = False
    gpu_name: str | None = None
    vram_total_gb = 0.0
    vram_free_gb = 0.0
    bf16_supported = False
    warnings: list[str] = []

    try:
        import torch

        cuda_available = torch.cuda.is_available()
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            vram_total_gb = total_bytes / (1024**3)
            vram_free_gb = free_bytes / (1024**3)
            bf16_supported = bool(torch.cuda.is_bf16_supported())
    except Exception as exc:  # pragma: no cover - defensive runtime check
        warnings.append(f"Unable to query PyTorch CUDA runtime: {exc}")

    if not cuda_available:
        warnings.append("CUDA GPU not detected. Training SDXL LoRA requires an NVIDIA CUDA GPU.")
    elif vram_free_gb < 5.5:
        warnings.append(
            f"Only {vram_free_gb:.1f} GB free VRAM detected. Close heavy GPU apps or "
            "set prepare.base_resolution=768 for extra headroom."
        )

    if is_wsl2 and 0.0 < ram_total < 10.0:
        warnings.append(
            f"WSL2 RAM limit is {ram_total:.1f} GB (swap {swap_total:.1f} GB). "
            "4-bit QLoRA + disk caching is enabled to fit safely, but raising memory=12GB "
            "and swap=8GB in Windows .wslconfig is recommended if your host has 16 GB+ RAM."
        )

    if disk_free_gb < 20.0:
        warnings.append(
            f"Low free disk space ({disk_free_gb:.1f} GB). At least 20 GB is recommended "
            "for Hugging Face base weights (~9 GB), caches, and LoRA checkpoints."
        )

    missing_pkgs = [k for k, v in packages.items() if v is None]
    if missing_pkgs:
        warnings.append(f"Missing packages: {', '.join(missing_pkgs)}. Run `uv sync`.")

    return HardwareReport(
        python_version=sys.version.split()[0],
        os_info=f"{platform.system()} {platform.release()}",
        is_wsl2=is_wsl2,
        ram_total_gb=ram_total,
        ram_available_gb=ram_avail,
        swap_total_gb=swap_total,
        disk_free_gb=disk_free_gb,
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        vram_total_gb=vram_total_gb,
        vram_free_gb=vram_free_gb,
        bf16_supported=bf16_supported,
        packages=packages,
        warnings=warnings,
    )
