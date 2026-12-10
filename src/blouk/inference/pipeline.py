"""Memory-safe SDXL inference with 4-bit UNet, staged offload, LoRA hot-swap, and PNG metadata."""

from __future__ import annotations

import gc
import random
import re
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image
from PIL.PngImagePlugin import PngInfo
from pydantic import BaseModel

from blouk.config import BloukConfig

METADATA_PNG_KEY = "blouk_metadata"
VALID_SCHEDULERS: tuple[str, ...] = ("dpmpp_2m_karras", "euler_a")

ASPECT_PRESETS: dict[str, tuple[int, int]] = {
    "Square (1024x1024)": (1024, 1024),
    "Portrait (832x1216)": (832, 1216),
    "Landscape (1216x832)": (1216, 832),
    "Tall (768x1344)": (768, 1344),
    "Wide (1344x768)": (1344, 768),
    "Fast Square (768x768)": (768, 768),
}


class GenerationMetadata(BaseModel):
    """Reproducible generation parameters embedded inside every generated PNG."""

    prompt: str
    negative_prompt: str
    seed: int
    steps: int
    guidance_scale: float
    width: int
    height: int
    lora_path: str | None = None
    lora_scale: float = 0.0
    scheduler: str = "dpmpp_2m_karras"
    base_model_id: str = ""
    created_at: str = ""


@dataclass
class GeneratedItem:
    """Single generated PIL image along with its saved path and metadata."""

    image: Image.Image
    path: Path
    metadata: GenerationMetadata


def ensure_trigger_in_prompt(prompt: str, trigger_token: str, auto_prepend: bool = True) -> str:
    """Idempotently prepend the LoRA trigger token if not already present in the prompt."""
    cleaned = prompt.strip()
    token = trigger_token.strip()
    if not auto_prepend or not token:
        return cleaned
    if not cleaned:
        return token
    if re.search(rf"\b{re.escape(token)}\b", cleaned, flags=re.IGNORECASE):
        return cleaned
    return f"{token}, {cleaned}"


def save_image_with_metadata(
    image: Image.Image,
    output_path: Path,
    metadata: GenerationMetadata,
) -> Path:
    """Save a PIL image as PNG with embedded JSON generation metadata."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    png_info = PngInfo()
    png_info.add_text(METADATA_PNG_KEY, metadata.model_dump_json())
    png_info.add_text("Software", "blouk")
    png_info.add_text("Description", metadata.prompt)
    image.save(output_path, format="PNG", pnginfo=png_info)
    return output_path


def read_png_metadata(image_path: Path) -> GenerationMetadata | None:
    """Extract embedded blouk GenerationMetadata from a saved PNG, if present."""
    if not image_path.exists():
        return None
    try:
        with Image.open(image_path) as img:
            raw = img.info.get(METADATA_PNG_KEY)
            if not raw:
                return None
            return GenerationMetadata.model_validate_json(raw)
    except Exception:
        return None


def discover_lora_checkpoints(models_dir: Path) -> list[Path]:
    """List Diffusers LoRA checkpoint folders (or .safetensors files) under models_dir."""
    if not models_dir.exists():
        return []
    found: list[Path] = []
    for weight_file in sorted(models_dir.rglob("pytorch_lora_weights.safetensors")):
        found.append(weight_file.parent)
    # Also include any standalone .safetensors placed directly by user (excluding adapter_state)
    known_dirs = set(found)
    for st_file in sorted(models_dir.rglob("*.safetensors")):
        if st_file.name in ("pytorch_lora_weights.safetensors", "adapter_state.safetensors"):
            continue
        if st_file.parent not in known_dirs:
            found.append(st_file)
    found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return found


def sort_checkpoints_chronologically(checkpoints: list[Path]) -> list[Path]:
    """Order checkpoints numerically by step count, always placing 'final' last."""

    def _sort_key(path: Path) -> tuple[int, int, str]:
        name = path.name.lower()
        if name == "final":
            return (2, 0, name)
        match = re.search(r"(\d+)", name)
        if match:
            return (0, int(match.group(1)), name)
        return (1, 0, name)

    return sorted(checkpoints, key=_sort_key)


def _build_scheduler(scheduler_name: str, base_config):
    from diffusers import DPMSolverMultistepScheduler, EulerAncestralDiscreteScheduler

    if scheduler_name == "euler_a":
        return EulerAncestralDiscreteScheduler.from_config(base_config)
    if scheduler_name == "dpmpp_2m_karras":
        return DPMSolverMultistepScheduler.from_config(
            base_config,
            algorithm_type="dpmsolver++",
            use_karras_sigmas=True,
        )
    allowed = ", ".join(VALID_SCHEDULERS)
    raise ValueError(f"Unsupported scheduler '{scheduler_name}'. Expected one of: {allowed}")


class BloukGenerator:
    """Staged SDXL inference engine keeping 4-bit UNet on GPU while offloading TE & VAE to CPU."""

    def __init__(self, config: BloukConfig) -> None:
        self.config = config
        self.pipe = None
        self.device: str = "cpu"
        self._compute_dtype = None
        self._active_lora_path: str | None = None
        self._active_scheduler: str | None = None
        self._lock = threading.Lock()

    def load(self) -> None:
        """Lazily initialize the SDXL pipeline with memory-safe quantization and fp16 VAE."""
        if self.pipe is not None:
            return

        import torch
        from diffusers import (
            AutoencoderKL,
            DDPMScheduler,
            StableDiffusionXLPipeline,
            UNet2DConditionModel,
        )
        from transformers import AutoTokenizer, CLIPTextModel, CLIPTextModelWithProjection

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        weight_dtype = torch.float16 if self.device == "cuda" else torch.float32
        self._compute_dtype = weight_dtype
        model_id = self.config.project.base_model_id

        if self.config.inference.quantize_unet_4bit and self.device == "cuda":
            from diffusers import BitsAndBytesConfig as DiffusersBitsAndBytesConfig

            bnb_config = DiffusersBitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=weight_dtype,
                bnb_4bit_use_double_quant=True,
            )
            unet = UNet2DConditionModel.from_pretrained(
                model_id,
                subfolder="unet",
                quantization_config=bnb_config,
                dtype=weight_dtype,
                variant="fp16",
                low_cpu_mem_usage=True,
                device_map={"": 0},
            )
        else:
            unet = UNet2DConditionModel.from_pretrained(
                model_id,
                subfolder="unet",
                dtype=weight_dtype,
                variant="fp16" if self.device == "cuda" else None,
                low_cpu_mem_usage=True,
            ).to(self.device)

        vae = AutoencoderKL.from_pretrained(
            self.config.project.vae_model_id,
            dtype=weight_dtype,
            low_cpu_mem_usage=True,
        )
        vae.enable_slicing()
        vae.enable_tiling()

        # Load text encoders, tokenizers, and scheduler individually so we never require
        # SDXL's unused default VAE files in offline cache.
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            subfolder="tokenizer",
            use_fast=False,
        )
        tokenizer_2 = AutoTokenizer.from_pretrained(
            model_id,
            subfolder="tokenizer_2",
            use_fast=False,
        )
        text_encoder = CLIPTextModel.from_pretrained(
            model_id,
            subfolder="text_encoder",
            dtype=weight_dtype,
            variant="fp16" if self.device == "cuda" else None,
            low_cpu_mem_usage=True,
        )
        text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
            model_id,
            subfolder="text_encoder_2",
            dtype=weight_dtype,
            variant="fp16" if self.device == "cuda" else None,
            low_cpu_mem_usage=True,
        )
        base_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")

        # Keep text encoders and VAE on CPU by default; staged onto GPU on demand in generate().
        self.pipe = StableDiffusionXLPipeline(
            vae=vae,
            text_encoder=text_encoder,
            text_encoder_2=text_encoder_2,
            tokenizer=tokenizer,
            tokenizer_2=tokenizer_2,
            unet=unet,
            scheduler=_build_scheduler(self.config.inference.scheduler, base_scheduler.config),
        )
        self.pipe.set_progress_bar_config(disable=True)
        self._active_scheduler = self.config.inference.scheduler

    def _set_scheduler(self, scheduler_name: str) -> None:
        if self.pipe is None or self._active_scheduler == scheduler_name:
            return
        self.pipe.scheduler = _build_scheduler(scheduler_name, self.pipe.scheduler.config)
        self._active_scheduler = scheduler_name

    def _apply_lora(self, lora_path: Path | str | None, lora_scale: float) -> str | None:
        assert self.pipe is not None
        normalized = str(Path(lora_path).resolve()) if lora_path else None

        if normalized != self._active_lora_path:
            if self._active_lora_path is not None:
                self.pipe.unload_lora_weights()
                self._active_lora_path = None

            if normalized is not None:
                target = Path(normalized)
                if not target.exists():
                    raise FileNotFoundError(f"LoRA checkpoint not found: {target}")
                if target.is_file():
                    self.pipe.load_lora_weights(
                        str(target.parent),
                        weight_name=target.name,
                        adapter_name="blouk_lora",
                    )
                else:
                    self.pipe.load_lora_weights(
                        str(target),
                        weight_name="pytorch_lora_weights.safetensors",
                        adapter_name="blouk_lora",
                    )
                self._active_lora_path = normalized

        if self._active_lora_path is not None:
            self.pipe.set_adapters(["blouk_lora"], adapter_weights=[float(lora_scale)])
        return self._active_lora_path

    def unload(self) -> None:
        """Release pipeline and free CUDA memory."""
        import torch

        with self._lock:
            self.pipe = None
            self._compute_dtype = None
            self._active_lora_path = None
            self._active_scheduler = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def generate(
        self,
        prompt: str,
        negative_prompt: str | None = None,
        lora_path: Path | str | None = None,
        lora_scale: float | None = None,
        steps: int | None = None,
        guidance_scale: float | None = None,
        width: int | None = None,
        height: int | None = None,
        seed: int | None = None,
        count: int = 1,
        scheduler: str | None = None,
        auto_prepend_trigger: bool = True,
        save_dir: Path | None = None,
        save: bool = True,
    ) -> list[GeneratedItem]:
        """Generate one or more images using thread-safe deterministic staged GPU execution."""
        with self._lock:
            return self._generate_locked(
                prompt=prompt,
                negative_prompt=negative_prompt,
                lora_path=lora_path,
                lora_scale=lora_scale,
                steps=steps,
                guidance_scale=guidance_scale,
                width=width,
                height=height,
                seed=seed,
                count=count,
                scheduler=scheduler,
                auto_prepend_trigger=auto_prepend_trigger,
                save_dir=save_dir,
                save=save,
            )

    def _generate_locked(
        self,
        prompt: str,
        negative_prompt: str | None,
        lora_path: Path | str | None,
        lora_scale: float | None,
        steps: int | None,
        guidance_scale: float | None,
        width: int | None,
        height: int | None,
        seed: int | None,
        count: int,
        scheduler: str | None,
        auto_prepend_trigger: bool,
        save_dir: Path | None,
        save: bool,
    ) -> list[GeneratedItem]:
        import torch

        self.load()
        assert self.pipe is not None
        assert self._compute_dtype is not None

        inf_cfg = self.config.inference
        final_prompt = ensure_trigger_in_prompt(
            prompt,
            self.config.project.trigger_token,
            auto_prepend=auto_prepend_trigger,
        )
        final_neg = inf_cfg.default_negative_prompt if negative_prompt is None else negative_prompt
        final_scale = inf_cfg.default_lora_scale if lora_scale is None else lora_scale
        final_steps = inf_cfg.default_steps if steps is None else steps
        final_cfg = inf_cfg.default_guidance_scale if guidance_scale is None else guidance_scale
        final_w = inf_cfg.default_width if width is None else width
        final_h = inf_cfg.default_height if height is None else height
        final_sched = inf_cfg.scheduler if scheduler is None else scheduler
        base_seed = random.randint(0, 2**31 - 1) if (seed is None or seed < 0) else int(seed)

        if final_w % 64 != 0 or final_h % 64 != 0:
            raise ValueError(f"Dimensions must be multiples of 64, got {final_w}x{final_h}")

        self._set_scheduler(final_sched)
        active_lora = self._apply_lora(lora_path, final_scale)

        # Stage 1: Move dual-CLIP text encoders to GPU, encode prompt once, then return to CPU
        if self.device == "cuda":
            self.pipe.text_encoder.to("cuda")
            self.pipe.text_encoder_2.to("cuda")

        with torch.inference_mode():
            (
                prompt_embeds,
                negative_prompt_embeds,
                pooled_prompt_embeds,
                negative_pooled_prompt_embeds,
            ) = self.pipe.encode_prompt(
                prompt=final_prompt,
                negative_prompt=final_neg,
                device=self.device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=(final_cfg > 1.0),
            )

        if self.device == "cuda":
            self.pipe.text_encoder.to("cpu")
            self.pipe.text_encoder_2.to("cpu")
            torch.cuda.empty_cache()

        unet_dtype = self._compute_dtype
        prompt_embeds = prompt_embeds.to(device=self.device, dtype=unet_dtype)
        pooled_prompt_embeds = pooled_prompt_embeds.to(device=self.device, dtype=unet_dtype)
        if negative_prompt_embeds is not None:
            negative_prompt_embeds = negative_prompt_embeds.to(device=self.device, dtype=unet_dtype)
        if negative_pooled_prompt_embeds is not None:
            negative_pooled_prompt_embeds = negative_pooled_prompt_embeds.to(
                device=self.device, dtype=unet_dtype
            )

        out_dir = save_dir or self.config.paths.outputs_dir
        results: list[GeneratedItem] = []

        for idx in range(count):
            img_seed = base_seed + idx
            generator = torch.Generator(device=self.device).manual_seed(img_seed)

            # Stage 2: UNet denoising on GPU outputting raw latents
            with torch.inference_mode():
                latents = self.pipe(
                    prompt_embeds=prompt_embeds,
                    negative_prompt_embeds=negative_prompt_embeds,
                    pooled_prompt_embeds=pooled_prompt_embeds,
                    negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
                    width=final_w,
                    height=final_h,
                    num_inference_steps=final_steps,
                    guidance_scale=final_cfg,
                    generator=generator,
                    output_type="latent",
                ).images

            # Stage 3: Move fp16-fix VAE to GPU, decode image, then return VAE to CPU
            if self.device == "cuda":
                self.pipe.vae.to("cuda")
            with torch.inference_mode():
                latents_for_vae = (latents / self.pipe.vae.config.scaling_factor).to(
                    dtype=self.pipe.vae.dtype
                )
                decoded = self.pipe.vae.decode(latents_for_vae, return_dict=False)[0]
                pil_image = self.pipe.image_processor.postprocess(decoded, output_type="pil")[0]
            if self.device == "cuda":
                self.pipe.vae.to("cpu")
                torch.cuda.empty_cache()

            timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
            slug = re.sub(r"[^a-zA-Z0-9]+", "_", prompt.strip().lower()).strip("_")[:36] or "art"
            out_path = out_dir / f"{timestamp}_{img_seed}_{slug}.png"

            metadata = GenerationMetadata(
                prompt=final_prompt,
                negative_prompt=final_neg,
                seed=img_seed,
                steps=final_steps,
                guidance_scale=final_cfg,
                width=final_w,
                height=final_h,
                lora_path=active_lora,
                lora_scale=final_scale if active_lora else 0.0,
                scheduler=final_sched,
                base_model_id=self.config.project.base_model_id,
                created_at=datetime.now(UTC).isoformat(),
            )
            if save:
                save_image_with_metadata(pil_image, out_path, metadata)

            results.append(GeneratedItem(image=pil_image, path=out_path, metadata=metadata))

        return results
