"""Memory-safe SDXL 4-bit NF4 QLoRA training engine for 8 GB VRAM / 8 GB RAM."""

from __future__ import annotations

import gc
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn
from torch.utils.data import DataLoader

from blouk.config import BloukConfig
from blouk.training.dataset import BucketBatchSampler, CachedLatentDataset

console = Console()


@dataclass
class TrainReport:
    """Final statistics returned after a QLoRA training run completes or pauses."""

    run_dir: Path
    final_checkpoint: Path
    total_optimizer_steps: int
    epochs_completed: int
    final_loss: float
    interrupted: bool = False


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _move_optimizer_state_to_device(optimizer, device: torch.device) -> None:
    """Ensure all restored optimizer state tensors live on the target training device."""
    for state in optimizer.state.values():
        if not isinstance(state, dict):
            continue
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device=device)


def _save_lora_checkpoint(
    unet,
    optimizer,
    lr_scheduler,
    checkpoint_dir: Path,
    global_step: int,
    epoch: int,
    step_in_epoch: int,
    config: BloukConfig,
) -> Path:
    """Export both standard Diffusers/ComfyUI LoRA weights and resumable trainer state."""
    from diffusers import StableDiffusionXLPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    raw_peft_state = {
        k: v.detach().to(device="cpu", dtype=torch.float32).contiguous()
        for k, v in get_peft_model_state_dict(unet).items()
    }
    save_file(raw_peft_state, str(checkpoint_dir / "adapter_state.safetensors"))

    diffusers_lora_state = convert_state_dict_to_diffusers(raw_peft_state)
    StableDiffusionXLPipeline.save_lora_weights(
        save_directory=str(checkpoint_dir),
        unet_lora_layers=diffusers_lora_state,
        safe_serialization=True,
    )

    torch.save(
        {
            "global_step": global_step,
            "epoch": epoch,
            "step_in_epoch": step_in_epoch,
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
            "trigger_token": config.project.trigger_token,
            "base_model_id": config.project.base_model_id,
        },
        checkpoint_dir / "trainer_state.pt",
    )
    return checkpoint_dir


def _append_metric(metrics_path: Path, payload: dict) -> None:
    with metrics_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def train_sdxl_lora(
    config: BloukConfig,
    resume_from: Path | None = None,
) -> TrainReport:
    """Run UNet-only SDXL 4-bit NF4 QLoRA training using pre-cached disk latents & embeddings."""
    from diffusers import DDPMScheduler, UNet2DConditionModel
    from diffusers.optimization import get_scheduler
    from diffusers.training_utils import compute_snr
    from peft import LoraConfig, set_peft_model_state_dict
    from safetensors.torch import load_file

    train_cfg = config.training
    _seed_everything(train_cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    compute_dtype = (
        torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)
    )
    use_grad_scaler = device.type == "cuda" and compute_dtype == torch.float16

    dataset = CachedLatentDataset(
        manifest_path=config.paths.manifest_path,
        latents_dir=config.paths.latents_dir,
        embeddings_dir=config.paths.embeddings_dir,
        caption_dropout_prob=train_cfg.caption_dropout_prob,
        resample_latents=True,
    )
    sampler = BucketBatchSampler(
        dataset.entries,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        seed=train_cfg.seed,
    )
    dataloader = DataLoader(dataset, batch_sampler=sampler, num_workers=0)

    steps_per_epoch = math.ceil(len(dataloader) / train_cfg.gradient_accumulation_steps)
    total_optimizer_steps = max(1, steps_per_epoch * train_cfg.epochs)

    run_dir = config.paths.models_dir / train_cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    (run_dir / "run_config.yaml").write_text(
        yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )

    noise_scheduler = DDPMScheduler.from_pretrained(
        config.project.base_model_id,
        subfolder="scheduler",
    )

    unet = None
    optimizer = None
    lr_scheduler = None
    conv_in_hook = None

    try:
        if train_cfg.quantize_unet_4bit and device.type == "cuda":
            from diffusers import BitsAndBytesConfig as DiffusersBitsAndBytesConfig

            bnb_config = DiffusersBitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
            )
            unet = UNet2DConditionModel.from_pretrained(
                config.project.base_model_id,
                subfolder="unet",
                quantization_config=bnb_config,
                dtype=compute_dtype,
                variant="fp16",
                low_cpu_mem_usage=True,
                device_map={"": 0},
            )
        else:
            unet = UNet2DConditionModel.from_pretrained(
                config.project.base_model_id,
                subfolder="unet",
                dtype=compute_dtype,
                variant="fp16" if device.type == "cuda" else None,
                low_cpu_mem_usage=True,
            ).to(device)

        unet.requires_grad_(False)
        unet.enable_gradient_checkpointing()

        # Ensure checkpointed residual/attention blocks receive a tensor with requires_grad=True
        # even though base conv_in weights remain frozen.
        def _enable_output_grad(_module, _inputs, output):
            if isinstance(output, torch.Tensor) and not output.requires_grad:
                output.requires_grad_(True)
            return output

        conv_in_hook = unet.conv_in.register_forward_hook(_enable_output_grad)

        lora_config = LoraConfig(
            r=train_cfg.lora_rank,
            lora_alpha=train_cfg.lora_alpha,
            lora_dropout=train_cfg.lora_dropout,
            init_lora_weights="gaussian",
            target_modules=list(train_cfg.target_modules),
        )
        unet.add_adapter(lora_config)

        # Keep trainable LoRA adapter weights in FP32 for numerical stability under BF16/FP16 AMP
        trainable_params: list[torch.nn.Parameter] = []
        for param in unet.parameters():
            if param.requires_grad:
                param.data = param.data.to(torch.float32)
                trainable_params.append(param)

        if device.type == "cuda":
            import bitsandbytes as bnb

            optimizer = bnb.optim.AdamW8bit(
                trainable_params,
                lr=train_cfg.learning_rate,
                betas=(0.9, 0.999),
                weight_decay=1e-2,
                eps=1e-8,
            )
        else:
            optimizer = torch.optim.AdamW(
                trainable_params,
                lr=train_cfg.learning_rate,
                weight_decay=1e-2,
            )

        lr_scheduler = get_scheduler(
            train_cfg.lr_scheduler,
            optimizer=optimizer,
            num_warmup_steps=min(train_cfg.lr_warmup_steps, total_optimizer_steps),
            num_training_steps=total_optimizer_steps,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

        global_step = 0
        start_epoch = 0
        current_epoch = 0
        resume_skip_batches = 0
        last_completed_batch = 0

        if resume_from is not None:
            resume_dir = resume_from.resolve()
            adapter_file = resume_dir / "adapter_state.safetensors"
            state_file = resume_dir / "trainer_state.pt"
            if not adapter_file.exists() or not state_file.exists():
                raise FileNotFoundError(
                    f"Resume directory {resume_dir} is missing adapter_state.safetensors "
                    "or trainer_state.pt."
                )
            set_peft_model_state_dict(unet, load_file(str(adapter_file), device="cpu"))
            for param in trainable_params:
                param.data = param.data.to(device=device, dtype=torch.float32)

            # Local trainer checkpoint created by blouk itself; AdamW8bit/scheduler state
            # may contain non-tensor objects unsupported by weights_only=True.
            state = torch.load(state_file, map_location="cpu", weights_only=False)
            optimizer.load_state_dict(state["optimizer"])
            _move_optimizer_state_to_device(optimizer, device)
            lr_scheduler.load_state_dict(state["lr_scheduler"])
            global_step = int(state["global_step"])
            start_epoch = int(state["epoch"])
            resume_skip_batches = int(state.get("step_in_epoch", 0))
            if resume_skip_batches >= len(dataloader):
                start_epoch += 1
                resume_skip_batches = 0
            current_epoch = start_epoch
            console.print(
                f"[green]Resumed from {resume_dir} "
                f"(step={global_step}, epoch={start_epoch}, "
                f"skip_batches={resume_skip_batches})[/green]"
            )

        total_trainable = sum(p.numel() for p in trainable_params)
        console.print(
            f"[bold]Training SDXL QLoRA[/bold]: {len(dataset)} images | "
            f"trainable params={total_trainable:,} | "
            f"epochs={train_cfg.epochs} | total steps={total_optimizer_steps} | "
            f"dtype={compute_dtype} | 4-bit={train_cfg.quantize_unet_4bit}"
        )

        unet.train()
        running_loss = 0.0
        last_loss = 0.0
        last_checkpoint = run_dir / "final"
        start_time = time.monotonic()

        progress = Progress(
            TextColumn("[bold magenta]QLoRA Train[/bold magenta]"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn(
                "• loss={task.fields[loss]} • lr={task.fields[lr]} • vram={task.fields[vram]}"
            ),
            TimeRemainingColumn(),
        )

        try:
            with progress:
                task = progress.add_task(
                    "train",
                    total=total_optimizer_steps,
                    completed=global_step,
                    loss="--",
                    lr=f"{train_cfg.learning_rate:.1e}",
                    vram="--",
                )

                num_batches = len(dataloader)
                for epoch in range(start_epoch, train_cfg.epochs):
                    current_epoch = epoch
                    last_completed_batch = 0
                    sampler.set_epoch(epoch)
                    optimizer.zero_grad(set_to_none=True)
                    accum_loss = 0.0
                    accum_count = 0

                    for step_in_epoch, batch in enumerate(dataloader, start=1):
                        if epoch == start_epoch and step_in_epoch <= resume_skip_batches:
                            last_completed_batch = step_in_epoch
                            continue

                        latents = batch["latents"].to(device=device, dtype=compute_dtype)
                        prompt_embeds = batch["prompt_embeds"].to(
                            device=device, dtype=compute_dtype
                        )
                        pooled_embeds = batch["pooled_prompt_embeds"].to(
                            device=device, dtype=compute_dtype
                        )
                        time_ids = batch["time_ids"].to(device=device, dtype=compute_dtype)

                        noise = torch.randn_like(latents)
                        if train_cfg.noise_offset > 0.0:
                            noise = noise + train_cfg.noise_offset * torch.randn(
                                (latents.shape[0], latents.shape[1], 1, 1),
                                device=device,
                                dtype=compute_dtype,
                            )

                        timesteps = torch.randint(
                            0,
                            noise_scheduler.config.num_train_timesteps,
                            (latents.shape[0],),
                            device=device,
                        ).long()

                        noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                        if noise_scheduler.config.prediction_type == "epsilon":
                            target = noise
                        elif noise_scheduler.config.prediction_type == "v_prediction":
                            target = noise_scheduler.get_velocity(latents, noise, timesteps)
                        else:
                            pred_type = noise_scheduler.config.prediction_type
                            raise ValueError(f"Unsupported prediction_type: {pred_type}")

                        autocast_ctx = (
                            torch.amp.autocast(device_type="cuda", dtype=compute_dtype)
                            if device.type == "cuda"
                            else torch.amp.autocast(device_type="cpu", enabled=False)
                        )
                        with autocast_ctx:
                            model_pred = unet(
                                noisy_latents,
                                timesteps,
                                encoder_hidden_states=prompt_embeds,
                                added_cond_kwargs={
                                    "text_embeds": pooled_embeds,
                                    "time_ids": time_ids,
                                },
                                return_dict=False,
                            )[0]

                            if train_cfg.snr_gamma and train_cfg.snr_gamma > 0.0:
                                snr = compute_snr(noise_scheduler, timesteps)
                                mse_loss_weights = torch.stack(
                                    [
                                        snr,
                                        train_cfg.snr_gamma * torch.ones_like(timesteps),
                                    ],
                                    dim=1,
                                ).min(dim=1)[0] / snr.clamp(min=1e-6)
                                per_sample = F.mse_loss(
                                    model_pred.float(), target.float(), reduction="none"
                                ).mean(dim=(1, 2, 3))
                                loss = (per_sample * mse_loss_weights.to(per_sample.device)).mean()
                            else:
                                loss = F.mse_loss(
                                    model_pred.float(), target.float(), reduction="mean"
                                )

                        accum_loss += float(loss.detach().item())
                        accum_count += 1

                        # Compute exact accumulation window size (handles partial last window)
                        window_start = (
                            (step_in_epoch - 1) // train_cfg.gradient_accumulation_steps
                        ) * train_cfg.gradient_accumulation_steps
                        window_size = min(
                            train_cfg.gradient_accumulation_steps,
                            num_batches - window_start,
                        )
                        scaled_loss = loss / window_size
                        if use_grad_scaler:
                            scaler.scale(scaled_loss).backward()
                        else:
                            scaled_loss.backward()

                        is_accum_boundary = (
                            step_in_epoch % train_cfg.gradient_accumulation_steps == 0
                            or step_in_epoch == num_batches
                        )
                        if not is_accum_boundary:
                            continue

                        if use_grad_scaler:
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(
                                trainable_params, train_cfg.max_grad_norm
                            )
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            torch.nn.utils.clip_grad_norm_(
                                trainable_params, train_cfg.max_grad_norm
                            )
                            optimizer.step()

                        lr_scheduler.step()
                        optimizer.zero_grad(set_to_none=True)

                        global_step += 1
                        last_completed_batch = step_in_epoch
                        step_loss = accum_loss / max(1, accum_count)
                        last_loss = step_loss
                        running_loss = (
                            step_loss
                            if global_step == 1
                            else (0.9 * running_loss + 0.1 * step_loss)
                        )
                        accum_loss = 0.0
                        accum_count = 0

                        current_lr = lr_scheduler.get_last_lr()[0]
                        vram_gb = (
                            torch.cuda.memory_allocated(0) / (1024**3)
                            if device.type == "cuda"
                            else 0.0
                        )
                        progress.update(
                            task,
                            advance=1,
                            loss=f"{running_loss:.4f}",
                            lr=f"{current_lr:.1e}",
                            vram=f"{vram_gb:.2f}GB",
                        )

                        _append_metric(
                            metrics_path,
                            {
                                "step": global_step,
                                "epoch": epoch + 1,
                                "loss": round(step_loss, 6),
                                "ema_loss": round(running_loss, 6),
                                "lr": current_lr,
                                "vram_gb": round(vram_gb, 3),
                                "elapsed_s": round(time.monotonic() - start_time, 1),
                            },
                        )

                        if global_step % train_cfg.save_every_steps == 0:
                            ckpt_dir = run_dir / f"checkpoint-{global_step:05d}"
                            last_checkpoint = _save_lora_checkpoint(
                                unet,
                                optimizer,
                                lr_scheduler,
                                ckpt_dir,
                                global_step=global_step,
                                epoch=epoch,
                                step_in_epoch=step_in_epoch,
                                config=config,
                            )

        except KeyboardInterrupt:
            ckpt_dir = run_dir / f"interrupted-{global_step:05d}"
            last_checkpoint = _save_lora_checkpoint(
                unet,
                optimizer,
                lr_scheduler,
                ckpt_dir,
                global_step=global_step,
                epoch=current_epoch,
                step_in_epoch=last_completed_batch,
                config=config,
            )
            console.print(
                "\n[yellow]Training interrupted safely. "
                f"Checkpoint saved to {last_checkpoint}.[/yellow]\n"
                f"Resume anytime with: [bold]uv run blouk train --resume {last_checkpoint}[/bold]"
            )
            return TrainReport(
                run_dir=run_dir,
                final_checkpoint=last_checkpoint,
                total_optimizer_steps=global_step,
                epochs_completed=current_epoch,
                final_loss=last_loss,
                interrupted=True,
            )

        last_checkpoint = _save_lora_checkpoint(
            unet,
            optimizer,
            lr_scheduler,
            run_dir / "final",
            global_step=global_step,
            epoch=train_cfg.epochs,
            step_in_epoch=0,
            config=config,
        )

        return TrainReport(
            run_dir=run_dir,
            final_checkpoint=last_checkpoint,
            total_optimizer_steps=global_step,
            epochs_completed=train_cfg.epochs,
            final_loss=last_loss,
            interrupted=False,
        )
    finally:
        if conv_in_hook is not None:
            conv_in_hook.remove()
        del optimizer
        del lr_scheduler
        del unet
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
