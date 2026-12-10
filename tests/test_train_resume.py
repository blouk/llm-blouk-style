"""Unit tests for QLoRA checkpoint save/resume state round-trip and CLI validation."""

from __future__ import annotations

from pathlib import Path

import torch
from diffusers import UNet2DConditionModel
from diffusers.optimization import get_scheduler
from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
from typer.testing import CliRunner

from blouk.cli import app
from blouk.config import BloukConfig
from blouk.training.train_lora import _move_optimizer_state_to_device, _save_lora_checkpoint


def test_save_and_resume_lora_checkpoint_roundtrip(tmp_path: Path) -> None:
    cfg = BloukConfig().resolve_paths(tmp_path)

    # Tiny synthetic UNet so save/resume runs in <1s on CPU
    unet = UNet2DConditionModel(
        sample_size=8,
        in_channels=4,
        out_channels=4,
        layers_per_block=1,
        block_out_channels=(16, 16),
        norm_num_groups=4,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        cross_attention_dim=16,
        attention_head_dim=8,
    )
    unet.requires_grad_(False)
    unet.add_adapter(
        LoraConfig(
            r=4,
            lora_alpha=4,
            init_lora_weights="gaussian",
            target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        )
    )
    trainable = [p for p in unet.parameters() if p.requires_grad]
    assert len(trainable) > 0

    optimizer = torch.optim.AdamW(trainable, lr=1e-3)
    scheduler = get_scheduler(
        "cosine", optimizer=optimizer, num_warmup_steps=1, num_training_steps=4
    )

    # Simulate one gradient update so optimizer & scheduler states are populated
    sample = torch.randn(1, 4, 8, 8)
    enc = torch.randn(1, 4, 16)
    out = unet(sample, torch.tensor([1]), encoder_hidden_states=enc, return_dict=False)[0]
    out.pow(2).mean().backward()
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()

    saved_before = {k: v.detach().clone() for k, v in get_peft_model_state_dict(unet).items()}

    ckpt_dir = tmp_path / "checkpoint-00001"
    _save_lora_checkpoint(
        unet=unet,
        optimizer=optimizer,
        lr_scheduler=scheduler,
        checkpoint_dir=ckpt_dir,
        global_step=1,
        epoch=0,
        step_in_epoch=4,
        config=cfg,
    )

    assert (ckpt_dir / "pytorch_lora_weights.safetensors").exists()
    assert (ckpt_dir / "adapter_state.safetensors").exists()
    assert (ckpt_dir / "trainer_state.pt").exists()

    # Zero out LoRA weights and verify exact restoration
    for p in trainable:
        p.data.zero_()

    set_peft_model_state_dict(
        unet, load_file(str(ckpt_dir / "adapter_state.safetensors"), device="cpu")
    )
    restored = get_peft_model_state_dict(unet)
    for key, expected in saved_before.items():
        assert torch.allclose(restored[key], expected)

    state = torch.load(ckpt_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
    assert state["global_step"] == 1
    assert state["epoch"] == 0
    assert state["step_in_epoch"] == 4

    optimizer.load_state_dict(state["optimizer"])
    _move_optimizer_state_to_device(optimizer, torch.device("cpu"))
    scheduler.load_state_dict(state["lr_scheduler"])


def test_cli_rejects_invalid_training_and_scheduler_flags() -> None:
    runner = CliRunner()

    bad_epochs = runner.invoke(app, ["train", "--epochs", "0"])
    assert bad_epochs.exit_code == 1
    assert "Invalid training override" in bad_epochs.stdout

    bad_sched = runner.invoke(app, ["generate", "a cat", "--scheduler", "bogus"])
    assert bad_sched.exit_code == 1
    assert "Invalid --scheduler" in bad_sched.stdout
