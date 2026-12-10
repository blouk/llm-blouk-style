"""Smoke tests verifying ML runtime imports, CLI wiring, and Gradio UI construction."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from blouk.cli import app
from blouk.config import BloukConfig
from blouk.ui.app import create_ui


def test_core_ml_symbols_import_cleanly() -> None:
    import bitsandbytes as bnb
    from diffusers import (
        AutoencoderKL,
        BitsAndBytesConfig,
        DDPMScheduler,
        DPMSolverMultistepScheduler,
        EulerAncestralDiscreteScheduler,
        StableDiffusionXLPipeline,
        UNet2DConditionModel,
    )
    from diffusers.training_utils import compute_snr
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import (
        AutoProcessor,
        AutoTokenizer,
        CLIPTextModel,
        CLIPTextModelWithProjection,
        Florence2ForConditionalGeneration,
    )

    assert bnb.optim.AdamW8bit is not None
    assert AutoencoderKL is not None
    assert BitsAndBytesConfig is not None
    assert DDPMScheduler is not None
    assert DPMSolverMultistepScheduler is not None
    assert EulerAncestralDiscreteScheduler is not None
    assert StableDiffusionXLPipeline is not None
    assert UNet2DConditionModel is not None
    assert compute_snr is not None
    assert convert_state_dict_to_diffusers is not None
    assert LoraConfig is not None
    assert get_peft_model_state_dict is not None
    assert set_peft_model_state_dict is not None
    assert AutoProcessor is not None
    assert AutoTokenizer is not None
    assert CLIPTextModel is not None
    assert CLIPTextModelWithProjection is not None
    assert Florence2ForConditionalGeneration is not None


def test_gradio_ui_builds_without_error(tmp_path: Path) -> None:
    cfg = BloukConfig().resolve_paths(tmp_path)
    demo = create_ui(cfg)
    assert demo is not None


def test_cli_help_lists_all_commands() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("doctor", "prepare", "caption", "cache", "train", "eval", "generate", "ui"):
        assert cmd in result.stdout
