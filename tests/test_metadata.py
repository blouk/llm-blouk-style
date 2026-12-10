"""Unit tests for PNG metadata embedding, trigger injection, and checkpoint discovery."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from blouk.inference.eval_grid import _compose_labeled_grid
from blouk.inference.pipeline import (
    GenerationMetadata,
    _build_scheduler,
    discover_lora_checkpoints,
    ensure_trigger_in_prompt,
    read_png_metadata,
    save_image_with_metadata,
    sort_checkpoints_chronologically,
)


def test_png_metadata_roundtrip(tmp_path: Path) -> None:
    img = Image.new("RGB", (128, 128), color=(255, 255, 255))
    meta = GenerationMetadata(
        prompt="BloukStyle, a raven perched on an iron gate",
        negative_prompt="blurry, photo",
        seed=1337,
        steps=28,
        guidance_scale=6.5,
        width=1024,
        height=1024,
        lora_path="/models/run/checkpoint-01500",
        lora_scale=0.85,
        scheduler="dpmpp_2m_karras",
        base_model_id="stabilityai/stable-diffusion-xl-base-1.0",
        created_at="2026-12-09T12:00:00+00:00",
    )
    out = save_image_with_metadata(img, tmp_path / "art.png", meta)
    loaded = read_png_metadata(out)

    assert loaded is not None
    assert loaded == meta


def test_ensure_trigger_in_prompt() -> None:
    assert ensure_trigger_in_prompt("a cozy cabin", "BloukStyle") == "BloukStyle, a cozy cabin"
    assert (
        ensure_trigger_in_prompt("BloukStyle, a cozy cabin", "BloukStyle")
        == "BloukStyle, a cozy cabin"
    )
    assert (
        ensure_trigger_in_prompt("a cozy cabin", "BloukStyle", auto_prepend=False) == "a cozy cabin"
    )


def test_discover_lora_checkpoints_ignores_adapter_state(tmp_path: Path) -> None:
    ckpt1 = tmp_path / "run1/checkpoint-00500"
    ckpt1.mkdir(parents=True)
    (ckpt1 / "pytorch_lora_weights.safetensors").write_bytes(b"mock")
    (ckpt1 / "adapter_state.safetensors").write_bytes(b"mock")

    standalone = tmp_path / "custom_style.safetensors"
    standalone.write_bytes(b"mock")

    found = discover_lora_checkpoints(tmp_path)
    assert ckpt1 in found
    assert standalone in found
    assert (ckpt1 / "adapter_state.safetensors") not in found


def test_sort_checkpoints_chronologically_places_final_last(tmp_path: Path) -> None:
    paths = [
        tmp_path / "final",
        tmp_path / "checkpoint-01000",
        tmp_path / "interrupted-00150",
        tmp_path / "checkpoint-00200",
        tmp_path / "checkpoint-00100",
    ]
    ordered = [p.name for p in sort_checkpoints_chronologically(paths)]
    assert ordered == [
        "checkpoint-00100",
        "interrupted-00150",
        "checkpoint-00200",
        "checkpoint-01000",
        "final",
    ]


def test_build_scheduler_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="Unsupported scheduler"):
        _build_scheduler("invalid_sched", {})


def test_compose_labeled_grid_dimensions() -> None:
    tile = Image.new("RGB", (256, 256), color=(255, 255, 255))
    grid = _compose_labeled_grid(
        rows=[[tile, tile], [tile, tile]],
        row_labels=["first test prompt", "second test prompt"],
        col_labels=["Base SDXL", "final"],
        cell_size=128,
    )
    assert grid.mode == "RGB"
    assert grid.width > 256
    assert grid.height > 256
