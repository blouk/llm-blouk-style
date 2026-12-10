"""Unit tests for configuration loading and Pydantic validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from blouk.config import BloukConfig, InferenceConfig, PrepareConfig, ProjectConfig, load_config


def test_load_default_yaml_config() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(repo_root / "configs/default.yaml", root_dir=repo_root)

    assert cfg.project.trigger_token == "BloukStyle"
    assert cfg.prepare.rgba_background == (255, 255, 255)
    assert cfg.training.quantize_unet_4bit is True
    assert cfg.training.noise_offset == pytest.approx(0.04)
    assert cfg.paths.raw_dir == (repo_root / "data/raw").resolve()
    assert cfg.paths.manifest_path == (repo_root / "data/prepared/manifest.jsonl").resolve()


def test_missing_explicit_config_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml", root_dir=tmp_path)


def test_config_validation_rejects_bad_values() -> None:
    with pytest.raises(ValidationError):
        ProjectConfig(trigger_token="   ")

    with pytest.raises(ValidationError):
        PrepareConfig(rgba_background=(255, 300, 0))

    with pytest.raises(ValidationError):
        InferenceConfig(default_width=1000)


def test_ensure_workspace_dirs_creates_structure(tmp_path: Path) -> None:
    cfg = BloukConfig().resolve_paths(tmp_path)
    cfg.ensure_workspace_dirs()

    assert cfg.paths.raw_dir.is_dir()
    assert cfg.paths.prepared_images_dir.is_dir()
    assert cfg.paths.duplicates_dir.is_dir()
    assert cfg.paths.latents_dir.is_dir()
    assert cfg.paths.embeddings_dir.is_dir()
    assert cfg.paths.models_dir.is_dir()
    assert cfg.paths.outputs_dir.is_dir()
