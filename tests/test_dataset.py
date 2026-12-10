"""Unit tests for lazy CachedLatentDataset and BucketBatchSampler."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.utils.data import DataLoader

from blouk.data.cache import TRIGGER_ONLY_EMBEDDING_FILE
from blouk.data.prepare import ManifestEntry, save_manifest
from blouk.training.dataset import BucketBatchSampler, CachedLatentDataset


def _populate_mock_cache(tmp_path: Path) -> tuple[Path, Path, Path]:
    prepared_dir = tmp_path / "prepared"
    manifest_path = prepared_dir / "manifest.jsonl"
    latents_dir = tmp_path / "cache/latents"
    embeddings_dir = tmp_path / "cache/embeddings"
    latents_dir.mkdir(parents=True)
    embeddings_dir.mkdir(parents=True)

    specs = [
        ("sq1", 1024, 1024, 1.0),
        ("sq2", 1024, 1024, 2.0),
        ("pt1", 832, 1216, 3.0),
        ("pt2", 832, 1216, 4.0),
    ]
    entries: list[ManifestEntry] = []
    for eid, w, h, fill_val in specs:
        entries.append(
            ManifestEntry(
                id=eid,
                source_path=f"{eid}.png",
                image_path=f"images/{eid}.png",
                caption_path=f"images/{eid}.txt",
                caption=f"BloukStyle, drawing {eid}",
                orig_width=w,
                orig_height=h,
                crop_top=0,
                crop_left=0,
                target_width=w,
                target_height=h,
                phash="0" * 16,
            )
        )
        save_file(
            {
                "latent_mean": torch.full((4, h // 8, w // 8), fill_val, dtype=torch.float16),
                "latent_std": torch.zeros((4, h // 8, w // 8), dtype=torch.float16),
                "time_ids": torch.tensor([h, w, 0, 0, h, w], dtype=torch.int64),
            },
            str(latents_dir / f"{eid}.safetensors"),
            metadata={"target_height": str(h), "target_width": str(w), "scaling_factor": "0.13025"},
        )
        save_file(
            {
                "prompt_embeds": torch.full((77, 2048), fill_val, dtype=torch.float16),
                "pooled_prompt_embeds": torch.full((1280,), fill_val, dtype=torch.float16),
            },
            str(embeddings_dir / f"{eid}.safetensors"),
        )

    save_file(
        {
            "prompt_embeds": torch.full((77, 2048), -9.0, dtype=torch.float16),
            "pooled_prompt_embeds": torch.full((1280,), -9.0, dtype=torch.float16),
        },
        str(embeddings_dir / TRIGGER_ONLY_EMBEDDING_FILE),
    )

    save_manifest(entries, manifest_path)
    return manifest_path, latents_dir, embeddings_dir


def test_bucket_batch_sampler_keeps_identical_shapes_per_batch(tmp_path: Path) -> None:
    manifest_path, latents_dir, embeddings_dir = _populate_mock_cache(tmp_path)
    dataset = CachedLatentDataset(
        manifest_path=manifest_path,
        latents_dir=latents_dir,
        embeddings_dir=embeddings_dir,
        caption_dropout_prob=0.0,
        resample_latents=False,
    )
    sampler = BucketBatchSampler(dataset.entries, batch_size=2, shuffle=True, seed=123)
    loader = DataLoader(dataset, batch_sampler=sampler)

    batches = list(loader)
    assert len(batches) == 2
    shapes = sorted(tuple(b["latents"].shape) for b in batches)
    assert shapes == [(2, 4, 128, 128), (2, 4, 152, 104)]


def test_caption_dropout_swaps_to_trigger_only_embedding(tmp_path: Path) -> None:
    manifest_path, latents_dir, embeddings_dir = _populate_mock_cache(tmp_path)
    dataset = CachedLatentDataset(
        manifest_path=manifest_path,
        latents_dir=latents_dir,
        embeddings_dir=embeddings_dir,
        caption_dropout_prob=1.0,
        resample_latents=False,
    )
    sample = dataset[0]
    assert torch.allclose(sample["prompt_embeds"], torch.full((77, 2048), -9.0))
    assert torch.allclose(sample["pooled_prompt_embeds"], torch.full((1280,), -9.0))
