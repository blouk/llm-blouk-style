"""Lazy disk-backed cached latent/embedding dataset and bucket-aware batch sampler."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch.utils.data import Dataset, Sampler

from blouk.data.cache import TRIGGER_ONLY_EMBEDDING_FILE
from blouk.data.prepare import ManifestEntry, load_manifest

DEFAULT_SDXL_SCALING_FACTOR = 0.13025


class CachedLatentDataset(Dataset):
    """Streams pre-cached SDXL VAE latents and dual-CLIP embeddings directly from disk."""

    def __init__(
        self,
        manifest_path: Path,
        latents_dir: Path,
        embeddings_dir: Path,
        caption_dropout_prob: float = 0.10,
        resample_latents: bool = True,
    ) -> None:
        all_entries = load_manifest(manifest_path)
        self.latents_dir = latents_dir
        self.embeddings_dir = embeddings_dir
        self.caption_dropout_prob = caption_dropout_prob
        self.resample_latents = resample_latents
        self.trigger_only_path = embeddings_dir / TRIGGER_ONLY_EMBEDDING_FILE

        self.entries: list[ManifestEntry] = [
            entry
            for entry in all_entries
            if (latents_dir / f"{entry.id}.safetensors").exists()
            and (embeddings_dir / f"{entry.id}.safetensors").exists()
        ]
        if not self.entries:
            raise FileNotFoundError(
                f"No cached latent/embedding pairs found under {latents_dir} and {embeddings_dir}. "
                "Run `blouk cache` before training."
            )

        first_latent = latents_dir / f"{self.entries[0].id}.safetensors"
        self.scaling_factor = self._read_scaling_factor(first_latent)

    @staticmethod
    def _read_scaling_factor(latent_path: Path) -> float:
        try:
            with safe_open(str(latent_path), framework="pt", device="cpu") as handle:
                meta = handle.metadata() or {}
                if "scaling_factor" in meta:
                    return float(meta["scaling_factor"])
        except Exception:
            pass
        return DEFAULT_SDXL_SCALING_FACTOR

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        entry = self.entries[index]
        latent_data = load_file(str(self.latents_dir / f"{entry.id}.safetensors"), device="cpu")

        mean = latent_data["latent_mean"].to(torch.float32)
        if self.resample_latents and "latent_std" in latent_data:
            std = latent_data["latent_std"].to(torch.float32)
            latents = (mean + std * torch.randn_like(mean)) * self.scaling_factor
        else:
            latents = mean * self.scaling_factor

        time_ids = latent_data["time_ids"].to(torch.float32)

        use_trigger_only = (
            self.caption_dropout_prob > 0.0
            and self.trigger_only_path.exists()
            and random.random() < self.caption_dropout_prob
        )
        embed_path = (
            self.trigger_only_path
            if use_trigger_only
            else (self.embeddings_dir / f"{entry.id}.safetensors")
        )
        embed_data = load_file(str(embed_path), device="cpu")

        return {
            "id": entry.id,
            "latents": latents,
            "time_ids": time_ids,
            "prompt_embeds": embed_data["prompt_embeds"].to(torch.float32),
            "pooled_prompt_embeds": embed_data["pooled_prompt_embeds"].to(torch.float32),
        }


class BucketBatchSampler(Sampler[list[int]]):
    """Groups sample indices by (width, height) bucket so batches share identical tensor shapes."""

    def __init__(
        self,
        entries: list[ManifestEntry],
        batch_size: int = 1,
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

        self.buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
        for idx, entry in enumerate(entries):
            self.buckets[entry.bucket_key].append(idx)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return sum(math.ceil(len(indices) / self.batch_size) for indices in self.buckets.values())

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        batches: list[list[int]] = []

        for bucket_key in sorted(self.buckets.keys()):
            indices = list(self.buckets[bucket_key])
            if self.shuffle:
                rng.shuffle(indices)
            for start in range(0, len(indices), self.batch_size):
                batches.append(indices[start : start + self.batch_size])

        if self.shuffle:
            rng.shuffle(batches)

        yield from batches
