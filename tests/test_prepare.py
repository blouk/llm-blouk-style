"""Unit tests for dataset preparation, RGBA white-paper compositing, and deduplication."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from blouk.config import BloukConfig
from blouk.data.prepare import (
    load_manifest,
    normalize_paper_levels,
    normalize_to_rgb,
    prepare_dataset,
)


def _make_ink_drawing(
    size: tuple[int, int], seed_offset: int, transparent: bool = False
) -> Image.Image:
    mode = "RGBA" if transparent else "RGB"
    bg = (0, 0, 0, 0) if transparent else (255, 255, 255)
    img = Image.new(mode, size, color=bg)
    draw = ImageDraw.Draw(img)
    ink = (0, 0, 0, 255) if transparent else (0, 0, 0)

    w, h = size
    # Draw distinct geometric patterns so pHash separates different drawings reliably
    if seed_offset == 0:
        draw.rectangle([w * 0.15, h * 0.15, w * 0.85, h * 0.85], outline=ink, width=18)
        draw.line([0, 0, w, h], fill=ink, width=16)
    else:
        draw.ellipse([w * 0.2, h * 0.1, w * 0.8, h * 0.7], fill=ink)
        draw.rectangle([w * 0.1, h * 0.75, w * 0.9, h * 0.92], fill=ink)
    return img


def test_normalize_to_rgb_composites_transparent_png_on_white() -> None:
    rgba = Image.new("RGBA", (64, 64), color=(0, 0, 0, 0))
    rgba.putpixel((32, 32), (0, 0, 0, 255))

    rgb = normalize_to_rgb(rgba, rgba_background=(255, 255, 255))
    assert rgb.mode == "RGB"
    assert rgb.getpixel((0, 0)) == (255, 255, 255)
    assert rgb.getpixel((32, 32)) == (0, 0, 0)


def test_normalize_to_rgb_scales_16bit_grayscale_tiff(tmp_path: Path) -> None:
    arr = np.array([[0, 32768, 65535], [16384, 49152, 65535]], dtype=np.uint16)
    tiff_path = tmp_path / "scan16.tiff"
    Image.fromarray(arr).save(tiff_path, format="TIFF")

    with Image.open(tiff_path) as loaded:
        rgb = normalize_to_rgb(loaded)

    assert rgb.mode == "RGB"
    assert rgb.getpixel((0, 0)) == (0, 0, 0)
    assert rgb.getpixel((1, 0)) == (128, 128, 128)
    assert rgb.getpixel((2, 0)) == (255, 255, 255)


def test_prepare_dataset_filters_dedups_and_preserves_sidecars(tmp_path: Path) -> None:
    cfg = BloukConfig().resolve_paths(tmp_path)
    cfg.prepare.base_resolution = 768
    cfg.paths.raw_dir.mkdir(parents=True, exist_ok=True)

    # 1. Valid transparent PNG drawing with manual sidecar caption
    d1 = _make_ink_drawing((800, 800), seed_offset=0, transparent=True)
    d1_path = cfg.paths.raw_dir / "drawing_one.png"
    d1.save(d1_path)
    d1_path.with_suffix(".txt").write_text("BloukStyle, a geometric square\n", encoding="utf-8")

    # 2. Exact duplicate of drawing_one -> should be quarantined, never deleted from raw_dir
    d1.save(cfg.paths.raw_dir / "drawing_one_copy.png")

    # 3. Distinct portrait drawing
    d2 = _make_ink_drawing((700, 1000), seed_offset=1, transparent=False)
    d2.save(cfg.paths.raw_dir / "drawing_two.jpg")

    # 4. Too small image -> skipped
    Image.new("RGB", (200, 200), color=(255, 255, 255)).save(cfg.paths.raw_dir / "tiny.png")

    # 5. Corrupt image -> skipped
    (cfg.paths.raw_dir / "corrupt.png").write_bytes(b"not a real png")

    report = prepare_dataset(cfg)

    assert report.scanned == 5
    assert report.accepted == 2
    assert report.duplicates == 1
    assert report.skipped_too_small == 1
    assert report.skipped_corrupt == 1

    # Raw originals must remain untouched
    assert (cfg.paths.raw_dir / "drawing_one_copy.png").exists()
    assert len(list(cfg.paths.duplicates_dir.glob("*"))) == 1

    entries = load_manifest(cfg.paths.manifest_path)
    assert len(entries) == 2

    by_src = {e.source_path: e for e in entries}
    assert by_src["drawing_one.png"].caption == "BloukStyle, a geometric square"
    assert (cfg.paths.prepared_dir / by_src["drawing_one.png"].image_path).exists()

    # Check white background compositing persisted on disk
    with Image.open(cfg.paths.prepared_dir / by_src["drawing_one.png"].image_path) as saved:
        assert saved.size == (768, 768)
        assert saved.getpixel((0, 0)) == (0, 0, 0) or saved.getpixel((10, 750)) == (255, 255, 255)


def test_prepare_prefers_lossless_and_supports_incremental_reuse_and_prune(tmp_path: Path) -> None:
    cfg = BloukConfig().resolve_paths(tmp_path)
    cfg.prepare.base_resolution = 768
    cfg.paths.raw_dir.mkdir(parents=True, exist_ok=True)

    img = _make_ink_drawing((800, 800), seed_offset=0, transparent=False)
    # Save both .jpg and .png of the exact same drawing -> PNG must win over JPG
    img.save(cfg.paths.raw_dir / "same.jpg", quality=92)
    img.save(cfg.paths.raw_dir / "same.png")

    first_report = prepare_dataset(cfg)
    assert first_report.accepted == 1
    assert first_report.duplicates == 1
    entries = load_manifest(cfg.paths.manifest_path)
    assert entries[0].source_path == "same.png"

    # Second run without changes should reuse the already-prepared PNG
    second_report = prepare_dataset(cfg)
    assert second_report.reused == 1

    # Create orphaned files + trigger-only cache, then verify --prune cleans only orphans
    cfg.paths.latents_dir.mkdir(parents=True, exist_ok=True)
    cfg.paths.embeddings_dir.mkdir(parents=True, exist_ok=True)
    orphan_png = cfg.paths.prepared_images_dir / "deleted_drawing.png"
    orphan_lat = cfg.paths.latents_dir / "deleted_drawing.safetensors"
    trigger_embed = cfg.paths.embeddings_dir / "_trigger_only.safetensors"
    orphan_png.write_bytes(b"stale")
    orphan_lat.write_bytes(b"stale")
    trigger_embed.write_bytes(b"keep")

    pruned_report = prepare_dataset(cfg, prune=True)
    assert pruned_report.pruned == 2
    assert not orphan_png.exists()
    assert not orphan_lat.exists()
    assert trigger_embed.exists()


def test_normalize_paper_levels_cleans_cream_scans_but_preserves_colored_backgrounds() -> None:
    # 1. Grayish/cream scanned white paper (195, 188, 176) with dark ink (22, 22, 22)
    scan_arr = np.full((128, 128, 3), [195, 188, 176], dtype=np.uint8)
    scan_arr[20:40, 20:100] = [22, 22, 22]
    scan_arr[60:80, 20:100] = [110, 106, 100]  # midtone pencil shading
    cleaned, changed = normalize_paper_levels(Image.fromarray(scan_arr, mode="RGB"))
    assert changed is True
    assert cleaned.getpixel((5, 5)) == (255, 255, 255)
    assert cleaned.getpixel((30, 30)) == (0, 0, 0)
    # Midtone shading must remain mid-gray (not posterized to pure black or white)
    mid_r, mid_g, mid_b = cleaned.getpixel((70, 70))
    assert 100 < mid_r < 160 and 100 < mid_g < 160 and 100 < mid_b < 160

    # 2. Intentional red poster background -> untouched
    red_arr = np.full((64, 64, 3), [237, 37, 38], dtype=np.uint8)
    _, red_changed = normalize_paper_levels(Image.fromarray(red_arr, mode="RGB"))
    assert red_changed is False

    # 3. Pastel blue background (spread=39 > 28) -> untouched
    pastel_arr = np.full((64, 64, 3), [172, 190, 211], dtype=np.uint8)
    _, pastel_changed = normalize_paper_levels(Image.fromarray(pastel_arr, mode="RGB"))
    assert pastel_changed is False

    # 4. Already pure white digital drawing -> untouched
    white_arr = np.full((64, 64, 3), [255, 255, 255], dtype=np.uint8)
    _, white_changed = normalize_paper_levels(Image.fromarray(white_arr, mode="RGB"))
    assert white_changed is False
