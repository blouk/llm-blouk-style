"""Unit tests for Florence-2 caption cleaning and BloukStyle trigger injection."""

from __future__ import annotations

from pathlib import Path

from blouk.data.caption import (
    format_training_caption,
    strip_style_boilerplate,
    update_entry_caption,
)
from blouk.data.prepare import ManifestEntry, load_manifest, save_manifest


def test_strip_style_boilerplate_removes_bw_and_drawing_prefixes() -> None:
    raw = "The image shows a black and white ink drawing of a cat sitting on a wooden fence."
    assert strip_style_boilerplate(raw) == "a cat sitting on a wooden fence."

    raw2 = "A detailed hand-drawn pencil sketch depicting a tall lighthouse in black and white."
    assert strip_style_boilerplate(raw2) == "a tall lighthouse"

    raw3 = "a black and white image. In this image we can see a drawing of an octopus."
    assert strip_style_boilerplate(raw3) == "an octopus."


def test_strip_style_preserves_actual_subject_colors() -> None:
    raw = "A black and white cat sleeping beside an old book."
    assert strip_style_boilerplate(raw) == "A black and white cat sleeping beside an old book."


def test_format_training_caption_is_idempotent() -> None:
    first = format_training_caption(
        "This is a monochrome illustration of a crooked house under a moon.",
        trigger_token="BloukStyle",
    )
    assert first == "BloukStyle, a crooked house under a moon."

    second = format_training_caption(first, trigger_token="BloukStyle")
    assert second == first


def test_format_training_caption_handles_empty() -> None:
    assert format_training_caption("   ", trigger_token="BloukStyle") == "BloukStyle"


def test_update_entry_caption_persists_txt_and_manifest(tmp_path: Path) -> None:
    prepared_dir = tmp_path / "prepared"
    manifest_path = prepared_dir / "manifest.jsonl"
    entry = ManifestEntry(
        id="sample_1234",
        source_path="sample.png",
        image_path="images/sample_1234.png",
        caption_path="images/sample_1234.txt",
        caption="BloukStyle, old text",
        orig_width=1024,
        orig_height=1024,
        crop_top=0,
        crop_left=0,
        target_width=1024,
        target_height=1024,
        phash="0" * 16,
    )
    save_manifest([entry], manifest_path)

    update_entry_caption(
        prepared_dir=prepared_dir,
        entries=[entry],
        entry_id="sample_1234",
        new_caption="BloukStyle, a solitary tree on a hill",
        manifest_path=manifest_path,
    )

    reloaded = load_manifest(manifest_path)
    assert reloaded[0].caption == "BloukStyle, a solitary tree on a hill"
    txt_content = (prepared_dir / "images/sample_1234.txt").read_text(encoding="utf-8").strip()
    assert txt_content == "BloukStyle, a solitary tree on a hill"
