"""Checkpoint comparison grid generator to visually pick the best LoRA epoch/step."""

from __future__ import annotations

import textwrap
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from blouk.config import BloukConfig
from blouk.inference.pipeline import BloukGenerator

DEFAULT_EVAL_PROMPTS: list[str] = [
    "a lone traveler standing on a windy cliff overlooking the sea",
    "a quiet cobblestone alley with old crooked houses and lanterns",
    "a curious cat sitting beside a teacup on a wooden table",
]


def _load_label_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _compose_labeled_grid(
    rows: list[list[Image.Image]],
    row_labels: list[str],
    col_labels: list[str],
    cell_size: int = 512,
) -> Image.Image:
    """Assemble a clean contact sheet with legible column headers and row captions."""
    header_h = 56
    label_w = 290
    pad = 14

    n_rows = len(rows)
    n_cols = len(col_labels)
    canvas_w = label_w + n_cols * (cell_size + pad) + pad
    canvas_h = header_h + n_rows * (cell_size + pad) + pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    header_font = _load_label_font(20)
    prompt_font = _load_label_font(17)

    for col_idx, col_name in enumerate(col_labels):
        x = label_w + pad + col_idx * (cell_size + pad)
        draw.text((x + 8, 16), col_name[:36], fill=(15, 15, 15), font=header_font)

    for row_idx, (prompt, images) in enumerate(zip(row_labels, rows, strict=True)):
        y = header_h + pad + row_idx * (cell_size + pad)
        wrapped = "\n".join(textwrap.wrap(prompt[:180], width=24))
        draw.multiline_text((16, y + 16), wrapped, fill=(25, 25, 25), font=prompt_font, spacing=6)

        for col_idx, img in enumerate(images):
            x = label_w + pad + col_idx * (cell_size + pad)
            thumb = img.copy()
            thumb.thumbnail((cell_size, cell_size), Image.Resampling.LANCZOS)
            offset_x = x + (cell_size - thumb.width) // 2
            offset_y = y + (cell_size - thumb.height) // 2
            canvas.paste(thumb, (offset_x, offset_y))

    return canvas


def generate_eval_grid(
    config: BloukConfig,
    checkpoints: list[Path],
    prompts: list[str] | None = None,
    include_base: bool = True,
    seed: int = 42,
    lora_scale: float | None = None,
    steps: int | None = None,
    guidance_scale: float | None = None,
    width: int = 1024,
    height: int = 1024,
    output_path: Path | None = None,
) -> Path:
    """Generate a side-by-side comparison grid across multiple LoRA checkpoints."""
    eval_prompts = prompts or DEFAULT_EVAL_PROMPTS
    targets: list[tuple[str, Path | None]] = []
    if include_base:
        targets.append(("Base SDXL (no LoRA)", None))
    for ckpt in checkpoints:
        targets.append((ckpt.name, ckpt))

    if not targets:
        raise ValueError("No checkpoints selected for evaluation.")

    generator = BloukGenerator(config)
    grid_rows: list[list[Image.Image]] = [[] for _ in eval_prompts]

    try:
        for _label, ckpt_path in targets:
            for row_idx, prompt in enumerate(eval_prompts):
                items = generator.generate(
                    prompt=prompt,
                    lora_path=ckpt_path,
                    lora_scale=lora_scale,
                    steps=steps,
                    guidance_scale=guidance_scale,
                    width=width,
                    height=height,
                    seed=seed + row_idx,
                    count=1,
                    auto_prepend_trigger=(ckpt_path is not None),
                    save=False,
                )
                grid_rows[row_idx].append(items[0].image)
    finally:
        generator.unload()

    col_labels = [label for label, _ in targets]
    grid_img = _compose_labeled_grid(grid_rows, eval_prompts, col_labels)

    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    dest = output_path or (config.paths.outputs_dir / f"eval_grid_{timestamp}.png")
    dest.parent.mkdir(parents=True, exist_ok=True)
    grid_img.save(dest, format="PNG")
    return dest
