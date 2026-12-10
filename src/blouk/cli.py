"""Typer command-line interface for the blouk local LoRA training & generation studio."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from blouk.config import BloukConfig, TrainingConfig, diagnose_hardware, load_config

app = typer.Typer(
    name="blouk",
    help="100% local SDXL QLoRA fine-tuning and image generation studio for personal drawings.",
    no_args_is_help=True,
)
console = Console()


def _load(config_path: Path | None) -> BloukConfig:
    try:
        return load_config(config_path)
    except FileNotFoundError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc


@app.command()
def doctor(
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Path to YAML configuration file."),
    ] = None,
) -> None:
    """Inspect local GPU, VRAM, RAM, WSL2 limits, disk space, and ML libraries."""
    cfg = _load(config)
    report = diagnose_hardware(Path.cwd())

    table = Table(title="blouk Hardware & Environment Diagnostics")
    table.add_column("Check", style="bold cyan")
    table.add_column("Value")

    table.add_row("Python", report.python_version)
    table.add_row("OS / Kernel", f"{report.os_info} ({'WSL2' if report.is_wsl2 else 'Native'})")
    table.add_row(
        "System RAM",
        f"{report.ram_available_gb:.1f} GB available / {report.ram_total_gb:.1f} GB total "
        f"(swap: {report.swap_total_gb:.1f} GB)",
    )
    table.add_row("Free Disk", f"{report.disk_free_gb:.1f} GB")
    if report.cuda_available:
        table.add_row(
            "GPU / VRAM",
            f"[green]{report.gpu_name}[/green] — "
            f"{report.vram_free_gb:.2f} GB free / {report.vram_total_gb:.2f} GB total "
            f"(bf16={'yes' if report.bf16_supported else 'no'})",
        )
    else:
        table.add_row("GPU / VRAM", "[red]CUDA not available[/red]")

    table.add_row("Trigger Token", cfg.project.trigger_token)
    table.add_row("Base Model", cfg.project.base_model_id)
    table.add_row("4-bit QLoRA Mode", "enabled" if cfg.training.quantize_unet_4bit else "disabled")
    console.print(table)

    pkg_table = Table(title="Installed ML Libraries")
    pkg_table.add_column("Package", style="bold")
    pkg_table.add_column("Version")
    for pkg, ver in report.packages.items():
        pkg_table.add_row(pkg, f"[green]{ver}[/green]" if ver else "[red]missing[/red]")
    console.print(pkg_table)

    if report.warnings:
        console.print("\n[bold yellow]Warnings & Tips:[/bold yellow]")
        for warning in report.warnings:
            console.print(f"  • {warning}")
    else:
        console.print("\n[bold green]All checks passed! Ready to prepare and train.[/bold green]")


@app.command()
def prepare(
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    clean: Annotated[
        bool,
        typer.Option("--clean", help="Clear existing prepared and duplicate folders first."),
    ] = False,
    prune: Annotated[
        bool,
        typer.Option("--prune", help="Remove orphaned prepared/cached files no longer in raw_dir."),
    ] = False,
    normalize_paper: Annotated[
        bool | None,
        typer.Option(
            "--normalize-paper/--no-normalize-paper",
            help="Lift grayish/cream scanned paper to crisp white (leaves colored art intact).",
        ),
    ] = None,
    resolution: Annotated[
        int | None,
        typer.Option("--resolution", help="Override base bucket resolution (1024 or 768)."),
    ] = None,
) -> None:
    """Validate, normalize (EXIF + RGBA white paper), deduplicate, and bucket drawings."""
    from blouk.data.prepare import prepare_dataset

    cfg = _load(config)
    if normalize_paper is not None:
        cfg.prepare.normalize_paper_white = normalize_paper
    if resolution is not None:
        if resolution not in (768, 1024):
            console.print("[red]--resolution must be 768 or 1024.[/red]")
            raise typer.Exit(code=1)
        cfg.prepare.base_resolution = resolution  # type: ignore[assignment]

    try:
        report = prepare_dataset(cfg, clean=clean, prune=prune)
    except FileNotFoundError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    table = Table(title="Dataset Preparation Summary")
    table.add_column("Metric", style="bold cyan")
    table.add_column("Count", justify="right")
    table.add_row("Scanned raw files", str(report.scanned))
    table.add_row("Accepted drawings", f"[green]{report.accepted}[/green]")
    table.add_row("Reused existing prepared PNGs", str(report.reused))
    table.add_row("Paper white-balanced", str(report.paper_normalized))
    table.add_row("Quarantined duplicates", str(report.duplicates))
    if prune:
        table.add_row("Pruned orphaned files", str(report.pruned))
    table.add_row("Skipped (too small)", str(report.skipped_too_small))
    table.add_row("Skipped (corrupt)", str(report.skipped_corrupt))
    console.print(table)

    if report.bucket_counts:
        b_table = Table(title="SDXL Aspect-Ratio Bucket Distribution")
        b_table.add_column("Bucket", style="bold")
        b_table.add_column("Images", justify="right")
        for label, count in report.bucket_counts.items():
            b_table.add_row(label, str(count))
        console.print(b_table)

    console.print(f"Manifest written to: [bold]{report.manifest_path}[/bold]")


@app.command()
def caption(
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Regenerate captions even if they already exist."),
    ] = False,
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit", help="Only caption the first N pending images (useful for testing)."
        ),
    ] = None,
) -> None:
    """Auto-caption prepared drawings locally with Florence-2-base-ft."""
    from blouk.data.caption import caption_dataset

    cfg = _load(config)
    try:
        report = caption_dataset(cfg, force=force, limit=limit)
    except FileNotFoundError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[green]Captioning finished[/green]: total={report.total}, "
        f"captioned={report.captioned}, skipped={report.skipped}, failed={report.failed}"
    )
    if report.errors:
        console.print("[yellow]Failed items:[/yellow]")
        for err in report.errors[:10]:
            console.print(f"  • {err}")


@app.command()
def cache(
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Recompute all latents and text embeddings from scratch."),
    ] = False,
) -> None:
    """Pre-compute SDXL VAE latents and dual-CLIP embeddings to disk in two memory-safe passes."""
    from blouk.data.cache import cache_dataset

    cfg = _load(config)
    try:
        report = cache_dataset(cfg, force=force)
    except FileNotFoundError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[green]Caching finished[/green] ({report.total} images): "
        f"latents computed={report.latents_computed} (reused={report.latents_reused}) | "
        f"embeddings computed={report.embeddings_computed} (reused={report.embeddings_reused})"
    )


@app.command()
def train(
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    epochs: Annotated[
        int | None, typer.Option("--epochs", help="Override number of epochs.")
    ] = None,
    lr: Annotated[float | None, typer.Option("--lr", help="Override learning rate.")] = None,
    rank: Annotated[int | None, typer.Option("--rank", help="Override LoRA rank.")] = None,
    save_every: Annotated[
        int | None,
        typer.Option("--save-every", help="Save a checkpoint every N optimizer steps."),
    ] = None,
    run_name: Annotated[
        str | None, typer.Option("--run-name", help="Override output run folder.")
    ] = None,
    resume: Annotated[
        Path | None,
        typer.Option("--resume", help="Resume training from a saved checkpoint directory."),
    ] = None,
    no_4bit: Annotated[
        bool,
        typer.Option("--no-4bit", help="Disable 4-bit UNet quantization (needs >=12 GB VRAM/RAM)."),
    ] = False,
) -> None:
    """Train a personal SDXL QLoRA on pre-cached drawings (resumable with --resume)."""
    from blouk.training.train_lora import train_sdxl_lora

    cfg = _load(config)
    updates: dict[str, object] = {}
    if epochs is not None:
        updates["epochs"] = epochs
    if lr is not None:
        updates["learning_rate"] = lr
    if rank is not None:
        updates["lora_rank"] = rank
    if save_every is not None:
        updates["save_every_steps"] = save_every
    if run_name is not None:
        updates["run_name"] = run_name
    if no_4bit:
        updates["quantize_unet_4bit"] = False

    if updates:
        merged = cfg.training.model_dump()
        merged.update(updates)
        try:
            cfg.training = TrainingConfig.model_validate(merged)
        except ValidationError as exc:
            console.print(f"[red]Invalid training override:[/red]\n{exc}")
            raise typer.Exit(code=1) from exc

    try:
        report = train_sdxl_lora(cfg, resume_from=resume)
    except FileNotFoundError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    status = "Interrupted (saved safely)" if report.interrupted else "Completed"
    console.print(
        f"[bold green]Training {status}[/bold green]: steps={report.total_optimizer_steps}, "
        f"final_loss={report.final_loss:.4f}, checkpoint={report.final_checkpoint}"
    )


@app.command("eval")
def evaluate(
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    run: Annotated[
        str | None,
        typer.Option(
            "--run", help="Run folder name inside models/ (defaults to training.run_name)."
        ),
    ] = None,
    prompt: Annotated[
        list[str] | None,
        typer.Option("--prompt", "-p", help="Evaluation prompt (repeatable)."),
    ] = None,
    seed: Annotated[
        int, typer.Option("--seed", help="Base seed for deterministic comparison.")
    ] = 42,
    scale: Annotated[float | None, typer.Option("--scale", help="LoRA strength scale.")] = None,
    include_base: Annotated[
        bool,
        typer.Option("--include-base/--no-base", help="Include base SDXL column without LoRA."),
    ] = True,
    output: Annotated[Path | None, typer.Option("--out", "-o", help="Output PNG path.")] = None,
) -> None:
    """Generate a side-by-side comparison grid across saved checkpoints of a training run."""
    from blouk.inference.eval_grid import generate_eval_grid
    from blouk.inference.pipeline import (
        discover_lora_checkpoints,
        sort_checkpoints_chronologically,
    )

    cfg = _load(config)
    run_dir = cfg.paths.models_dir / (run or cfg.training.run_name)
    checkpoints = sort_checkpoints_chronologically(discover_lora_checkpoints(run_dir))
    if not checkpoints:
        console.print(f"[red]No LoRA checkpoints found in {run_dir}.[/red]")
        raise typer.Exit(code=1)

    grid_path = generate_eval_grid(
        config=cfg,
        checkpoints=checkpoints,
        prompts=prompt or None,
        include_base=include_base,
        seed=seed,
        lora_scale=scale,
        output_path=output,
    )
    console.print(f"[green]Evaluation grid saved to:[/green] [bold]{grid_path}[/bold]")


@app.command()
def generate(
    prompt: Annotated[str, typer.Argument(help="Text prompt describing the image to generate.")],
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    lora: Annotated[
        Path | None,
        typer.Option(
            "--lora", "-l", help="Path to a LoRA checkpoint directory or .safetensors file."
        ),
    ] = None,
    scale: Annotated[
        float | None, typer.Option("--scale", help="LoRA strength (0.0 - 1.5).")
    ] = None,
    negative: Annotated[
        str | None, typer.Option("--negative", "-n", help="Negative prompt.")
    ] = None,
    width: Annotated[
        int | None, typer.Option("--width", "-W", help="Image width (multiple of 64).")
    ] = None,
    height: Annotated[
        int | None, typer.Option("--height", "-H", help="Image height (multiple of 64).")
    ] = None,
    steps: Annotated[int | None, typer.Option("--steps", help="Denoising steps.")] = None,
    cfg_scale: Annotated[float | None, typer.Option("--cfg", help="Guidance scale.")] = None,
    seed: Annotated[
        int | None, typer.Option("--seed", help="Fixed seed (random if omitted).")
    ] = None,
    count: Annotated[int, typer.Option("--count", help="Number of images to generate.")] = 1,
    scheduler: Annotated[
        str | None, typer.Option("--scheduler", help="dpmpp_2m_karras or euler_a")
    ] = None,
    no_trigger: Annotated[
        bool,
        typer.Option("--no-trigger", help="Do not auto-prepend the project trigger token."),
    ] = False,
    out_dir: Annotated[
        Path | None, typer.Option("--out-dir", "-o", help="Output directory.")
    ] = None,
) -> None:
    """Generate images from a text prompt using your local SDXL + LoRA pipeline."""
    from blouk.inference.pipeline import (
        VALID_SCHEDULERS,
        BloukGenerator,
        discover_lora_checkpoints,
    )

    cfg = _load(config)
    if scheduler is not None and scheduler not in VALID_SCHEDULERS:
        allowed = ", ".join(VALID_SCHEDULERS)
        console.print(f"[red]Invalid --scheduler '{scheduler}'. Choose one of: {allowed}[/red]")
        raise typer.Exit(code=1)
    chosen_lora = lora
    if chosen_lora is None:
        discovered = discover_lora_checkpoints(cfg.paths.models_dir)
        if discovered:
            chosen_lora = discovered[0]
            console.print(f"[cyan]Auto-selected latest LoRA checkpoint:[/cyan] {chosen_lora}")
        else:
            console.print("[yellow]No trained LoRA found yet; generating with base SDXL.[/yellow]")

    generator = BloukGenerator(cfg)
    try:
        items = generator.generate(
            prompt=prompt,
            negative_prompt=negative,
            lora_path=chosen_lora,
            lora_scale=scale,
            steps=steps,
            guidance_scale=cfg_scale,
            width=width,
            height=height,
            seed=seed,
            count=count,
            scheduler=scheduler,
            auto_prepend_trigger=not no_trigger,
            save_dir=out_dir,
            save=True,
        )
    finally:
        generator.unload()

    for item in items:
        console.print(
            f"[green]Saved:[/green] [bold]{item.path}[/bold] "
            f"(seed={item.metadata.seed}, lora_scale={item.metadata.lora_scale})"
        )


@app.command()
def ui(
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    host: Annotated[str, typer.Option("--host", help="Bind host address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="HTTP port for the local Web UI.")] = 7860,
) -> None:
    """Launch the local Gradio Web UI (Generate, Gallery, Caption Inspector)."""
    from blouk.ui.app import launch_ui

    cfg = _load(config)
    console.print(f"[bold cyan]Starting blouk Web UI at http://{host}:{port}[/bold cyan]")
    launch_ui(cfg, host=host, port=port)


if __name__ == "__main__":
    app()
