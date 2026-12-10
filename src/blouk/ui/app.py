"""Gradio Web UI: Generate, Gallery (with PNG metadata), and Caption Inspector."""

import json
from pathlib import Path

from blouk.config import BloukConfig
from blouk.data.caption import update_entry_caption
from blouk.data.prepare import ManifestEntry, load_manifest
from blouk.inference.pipeline import (
    ASPECT_PRESETS,
    BloukGenerator,
    discover_lora_checkpoints,
    read_png_metadata,
)

NO_LORA_LABEL = "None (Base SDXL)"


def _checkpoint_choices(models_dir: Path) -> list[tuple[str, str]]:
    choices: list[tuple[str, str]] = [(NO_LORA_LABEL, "")]
    for ckpt in discover_lora_checkpoints(models_dir):
        try:
            label = str(ckpt.relative_to(models_dir))
        except ValueError:
            label = ckpt.name
        choices.append((label, str(ckpt)))
    return choices


def _list_output_images(outputs_dir: Path) -> list[Path]:
    if not outputs_dir.exists():
        return []
    return sorted(
        (p for p in outputs_dir.glob("*.png") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


def create_ui(config: BloukConfig):
    """Build and return the Gradio Blocks application."""
    import gradio as gr

    generator = BloukGenerator(config)
    trigger = config.project.trigger_token
    inf_cfg = config.inference

    def refresh_checkpoints():
        choices = _checkpoint_choices(config.paths.models_dir)
        default_val = choices[1][1] if len(choices) > 1 else ""
        return gr.Dropdown(choices=choices, value=default_val)

    def run_generate(
        prompt: str,
        auto_trigger: bool,
        negative_prompt: str,
        lora_path_str: str,
        lora_scale: float,
        aspect_label: str,
        steps: int,
        guidance: float,
        seed: int,
        count: int,
        scheduler: str,
    ):
        if not prompt.strip():
            raise gr.Error("Please enter a prompt before generating.")
        width, height = ASPECT_PRESETS.get(aspect_label, (1024, 1024))
        items = generator.generate(
            prompt=prompt,
            negative_prompt=negative_prompt,
            lora_path=lora_path_str or None,
            lora_scale=lora_scale,
            steps=int(steps),
            guidance_scale=float(guidance),
            width=width,
            height=height,
            seed=int(seed),
            count=int(count),
            scheduler=scheduler,
            auto_prepend_trigger=auto_trigger,
            save=True,
        )
        gallery_items = [(item.image, f"seed={item.metadata.seed}") for item in items]
        info_payload = [
            {
                "file": str(item.path),
                "seed": item.metadata.seed,
                "prompt": item.metadata.prompt,
                "lora": item.metadata.lora_path,
                "lora_scale": item.metadata.lora_scale,
            }
            for item in items
        ]
        return gallery_items, json.dumps(info_payload, indent=2)

    def refresh_gallery():
        paths = _list_output_images(config.paths.outputs_dir)
        return [str(p) for p in paths], [str(p) for p in paths]

    def inspect_gallery_image(evt: gr.SelectData, file_paths: list[str]):
        if not file_paths or evt.index >= len(file_paths):
            return "", "{}"
        selected = Path(file_paths[evt.index])
        meta = read_png_metadata(selected)
        if meta is None:
            return str(selected), json.dumps({"file": str(selected), "metadata": "none"}, indent=2)
        return str(selected), meta.model_dump_json(indent=2)

    def _aspect_label_for(width: int, height: int) -> str:
        for label, dims in ASPECT_PRESETS.items():
            if dims == (width, height):
                return label
        return "Square (1024x1024)"

    def send_to_generate(selected_path_str: str):
        if not selected_path_str:
            raise gr.Error("Select an image in the gallery first.")
        meta = read_png_metadata(Path(selected_path_str))
        if meta is None:
            raise gr.Error("Selected PNG does not contain embedded blouk metadata.")
        choices = _checkpoint_choices(config.paths.models_dir)
        valid_values = {val for _, val in choices}
        lora_val = meta.lora_path if (meta.lora_path and meta.lora_path in valid_values) else ""
        return (
            meta.prompt,
            False,
            meta.negative_prompt,
            gr.Dropdown(choices=choices, value=lora_val),
            meta.lora_scale if meta.lora_path else inf_cfg.default_lora_scale,
            _aspect_label_for(meta.width, meta.height),
            meta.steps,
            meta.guidance_scale,
            meta.seed,
            meta.scheduler,
        )

    # Caption Inspector helpers
    def _filter_entries(query: str) -> list[ManifestEntry]:
        entries = load_manifest(config.paths.manifest_path)
        q = query.strip().lower()
        if not q:
            return entries
        return [
            e
            for e in entries
            if q in e.caption.lower() or q in e.id.lower() or q in e.source_path.lower()
        ]

    def load_caption_item(query: str, index: int):
        entries = _filter_entries(query)
        if not entries:
            return (
                None,
                "",
                "",
                "No prepared drawings found. Run `blouk prepare` and `blouk caption` first.",
                0,
                0,
            )
        clamped = max(0, min(index, len(entries) - 1))
        entry = entries[clamped]
        img_path = config.paths.prepared_dir / entry.image_path
        status = (
            f"Showing {clamped + 1} / {len(entries)} — "
            f"ID: `{entry.id}` | Source: `{entry.source_path}` | "
            f"Bucket: `{entry.target_width}x{entry.target_height}`"
        )
        return (
            str(img_path) if img_path.exists() else None,
            entry.id,
            entry.caption,
            status,
            clamped,
            len(entries) - 1,
        )

    def save_caption_edit(entry_id: str, new_caption: str):
        if not entry_id:
            return "Nothing selected to save."
        entries = load_manifest(config.paths.manifest_path)
        update_entry_caption(
            prepared_dir=config.paths.prepared_dir,
            entries=entries,
            entry_id=entry_id,
            new_caption=new_caption,
            manifest_path=config.paths.manifest_path,
        )
        return (
            f"Saved caption for `{entry_id}`. "
            "Re-run `uv run blouk cache` to refresh modified text embeddings before training."
        )

    initial_choices = _checkpoint_choices(config.paths.models_dir)
    default_ckpt = initial_choices[1][1] if len(initial_choices) > 1 else ""

    with gr.Blocks(title=f"{config.project.name} — Local LoRA Studio") as demo:
        gr.Markdown(
            f"# {config.project.name} — Local SDXL LoRA Studio\n"
            f"100% local image generation and caption inspector (trigger token: `{trigger}`)."
        )

        with gr.Tabs():
            with gr.Tab("Generate"):
                with gr.Row():
                    with gr.Column(scale=1):
                        prompt_box = gr.Textbox(
                            label="Prompt",
                            placeholder="a quiet lighthouse on a rocky cliff under dramatic clouds",
                            lines=3,
                        )
                        auto_trigger_chk = gr.Checkbox(
                            label=f"Auto-prepend trigger token ({trigger})",
                            value=True,
                        )
                        neg_prompt_box = gr.Textbox(
                            label="Negative Prompt",
                            value=inf_cfg.default_negative_prompt,
                            lines=2,
                        )
                        with gr.Row():
                            lora_dropdown = gr.Dropdown(
                                label="LoRA Checkpoint",
                                choices=initial_choices,
                                value=default_ckpt,
                                scale=4,
                            )
                            refresh_lora_btn = gr.Button("Refresh", scale=1)
                        lora_scale_slider = gr.Slider(
                            label="LoRA Strength",
                            minimum=0.0,
                            maximum=1.5,
                            step=0.05,
                            value=inf_cfg.default_lora_scale,
                        )
                        aspect_dropdown = gr.Dropdown(
                            label="Aspect Ratio",
                            choices=list(ASPECT_PRESETS.keys()),
                            value="Square (1024x1024)",
                        )
                        with gr.Row():
                            steps_slider = gr.Slider(
                                label="Steps",
                                minimum=10,
                                maximum=60,
                                step=1,
                                value=inf_cfg.default_steps,
                            )
                            cfg_slider = gr.Slider(
                                label="Guidance Scale (CFG)",
                                minimum=1.0,
                                maximum=15.0,
                                step=0.5,
                                value=inf_cfg.default_guidance_scale,
                            )
                        with gr.Row():
                            seed_num = gr.Number(
                                label="Seed (-1 = random)",
                                value=-1,
                                precision=0,
                            )
                            count_slider = gr.Slider(
                                label="Images",
                                minimum=1,
                                maximum=4,
                                step=1,
                                value=1,
                            )
                        scheduler_dropdown = gr.Dropdown(
                            label="Scheduler",
                            choices=["dpmpp_2m_karras", "euler_a"],
                            value=inf_cfg.scheduler,
                        )
                        generate_btn = gr.Button("Generate", variant="primary")

                    with gr.Column(scale=1):
                        gen_gallery = gr.Gallery(
                            label="Generated Images",
                            columns=2,
                            height=580,
                            object_fit="contain",
                        )
                        gen_info = gr.Code(label="Generation Metadata", language="json")

                refresh_lora_btn.click(fn=refresh_checkpoints, outputs=[lora_dropdown])
                generate_btn.click(
                    fn=run_generate,
                    inputs=[
                        prompt_box,
                        auto_trigger_chk,
                        neg_prompt_box,
                        lora_dropdown,
                        lora_scale_slider,
                        aspect_dropdown,
                        steps_slider,
                        cfg_slider,
                        seed_num,
                        count_slider,
                        scheduler_dropdown,
                    ],
                    outputs=[gen_gallery, gen_info],
                    concurrency_limit=1,
                )

            with gr.Tab("Gallery"):
                gallery_paths_state = gr.State([])
                selected_path_state = gr.State("")
                with gr.Row():
                    refresh_gal_btn = gr.Button("Refresh Gallery")
                    send_params_btn = gr.Button("Send Parameters to Generate", variant="secondary")
                with gr.Row():
                    saved_gallery = gr.Gallery(
                        label="Saved Outputs (outputs/)",
                        columns=4,
                        height=540,
                        object_fit="contain",
                    )
                    gal_meta_code = gr.Code(label="Selected PNG Metadata", language="json")

                refresh_gal_btn.click(
                    fn=refresh_gallery,
                    outputs=[saved_gallery, gallery_paths_state],
                )
                saved_gallery.select(
                    fn=inspect_gallery_image,
                    inputs=[gallery_paths_state],
                    outputs=[selected_path_state, gal_meta_code],
                )
                send_params_btn.click(
                    fn=send_to_generate,
                    inputs=[selected_path_state],
                    outputs=[
                        prompt_box,
                        auto_trigger_chk,
                        neg_prompt_box,
                        lora_dropdown,
                        lora_scale_slider,
                        aspect_dropdown,
                        steps_slider,
                        cfg_slider,
                        seed_num,
                        scheduler_dropdown,
                    ],
                )
                demo.load(fn=refresh_gallery, outputs=[saved_gallery, gallery_paths_state])

            with gr.Tab("Caption Inspector"):
                cap_index_state = gr.State(0)
                cap_max_state = gr.State(0)
                cap_entry_id_state = gr.State("")

                with gr.Row():
                    cap_search = gr.Textbox(
                        label="Filter captions or filenames",
                        placeholder="e.g. tree, portrait, house...",
                        scale=4,
                    )
                    cap_load_btn = gr.Button("Load / Filter", scale=1)
                cap_status = gr.Markdown("Click **Load / Filter** to inspect prepared drawings.")

                with gr.Row():
                    cap_image = gr.Image(label="Prepared Drawing", height=480, interactive=False)
                    with gr.Column():
                        cap_textbox = gr.Textbox(label="Training Caption", lines=6)
                        with gr.Row():
                            prev_btn = gr.Button("Previous")
                            next_btn = gr.Button("Next")
                            save_cap_btn = gr.Button("Save Caption", variant="primary")
                        cap_save_msg = gr.Markdown("")

                def _load_first(query: str):
                    img, eid, cap, status, idx, max_idx = load_caption_item(query, 0)
                    return img, eid, cap, status, idx, max_idx, ""

                def _step(query: str, idx: int, delta: int):
                    img, eid, cap, status, new_idx, max_idx = load_caption_item(query, idx + delta)
                    return img, eid, cap, status, new_idx, max_idx, ""

                cap_load_btn.click(
                    fn=_load_first,
                    inputs=[cap_search],
                    outputs=[
                        cap_image,
                        cap_entry_id_state,
                        cap_textbox,
                        cap_status,
                        cap_index_state,
                        cap_max_state,
                        cap_save_msg,
                    ],
                )
                prev_btn.click(
                    fn=lambda q, i: _step(q, i, -1),
                    inputs=[cap_search, cap_index_state],
                    outputs=[
                        cap_image,
                        cap_entry_id_state,
                        cap_textbox,
                        cap_status,
                        cap_index_state,
                        cap_max_state,
                        cap_save_msg,
                    ],
                )
                next_btn.click(
                    fn=lambda q, i: _step(q, i, 1),
                    inputs=[cap_search, cap_index_state],
                    outputs=[
                        cap_image,
                        cap_entry_id_state,
                        cap_textbox,
                        cap_status,
                        cap_index_state,
                        cap_max_state,
                        cap_save_msg,
                    ],
                )
                save_cap_btn.click(
                    fn=save_caption_edit,
                    inputs=[cap_entry_id_state, cap_textbox],
                    outputs=[cap_save_msg],
                )
                demo.load(
                    fn=lambda: _load_first(""),
                    outputs=[
                        cap_image,
                        cap_entry_id_state,
                        cap_textbox,
                        cap_status,
                        cap_index_state,
                        cap_max_state,
                        cap_save_msg,
                    ],
                )

    return demo


def launch_ui(config: BloukConfig, host: str = "127.0.0.1", port: int = 7860) -> None:
    """Launch the local Gradio web server."""
    demo = create_ui(config)
    demo.launch(
        server_name=host,
        server_port=port,
        inbrowser=False,
        allowed_paths=[str(config.paths.outputs_dir), str(config.paths.prepared_dir)],
    )
