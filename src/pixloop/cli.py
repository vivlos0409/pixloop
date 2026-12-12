"""Typer + Rich CLI entrypoint for pixloop (v0.2.0)."""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from typing import Optional

import typer
from PIL import Image
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from pixloop import __version__
from pixloop.batch_runner import BatchRunner
from pixloop.comfy_client import ComfyUIClient, ComfyUIError
from pixloop.config import PixloopConfig, load_config
from pixloop.controller import RefinementController
from pixloop.models import BatchCandidate, LoopState, LoopSummary, RoundRecord
from pixloop.vlm_inspector import VLMInspectionError, VLMInspector
from pixloop.workflow_patcher import (
    WorkflowPatchError,
    extract_params,
    load_workflow,
    resolve_nodes,
)

console = Console()
app = typer.Typer(
    name="pixloop",
    help="Local ComfyUI generation + cloud VLM inspection, two-stage upscale, resume & batch Top-K CLI.",
    no_args_is_help=True,
)


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True, show_path=False)],
        force=True,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def _print_run_summary(summary: LoopSummary) -> None:
    table = Table(title=f"pixloop Summary · {summary.run_id}", show_header=True)
    table.add_column("Round", style="cyan", justify="center")
    table.add_column("Stage", justify="center")
    table.add_column("Seed", justify="right")
    table.add_column("CFG / Steps / LoRA", justify="center")
    table.add_column("Score", justify="right")
    table.add_column("Ref Sim", justify="right")
    table.add_column("Result", justify="center")

    all_records = list(summary.rounds)
    if summary.upscaled_round is not None:
        all_records.append(summary.upscaled_round)

    for rec in all_records:
        lora_s = f"{rec.params.lora_strength}" if rec.params.lora_strength is not None else "-"
        score_s = f"{rec.inspection.overall_score:.1f}/10" if rec.inspection else "-"
        ref_s = (
            f"{rec.inspection.reference_similarity:.1f}/10"
            if (rec.inspection and rec.inspection.reference_similarity is not None)
            else "-"
        )
        if rec.inspection is None:
            res_s = "[yellow]SKIP[/yellow]"
        elif rec.inspection.passed:
            res_s = "[green]PASS[/green]"
        else:
            res_s = "[red]RETRY[/red]"
        r_label = f"#{rec.round_index}" + (" *" if rec.stage == "draft" and rec.round_index == summary.best_round_index else "")
        table.add_row(
            r_label,
            rec.stage.upper(),
            str(rec.params.seed),
            f"{rec.params.cfg} / {rec.params.steps} / {lora_s}",
            score_s,
            ref_s,
            res_s,
        )

    console.print(table)
    info_lines = [
        f"Final State : [bold]{summary.final_state.value}[/bold]",
        f"Output Dir  : {summary.output_dir}",
    ]
    if summary.best_round is not None:
        info_lines.append(f"Best Draft  : {summary.best_round.image_path}")
    if summary.upscaled_round is not None:
        info_lines.append(f"Upscaled    : {summary.upscaled_round.image_path}")
    usage = summary.total_token_usage
    if usage.total_tokens > 0:
        info_lines.append(
            f"VLM Tokens  : {usage.total_tokens:,} "
            f"(prompt={usage.prompt_tokens:,}, completion={usage.completion_tokens:,})"
        )
    if summary.report_path is not None:
        info_lines.append(f"HTML Report : {summary.report_path}")
    if summary.error_message:
        info_lines.append(f"[red]Error       : {summary.error_message}[/red]")
    console.print(Panel("\n".join(info_lines), title="Result", expand=False))


def _load_optional_upscale(
    cfg: PixloopConfig,
    upscale_flag: bool | None,
    upscale_workflow_override: Path | None,
) -> tuple[dict | None, object | None, Path | None]:
    enabled = cfg.workflow.upscale_enabled if upscale_flag is None else upscale_flag
    if not enabled:
        return None, None, None
    up_path = upscale_workflow_override or (
        Path(cfg.workflow.upscale_path) if cfg.workflow.upscale_path else None
    )
    if up_path is None:
        raise WorkflowPatchError("Upscale is enabled but no upscale_workflow path was provided.")
    up_wf = load_workflow(up_path)
    up_map = resolve_nodes(up_wf, explicit_map=cfg.workflow.upscale_node_map)
    return up_wf, up_map, up_path


@app.command()
def version() -> None:
    """Print pixloop version."""
    console.print(f"pixloop [bold cyan]{__version__}[/bold cyan]")


@app.command()
def init(
    target_dir: Path = typer.Option(Path("."), "--dir", "-d", help="Directory to initialize."),
    force: bool = typer.Option(False, "--force", "-f", help="Overwrite existing template files."),
) -> None:
    """Initialize starter config.yaml and placeholder draft/upscale ComfyUI workflows."""
    target_dir.mkdir(parents=True, exist_ok=True)
    pkg_root = Path(__file__).resolve().parent.parent.parent

    config_template = (
        (pkg_root / "config.yaml").read_text(encoding="utf-8")
        if (pkg_root / "config.yaml").exists()
        else (
            'comfyui:\n  base_url: "http://127.0.0.1:8188"\n'
            'vlm:\n  base_url: "https://api.openai.com/v1"\n'
            '  api_key: "${PIXLOOP_VLM_API_KEY}"\n  model: "gpt-4o-mini"\n'
            'workflow:\n  draft_path: "workflows/draft_workflow.json"\n'
            '  upscale_path: "workflows/upscale_workflow.json"\n'
        )
    )
    draft_template = (
        (pkg_root / "workflows" / "draft_workflow.json").read_text(encoding="utf-8")
        if (pkg_root / "workflows" / "draft_workflow.json").exists()
        else json.dumps(
            {
                "3": {
                    "class_type": "KSampler",
                    "inputs": {
                        "cfg": 5.0,
                        "denoise": 1.0,
                        "latent_image": ["5", 0],
                        "model": ["4", 0],
                        "negative": ["7", 0],
                        "positive": ["6", 0],
                        "sampler_name": "euler",
                        "scheduler": "normal",
                        "seed": 424242,
                        "steps": 28,
                    },
                },
                "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "REPLACE.safetensors"}},
                "5": {"class_type": "EmptyLatentImage", "inputs": {"batch_size": 1, "height": 1024, "width": 768}},
                "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 1], "text": "masterpiece, 1girl"}},
                "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 1], "text": "lowres, bad hands"}},
                "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
                "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "pixloop_draft", "images": ["8", 0]}},
            },
            indent=2,
        )
        + "\n"
    )
    upscale_template = (
        (pkg_root / "workflows" / "upscale_workflow.json").read_text(encoding="utf-8")
        if (pkg_root / "workflows" / "upscale_workflow.json").exists()
        else json.dumps(
            {
                "1": {"class_type": "LoadImage", "inputs": {"image": "INPUT_DRAFT_IMAGE.png"}},
                "3": {
                    "class_type": "KSampler",
                    "inputs": {
                        "cfg": 5.0,
                        "denoise": 0.35,
                        "latent_image": ["5", 0],
                        "model": ["4", 0],
                        "negative": ["7", 0],
                        "positive": ["6", 0],
                        "sampler_name": "euler",
                        "scheduler": "normal",
                        "seed": 424242,
                        "steps": 24,
                    },
                },
                "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "REPLACE.safetensors"}},
                "5": {"class_type": "VAEEncode", "inputs": {"pixels": ["1", 0], "vae": ["4", 2]}},
                "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 1], "text": "masterpiece, sharp focus"}},
                "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["4", 1], "text": "lowres, blurry"}},
                "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
                "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "pixloop_upscale", "images": ["8", 0]}},
            },
            indent=2,
        )
        + "\n"
    )

    files_to_create = [
        (target_dir / "config.yaml", config_template),
        (target_dir / "workflows" / "draft_workflow.json", draft_template),
        (target_dir / "workflows" / "upscale_workflow.json", upscale_template),
    ]
    for dest, content in files_to_create:
        if dest.exists() and not force:
            console.print(f"[yellow][skip][/yellow] {dest} already exists (use --force to overwrite).")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
            console.print(f"[green][ok][/green] Created {dest}")


@app.command("inspect-workflow")
def inspect_workflow(
    workflow_path: Optional[Path] = typer.Argument(None, help="Path to workflow JSON."),
    config_path: Path = typer.Option(Path("config.yaml"), "--config", "-c", help="Path to config.yaml."),
) -> None:
    """Inspect a ComfyUI API workflow and display resolved nodes and initial parameters."""
    explicit_map = None
    resolved_wf_path = workflow_path
    if config_path.exists():
        cfg = load_config(config_path)
        explicit_map = cfg.workflow.node_map
        if resolved_wf_path is None:
            resolved_wf_path = Path(cfg.workflow.effective_draft_path)

    if resolved_wf_path is None:
        console.print("[red]Error:[/red] provide workflow_path or a valid config.yaml.")
        raise typer.Exit(code=1)

    try:
        wf = load_workflow(resolved_wf_path)
        node_map = resolve_nodes(wf, explicit_map=explicit_map)
        params = extract_params(wf, node_map)
    except (FileNotFoundError, WorkflowPatchError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1)

    console.print(f"[bold]Workflow:[/bold] {resolved_wf_path}")
    console.print(
        f"[bold]Resolved nodes:[/bold] sampler={node_map.sampler_id}, "
        f"seed={node_map.effective_seed_node_id}.{node_map.seed_key}, "
        f"cfg={node_map.effective_cfg_node_id}.{node_map.cfg_key}, "
        f"steps={node_map.effective_steps_node_id}, "
        f"positive={node_map.positive_id}, negative={node_map.negative_id}, "
        f"latent={node_map.latent_id}, lora={node_map.lora_id}, "
        f"load_image={node_map.load_image_id}, save={node_map.save_id}"
    )
    console.print_json(params.model_dump_json(indent=2))


@app.command("test-vlm")
def test_vlm(
    image_path: Optional[Path] = typer.Argument(
        None, help="Optional candidate image. If omitted, a synthetic test image is used."
    ),
    reference: Optional[Path] = typer.Option(
        None, "--reference", "-r", help="Optional reference image for consistency check."
    ),
    config_path: Path = typer.Option(Path("config.yaml"), "--config", "-c", help="Path to config.yaml."),
    preset: Optional[str] = typer.Option(None, "--preset", "-p", help="Inspection preset name."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
) -> None:
    """Test cloud VLM API connectivity and structured JSON inspection output."""
    _configure_logging(verbose)
    try:
        cfg = load_config(config_path)
    except Exception as exc:
        console.print(f"[red]Failed to load config:[/red] {exc}")
        raise typer.Exit(code=1)

    preset_obj = cfg.get_preset(preset)
    temp_file: Path | None = None
    target_image = image_path

    if target_image is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        tmp.close()
        temp_file = Path(tmp.name)
        Image.new("RGB", (512, 512), color=(40, 80, 140)).save(temp_file)
        target_image = temp_file
        console.print(f"[yellow]No image specified; using synthetic test image {temp_file}[/yellow]")

    try:
        with console.status("[cyan]Calling cloud VLM inspector...[/cyan]"):
            with VLMInspector(cfg.vlm) as inspector:
                result = inspector.inspect(
                    image_path=target_image,
                    preset=preset_obj,
                    pass_score=cfg.loop.pass_score,
                    reference_image_path=reference,
                    min_reference_similarity=cfg.loop.min_reference_similarity,
                )
        console.print("[green]VLM inspection succeeded:[/green]")
        console.print_json(result.model_dump_json(indent=2))
    except (FileNotFoundError, VLMInspectionError) as exc:
        console.print(f"[red]VLM test failed:[/red] {exc}")
        raise typer.Exit(code=1)
    finally:
        if temp_file is not None and temp_file.exists():
            temp_file.unlink(missing_ok=True)


@app.command()
def run(
    config_path: Path = typer.Option(Path("config.yaml"), "--config", "-c", help="Path to config.yaml."),
    workflow: Optional[Path] = typer.Option(None, "--workflow", "-w", help="Override draft workflow path."),
    upscale_workflow: Optional[Path] = typer.Option(
        None, "--upscale-workflow", help="Override stage-2 upscale workflow path."
    ),
    upscale: Optional[bool] = typer.Option(
        None, "--upscale/--no-upscale", help="Enable or disable stage-2 upscale."
    ),
    reference: Optional[Path] = typer.Option(
        None, "--reference", "-r", help="Reference image path for character/style consistency check."
    ),
    prompt: Optional[str] = typer.Option(None, "--prompt", help="Override positive prompt."),
    negative: Optional[str] = typer.Option(None, "--negative", help="Override negative prompt."),
    seed: Optional[int] = typer.Option(None, "--seed", help="Override initial seed."),
    cfg_scale: Optional[float] = typer.Option(None, "--cfg", help="Override initial CFG scale."),
    steps: Optional[int] = typer.Option(None, "--steps", help="Override initial sampling steps."),
    lora_strength: Optional[float] = typer.Option(
        None, "--lora-strength", help="Override initial LoRA strength."
    ),
    max_rounds: Optional[int] = typer.Option(None, "--max-rounds", "-n", help="Override max loop rounds."),
    pass_score: Optional[float] = typer.Option(None, "--pass-score", help="Override passing score (0-10)."),
    preset: Optional[str] = typer.Option(None, "--preset", "-p", help="Override inspection preset."),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", "-o", help="Override output directory."),
    embed_images: Optional[bool] = typer.Option(
        None, "--embed-images/--no-embed-images", help="Embed images as base64 in HTML report."
    ),
    skip_health_check: bool = typer.Option(False, "--skip-health-check", help="Skip /system_stats check."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
) -> None:
    """Run the ComfyUI generation + VLM inspection loop (with optional stage-2 upscale)."""
    _configure_logging(verbose)

    try:
        cfg = load_config(config_path)
    except Exception as exc:
        console.print(f"[red]Failed to load config:[/red] {exc}")
        raise typer.Exit(code=1)

    if max_rounds is not None:
        cfg.loop.max_rounds = max_rounds
    if pass_score is not None:
        cfg.loop.pass_score = pass_score
    if preset is not None:
        cfg.loop.preset = preset
    if output_dir is not None:
        cfg.loop.output_dir = str(output_dir)
    if embed_images is not None:
        cfg.loop.embed_images_in_report = embed_images

    ref_path = reference or (Path(cfg.loop.reference_image) if cfg.loop.reference_image else None)
    wf_path = workflow or Path(cfg.workflow.effective_draft_path)

    try:
        wf_data = load_workflow(wf_path)
        node_map = resolve_nodes(wf_data, explicit_map=cfg.workflow.node_map)
        initial_params = extract_params(wf_data, node_map)
        up_wf, up_map, up_path = _load_optional_upscale(cfg, upscale, upscale_workflow)
    except (FileNotFoundError, WorkflowPatchError) as exc:
        console.print(f"[red]Workflow error:[/red] {exc}")
        raise typer.Exit(code=1)

    updates: dict[str, object] = {}
    if prompt is not None:
        updates["positive_prompt"] = prompt
    if negative is not None:
        updates["negative_prompt"] = negative
    if seed is not None:
        updates["seed"] = seed
    if cfg_scale is not None:
        updates["cfg"] = cfg_scale
    if steps is not None:
        updates["steps"] = steps
    if lora_strength is not None:
        updates["lora_strength"] = lora_strength
    if updates:
        initial_params = initial_params.model_copy(update=updates)

    def _on_round_complete(rec: RoundRecord) -> None:
        if rec.inspection is not None:
            console.print(
                f"  -> [{rec.stage.upper()} #{rec.round_index}] "
                f"score=[bold]{rec.inspection.overall_score:.1f}[/bold] "
                f"passed={rec.inspection.passed} image={rec.image_path.name}"
            )

    with ComfyUIClient(cfg.comfyui) as comfy, VLMInspector(cfg.vlm) as inspector:
        if not skip_health_check:
            try:
                comfy.check_health()
            except ComfyUIError as exc:
                console.print(f"[red]ComfyUI health check failed:[/red] {exc}")
                raise typer.Exit(code=1)

        controller = RefinementController(config=cfg, comfy_client=comfy, vlm_inspector=inspector)
        summary = controller.run(
            workflow=wf_data,
            node_map=node_map,
            initial_params=initial_params,
            workflow_path=wf_path,
            reference_image=ref_path,
            upscale_workflow=up_wf,
            upscale_node_map=up_map,
            upscale_workflow_path=up_path,
            on_round_complete=_on_round_complete,
        )

    _print_run_summary(summary)
    if summary.final_state == LoopState.FAILED:
        raise typer.Exit(code=1)


@app.command()
def resume(
    run_dir: Path = typer.Argument(..., help="Existing run directory containing run_summary.json."),
    config_path: Path = typer.Option(Path("config.yaml"), "--config", "-c", help="Path to config.yaml."),
    skip_health_check: bool = typer.Option(False, "--skip-health-check", help="Skip /system_stats check."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
) -> None:
    """Resume an interrupted or failed pixloop run from persisted state."""
    _configure_logging(verbose)
    try:
        cfg = load_config(config_path)
    except Exception as exc:
        console.print(f"[red]Failed to load config:[/red] {exc}")
        raise typer.Exit(code=1)

    with ComfyUIClient(cfg.comfyui) as comfy, VLMInspector(cfg.vlm) as inspector:
        if not skip_health_check:
            try:
                comfy.check_health()
            except ComfyUIError as exc:
                console.print(f"[red]ComfyUI health check failed:[/red] {exc}")
                raise typer.Exit(code=1)

        controller = RefinementController(config=cfg, comfy_client=comfy, vlm_inspector=inspector)
        try:
            summary = controller.resume(run_dir)
        except Exception as exc:
            console.print(f"[red]Resume failed:[/red] {exc}")
            raise typer.Exit(code=1)

    _print_run_summary(summary)
    if summary.final_state == LoopState.FAILED:
        raise typer.Exit(code=1)


@app.command()
def batch(
    config_path: Path = typer.Option(Path("config.yaml"), "--config", "-c", help="Path to config.yaml."),
    workflow: Optional[Path] = typer.Option(None, "--workflow", "-w", help="Override draft workflow path."),
    count: Optional[int] = typer.Option(None, "--count", "-n", help="Total candidate images to draw."),
    top_k: Optional[int] = typer.Option(None, "--top-k", "-k", help="Number of top candidates to select."),
    reference: Optional[Path] = typer.Option(
        None, "--reference", "-r", help="Optional reference image for consistency check."
    ),
    upscale_top_k: Optional[bool] = typer.Option(
        None, "--upscale-top-k/--no-upscale-top-k", help="Run stage-2 upscale on selected Top-K images."
    ),
    upscale_workflow: Optional[Path] = typer.Option(
        None, "--upscale-workflow", help="Override stage-2 upscale workflow path."
    ),
    prompt: Optional[str] = typer.Option(None, "--prompt", help="Override positive prompt."),
    negative: Optional[str] = typer.Option(None, "--negative", help="Override negative prompt."),
    cfg_scale: Optional[float] = typer.Option(None, "--cfg", help="Override CFG scale."),
    steps: Optional[int] = typer.Option(None, "--steps", help="Override sampling steps."),
    lora_strength: Optional[float] = typer.Option(None, "--lora-strength", help="Override LoRA strength."),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", "-o", help="Override output directory."),
    skip_health_check: bool = typer.Option(False, "--skip-health-check", help="Skip /system_stats check."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
) -> None:
    """Batch draw N candidates with distinct seeds, score via VLM, and auto-select Top-K."""
    _configure_logging(verbose)
    try:
        cfg = load_config(config_path)
    except Exception as exc:
        console.print(f"[red]Failed to load config:[/red] {exc}")
        raise typer.Exit(code=1)

    if output_dir is not None:
        cfg.loop.output_dir = str(output_dir)

    total_count = count or cfg.batch.default_count
    selected_k = top_k or cfg.batch.default_top_k
    do_upscale = cfg.batch.upscale_top_k if upscale_top_k is None else upscale_top_k
    ref_path = reference or (Path(cfg.loop.reference_image) if cfg.loop.reference_image else None)
    wf_path = workflow or Path(cfg.workflow.effective_draft_path)

    try:
        wf_data = load_workflow(wf_path)
        node_map = resolve_nodes(wf_data, explicit_map=cfg.workflow.node_map)
        base_params = extract_params(wf_data, node_map)
        up_wf, up_map, up_path = _load_optional_upscale(cfg, do_upscale, upscale_workflow)
    except (FileNotFoundError, WorkflowPatchError) as exc:
        console.print(f"[red]Workflow error:[/red] {exc}")
        raise typer.Exit(code=1)

    updates: dict[str, object] = {}
    if prompt is not None:
        updates["positive_prompt"] = prompt
    if negative is not None:
        updates["negative_prompt"] = negative
    if cfg_scale is not None:
        updates["cfg"] = cfg_scale
    if steps is not None:
        updates["steps"] = steps
    if lora_strength is not None:
        updates["lora_strength"] = lora_strength
    if updates:
        base_params = base_params.model_copy(update=updates)

    with ComfyUIClient(cfg.comfyui) as comfy, VLMInspector(cfg.vlm) as inspector:
        if not skip_health_check:
            try:
                comfy.check_health()
            except ComfyUIError as exc:
                console.print(f"[red]ComfyUI health check failed:[/red] {exc}")
                raise typer.Exit(code=1)

        runner = BatchRunner(config=cfg, comfy_client=comfy, vlm_inspector=inspector)
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task_id = progress.add_task("Batch drawing & inspecting...", total=total_count)

            def _on_done(idx: int, total: int, cand: BatchCandidate | None) -> None:
                progress.advance(task_id, 1)

            summary = runner.run(
                workflow=wf_data,
                node_map=node_map,
                base_params=base_params,
                workflow_path=wf_path,
                count=total_count,
                top_k=selected_k,
                reference_image=ref_path,
                upscale_workflow=up_wf,
                upscale_node_map=up_map,
                upscale_workflow_path=up_path,
                on_candidate_done=_on_done,
            )

    table = Table(title=f"Batch Top-{summary.top_k} Selection · {summary.batch_id}")
    table.add_column("Rank", justify="center", style="cyan")
    table.add_column("Candidate", justify="center")
    table.add_column("Seed", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Top-K", justify="center")
    table.add_column("File")

    for cand in sorted(summary.candidates, key=lambda c: c.rank or 9999):
        table.add_row(
            f"#{cand.rank}",
            f"#{cand.candidate_index}",
            str(cand.params.seed),
            f"{cand.inspection.overall_score:.1f}/10",
            "[green]YES[/green]" if cand.selected_top_k else "-",
            str(cand.top_k_copy_path or cand.image_path),
        )
    console.print(table)
    batch_usage = summary.total_token_usage
    if batch_usage.total_tokens > 0:
        console.print(
            f"[bold]VLM Tokens  :[/bold] {batch_usage.total_tokens:,} "
            f"(prompt={batch_usage.prompt_tokens:,}, completion={batch_usage.completion_tokens:,})"
        )
    console.print(f"[bold]Top-K Dir   :[/bold] {summary.top_k_dir}")
    console.print(f"[bold]HTML Report :[/bold] {summary.report_path}")


if __name__ == "__main__":
    app()
