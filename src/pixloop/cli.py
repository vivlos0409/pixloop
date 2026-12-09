"""Typer CLI entrypoint for pixloop."""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from typing import Optional

import typer
from PIL import Image

from pixloop import __version__
from pixloop.comfy_client import ComfyUIClient, ComfyUIError
from pixloop.config import load_config
from pixloop.controller import RefinementController
from pixloop.models import LoopState
from pixloop.vlm_inspector import VLMInspectionError, VLMInspector
from pixloop.workflow_patcher import (
    WorkflowPatchError,
    extract_params,
    load_workflow,
    resolve_nodes,
)

app = typer.Typer(
    name="pixloop",
    help="Local ComfyUI image generation + VLM automated visual inspection and refinement loop.",
    no_args_is_help=True,
)

DEFAULT_CONFIG_TEMPLATE = """\
# pixloop MVP v0.1 configuration
# Use ${ENV_VAR} to reference environment variables instead of storing secrets in plain text.

comfyui:
  base_url: "http://127.0.0.1:8188"
  timeout_seconds: 300
  poll_interval_seconds: 1.5

vlm:
  base_url: "https://api.openai.com/v1"
  api_key: "${PIXLOOP_VLM_API_KEY}"
  model: "gpt-4o-mini"
  timeout_seconds: 90
  temperature: 0.1
  max_image_size: 1024
  jpeg_quality: 85

workflow:
  path: "workflows/workflow_api.json"
  node_map:
    sampler: null
    positive: null
    negative: null
    latent: null
    save: null

bounds:
  cfg:
    min: 2.0
    max: 10.0
    max_step_delta: 1.5
  steps:
    min: 15
    max: 50
    max_step_delta: 8
  max_negative_additions: 12

loop:
  max_rounds: 4
  pass_score: 8.0
  preset: "anime_character"
  output_dir: "outputs"
  embed_images_in_report: false

presets:
  anime_character:
    description: "二次元角色插画质检（手部、解剖、脸部五官、伪影、提示词一致性）"
    focus_dimensions:
      - anatomy
      - hands
      - face
      - prompt_adherence
      - aesthetics
    extra_instructions: >
      重点检查手指数量与关节结构、肢体比例、眼神与五官崩坏、背景伪影。
      若存在明显手部或解剖严重缺陷，overall_score 不得高于 6.5。

  general:
    description: "通用图像质量检测（构图、清晰度、伪影、提示词匹配度）"
    focus_dimensions:
      - prompt_adherence
      - composition
      - clarity
      - artifacts
      - aesthetics
    extra_instructions: >
      综合评估画面是否准确符合提示词描述、是否存在畸变/模糊/多余物体/构图割裂等问题。
"""

DEFAULT_WORKFLOW_TEMPLATE = {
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
            "steps": 30,
        },
        "_meta": {"title": "KSampler"},
    },
    "4": {
        "class_type": "CheckpointLoaderSimple",
        "inputs": {"ckpt_name": "REPLACE_WITH_YOUR_CHECKPOINT.safetensors"},
        "_meta": {"title": "Load Checkpoint"},
    },
    "5": {
        "class_type": "EmptyLatentImage",
        "inputs": {"batch_size": 1, "height": 1024, "width": 1024},
        "_meta": {"title": "Empty Latent Image"},
    },
    "6": {
        "class_type": "CLIPTextEncode",
        "inputs": {
            "clip": ["4", 1],
            "text": "masterpiece, best quality, 1girl, solo, silver hair, school uniform, classroom sunlight",
        },
        "_meta": {"title": "CLIP Text Encode (Positive)"},
    },
    "7": {
        "class_type": "CLIPTextEncode",
        "inputs": {
            "clip": ["4", 1],
            "text": "lowres, bad anatomy, bad hands, extra fingers, missing fingers, worst quality, low quality",
        },
        "_meta": {"title": "CLIP Text Encode (Negative)"},
    },
    "8": {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["3", 0], "vae": ["4", 2]},
        "_meta": {"title": "VAE Decode"},
    },
    "9": {
        "class_type": "SaveImage",
        "inputs": {"filename_prefix": "pixloop", "images": ["8", 0]},
        "_meta": {"title": "Save Image"},
    },
}


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


@app.command()
def version() -> None:
    """Print pixloop version."""
    typer.echo(f"pixloop {__version__}")


@app.command()
def init(
    target_dir: Path = typer.Option(Path("."), "--dir", "-d", help="Directory to initialize."),
    force: bool = typer.Option(False, "--force", "-f", help="Overwrite existing files."),
) -> None:
    """Generate starter config.yaml and placeholder workflows/workflow_api.json."""
    target_dir.mkdir(parents=True, exist_ok=True)
    config_file = target_dir / "config.yaml"
    workflow_file = target_dir / "workflows" / "workflow_api.json"

    if config_file.exists() and not force:
        typer.echo(f"[skip] {config_file} already exists (use --force to overwrite).")
    else:
        config_file.write_text(DEFAULT_CONFIG_TEMPLATE, encoding="utf-8")
        typer.echo(f"[ok] Created {config_file}")

    if workflow_file.exists() and not force:
        typer.echo(f"[skip] {workflow_file} already exists (use --force to overwrite).")
    else:
        workflow_file.parent.mkdir(parents=True, exist_ok=True)
        workflow_file.write_text(
            json.dumps(DEFAULT_WORKFLOW_TEMPLATE, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        typer.echo(f"[ok] Created {workflow_file}")


@app.command("inspect-workflow")
def inspect_workflow(
    workflow_path: Optional[Path] = typer.Argument(None, help="Path to workflow_api.json."),
    config_path: Path = typer.Option(Path("config.yaml"), "--config", "-c", help="Path to config.yaml."),
) -> None:
    """Inspect a ComfyUI API workflow and display resolved nodes and initial parameters."""
    explicit_map = None
    resolved_wf_path = workflow_path
    if config_path.exists():
        cfg = load_config(config_path)
        explicit_map = cfg.workflow.node_map
        if resolved_wf_path is None:
            resolved_wf_path = Path(cfg.workflow.path)

    if resolved_wf_path is None:
        typer.echo("Error: provide workflow_path or a valid config.yaml.", err=True)
        raise typer.Exit(code=1)

    try:
        wf = load_workflow(resolved_wf_path)
        node_map = resolve_nodes(wf, explicit_map=explicit_map)
        params = extract_params(wf, node_map)
    except (FileNotFoundError, WorkflowPatchError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1)

    typer.echo(f"Workflow: {resolved_wf_path}")
    typer.echo(
        f"Resolved nodes: sampler={node_map.sampler_id} ({node_map.seed_key}), "
        f"positive={node_map.positive_id}, negative={node_map.negative_id}, "
        f"latent={node_map.latent_id}, save={node_map.save_id}"
    )
    typer.echo("Initial parameters:")
    typer.echo(params.model_dump_json(indent=2))


@app.command("test-vlm")
def test_vlm(
    image_path: Optional[Path] = typer.Argument(
        None, help="Optional image file to inspect. If omitted, a temporary synthetic test image is used."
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
        typer.echo(f"Failed to load config: {exc}", err=True)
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
        typer.echo(f"No image specified; using synthetic test image {temp_file}")

    try:
        with VLMInspector(cfg.vlm) as inspector:
            result = inspector.inspect(
                image_path=target_image,
                preset=preset_obj,
                pass_score=cfg.loop.pass_score,
            )
        typer.echo("VLM inspection succeeded:")
        typer.echo(result.model_dump_json(indent=2))
    except (FileNotFoundError, VLMInspectionError) as exc:
        typer.echo(f"VLM test failed: {exc}", err=True)
        raise typer.Exit(code=1)
    finally:
        if temp_file is not None and temp_file.exists():
            temp_file.unlink(missing_ok=True)


@app.command()
def run(
    config_path: Path = typer.Option(Path("config.yaml"), "--config", "-c", help="Path to config.yaml."),
    workflow: Optional[Path] = typer.Option(None, "--workflow", "-w", help="Override workflow_api.json path."),
    prompt: Optional[str] = typer.Option(None, "--prompt", help="Override positive prompt."),
    negative: Optional[str] = typer.Option(None, "--negative", help="Override negative prompt."),
    seed: Optional[int] = typer.Option(None, "--seed", help="Override initial seed."),
    cfg_scale: Optional[float] = typer.Option(None, "--cfg", help="Override initial CFG scale."),
    steps: Optional[int] = typer.Option(None, "--steps", help="Override initial sampling steps."),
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
    """Run the ComfyUI generation + VLM visual inspection refinement loop."""
    _configure_logging(verbose)

    try:
        cfg = load_config(config_path)
    except Exception as exc:
        typer.echo(f"Failed to load config: {exc}", err=True)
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

    wf_path = workflow or Path(cfg.workflow.path)
    try:
        wf_data = load_workflow(wf_path)
        node_map = resolve_nodes(wf_data, explicit_map=cfg.workflow.node_map)
        initial_params = extract_params(wf_data, node_map)
    except (FileNotFoundError, WorkflowPatchError) as exc:
        typer.echo(f"Workflow error: {exc}", err=True)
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
    if updates:
        initial_params = initial_params.model_copy(update=updates)

    def _on_progress(step: int, total: int) -> None:
        if step == total or step % 5 == 0:
            typer.echo(f"  [ComfyUI] sampling {step}/{total}")

    with ComfyUIClient(cfg.comfyui) as comfy, VLMInspector(cfg.vlm) as inspector:
        if not skip_health_check:
            try:
                comfy.check_health()
            except ComfyUIError as exc:
                typer.echo(f"ComfyUI health check failed: {exc}", err=True)
                raise typer.Exit(code=1)

        controller = RefinementController(
            config=cfg,
            comfy_client=comfy,
            vlm_inspector=inspector,
        )
        summary = controller.run(
            workflow=wf_data,
            node_map=node_map,
            initial_params=initial_params,
            workflow_path=wf_path,
            on_progress=_on_progress,
        )

    typer.echo("")
    typer.echo(f"Run ID      : {summary.run_id}")
    typer.echo(f"Final State : {summary.final_state.value}")
    typer.echo(f"Rounds      : {len(summary.rounds)} / {summary.max_rounds}")
    if summary.best_round is not None:
        typer.echo(
            f"Best Round  : #{summary.best_round.round_index} "
            f"(score={summary.best_round.inspection.overall_score:.1f}/10, image={summary.best_round.image_path})"
        )
    if summary.report_path is not None:
        typer.echo(f"HTML Report : {summary.report_path}")
    if summary.error_message:
        typer.echo(f"Error       : {summary.error_message}", err=True)

    if summary.final_state == LoopState.FAILED:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
