"""Dynamic parser and patcher for ComfyUI API-format workflow JSON (SD/SDXL/Anima/Flux + LoRA)."""

from __future__ import annotations

import copy
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pixloop.config import NodeMapConfig
from pixloop.models import GenerationParams

SAMPLER_CLASS_TYPES = (
    "KSampler",
    "KSamplerAdvanced",
    "SamplerCustom",
    "SamplerCustomAdvanced",
)

NOISE_SEED_CLASS_TYPES = (
    "RandomNoise",
    "Seed (rgthree)",
    "CR Seed",
    "Int",
)

SCHEDULER_CLASS_TYPES = (
    "BasicScheduler",
    "KarrasScheduler",
    "ExponentialScheduler",
    "PolyexponentialScheduler",
    "SDTurboScheduler",
    "AlignYourStepsScheduler",
)

GUIDANCE_CLASS_TYPES = (
    "FluxGuidance",
    "CFGGuider",
    "BasicGuider",
)

TEXT_CLASS_TYPES = (
    "CLIPTextEncode",
    "CLIPTextEncodeSDXL",
    "CLIPTextEncodeFlux",
)

LATENT_CLASS_TYPES = (
    "EmptyLatentImage",
    "EmptySD3LatentImage",
)

LORA_CLASS_TYPES = (
    "LoraLoader",
    "LoraLoaderModelOnly",
    "LoraLoaderStack",
)

LOAD_IMAGE_CLASS_TYPES = (
    "LoadImage",
    "LoadImageMask",
)

SAVE_CLASS_TYPES = (
    "SaveImage",
    "PreviewImage",
)


@dataclass(frozen=True)
class ResolvedNodeMap:
    """Resolved ComfyUI node IDs and field names for patching (supports Flux & linked nodes)."""

    sampler_id: str
    seed_key: str
    seed_node_id: str | None = None
    cfg_node_id: str | None = None
    cfg_key: str = "cfg"
    steps_node_id: str | None = None
    positive_id: str | None = None
    negative_id: str | None = None
    latent_id: str | None = None
    lora_id: str | None = None
    load_image_id: str | None = None
    save_id: str | None = None

    @property
    def effective_seed_node_id(self) -> str:
        return self.seed_node_id or self.sampler_id

    @property
    def effective_cfg_node_id(self) -> str:
        return self.cfg_node_id or self.sampler_id

    @property
    def effective_steps_node_id(self) -> str:
        return self.steps_node_id or self.sampler_id


class WorkflowPatchError(ValueError):
    """Raised when a workflow cannot be parsed or patched safely."""


def load_workflow(workflow_path: str | Path) -> dict[str, Any]:
    """Load a ComfyUI API-format workflow JSON file."""
    path = Path(workflow_path)
    if not path.exists():
        raise FileNotFoundError(f"Workflow file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise WorkflowPatchError("Workflow JSON must be a non-empty object keyed by node IDs.")
    if "nodes" in data and isinstance(data["nodes"], list) and "links" in data:
        raise WorkflowPatchError(
            "Detected ComfyUI UI-format workflow JSON. Please export in API format "
            "(Settings -> Enable Dev Mode Options -> Save (API Format))."
        )
    return data


def _is_node_link(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 2
        and isinstance(value[0], str)
        and isinstance(value[1], int)
    )


def _find_first_by_class(workflow: dict[str, Any], class_types: tuple[str, ...]) -> str | None:
    for target_type in class_types:
        for node_id, node in workflow.items():
            if isinstance(node, dict) and node.get("class_type") == target_type:
                return node_id
    return None


def _trace_upstream_text_node(workflow: dict[str, Any], start_link: Any) -> str | None:
    """BFS upstream from a conditioning/guider link to find the nearest text prompt node."""
    if not _is_node_link(start_link):
        return None

    queue: deque[str] = deque([start_link[0]])
    visited: set[str] = set()

    while queue:
        node_id = queue.popleft()
        if node_id in visited or node_id not in workflow:
            continue
        visited.add(node_id)

        node = workflow[node_id]
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs", {})
        if not isinstance(inputs, dict):
            continue

        class_type = node.get("class_type", "")
        if class_type in TEXT_CLASS_TYPES and isinstance(inputs.get("text"), str):
            return node_id
        if "text" in inputs and isinstance(inputs["text"], str):
            return node_id

        for key, val in inputs.items():
            if key in ("clip", "model", "vae"):
                continue
            if _is_node_link(val):
                queue.append(val[0])

    return None


def _trace_upstream_by_class(
    workflow: dict[str, Any],
    start_link: Any,
    class_types: tuple[str, ...],
) -> str | None:
    """BFS upstream along links to find the nearest matching node class."""
    if not _is_node_link(start_link):
        return None

    queue: deque[str] = deque([start_link[0]])
    visited: set[str] = set()

    while queue:
        node_id = queue.popleft()
        if node_id in visited or node_id not in workflow:
            continue
        visited.add(node_id)

        node = workflow[node_id]
        if not isinstance(node, dict):
            continue
        if node.get("class_type") in class_types:
            return node_id

        inputs = node.get("inputs", {})
        if isinstance(inputs, dict):
            for val in inputs.values():
                if _is_node_link(val):
                    queue.append(val[0])

    return None


def _trace_seed_node(workflow: dict[str, Any], start_link: Any) -> tuple[str, str] | None:
    """Follow a linked seed/noise input to an upstream node carrying an integer seed."""
    if not _is_node_link(start_link):
        return None
    queue: deque[str] = deque([start_link[0]])
    visited: set[str] = set()
    while queue:
        nid = queue.popleft()
        if nid in visited or nid not in workflow:
            continue
        visited.add(nid)
        node = workflow[nid]
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs", {})
        if not isinstance(inputs, dict):
            continue
        for key in ("noise_seed", "seed", "value"):
            if key in inputs and isinstance(inputs[key], int):
                return nid, key
        for val in inputs.values():
            if _is_node_link(val):
                queue.append(val[0])
    return None


def _resolve_seed(workflow: dict[str, Any], sampler_id: str) -> tuple[str, str]:
    sampler_inputs = workflow[sampler_id].get("inputs", {})
    for candidate in ("seed", "noise_seed"):
        if candidate in sampler_inputs:
            val = sampler_inputs[candidate]
            if isinstance(val, int):
                return sampler_id, candidate
            traced = _trace_seed_node(workflow, val)
            if traced is not None:
                return traced
    # Flux / SamplerCustomAdvanced: seed lives on upstream 'noise' (RandomNoise)
    if "noise" in sampler_inputs:
        traced = _trace_seed_node(workflow, sampler_inputs["noise"])
        if traced is not None:
            return traced
    noise_id = _find_first_by_class(workflow, NOISE_SEED_CLASS_TYPES)
    if noise_id is not None:
        n_inputs = workflow[noise_id].get("inputs", {})
        for key in ("noise_seed", "seed", "value"):
            if key in n_inputs and isinstance(n_inputs[key], int):
                return noise_id, key
    raise WorkflowPatchError(
        "Sampler node does not expose a supported seed input ('seed', 'noise_seed', or upstream RandomNoise)."
    )


def _resolve_cfg_and_steps(
    workflow: dict[str, Any], sampler_id: str
) -> tuple[str, str, str]:
    sampler_inputs = workflow[sampler_id].get("inputs", {})

    # CFG / Guidance
    cfg_node_id = sampler_id
    cfg_key = "cfg"
    if "cfg" in sampler_inputs and isinstance(sampler_inputs["cfg"], (int, float)):
        cfg_node_id, cfg_key = sampler_id, "cfg"
    else:
        guider_link = sampler_inputs.get("guider")
        # Prefer FluxGuidance if present upstream of guider/conditioning
        flux_g = _trace_upstream_by_class(workflow, guider_link, ("FluxGuidance",)) or _find_first_by_class(
            workflow, ("FluxGuidance",)
        )
        cfg_g = _trace_upstream_by_class(workflow, guider_link, ("CFGGuider",))
        if flux_g is not None and isinstance(
            workflow[flux_g].get("inputs", {}).get("guidance"), (int, float)
        ):
            cfg_node_id, cfg_key = flux_g, "guidance"
        elif cfg_g is not None and isinstance(
            workflow[cfg_g].get("inputs", {}).get("cfg"), (int, float)
        ):
            cfg_node_id, cfg_key = cfg_g, "cfg"

    # Steps
    steps_node_id = sampler_id
    if "steps" not in sampler_inputs or not isinstance(sampler_inputs.get("steps"), int):
        sigmas_link = sampler_inputs.get("sigmas")
        sched_id = _trace_upstream_by_class(
            workflow, sigmas_link, SCHEDULER_CLASS_TYPES
        ) or _find_first_by_class(workflow, SCHEDULER_CLASS_TYPES)
        if sched_id is not None and isinstance(
            workflow[sched_id].get("inputs", {}).get("steps"), int
        ):
            steps_node_id = sched_id

    return cfg_node_id, cfg_key, steps_node_id


def resolve_nodes(
    workflow: dict[str, Any],
    explicit_map: NodeMapConfig | None = None,
) -> ResolvedNodeMap:
    """Resolve key node IDs in a ComfyUI API workflow (supports KSampler & Flux SamplerCustomAdvanced)."""
    explicit = explicit_map or NodeMapConfig()

    sampler_id = explicit.sampler or _find_first_by_class(workflow, SAMPLER_CLASS_TYPES)
    if sampler_id is None or sampler_id not in workflow:
        raise WorkflowPatchError(
            "Could not locate a sampler node (KSampler / KSamplerAdvanced / SamplerCustom / SamplerCustomAdvanced). "
            "Specify workflow.node_map.sampler in config.yaml."
        )

    sampler_inputs = workflow[sampler_id].get("inputs", {})
    if not isinstance(sampler_inputs, dict):
        raise WorkflowPatchError(f"Sampler node '{sampler_id}' has invalid inputs.")

    seed_node_id, seed_key = _resolve_seed(workflow, sampler_id)
    cfg_node_id, cfg_key, steps_node_id = _resolve_cfg_and_steps(workflow, sampler_id)

    positive_id = explicit.positive or _trace_upstream_text_node(
        workflow, sampler_inputs.get("positive")
    )
    negative_id = explicit.negative or _trace_upstream_text_node(
        workflow, sampler_inputs.get("negative")
    )

    # For Flux SamplerCustomAdvanced, conditioning enters through 'guider'
    if positive_id is None and "guider" in sampler_inputs:
        guider_link = sampler_inputs.get("guider")
        if _is_node_link(guider_link) and guider_link[0] in workflow:
            g_inputs = workflow[guider_link[0]].get("inputs", {})
            positive_id = _trace_upstream_text_node(
                workflow, g_inputs.get("positive") or g_inputs.get("conditioning")
            )
            if negative_id is None and "negative" in g_inputs:
                negative_id = _trace_upstream_text_node(workflow, g_inputs.get("negative"))

    latent_id = explicit.latent
    if latent_id is None:
        latent_link = sampler_inputs.get("latent_image")
        if _is_node_link(latent_link) and latent_link[0] in workflow:
            latent_node = workflow[latent_link[0]]
            if isinstance(latent_node, dict) and latent_node.get("class_type") in LATENT_CLASS_TYPES:
                latent_id = latent_link[0]
        if latent_id is None:
            latent_id = _find_first_by_class(workflow, LATENT_CLASS_TYPES)

    lora_id = explicit.lora
    if lora_id is None:
        model_link = sampler_inputs.get("model") or sampler_inputs.get("guider")
        lora_id = _trace_upstream_by_class(
            workflow, model_link, LORA_CLASS_TYPES
        ) or _find_first_by_class(workflow, LORA_CLASS_TYPES)

    load_image_id = explicit.load_image or _find_first_by_class(workflow, LOAD_IMAGE_CLASS_TYPES)
    save_id = explicit.save or _find_first_by_class(workflow, SAVE_CLASS_TYPES)

    for label, nid in (
        ("positive", positive_id),
        ("negative", negative_id),
        ("latent", latent_id),
        ("lora", lora_id),
        ("load_image", load_image_id),
        ("save", save_id),
    ):
        if nid is not None and nid not in workflow:
            raise WorkflowPatchError(f"Configured {label} node ID '{nid}' does not exist in workflow.")

    return ResolvedNodeMap(
        sampler_id=sampler_id,
        seed_key=seed_key,
        seed_node_id=seed_node_id,
        cfg_node_id=cfg_node_id,
        cfg_key=cfg_key,
        steps_node_id=steps_node_id,
        positive_id=positive_id,
        negative_id=negative_id,
        latent_id=latent_id,
        lora_id=lora_id,
        load_image_id=load_image_id,
        save_id=save_id,
    )


def extract_params(
    workflow: dict[str, Any],
    node_map: ResolvedNodeMap,
) -> GenerationParams:
    """Extract current generation parameters from a workflow."""
    seed_inputs = workflow[node_map.effective_seed_node_id]["inputs"]
    cfg_inputs = workflow[node_map.effective_cfg_node_id]["inputs"]
    steps_inputs = workflow[node_map.effective_steps_node_id]["inputs"]
    sampler_inputs = workflow[node_map.sampler_id]["inputs"]

    seed_val = seed_inputs.get(node_map.seed_key, 0)
    cfg_val = float(cfg_inputs.get(node_map.cfg_key, 7.0))
    steps_val = int(steps_inputs.get("steps", 25))
    denoise_raw = steps_inputs.get("denoise", sampler_inputs.get("denoise"))
    denoise_val = float(denoise_raw) if isinstance(denoise_raw, (int, float)) else None

    positive_text = ""
    if node_map.positive_id is not None:
        positive_text = str(workflow[node_map.positive_id]["inputs"].get("text", ""))

    negative_text = ""
    if node_map.negative_id is not None:
        negative_text = str(workflow[node_map.negative_id]["inputs"].get("text", ""))

    lora_strength: float | None = None
    if node_map.lora_id is not None:
        lora_inputs = workflow[node_map.lora_id].get("inputs", {})
        if isinstance(lora_inputs.get("strength_model"), (int, float)):
            lora_strength = float(lora_inputs["strength_model"])

    width: int | None = None
    height: int | None = None
    if node_map.latent_id is not None:
        latent_inputs = workflow[node_map.latent_id].get("inputs", {})
        if isinstance(latent_inputs.get("width"), int):
            width = latent_inputs["width"]
        if isinstance(latent_inputs.get("height"), int):
            height = latent_inputs["height"]

    return GenerationParams(
        seed=int(seed_val),
        cfg=cfg_val,
        steps=steps_val,
        positive_prompt=positive_text,
        negative_prompt=negative_text,
        lora_strength=lora_strength,
        denoise=denoise_val,
        width=width,
        height=height,
    )


def patch_workflow(
    workflow: dict[str, Any],
    node_map: ResolvedNodeMap,
    params: GenerationParams,
    filename_prefix: str | None = None,
    input_image_name: str | None = None,
) -> dict[str, Any]:
    """Return a deep-copied workflow patched with the specified parameters."""
    patched = copy.deepcopy(workflow)

    patched[node_map.effective_seed_node_id]["inputs"][node_map.seed_key] = int(params.seed)
    cfg_inputs = patched[node_map.effective_cfg_node_id]["inputs"]
    if node_map.cfg_key in cfg_inputs:
        cfg_inputs[node_map.cfg_key] = round(float(params.cfg), 2)

    steps_inputs = patched[node_map.effective_steps_node_id]["inputs"]
    if "steps" in steps_inputs:
        steps_inputs["steps"] = int(params.steps)
    if params.denoise is not None:
        if "denoise" in steps_inputs:
            steps_inputs["denoise"] = round(float(params.denoise), 3)
        elif "denoise" in patched[node_map.sampler_id]["inputs"]:
            patched[node_map.sampler_id]["inputs"]["denoise"] = round(float(params.denoise), 3)

    if node_map.positive_id is not None:
        patched[node_map.positive_id]["inputs"]["text"] = params.positive_prompt

    if node_map.negative_id is not None:
        patched[node_map.negative_id]["inputs"]["text"] = params.negative_prompt

    if node_map.lora_id is not None and params.lora_strength is not None:
        lora_inputs = patched[node_map.lora_id].get("inputs", {})
        if "strength_model" in lora_inputs:
            lora_inputs["strength_model"] = round(float(params.lora_strength), 3)
        if "strength_clip" in lora_inputs:
            lora_inputs["strength_clip"] = round(float(params.lora_strength), 3)

    if node_map.latent_id is not None:
        latent_inputs = patched[node_map.latent_id].get("inputs", {})
        if params.width is not None and "width" in latent_inputs:
            latent_inputs["width"] = int(params.width)
        if params.height is not None and "height" in latent_inputs:
            latent_inputs["height"] = int(params.height)

    if input_image_name is not None:
        if node_map.load_image_id is None:
            raise WorkflowPatchError(
                "Upscale workflow requires a LoadImage node, but none was found. "
                "Specify workflow.upscale_node_map.load_image in config.yaml."
            )
        patched[node_map.load_image_id]["inputs"]["image"] = input_image_name

    if filename_prefix is not None and node_map.save_id is not None:
        save_inputs = patched[node_map.save_id].get("inputs", {})
        if "filename_prefix" in save_inputs:
            save_inputs["filename_prefix"] = filename_prefix

    return patched
