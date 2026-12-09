"""Dynamic parser and patcher for ComfyUI API-format workflow JSON."""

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

TEXT_CLASS_TYPES = (
    "CLIPTextEncode",
    "CLIPTextEncodeSDXL",
    "CLIPTextEncodeFlux",
)

LATENT_CLASS_TYPES = (
    "EmptyLatentImage",
    "EmptySD3LatentImage",
)

SAVE_CLASS_TYPES = (
    "SaveImage",
    "PreviewImage",
)


@dataclass(frozen=True)
class ResolvedNodeMap:
    """Resolved ComfyUI node IDs and field names for patching."""

    sampler_id: str
    seed_key: str
    positive_id: str | None = None
    negative_id: str | None = None
    latent_id: str | None = None
    save_id: str | None = None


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
    # Guard against UI-format workflow JSON instead of API-format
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
    """BFS upstream from a conditioning input link to find the nearest text prompt node."""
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

        # Continue upstream through conditioning/prompt links
        for key, val in inputs.items():
            if key in ("clip", "model", "vae"):
                continue
            if _is_node_link(val):
                queue.append(val[0])

    return None


def _detect_seed_key(sampler_inputs: dict[str, Any]) -> str:
    for candidate in ("seed", "noise_seed"):
        if candidate in sampler_inputs:
            return candidate
    raise WorkflowPatchError(
        "Sampler node does not expose a supported seed input ('seed' or 'noise_seed')."
    )


def resolve_nodes(
    workflow: dict[str, Any],
    explicit_map: NodeMapConfig | None = None,
) -> ResolvedNodeMap:
    """Resolve key node IDs in a ComfyUI API workflow."""
    explicit = explicit_map or NodeMapConfig()

    sampler_id = explicit.sampler or _find_first_by_class(workflow, SAMPLER_CLASS_TYPES)
    if sampler_id is None or sampler_id not in workflow:
        raise WorkflowPatchError(
            "Could not locate a sampler node (KSampler / KSamplerAdvanced / SamplerCustom). "
            "Specify workflow.node_map.sampler in config.yaml."
        )

    sampler_inputs = workflow[sampler_id].get("inputs", {})
    if not isinstance(sampler_inputs, dict):
        raise WorkflowPatchError(f"Sampler node '{sampler_id}' has invalid inputs.")
    seed_key = _detect_seed_key(sampler_inputs)

    positive_id = explicit.positive or _trace_upstream_text_node(
        workflow, sampler_inputs.get("positive")
    )
    negative_id = explicit.negative or _trace_upstream_text_node(
        workflow, sampler_inputs.get("negative")
    )

    latent_id = explicit.latent
    if latent_id is None:
        latent_link = sampler_inputs.get("latent_image")
        if _is_node_link(latent_link) and latent_link[0] in workflow:
            latent_node = workflow[latent_link[0]]
            if isinstance(latent_node, dict) and latent_node.get("class_type") in LATENT_CLASS_TYPES:
                latent_id = latent_link[0]
        if latent_id is None:
            latent_id = _find_first_by_class(workflow, LATENT_CLASS_TYPES)

    save_id = explicit.save or _find_first_by_class(workflow, SAVE_CLASS_TYPES)

    for label, nid in (
        ("positive", positive_id),
        ("negative", negative_id),
        ("latent", latent_id),
        ("save", save_id),
    ):
        if nid is not None and nid not in workflow:
            raise WorkflowPatchError(f"Configured {label} node ID '{nid}' does not exist in workflow.")

    return ResolvedNodeMap(
        sampler_id=sampler_id,
        seed_key=seed_key,
        positive_id=positive_id,
        negative_id=negative_id,
        latent_id=latent_id,
        save_id=save_id,
    )


def extract_params(
    workflow: dict[str, Any],
    node_map: ResolvedNodeMap,
) -> GenerationParams:
    """Extract current generation parameters from a workflow."""
    sampler_inputs = workflow[node_map.sampler_id]["inputs"]

    seed_val = sampler_inputs.get(node_map.seed_key, 0)
    if _is_node_link(seed_val):
        raise WorkflowPatchError(
            f"Sampler '{node_map.sampler_id}' field '{node_map.seed_key}' is linked to another node; "
            "direct numeric value is required in MVP v0.1."
        )

    cfg_val = float(sampler_inputs.get("cfg", 7.0))
    steps_val = int(sampler_inputs.get("steps", 25))

    positive_text = ""
    if node_map.positive_id is not None:
        positive_text = str(workflow[node_map.positive_id]["inputs"].get("text", ""))

    negative_text = ""
    if node_map.negative_id is not None:
        negative_text = str(workflow[node_map.negative_id]["inputs"].get("text", ""))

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
        width=width,
        height=height,
    )


def patch_workflow(
    workflow: dict[str, Any],
    node_map: ResolvedNodeMap,
    params: GenerationParams,
    filename_prefix: str | None = None,
) -> dict[str, Any]:
    """Return a deep-copied workflow patched with the specified parameters."""
    patched = copy.deepcopy(workflow)

    sampler_inputs = patched[node_map.sampler_id]["inputs"]
    sampler_inputs[node_map.seed_key] = int(params.seed)
    sampler_inputs["cfg"] = round(float(params.cfg), 2)
    sampler_inputs["steps"] = int(params.steps)

    if node_map.positive_id is not None:
        patched[node_map.positive_id]["inputs"]["text"] = params.positive_prompt

    if node_map.negative_id is not None:
        patched[node_map.negative_id]["inputs"]["text"] = params.negative_prompt

    if node_map.latent_id is not None:
        latent_inputs = patched[node_map.latent_id]["inputs"]
        if params.width is not None and "width" in latent_inputs:
            latent_inputs["width"] = int(params.width)
        if params.height is not None and "height" in latent_inputs:
            latent_inputs["height"] = int(params.height)

    if filename_prefix is not None and node_map.save_id is not None:
        save_inputs = patched[node_map.save_id].get("inputs", {})
        if "filename_prefix" in save_inputs:
            save_inputs["filename_prefix"] = filename_prefix

    return patched
