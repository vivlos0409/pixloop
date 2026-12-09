"""Unit tests for workflow_patcher."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pixloop.config import NodeMapConfig
from pixloop.models import GenerationParams
from pixloop.workflow_patcher import (
    WorkflowPatchError,
    extract_params,
    load_workflow,
    patch_workflow,
    resolve_nodes,
)


def _sample_workflow() -> dict:
    return {
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": 100,
                "steps": 28,
                "cfg": 5.5,
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            },
        },
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 832, "height": 1216}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "1girl, silver hair"}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "bad hands, blurry"}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "ComfyUI"}},
    }


def test_resolve_and_patch_roundtrip() -> None:
    wf = _sample_workflow()
    node_map = resolve_nodes(wf)
    assert node_map.sampler_id == "3"
    assert node_map.seed_key == "seed"
    assert node_map.positive_id == "6"
    assert node_map.negative_id == "7"
    assert node_map.latent_id == "5"
    assert node_map.save_id == "9"

    params = extract_params(wf, node_map)
    assert params.seed == 100
    assert params.cfg == 5.5
    assert params.steps == 28
    assert params.width == 832
    assert params.height == 1216

    new_params = GenerationParams(
        seed=999,
        cfg=4.5,
        steps=32,
        positive_prompt="1girl, red eyes",
        negative_prompt="bad hands, extra fingers",
        width=1024,
        height=1024,
    )
    patched = patch_workflow(wf, node_map, new_params, filename_prefix="pixloop_r01")
    # Original workflow must stay untouched
    assert wf["3"]["inputs"]["seed"] == 100
    assert patched["3"]["inputs"]["seed"] == 999
    assert patched["3"]["inputs"]["cfg"] == 4.5
    assert patched["3"]["inputs"]["steps"] == 32
    assert patched["6"]["inputs"]["text"] == "1girl, red eyes"
    assert patched["7"]["inputs"]["text"] == "bad hands, extra fingers"
    assert patched["5"]["inputs"]["width"] == 1024
    assert patched["9"]["inputs"]["filename_prefix"] == "pixloop_r01"


def test_rejects_ui_format_workflow(tmp_path: Path) -> None:
    ui_file = tmp_path / "ui.json"
    ui_file.write_text(json.dumps({"nodes": [], "links": []}), encoding="utf-8")
    with pytest.raises(WorkflowPatchError, match="UI-format"):
        load_workflow(ui_file)


def test_explicit_node_map_override() -> None:
    wf = _sample_workflow()
    wf["10"] = {
        "class_type": "KSamplerAdvanced",
        "inputs": {"noise_seed": 77, "steps": 20, "cfg": 6.0, "positive": ["6", 0], "negative": ["7", 0]},
    }
    node_map = resolve_nodes(wf, explicit_map=NodeMapConfig(sampler="10"))
    assert node_map.sampler_id == "10"
    assert node_map.seed_key == "noise_seed"
    params = extract_params(wf, node_map)
    assert params.seed == 77
