"""Unit tests for workflow_patcher (including LoRA & upscale LoadImage)."""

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


def _sample_draft_workflow() -> dict:
    return {
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": 100,
                "steps": 28,
                "cfg": 5.5,
                "denoise": 1.0,
                "model": ["10", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            },
        },
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "base.safetensors"}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 832, "height": 1216}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "1girl, silver hair"}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "bad hands, blurry"}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "ComfyUI"}},
        "10": {
            "class_type": "LoraLoader",
            "inputs": {
                "model": ["4", 0],
                "clip": ["4", 1],
                "lora_name": "style.safetensors",
                "strength_model": 0.9,
                "strength_clip": 0.9,
            },
        },
    }


def test_resolve_and_patch_with_lora() -> None:
    wf = _sample_draft_workflow()
    node_map = resolve_nodes(wf)
    assert node_map.sampler_id == "3"
    assert node_map.lora_id == "10"
    assert node_map.positive_id == "6"
    assert node_map.negative_id == "7"

    params = extract_params(wf, node_map)
    assert params.seed == 100
    assert params.lora_strength == 0.9
    assert params.denoise == 1.0

    new_params = params.model_copy(update={"seed": 999, "cfg": 4.5, "steps": 32, "lora_strength": 0.75})
    patched = patch_workflow(wf, node_map, new_params, filename_prefix="pixloop_r01")
    assert wf["10"]["inputs"]["strength_model"] == 0.9
    assert patched["10"]["inputs"]["strength_model"] == 0.75
    assert patched["10"]["inputs"]["strength_clip"] == 0.75
    assert patched["3"]["inputs"]["seed"] == 999


def test_patch_upscale_workflow_injects_load_image() -> None:
    wf = load_workflow(Path("/data/pixloop/workflows/upscale_workflow.json"))
    node_map = resolve_nodes(wf)
    assert node_map.load_image_id == "1"
    params = extract_params(wf, node_map)
    patched = patch_workflow(wf, node_map, params, input_image_name="round_02.png")
    assert patched["1"]["inputs"]["image"] == "round_02.png"


def test_rejects_ui_format_workflow(tmp_path: Path) -> None:
    ui_file = tmp_path / "ui.json"
    ui_file.write_text(json.dumps({"nodes": [], "links": []}), encoding="utf-8")
    with pytest.raises(WorkflowPatchError, match="UI-format"):
        load_workflow(ui_file)


def test_explicit_node_map_override() -> None:
    wf = _sample_draft_workflow()
    wf["11"] = {
        "class_type": "KSamplerAdvanced",
        "inputs": {"noise_seed": 77, "steps": 20, "cfg": 6.0, "positive": ["6", 0], "negative": ["7", 0]},
    }
    node_map = resolve_nodes(wf, explicit_map=NodeMapConfig(sampler="11"))
    assert node_map.sampler_id == "11"
    assert node_map.seed_key == "noise_seed"
    params = extract_params(wf, node_map)
    assert params.seed == 77


def test_flux_sampler_custom_advanced_and_linked_seed() -> None:
    flux_wf = {
        "1": {"class_type": "RandomNoise", "inputs": {"noise_seed": 2026}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "1girl, cyberpunk city"}},
        "3": {"class_type": "FluxGuidance", "inputs": {"conditioning": ["2", 0], "guidance": 3.5}},
        "4": {"class_type": "BasicGuider", "inputs": {"model": ["9", 0], "conditioning": ["3", 0]}},
        "5": {"class_type": "BasicScheduler", "inputs": {"model": ["9", 0], "steps": 24, "denoise": 1.0}},
        "6": {"class_type": "EmptySD3LatentImage", "inputs": {"width": 1024, "height": 1024}},
        "7": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["1", 0],
                "guider": ["4", 0],
                "sigmas": ["5", 0],
                "latent_image": ["6", 0],
            },
        },
        "8": {"class_type": "SaveImage", "inputs": {"filename_prefix": "flux"}},
        "9": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux1-dev.safetensors"}},
    }
    node_map = resolve_nodes(flux_wf)
    assert node_map.sampler_id == "7"
    assert node_map.effective_seed_node_id == "1"
    assert node_map.seed_key == "noise_seed"
    assert node_map.effective_cfg_node_id == "3"
    assert node_map.cfg_key == "guidance"
    assert node_map.effective_steps_node_id == "5"
    assert node_map.positive_id == "2"

    params = extract_params(flux_wf, node_map)
    assert params.seed == 2026
    assert params.cfg == 3.5
    assert params.steps == 24
    assert params.positive_prompt == "1girl, cyberpunk city"

    patched = patch_workflow(
        flux_wf,
        node_map,
        params.model_copy(update={"seed": 8888, "cfg": 4.0, "steps": 30}),
    )
    assert patched["1"]["inputs"]["noise_seed"] == 8888
    assert patched["3"]["inputs"]["guidance"] == 4.0
    assert patched["5"]["inputs"]["steps"] == 30


def test_ksampler_with_linked_upstream_seed_node() -> None:
    wf = _sample_draft_workflow()
    wf["20"] = {"class_type": "Seed (rgthree)", "inputs": {"seed": 54321}}
    wf["3"]["inputs"]["seed"] = ["20", 0]
    node_map = resolve_nodes(wf)
    assert node_map.effective_seed_node_id == "20"
    params = extract_params(wf, node_map)
    assert params.seed == 54321
    patched = patch_workflow(wf, node_map, params.model_copy(update={"seed": 99999}))
    assert patched["20"]["inputs"]["seed"] == 99999
    assert patched["3"]["inputs"]["seed"] == ["20", 0]

