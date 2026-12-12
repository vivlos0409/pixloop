"""Unit tests for pixloop ComfyUI custom nodes (torch-free, network-mocked)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest
from PIL import Image

# Ensure repo root is importable for `comfy_nodes`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from comfy_nodes.nodes import (  # noqa: E402
    ANY_TYPE,
    ExecutionBlocker,
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    PixloopPassGateNode,
    PixloopPromptMergerNode,
    PixloopVLMConfigNode,
    PixloopVLMInspectorNode,
    tensor_to_pil,
)
from pixloop.vlm_inspector import VLMInspector  # noqa: E402


def _make_fake_tensor(width: int = 8, height: int = 6, rgb: tuple[float, float, float] = (1.0, 0.5, 0.0)):
    """Build a pure-Python 4D [1, H, W, 3] float tensor matching ComfyUI IMAGE layout."""
    row = [list(rgb) for _ in range(width)]
    frame = [row for _ in range(height)]
    return [frame]


def test_node_mappings_have_exactly_four_nodes() -> None:
    expected = {
        "PixloopVLMConfig",
        "PixloopVLMInspector",
        "PixloopPassGate",
        "PixloopPromptMerger",
    }
    assert set(NODE_CLASS_MAPPINGS.keys()) == expected
    assert set(NODE_DISPLAY_NAME_MAPPINGS.keys()) == expected

    for key, cls in NODE_CLASS_MAPPINGS.items():
        assert cls.CATEGORY == "Pixloop"
        assert hasattr(cls, cls.FUNCTION)
        input_types = cls.INPUT_TYPES()
        assert "required" in input_types
        assert len(cls.RETURN_TYPES) == len(cls.RETURN_NAMES)


def test_tensor_to_pil_converts_4d_list_and_clamps() -> None:
    # Includes out-of-range values (-0.2 and 1.5) to test clamping to [0, 255]
    tensor = _make_fake_tensor(width=4, height=3, rgb=(1.5, 0.5, -0.2))
    img = tensor_to_pil(tensor)
    assert isinstance(img, Image.Image)
    assert img.size == (4, 3)
    assert img.mode == "RGB"
    r, g, b = img.getpixel((0, 0))
    assert r == 255
    assert 127 <= g <= 128
    assert b == 0


def test_tensor_to_pil_accepts_pil_image() -> None:
    src = Image.new("RGBA", (10, 12), (20, 40, 60, 128))
    out = tensor_to_pil(src)
    assert out.mode == "RGB"
    assert out.size == (10, 12)


def test_vlm_config_node_env_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_PIXLOOP_KEY", "env-secret-key")
    node = PixloopVLMConfigNode()

    (bundle,) = node.build_config(
        base_url="https://vlm.example.com/v1",
        model="gemini-4-neon",
        api_key_env="TEST_PIXLOOP_KEY",
        preset="anime_character",
        pass_score=8.5,
        min_ref_similarity=7.5,
        max_image_size=1024,
        api_key_override="",
        extra_instructions="重点检查发饰细节。",
    )
    assert bundle.vlm_config.api_key == "env-secret-key"
    assert bundle.vlm_config.model == "gemini-4-neon"
    assert bundle.pass_score == 8.5
    assert bundle.min_reference_similarity == 7.5
    assert "重点检查发饰细节。" in bundle.preset.extra_instructions

    (bundle2,) = node.build_config(
        base_url="https://vlm.example.com/v1",
        model="gpt-4o-mini",
        api_key_env="TEST_PIXLOOP_KEY",
        preset="general",
        pass_score=7.0,
        min_ref_similarity=6.0,
        max_image_size=768,
        api_key_override="manual-override-key",
    )
    assert bundle2.vlm_config.api_key == "manual-override-key"
    assert bundle2.vlm_config.max_image_size == 768


def test_vlm_inspector_node_bypass_when_disabled() -> None:
    cfg_node = PixloopVLMConfigNode()
    (bundle,) = cfg_node.build_config(
        base_url="https://vlm.example.com/v1",
        model="gpt-4o-mini",
        api_key_env="NON_EXISTENT_ENV",
        preset="anime_character",
        pass_score=8.0,
        min_ref_similarity=7.0,
        max_image_size=1024,
    )
    inspector_node = PixloopVLMInspectorNode()
    fake_img = _make_fake_tensor(4, 4)

    out = inspector_node.inspect(image=fake_img, vlm_config=bundle, enabled=False)
    assert "ui" in out and "result" in out
    assert "[BYPASS]" in out["ui"]["text"][0]
    img_out, passed, score, ref_sim, report_text, sug_neg, cfg_d, steps_d, lora_d = out["result"]
    assert img_out is fake_img
    assert passed is True
    assert score == 10.0
    assert sug_neg == ""
    assert (cfg_d, steps_d, lora_d) == (0.0, 0, 0.0)


def test_vlm_inspector_node_fail_and_pass_with_reference_mock() -> None:
    captured_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        user_content = body["messages"][1]["content"]
        image_blocks = [b for b in user_content if b.get("type") == "image_url"]

        if len(image_blocks) == 2:
            # Pass case with reference image
            payload = {
                "overall_score": 8.7,
                "passed": True,
                "dimension_scores": {"anatomy": 9.0, "hands": 8.5, "face": 8.8},
                "reference_similarity": 8.4,
                "defects": [],
                "summary": "画面稳定，与参考图画风一致。",
                "suggested_adjustments": {
                    "change_seed": False,
                    "cfg_delta": 0.0,
                    "steps_delta": 0,
                    "lora_delta": 0.0,
                    "add_negative_tags": [],
                    "reason": "已达标",
                },
            }
        else:
            # Fail case without reference image
            payload = {
                "overall_score": 5.4,
                "passed": False,
                "dimension_scores": {"anatomy": 6.0, "hands": 4.0, "face": 7.2},
                "reference_similarity": None,
                "defects": [
                    {
                        "category": "hands",
                        "severity": "high",
                        "description": "右手出现六指融合现象",
                    }
                ],
                "summary": "手部崩坏明显，需要重绘。",
                "suggested_adjustments": {
                    "change_seed": True,
                    "cfg_delta": -0.5,
                    "steps_delta": 4,
                    "lora_delta": -0.1,
                    "add_negative_tags": ["extra fingers", "fused fingers"],
                    "reason": "降低 LoRA 权重并补充手部负面词",
                },
            }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(payload, ensure_ascii=False)}}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 120, "total_tokens": 620},
            },
        )

    cfg_node = PixloopVLMConfigNode()
    (bundle,) = cfg_node.build_config(
        base_url="https://vlm.example.com/v1",
        model="gpt-4o-mini",
        api_key_env="UNUSED",
        preset="anime_character",
        pass_score=8.0,
        min_ref_similarity=7.0,
        max_image_size=512,
        api_key_override="test-key",
    )

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport, base_url="https://vlm.example.com/v1")
    mock_inspector = VLMInspector(bundle.vlm_config, http_client=client)

    inspector_node = PixloopVLMInspectorNode()
    cand_tensor = _make_fake_tensor(16, 16, (0.8, 0.6, 0.9))
    ref_tensor = _make_fake_tensor(16, 16, (0.7, 0.5, 0.85))

    # 1) Fail case (single image)
    fail_out = inspector_node.inspect(
        image=cand_tensor,
        vlm_config=bundle,
        enabled=True,
        positive_prompt="1girl, holding fan",
        negative_prompt="bad anatomy",
        seed=42,
        cfg=5.5,
        steps=28,
        lora_strength=1.5,
        inspector_override=mock_inspector,
    )
    _, passed, score, ref_sim, report_text, sug_neg, cfg_d, steps_d, lora_d = fail_out["result"]
    assert passed is False
    assert score == pytest.approx(5.4)
    assert ref_sim == -1.0
    assert sug_neg == "extra fingers, fused fingers"
    assert cfg_d == pytest.approx(-0.5)
    assert steps_d == 4
    assert lora_d == pytest.approx(-0.1)
    assert "FAIL" in report_text
    assert "右手出现六指融合现象" in report_text
    assert "VLM Tokens: 620" in report_text
    assert fail_out["ui"]["text"] == [report_text]

    # 2) Pass case (with reference image -> 2 images sent to VLM)
    pass_out = inspector_node.inspect(
        image=cand_tensor,
        reference_image=ref_tensor,
        vlm_config=bundle,
        enabled=True,
        inspector_override=mock_inspector,
    )
    _, passed2, score2, ref_sim2, report_text2, sug_neg2, _, _, _ = pass_out["result"]
    assert passed2 is True
    assert score2 == pytest.approx(8.7)
    assert ref_sim2 == pytest.approx(8.4)
    assert sug_neg2 == ""
    assert "PASS" in report_text2
    assert "参考图一致性: 8.4" in report_text2
    assert len(captured_payloads) == 2

    mock_inspector.close()


def test_pass_gate_node_blocks_on_fail_and_passes_otherwise() -> None:
    gate = PixloopPassGateNode()
    fake_img = _make_fake_tensor(4, 4)
    fake_latent = {"samples": [[[0.0]]]}

    # Wildcard type matches both IMAGE and LATENT
    assert ANY_TYPE == "IMAGE"
    assert ANY_TYPE == "LATENT"
    assert not (ANY_TYPE != "LATENT")

    # Passed -> returns original IMAGE or LATENT
    (out_pass,) = gate.gate(data=fake_img, passed=True, block_on_fail=True)
    assert out_pass is fake_img
    (out_latent,) = gate.gate(data=fake_latent, passed=True, block_on_fail=True)
    assert out_latent is fake_latent

    # Failed with block_on_fail=False -> returns original data
    (out_noblock,) = gate.gate(data=fake_img, passed=False, block_on_fail=False)
    assert out_noblock is fake_img

    # Failed with block_on_fail=True -> returns ExecutionBlocker
    (out_blocked,) = gate.gate(
        data=fake_latent,
        passed=False,
        block_on_fail=True,
        fail_message="质检未达标，跳过放大",
    )
    assert isinstance(out_blocked, ExecutionBlocker)
    assert out_blocked.message == "质检未达标，跳过放大"


def test_prompt_merger_node_deduplicates_and_caps() -> None:
    merger = PixloopPromptMergerNode()

    (merged,) = merger.merge(
        base_prompt="worst quality, Bad Hands, blurry",
        add_tags="bad hands, extra fingers, fused fingers, mutated hands, missing fingers",
        max_additions=3,
    )
    assert merged == "worst quality, Bad Hands, blurry, extra fingers, fused fingers, mutated hands"

    # max_additions=0 leaves base prompt cleaned without adding anything
    (unchanged,) = merger.merge(
        base_prompt="lowres, bad anatomy",
        add_tags="extra fingers, watermark",
        max_additions=0,
    )
    assert unchanged == "lowres, bad anatomy"
