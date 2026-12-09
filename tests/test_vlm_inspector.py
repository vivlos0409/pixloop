"""Unit tests for vlm_inspector."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from PIL import Image

from pixloop.config import PresetConfig, VLMConfig
from pixloop.vlm_inspector import (
    VLMInspectionError,
    VLMInspector,
    encode_image_to_data_url,
    extract_json_object,
)


def test_encode_image_downscales_large_image(tmp_path: Path) -> None:
    img_path = tmp_path / "big.png"
    Image.new("RGB", (2048, 1024), color=(120, 40, 200)).save(img_path)
    data_url, size = encode_image_to_data_url(img_path, max_size=512, jpeg_quality=80)
    assert data_url.startswith("data:image/jpeg;base64,")
    assert size == (512, 256)


def test_extract_json_object_handles_markdown_fence() -> None:
    raw = 'Here is the result:\n```json\n{"passed": true, "overall_score": 8.5}\n```'
    parsed = extract_json_object(raw)
    assert parsed["passed"] is True
    assert parsed["overall_score"] == 8.5


def test_vlm_inspector_fallback_without_response_format(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (256, 256), color=(10, 20, 30)).save(img_path)

    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": "response_format not supported"})
        reply = {
            "passed": True,
            "overall_score": 8.6,
            "dimension_scores": {"hands": 8.5, "anatomy": 8.8},
            "defects": [],
            "summary": "画面清晰，无明显缺陷。",
            "suggested_adjustments": {
                "change_seed": False,
                "cfg_delta": 0.0,
                "steps_delta": 0,
                "add_negative_tags": [],
                "reason": "已达标",
            },
        }
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps(reply)}}]},
        )

    transport = httpx.MockTransport(handler)
    http_client = httpx.Client(base_url="https://mock.vlm/v1", transport=transport)
    cfg = VLMConfig(base_url="https://mock.vlm/v1", api_key="test-key", model="mock-vlm")

    with VLMInspector(cfg, http_client=http_client) as inspector:
        result = inspector.inspect(img_path, PresetConfig(), pass_score=8.0)

    assert len(calls) == 2
    assert "response_format" in calls[0]
    assert "response_format" not in calls[1]
    assert result.passed is True
    assert result.overall_score == 8.6


def test_vlm_inspector_high_defect_overrides_passed_flag(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (256, 256), color=(10, 20, 30)).save(img_path)

    def handler(request: httpx.Request) -> httpx.Response:
        reply = {
            "passed": True,
            "overall_score": 8.2,
            "dimension_scores": {"hands": 4.0},
            "defects": [{"category": "hands", "severity": "high", "description": "6 fingers"}],
            "summary": "手部多指。",
            "suggested_adjustments": {"change_seed": True, "cfg_delta": -0.5, "steps_delta": 5},
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}]})

    http_client = httpx.Client(base_url="https://mock.vlm/v1", transport=httpx.MockTransport(handler))
    cfg = VLMConfig(base_url="https://mock.vlm/v1", api_key="test-key", model="mock-vlm")

    with VLMInspector(cfg, http_client=http_client) as inspector:
        result = inspector.inspect(img_path, PresetConfig(), pass_score=8.0)

    assert result.passed is False


def test_vlm_inspector_requires_api_key(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (64, 64), color=(0, 0, 0)).save(img_path)
    inspector = VLMInspector(VLMConfig(api_key=""))
    with pytest.raises(VLMInspectionError, match="api_key is empty"):
        inspector.inspect(img_path, PresetConfig())
