"""Unit tests for vlm_inspector (reference comparison + fault-tolerant JSON)."""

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


def test_extract_json_object_handles_fence_and_trailing_comma() -> None:
    raw = 'Result:\n```json\n{"passed": true, "overall_score": 8.5,}\n```'
    parsed = extract_json_object(raw)
    assert parsed["passed"] is True
    assert parsed["overall_score"] == 8.5


def test_vlm_inspector_reference_comparison_and_gate(tmp_path: Path) -> None:
    ref_path = tmp_path / "ref.png"
    cand_path = tmp_path / "cand.png"
    Image.new("RGB", (256, 256), color=(200, 100, 100)).save(ref_path)
    Image.new("RGB", (256, 256), color=(10, 20, 30)).save(cand_path)

    captured_images: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_parts = body["messages"][1]["content"]
        image_parts = [p for p in user_parts if p.get("type") == "image_url"]
        captured_images.append(len(image_parts))
        reply = {
            "passed": True,
            "overall_score": 8.5,
            "reference_similarity": 5.5,  # below threshold 7.0 -> must fail gate
            "dimension_scores": {"hands": 8.5},
            "defects": [{"category": "consistency", "severity": "medium", "description": "hair color drift"}],
            "summary": "画质良好但角色发色偏离参考图。",
            "suggested_adjustments": {
                "change_seed": True,
                "lora_delta": 0.1,
                "add_negative_tags": "wrong hair color",
            },
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}]})

    http_client = httpx.Client(base_url="https://mock.vlm/v1", transport=httpx.MockTransport(handler))
    cfg = VLMConfig(base_url="https://mock.vlm/v1", api_key="test-key", model="mock-vlm")

    with VLMInspector(cfg, http_client=http_client) as inspector:
        result = inspector.inspect(
            cand_path,
            PresetConfig(),
            pass_score=8.0,
            reference_image_path=ref_path,
            min_reference_similarity=7.0,
        )

    assert captured_images == [2]
    assert result.reference_similarity == 5.5
    assert result.passed is False
    assert result.suggested_adjustments.add_negative_tags == ["wrong hair color"]


def test_vlm_inspector_fallback_without_response_format(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (256, 256), color=(10, 20, 30)).save(img_path)

    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": "response_format not supported"})
        reply = {"passed": True, "overall_score": 8.8, "defects": [], "summary": "OK"}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(reply)}}]})

    http_client = httpx.Client(base_url="https://mock.vlm/v1", transport=httpx.MockTransport(handler))
    cfg = VLMConfig(base_url="https://mock.vlm/v1", api_key="test-key", model="mock-vlm")

    with VLMInspector(cfg, http_client=http_client) as inspector:
        result = inspector.inspect(img_path, PresetConfig(), pass_score=8.0)

    assert len(calls) == 2
    assert result.passed is True


def test_vlm_inspector_requires_api_key(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (64, 64), color=(0, 0, 0)).save(img_path)
    inspector = VLMInspector(VLMConfig(api_key=""))
    with pytest.raises(VLMInspectionError, match="api_key is empty"):
        inspector.inspect(img_path, PresetConfig())


def test_vlm_inspector_retries_on_429_and_records_token_usage(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (128, 128), color=(30, 40, 50)).save(img_path)

    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(429, json={"error": "rate limit"})
        reply = {"passed": True, "overall_score": 8.7, "defects": [], "summary": "通过"}
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(reply)}}],
                "usage": {"prompt_tokens": 350, "completion_tokens": 90, "total_tokens": 440},
            },
        )

    http_client = httpx.Client(base_url="https://mock.vlm/v1", transport=httpx.MockTransport(handler))
    cfg = VLMConfig(
        base_url="https://mock.vlm/v1",
        api_key="test-key",
        model="mock-vlm",
        max_retries=3,
        retry_backoff_seconds=0.0,
    )
    with VLMInspector(cfg, http_client=http_client) as inspector:
        result = inspector.inspect(img_path, PresetConfig(), pass_score=8.0)

    assert attempts == 3
    assert result.passed is True
    assert result.token_usage is not None
    assert result.token_usage.total_tokens == 440


def test_vlm_inspector_auto_repairs_malformed_json(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (128, 128), color=(30, 40, 50)).save(img_path)

    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Not valid JSON at all!"}}],
                    "usage": {"prompt_tokens": 300, "completion_tokens": 20, "total_tokens": 320},
                },
            )
        repaired = {"passed": True, "overall_score": 8.4, "defects": [], "summary": "修复后解析成功"}
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(repaired)}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 30, "total_tokens": 80},
            },
        )

    http_client = httpx.Client(base_url="https://mock.vlm/v1", transport=httpx.MockTransport(handler))
    cfg = VLMConfig(
        base_url="https://mock.vlm/v1",
        api_key="test-key",
        model="mock-vlm",
        retry_backoff_seconds=0.0,
    )
    with VLMInspector(cfg, http_client=http_client) as inspector:
        result = inspector.inspect(img_path, PresetConfig(), pass_score=8.0)

    assert call_count == 2
    assert result.passed is True
    assert result.token_usage is not None
    assert result.token_usage.total_tokens == 400

