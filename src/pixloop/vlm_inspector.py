"""VLM visual inspection client (OpenAI-compatible API, structured JSON output)."""

from __future__ import annotations

import base64
import io
import json
import logging
import re
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from pixloop.config import PresetConfig, VLMConfig
from pixloop.models import GenerationParams, InspectionResult

logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


class VLMInspectionError(RuntimeError):
    """Raised when VLM API request or structured output parsing fails."""


def encode_image_to_data_url(
    image_path: Path,
    max_size: int = 1024,
    jpeg_quality: int = 85,
) -> tuple[str, tuple[int, int]]:
    """Load, proportionally downscale if needed, and encode an image as a JPEG data URL."""
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        if max(rgb.size) > max_size:
            rgb.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        encoded_size = rgb.size
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)

    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", encoded_size


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from raw VLM text (handles markdown fences)."""
    stripped = text.strip()
    if not stripped:
        raise VLMInspectionError("VLM returned an empty response.")

    # Direct parse
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fenced code block
    fence_match = _CODE_FENCE_RE.search(stripped)
    if fence_match:
        try:
            parsed = json.loads(fence_match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    # Fallback: outermost braces
    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidate = stripped[first_brace : last_brace + 1]
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    raise VLMInspectionError(
        f"Failed to parse JSON object from VLM response: {stripped[:300]}"
    )


def build_system_prompt(preset: PresetConfig, pass_score: float) -> str:
    """Build strict JSON visual inspection instructions for the VLM."""
    dims = ", ".join(preset.focus_dimensions)
    return (
        "You are a strict, objective visual quality inspector for AI-generated images.\n"
        f"Inspection preset: {preset.description}\n"
        f"Focus dimensions (score each 0.0 to 10.0): {dims}\n"
        f"Passing threshold: overall_score >= {pass_score:.1f} AND no unresolved high-severity defects.\n"
        f"Additional criteria: {preset.extra_instructions.strip()}\n\n"
        "Respond ONLY with a single valid JSON object matching this exact schema:\n"
        "{\n"
        '  "passed": boolean,\n'
        '  "overall_score": number (0.0 to 10.0),\n'
        '  "dimension_scores": { "<dimension>": number },\n'
        '  "defects": [\n'
        '    {"category": "hands|anatomy|face|composition|artifacts|prompt|other", '
        '"severity": "low|medium|high", "description": "concise description"}\n'
        "  ],\n"
        '  "summary": "concise overall assessment in Chinese",\n'
        '  "suggested_adjustments": {\n'
        '    "change_seed": boolean,\n'
        '    "cfg_delta": number (e.g. -1.0 to +1.0, 0 if no change),\n'
        '    "steps_delta": integer (e.g. -5 to +8, 0 if no change),\n'
        '    "add_negative_tags": ["short English booru/SD negative tags to suppress observed defects"],\n'
        '    "reason": "concise rationale in Chinese"\n'
        "  }\n"
        "}\n"
        "Do not wrap the JSON in explanations. Keep add_negative_tags concise and English."
    )


def build_user_text(params: GenerationParams | None) -> str:
    if params is None:
        return "Inspect this image and return the structured JSON quality report."
    return (
        "Inspect this generated image against the generation parameters below and return ONLY the JSON report.\n"
        f"- Positive prompt: {params.positive_prompt}\n"
        f"- Negative prompt: {params.negative_prompt}\n"
        f"- Seed: {params.seed}, CFG: {params.cfg}, Steps: {params.steps}"
    )


class VLMInspector:
    """OpenAI-compatible cloud VLM client for automated image quality inspection."""

    def __init__(
        self,
        config: VLMConfig,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config
        self.base_url = config.base_url.rstrip("/")
        self._owns_http = http_client is None
        self._http = http_client or httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(30.0, read=config.timeout_seconds),
        )

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> VLMInspector:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def _call_chat_completions(self, payload: dict[str, Any]) -> dict[str, Any]:
        resp = self._http.post("/chat/completions", headers=self._headers(), json=payload)
        if resp.status_code == 400 and "response_format" in payload:
            # Some OpenAI-compatible gateways reject response_format; retry without it.
            logger.warning("VLM endpoint rejected response_format=json_object; retrying without it.")
            fallback_payload = dict(payload)
            fallback_payload.pop("response_format", None)
            resp = self._http.post(
                "/chat/completions", headers=self._headers(), json=fallback_payload
            )

        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            body_preview = resp.text[:400]
            raise VLMInspectionError(
                f"VLM API HTTP {resp.status_code}: {body_preview}"
            ) from exc

        return resp.json()

    def inspect(
        self,
        image_path: Path,
        preset: PresetConfig,
        pass_score: float = 8.0,
        params: GenerationParams | None = None,
    ) -> InspectionResult:
        """Compress image, invoke VLM, and parse structured InspectionResult."""
        if not self.config.api_key:
            raise VLMInspectionError(
                "VLM api_key is empty. Set PIXLOOP_VLM_API_KEY or configure vlm.api_key in config.yaml."
            )

        data_url, encoded_size = encode_image_to_data_url(
            image_path=image_path,
            max_size=self.config.max_image_size,
            jpeg_quality=self.config.jpeg_quality,
        )
        logger.debug("Encoded %s to JPEG %dx%d for VLM", image_path.name, *encoded_size)

        payload: dict[str, Any] = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": build_system_prompt(preset, pass_score)},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": build_user_text(params)},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
        }

        try:
            response_json = self._call_chat_completions(payload)
        except VLMInspectionError:
            raise
        except Exception as exc:
            raise VLMInspectionError(f"VLM request failed: {exc}") from exc

        try:
            content = response_json["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise VLMInspectionError(
                f"Unexpected VLM response structure: {str(response_json)[:300]}"
            ) from exc

        if isinstance(content, list):
            # Some OpenAI-compatible models return structured content parts
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )

        parsed = extract_json_object(str(content))
        try:
            result = InspectionResult.model_validate(parsed)
        except Exception as exc:
            raise VLMInspectionError(
                f"VLM JSON did not match InspectionResult schema: {exc}"
            ) from exc

        # Enforce deterministic pass gate: score must meet threshold and have no high-severity defects
        has_high_defect = any(d.severity == "high" for d in result.defects)
        result.passed = bool(result.overall_score >= pass_score and not has_high_defect)
        result.raw_response = str(content)
        return result
