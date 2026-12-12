"""VLM visual inspection client (OpenAI-compatible API, reference comparison, fault-tolerant JSON)."""

from __future__ import annotations

import base64
import io
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from pixloop.config import PresetConfig, VLMConfig
from pixloop.models import GenerationParams, InspectionResult, TokenUsage

logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class VLMInspectionError(RuntimeError):
    """Raised when VLM API request or structured output parsing fails."""


def encode_pil_image_to_data_url(
    image: Image.Image,
    max_size: int = 1024,
    jpeg_quality: int = 85,
) -> tuple[str, tuple[int, int]]:
    """Proportionally downscale and encode an in-memory PIL Image as a JPEG data URL."""
    rgb = image.convert("RGB")
    if max(rgb.size) > max_size:
        rgb.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    encoded_size = rgb.size
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", encoded_size


def encode_image_to_data_url(
    image_path: Path,
    max_size: int = 1024,
    jpeg_quality: int = 85,
) -> tuple[str, tuple[int, int]]:
    """Load, proportionally downscale if needed, and encode an image file as a JPEG data URL."""
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    with Image.open(image_path) as img:
        return encode_pil_image_to_data_url(img, max_size=max_size, jpeg_quality=jpeg_quality)


def _try_parse_json_dict(candidate: str) -> dict[str, Any] | None:
    for text in (candidate, _TRAILING_COMMA_RE.sub(r"\1", candidate)):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from raw VLM text with fault tolerance."""
    stripped = text.strip()
    if not stripped:
        raise VLMInspectionError("VLM returned an empty response.")

    parsed = _try_parse_json_dict(stripped)
    if parsed is not None:
        return parsed

    fence_match = _CODE_FENCE_RE.search(stripped)
    if fence_match:
        parsed = _try_parse_json_dict(fence_match.group(1))
        if parsed is not None:
            return parsed

    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        parsed = _try_parse_json_dict(stripped[first_brace : last_brace + 1])
        if parsed is not None:
            return parsed

    raise VLMInspectionError(
        f"Failed to parse JSON object from VLM response: {stripped[:300]}"
    )


def _coerce_raw_payload(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize minor VLM schema deviations before Pydantic validation."""
    data = dict(raw)

    # Clamp overall_score into [0, 10] if slightly out of range or stringified
    if "overall_score" in data:
        try:
            score = float(data["overall_score"])
            data["overall_score"] = max(0.0, min(10.0, score))
        except (TypeError, ValueError):
            data["overall_score"] = 0.0
    else:
        data["overall_score"] = 0.0

    data.setdefault("passed", False)

    if data.get("reference_similarity") is not None:
        try:
            sim = float(data["reference_similarity"])
            data["reference_similarity"] = max(0.0, min(10.0, sim))
        except (TypeError, ValueError):
            data["reference_similarity"] = None

    if isinstance(data.get("dimension_scores"), dict):
        cleaned_dims: dict[str, float] = {}
        for k, v in data["dimension_scores"].items():
            try:
                cleaned_dims[str(k)] = max(0.0, min(10.0, float(v)))
            except (TypeError, ValueError):
                continue
        data["dimension_scores"] = cleaned_dims
    else:
        data["dimension_scores"] = {}

    if isinstance(data.get("defects"), list):
        cleaned_defects: list[dict[str, Any]] = []
        for item in data["defects"]:
            if not isinstance(item, dict):
                continue
            sev = str(item.get("severity", "medium")).lower().strip()
            if sev not in ("low", "medium", "high"):
                sev = "medium"
            cleaned_defects.append(
                {
                    "category": str(item.get("category", "other")),
                    "severity": sev,
                    "description": str(item.get("description", "")),
                }
            )
        data["defects"] = cleaned_defects
    else:
        data["defects"] = []

    if not isinstance(data.get("suggested_adjustments"), dict):
        data["suggested_adjustments"] = {}
    else:
        adj = dict(data["suggested_adjustments"])
        if isinstance(adj.get("add_negative_tags"), str):
            adj["add_negative_tags"] = [
                t.strip() for t in adj["add_negative_tags"].split(",") if t.strip()
            ]
        data["suggested_adjustments"] = adj

    return data


def build_system_prompt(
    preset: PresetConfig,
    pass_score: float,
    has_reference: bool = False,
    min_reference_similarity: float = 7.0,
) -> str:
    """Build strict JSON visual inspection instructions for the VLM."""
    dims = ", ".join(preset.focus_dimensions)
    ref_block = ""
    if has_reference:
        ref_block = (
            "\nReference consistency check IS ENABLED:\n"
            "- Image #1 is the REFERENCE image (target character/style/outfit).\n"
            "- Image #2 is the GENERATED candidate image to evaluate.\n"
            f"- Score 'reference_similarity' from 0.0 to 10.0 (threshold >= {min_reference_similarity:.1f}).\n"
            "- Report character/style drift as a defect with category 'consistency'.\n"
        )

    return (
        "You are a strict, objective visual quality inspector for AI-generated images.\n"
        f"Inspection preset: {preset.description}\n"
        f"Focus dimensions (score each 0.0 to 10.0): {dims}\n"
        f"Passing threshold: overall_score >= {pass_score:.1f} AND no unresolved high-severity defects.\n"
        f"Additional criteria: {preset.extra_instructions.strip()}\n"
        f"{ref_block}\n"
        "Respond ONLY with a single valid JSON object matching this exact schema:\n"
        "{\n"
        '  "passed": boolean,\n'
        '  "overall_score": number (0.0 to 10.0),\n'
        '  "reference_similarity": number (0.0 to 10.0) or null if no reference image,\n'
        '  "dimension_scores": { "<dimension>": number },\n'
        '  "defects": [\n'
        '    {"category": "hands|anatomy|face|composition|artifacts|consistency|prompt|other", '
        '"severity": "low|medium|high", "description": "concise description"}\n'
        "  ],\n"
        '  "summary": "concise overall assessment in Chinese",\n'
        '  "suggested_adjustments": {\n'
        '    "change_seed": boolean,\n'
        '    "cfg_delta": number (e.g. -1.0 to +1.0, 0 if no change),\n'
        '    "steps_delta": integer (e.g. -5 to +8, 0 if no change),\n'
        '    "lora_delta": number (e.g. -0.2 to +0.2, 0 if no change or no LoRA),\n'
        '    "add_negative_tags": ["short English booru/SD negative tags to suppress observed defects"],\n'
        '    "reason": "concise rationale in Chinese"\n'
        "  }\n"
        "}\n"
        "Do not wrap the JSON in explanations. Keep add_negative_tags concise and English."
    )


def build_user_text(
    params: GenerationParams | None,
    has_reference: bool = False,
) -> str:
    prefix = (
        "Image #1 is the reference image. Image #2 is the generated candidate image.\n"
        if has_reference
        else ""
    )
    if params is None:
        return f"{prefix}Inspect the generated image and return ONLY the structured JSON quality report."
    lora_str = f", LoRA strength: {params.lora_strength}" if params.lora_strength is not None else ""
    return (
        f"{prefix}Inspect the generated image against the generation parameters below and return ONLY the JSON report.\n"
        f"- Positive prompt: {params.positive_prompt}\n"
        f"- Negative prompt: {params.negative_prompt}\n"
        f"- Seed: {params.seed}, CFG: {params.cfg}, Steps: {params.steps}{lora_str}"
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

    @staticmethod
    def _parse_usage(response_json: dict[str, Any]) -> TokenUsage | None:
        raw_usage = response_json.get("usage")
        if not isinstance(raw_usage, dict):
            return None
        prompt_t = int(raw_usage.get("prompt_tokens") or 0)
        comp_t = int(raw_usage.get("completion_tokens") or 0)
        total_t = int(raw_usage.get("total_tokens") or (prompt_t + comp_t))
        return TokenUsage(
            prompt_tokens=prompt_t,
            completion_tokens=comp_t,
            total_tokens=total_t,
        )

    @staticmethod
    def _merge_usage(a: TokenUsage | None, b: TokenUsage | None) -> TokenUsage | None:
        if a is None:
            return b
        if b is None:
            return a
        return TokenUsage(
            prompt_tokens=a.prompt_tokens + b.prompt_tokens,
            completion_tokens=a.completion_tokens + b.completion_tokens,
            total_tokens=a.total_tokens + b.total_tokens,
        )

    def _call_chat_completions(self, payload: dict[str, Any]) -> dict[str, Any]:
        attempts = max(1, int(self.config.max_retries))
        backoff = float(self.config.retry_backoff_seconds)
        active_payload = dict(payload)
        last_exc: Exception | None = None

        for attempt in range(1, attempts + 1):
            try:
                resp = self._http.post(
                    "/chat/completions", headers=self._headers(), json=active_payload
                )
                if resp.status_code == 400 and "response_format" in active_payload:
                    logger.warning(
                        "VLM endpoint rejected response_format=json_object; retrying without it."
                    )
                    active_payload.pop("response_format", None)
                    resp = self._http.post(
                        "/chat/completions", headers=self._headers(), json=active_payload
                    )

                if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < attempts:
                    delay = backoff * (2 ** (attempt - 1))
                    logger.warning(
                        "VLM HTTP %d (attempt %d/%d); retrying in %.1fs...",
                        resp.status_code,
                        attempt,
                        attempts,
                        delay,
                    )
                    if delay > 0:
                        time.sleep(delay)
                    continue

                resp.raise_for_status()
                return resp.json()
            except httpx.HTTPStatusError as exc:
                body_preview = exc.response.text[:400]
                raise VLMInspectionError(
                    f"VLM API HTTP {exc.response.status_code}: {body_preview}"
                ) from exc
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_exc = exc
                if attempt < attempts:
                    delay = backoff * (2 ** (attempt - 1))
                    logger.warning(
                        "VLM transport error '%s' (attempt %d/%d); retrying in %.1fs...",
                        exc,
                        attempt,
                        attempts,
                        delay,
                    )
                    if delay > 0:
                        time.sleep(delay)
                    continue
                raise VLMInspectionError(f"VLM request failed after {attempts} attempts: {exc}") from exc

        raise VLMInspectionError(f"VLM request failed after {attempts} attempts: {last_exc}")

    @staticmethod
    def _extract_content_text(response_json: dict[str, Any]) -> str:
        try:
            content = response_json["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise VLMInspectionError(
                f"Unexpected VLM response structure: {str(response_json)[:300]}"
            ) from exc

        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        return str(content)

    def _repair_malformed_json(self, bad_text: str) -> tuple[dict[str, Any], TokenUsage | None]:
        """Ask the model once to convert malformed output into strict valid JSON."""
        repair_payload: dict[str, Any] = {
            "model": self.config.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Convert the user's malformed inspection output into a single strictly valid JSON object "
                        "matching keys: passed, overall_score, reference_similarity, dimension_scores, defects, "
                        "summary, suggested_adjustments. Respond ONLY with raw JSON."
                    ),
                },
                {"role": "user", "content": bad_text[:4000]},
            ],
        }
        repair_resp = self._call_chat_completions(repair_payload)
        repaired_text = self._extract_content_text(repair_resp)
        return extract_json_object(repaired_text), self._parse_usage(repair_resp)

    def _inspect_encoded(
        self,
        cand_url: str,
        preset: PresetConfig,
        pass_score: float = 8.0,
        params: GenerationParams | None = None,
        ref_url: str | None = None,
        min_reference_similarity: float = 7.0,
    ) -> InspectionResult:
        if not self.config.api_key:
            raise VLMInspectionError(
                "VLM api_key is empty. Set PIXLOOP_VLM_API_KEY or configure vlm.api_key in config.yaml."
            )

        has_ref = ref_url is not None
        user_content: list[dict[str, Any]] = [
            {"type": "text", "text": build_user_text(params, has_reference=has_ref)}
        ]
        if ref_url is not None:
            user_content.append({"type": "image_url", "image_url": {"url": ref_url}})
        user_content.append({"type": "image_url", "image_url": {"url": cand_url}})

        payload: dict[str, Any] = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": build_system_prompt(
                        preset=preset,
                        pass_score=pass_score,
                        has_reference=has_ref,
                        min_reference_similarity=min_reference_similarity,
                    ),
                },
                {"role": "user", "content": user_content},
            ],
        }

        try:
            response_json = self._call_chat_completions(payload)
        except VLMInspectionError:
            raise
        except Exception as exc:
            raise VLMInspectionError(f"VLM request failed: {exc}") from exc

        usage = self._parse_usage(response_json)
        content = self._extract_content_text(response_json)

        try:
            raw_obj = extract_json_object(content)
        except VLMInspectionError:
            logger.warning("VLM returned malformed JSON; attempting one automatic JSON repair pass.")
            raw_obj, repair_usage = self._repair_malformed_json(content)
            usage = self._merge_usage(usage, repair_usage)

        parsed = _coerce_raw_payload(raw_obj)
        try:
            result = InspectionResult.model_validate(parsed)
        except Exception as exc:
            raise VLMInspectionError(
                f"VLM JSON did not match InspectionResult schema: {exc}"
            ) from exc

        has_high_defect = any(d.severity == "high" for d in result.defects)
        ref_ok = True
        if has_ref and result.reference_similarity is not None:
            ref_ok = result.reference_similarity >= min_reference_similarity
        result.passed = bool(result.overall_score >= pass_score and not has_high_defect and ref_ok)
        result.token_usage = usage
        result.raw_response = content
        return result

    def inspect_pil(
        self,
        image: Image.Image,
        preset: PresetConfig,
        pass_score: float = 8.0,
        params: GenerationParams | None = None,
        reference_image: Image.Image | None = None,
        min_reference_similarity: float = 7.0,
    ) -> InspectionResult:
        """Inspect an in-memory PIL Image (used by ComfyUI custom nodes without disk temp files)."""
        ref_url: str | None = None
        if reference_image is not None:
            ref_url, _ = encode_pil_image_to_data_url(
                reference_image,
                max_size=self.config.max_image_size,
                jpeg_quality=self.config.jpeg_quality,
            )
        cand_url, _ = encode_pil_image_to_data_url(
            image,
            max_size=self.config.max_image_size,
            jpeg_quality=self.config.jpeg_quality,
        )
        return self._inspect_encoded(
            cand_url=cand_url,
            preset=preset,
            pass_score=pass_score,
            params=params,
            ref_url=ref_url,
            min_reference_similarity=min_reference_similarity,
        )

    def inspect(
        self,
        image_path: Path,
        preset: PresetConfig,
        pass_score: float = 8.0,
        params: GenerationParams | None = None,
        reference_image_path: Path | None = None,
        min_reference_similarity: float = 7.0,
    ) -> InspectionResult:
        """Compress image file(s), invoke cloud VLM, and parse structured InspectionResult."""
        if not self.config.api_key:
            raise VLMInspectionError(
                "VLM api_key is empty. Set PIXLOOP_VLM_API_KEY or configure vlm.api_key in config.yaml."
            )

        ref_url: str | None = None
        if reference_image_path is not None:
            ref_url, ref_size = encode_image_to_data_url(
                image_path=reference_image_path,
                max_size=self.config.max_image_size,
                jpeg_quality=self.config.jpeg_quality,
            )
            logger.debug("Encoded reference %s to JPEG %dx%d", reference_image_path.name, *ref_size)

        cand_url, cand_size = encode_image_to_data_url(
            image_path=image_path,
            max_size=self.config.max_image_size,
            jpeg_quality=self.config.jpeg_quality,
        )
        logger.debug("Encoded candidate %s to JPEG %dx%d", image_path.name, *cand_size)

        return self._inspect_encoded(
            cand_url=cand_url,
            preset=preset,
            pass_score=pass_score,
            params=params,
            ref_url=ref_url,
            min_reference_similarity=min_reference_similarity,
        )
