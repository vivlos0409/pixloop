"""ComfyUI Custom Nodes for pixloop (4 zero-VRAM cloud VLM visual inspection nodes)."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

from PIL import Image

from pixloop.config import PresetConfig, VLMConfig
from pixloop.models import GenerationParams, InspectionResult
from pixloop.vlm_inspector import VLMInspector

logger = logging.getLogger(__name__)

try:
    from comfy_execution.graph import ExecutionBlocker  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - fallback outside ComfyUI runtime
    class ExecutionBlocker:  # type: ignore[no-redef]
        """Fallback blocker mimicking comfy_execution.graph.ExecutionBlocker for unit tests."""

        def __init__(self, message: str | None) -> None:
            self.message = message

        def __repr__(self) -> str:
            return f"ExecutionBlocker({self.message!r})"


BUILTIN_PRESETS: dict[str, PresetConfig] = {
    "anime_character": PresetConfig(
        description="二次元角色插画质检（手部、人体解剖、脸部五官、画风一致性、伪影与提示词匹配）",
        focus_dimensions=["anatomy", "hands", "face", "prompt_adherence", "aesthetics"],
        extra_instructions=(
            "重点检查手指数量与关节结构（多指、融合、爪状变形）、肢体比例、眼神与五官崩坏、"
            "背景伪影或文字乱码。若存在明显手部或解剖严重缺陷，overall_score 不得高于 6.5。"
        ),
    ),
    "general": PresetConfig(
        description="通用图像质量检测（构图、清晰度、伪影、提示词匹配度）",
        focus_dimensions=["prompt_adherence", "composition", "clarity", "artifacts", "aesthetics"],
        extra_instructions="综合评估画面是否准确符合提示词描述、是否存在畸变/模糊/多余物体/构图割裂等问题。",
    ),
}


@dataclass(frozen=True)
class VLMRuntimeBundle:
    """Typed payload passed between Pixloop VLM Config and Pixloop VLM Inspector."""

    vlm_config: VLMConfig
    preset_name: str
    preset: PresetConfig
    pass_score: float
    min_reference_similarity: float


def tensor_to_pil(image_tensor: Any) -> Image.Image:
    """Convert a ComfyUI IMAGE tensor ([B, H, W, C] float 0..1) into a PIL RGB Image."""
    if isinstance(image_tensor, Image.Image):
        return image_tensor.convert("RGB")

    # Unwrap torch.Tensor if available
    arr = image_tensor
    if hasattr(arr, "detach"):
        arr = arr.detach()
    if hasattr(arr, "cpu"):
        arr = arr.cpu()
    if hasattr(arr, "numpy"):
        arr = arr.numpy()

    # Handle numpy.ndarray fast path
    if hasattr(arr, "ndim") and hasattr(arr, "astype"):
        import numpy as np  # local import; ComfyUI ships numpy

        if arr.ndim == 4:
            arr = arr[0]
        arr_u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(arr_u8).convert("RGB")

    # Pure-Python nested list fallback (for lightweight unit tests without torch/numpy)
    if isinstance(arr, (list, tuple)) and len(arr) > 0:
        first = arr[0]
        # 4D [B, H, W, C] -> take batch item 0
        if isinstance(first, (list, tuple)) and len(first) > 0 and isinstance(first[0], (list, tuple)) and len(first[0]) > 0 and isinstance(first[0][0], (list, tuple)):
            grid = first
        else:
            grid = arr
        h = len(grid)
        w = len(grid[0])
        raw = bytearray()
        for row in grid:
            for pixel in row:
                for ch in pixel[:3]:
                    val = int(round(max(0.0, min(1.0, float(ch))) * 255.0))
                    raw.append(val)
        return Image.frombytes("RGB", (w, h), bytes(raw))

    raise TypeError(f"Unsupported ComfyUI IMAGE type: {type(image_tensor)!r}")


def format_inspection_report(result: InspectionResult, pass_score: float) -> str:
    """Format a concise Chinese report string for display directly inside the ComfyUI node."""
    status = "PASS ✅" if result.passed else "FAIL ❌"
    lines = [f"[{status}] 综合评分: {result.overall_score:.1f} / 10 (阈值 {pass_score:.1f})"]
    if result.reference_similarity is not None:
        lines.append(f"参考图一致性: {result.reference_similarity:.1f} / 10")
    if result.dimension_scores:
        dims = " | ".join(f"{k}:{v:.1f}" for k, v in result.dimension_scores.items())
        lines.append(f"分项: {dims}")
    if result.summary:
        lines.append(f"评语: {result.summary}")
    if result.defects:
        lines.append("缺陷:")
        for d in result.defects:
            lines.append(f"  - [{d.severity.upper()}] {d.category}: {d.description}")
    sug = result.suggested_adjustments
    if not result.passed:
        tips: list[str] = []
        if sug.change_seed:
            tips.append("更换 Seed")
        if sug.cfg_delta:
            tips.append(f"CFG {sug.cfg_delta:+.2f}")
        if sug.steps_delta:
            tips.append(f"Steps {sug.steps_delta:+d}")
        if sug.lora_delta:
            tips.append(f"LoRA {sug.lora_delta:+.2f}")
        if sug.add_negative_tags:
            tips.append(f"负面词 += {', '.join(sug.add_negative_tags)}")
        if tips:
            lines.append("建议调参: " + " ; ".join(tips))
        if sug.reason:
            lines.append(f"理由: {sug.reason}")
    if result.token_usage and result.token_usage.total_tokens > 0:
        lines.append(
            f"VLM Tokens: {result.token_usage.total_tokens:,} "
            f"(in {result.token_usage.prompt_tokens:,} / out {result.token_usage.completion_tokens:,})"
        )
    return "\n".join(lines)


class PixloopVLMConfigNode:
    """Node 1: Configure OpenAI-compatible cloud VLM endpoint, preset, and quality gates."""

    CATEGORY = "Pixloop"
    RETURN_TYPES = ("PIXLOOP_VLM_CONFIG",)
    RETURN_NAMES = ("vlm_config",)
    FUNCTION = "build_config"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "base_url": ("STRING", {"default": "https://api.openai.com/v1", "multiline": False}),
                "model": ("STRING", {"default": "gpt-4o-mini", "multiline": False}),
                "api_key_env": ("STRING", {"default": "PIXLOOP_VLM_API_KEY", "multiline": False}),
                "preset": (list(BUILTIN_PRESETS.keys()), {"default": "anime_character"}),
                "pass_score": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 10.0, "step": 0.1}),
                "min_ref_similarity": ("FLOAT", {"default": 7.0, "min": 0.0, "max": 10.0, "step": 0.1}),
                "max_image_size": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 64}),
            },
            "optional": {
                "api_key_override": ("STRING", {"default": "", "multiline": False}),
                "extra_instructions": ("STRING", {"default": "", "multiline": True}),
            },
        }

    def build_config(
        self,
        base_url: str,
        model: str,
        api_key_env: str,
        preset: str,
        pass_score: float,
        min_ref_similarity: float,
        max_image_size: int,
        api_key_override: str = "",
        extra_instructions: str = "",
    ) -> tuple[VLMRuntimeBundle]:
        api_key = api_key_override.strip() or os.environ.get(api_key_env.strip(), "")
        vlm_cfg = VLMConfig(
            base_url=base_url.strip(),
            api_key=api_key,
            model=model.strip(),
            max_image_size=int(max_image_size),
        )
        base_preset = BUILTIN_PRESETS.get(preset, BUILTIN_PRESETS["general"])
        if extra_instructions.strip():
            merged_extra = f"{base_preset.extra_instructions}\n{extra_instructions.strip()}"
            preset_obj = base_preset.model_copy(update={"extra_instructions": merged_extra})
        else:
            preset_obj = base_preset

        return (
            VLMRuntimeBundle(
                vlm_config=vlm_cfg,
                preset_name=preset,
                preset=preset_obj,
                pass_score=float(pass_score),
                min_reference_similarity=float(min_ref_similarity),
            ),
        )


class PixloopVLMInspectorNode:
    """Node 2: Cloud VLM visual quality inspector with direct node-card text feedback."""

    CATEGORY = "Pixloop"
    RETURN_TYPES = (
        "IMAGE",
        "BOOLEAN",
        "FLOAT",
        "FLOAT",
        "STRING",
        "STRING",
        "FLOAT",
        "INT",
        "FLOAT",
    )
    RETURN_NAMES = (
        "image",
        "passed",
        "score",
        "ref_similarity",
        "report_text",
        "suggested_negative",
        "cfg_delta",
        "steps_delta",
        "lora_delta",
    )
    FUNCTION = "inspect"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE",),
                "vlm_config": ("PIXLOOP_VLM_CONFIG",),
                "enabled": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "reference_image": ("IMAGE",),
                "positive_prompt": ("STRING", {"default": "", "multiline": True}),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**32 - 1}),
                "cfg": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 30.0, "step": 0.1}),
                "steps": ("INT", {"default": 28, "min": 1, "max": 150}),
                "lora_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05}),
            },
        }

    def inspect(
        self,
        image: Any,
        vlm_config: VLMRuntimeBundle,
        enabled: bool = True,
        reference_image: Any | None = None,
        positive_prompt: str = "",
        negative_prompt: str = "",
        seed: int = 0,
        cfg: float = 5.0,
        steps: int = 28,
        lora_strength: float = 0.0,
        inspector_override: VLMInspector | None = None,
    ) -> dict[str, Any]:
        if not enabled:
            bypass_msg = "[BYPASS] Pixloop VLM 质检已关闭，直接放行。"
            return {
                "ui": {"text": [bypass_msg]},
                "result": (image, True, 10.0, 0.0, bypass_msg, "", 0.0, 0, 0.0),
            }

        cand_pil = tensor_to_pil(image)
        ref_pil = tensor_to_pil(reference_image) if reference_image is not None else None
        params = GenerationParams(
            seed=int(seed),
            cfg=float(cfg),
            steps=int(steps),
            positive_prompt=positive_prompt,
            negative_prompt=negative_prompt,
            lora_strength=float(lora_strength) if lora_strength > 0 else None,
        )

        if inspector_override is not None:
            result = inspector_override.inspect_pil(
                image=cand_pil,
                preset=vlm_config.preset,
                pass_score=vlm_config.pass_score,
                params=params,
                reference_image=ref_pil,
                min_reference_similarity=vlm_config.min_reference_similarity,
            )
        else:
            with VLMInspector(vlm_config.vlm_config) as inspector:
                result = inspector.inspect_pil(
                    image=cand_pil,
                    preset=vlm_config.preset,
                    pass_score=vlm_config.pass_score,
                    params=params,
                    reference_image=ref_pil,
                    min_reference_similarity=vlm_config.min_reference_similarity,
                )

        report_text = format_inspection_report(result, vlm_config.pass_score)
        sug = result.suggested_adjustments
        suggested_neg = ", ".join(t.strip() for t in sug.add_negative_tags if t and t.strip())
        ref_sim = float(result.reference_similarity) if result.reference_similarity is not None else -1.0

        return {
            "ui": {"text": [report_text]},
            "result": (
                image,
                bool(result.passed),
                float(result.overall_score),
                ref_sim,
                report_text,
                suggested_neg,
                float(sug.cfg_delta),
                int(sug.steps_delta),
                float(sug.lora_delta),
            ),
        }


class _AnyType(str):
    """ComfyUI wildcard type matching any slot (IMAGE, LATENT, MODEL, STRING, etc.)."""

    def __eq__(self, value: object) -> bool:
        return True

    def __ne__(self, value: object) -> bool:
        return False


ANY_TYPE = _AnyType("*")


class PixloopPassGateNode:
    """Node 3: Gate downstream Stage-2 upscale/save using ComfyUI ExecutionBlocker.

    Uses a ComfyUI wildcard (`*`) slot so it can gate either `IMAGE` (before SaveImage)
    or `LATENT` (between Stage-1 KSampler and Stage-2 LatentUpscaleBy).
    """

    CATEGORY = "Pixloop"
    RETURN_TYPES = (ANY_TYPE,)
    RETURN_NAMES = ("data",)
    FUNCTION = "gate"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "data": (ANY_TYPE,),
                "passed": ("BOOLEAN", {"default": True}),
                "block_on_fail": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "fail_message": (
                    "STRING",
                    {"default": "Pixloop VLM 质检未通过，已自动阻断后续放大/保存节点。", "multiline": False},
                ),
            },
        }

    def gate(
        self,
        data: Any,
        passed: bool,
        block_on_fail: bool = True,
        fail_message: str = "Pixloop VLM quality gate failed.",
    ) -> tuple[Any]:
        if block_on_fail and not passed:
            logger.info("PixloopPassGateNode blocked downstream execution: %s", fail_message)
            return (ExecutionBlocker(fail_message),)
        return (data,)


class PixloopPromptMergerNode:
    """Node 4: Cleanly merge and deduplicate VLM-suggested negative tags into a prompt."""

    CATEGORY = "Pixloop"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("merged_prompt",)
    FUNCTION = "merge"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "base_prompt": ("STRING", {"default": "", "multiline": True}),
                "add_tags": ("STRING", {"default": "", "multiline": True}),
                "max_additions": ("INT", {"default": 8, "min": 0, "max": 50}),
            }
        }

    def merge(
        self,
        base_prompt: str,
        add_tags: str,
        max_additions: int = 8,
    ) -> tuple[str]:
        existing = [t.strip() for t in base_prompt.split(",") if t.strip()]
        seen = {t.lower() for t in existing}
        added = 0
        for raw_tag in add_tags.split(","):
            clean = raw_tag.strip()
            if not clean or clean.lower() in seen:
                continue
            if added >= max_additions:
                break
            existing.append(clean)
            seen.add(clean.lower())
            added += 1
        return (", ".join(existing),)


NODE_CLASS_MAPPINGS: dict[str, Any] = {
    "PixloopVLMConfig": PixloopVLMConfigNode,
    "PixloopVLMInspector": PixloopVLMInspectorNode,
    "PixloopPassGate": PixloopPassGateNode,
    "PixloopPromptMerger": PixloopPromptMergerNode,
}

NODE_DISPLAY_NAME_MAPPINGS: dict[str, str] = {
    "PixloopVLMConfig": "Pixloop VLM Config",
    "PixloopVLMInspector": "Pixloop VLM Inspector",
    "PixloopPassGate": "Pixloop Pass Gate",
    "PixloopPromptMerger": "Pixloop Prompt Merger",
}
