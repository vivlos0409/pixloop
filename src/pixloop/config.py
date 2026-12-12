"""Configuration models and YAML loader with environment variable expansion."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def expand_env_vars(value: Any) -> Any:
    """Recursively expand ${VAR} and ${VAR:-default} placeholders in config data."""
    if isinstance(value, str):
        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default_val = match.group(2)
            env_val = os.environ.get(var_name)
            if env_val is not None:
                return env_val
            if default_val is not None:
                return default_val
            return ""

        return _ENV_PATTERN.sub(_replace, value)
    if isinstance(value, dict):
        return {k: expand_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env_vars(item) for item in value]
    return value


class ComfyUIConfig(BaseModel):
    base_url: str = "http://127.0.0.1:8188"
    timeout_seconds: float = Field(default=300.0, gt=0)
    poll_interval_seconds: float = Field(default=1.5, gt=0)


class VLMConfig(BaseModel):
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    model: str = "gpt-4o-mini"
    timeout_seconds: float = Field(default=90.0, gt=0)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_image_size: int = Field(default=1024, ge=256, le=4096)
    jpeg_quality: int = Field(default=85, ge=40, le=100)
    max_retries: int = Field(default=3, ge=1, le=8)
    retry_backoff_seconds: float = Field(default=1.0, ge=0.0, le=30.0)


class NodeMapConfig(BaseModel):
    sampler: str | None = None
    positive: str | None = None
    negative: str | None = None
    latent: str | None = None
    lora: str | None = None
    load_image: str | None = None
    save: str | None = None


class WorkflowConfig(BaseModel):
    draft_path: str = "workflows/draft_workflow.json"
    path: str | None = None  # Backward compatibility alias for v0.1 configs
    upscale_path: str | None = "workflows/upscale_workflow.json"
    upscale_enabled: bool = False
    upscale_on_best_if_not_passed: bool = False
    inspect_upscaled: bool = True
    node_map: NodeMapConfig = Field(default_factory=NodeMapConfig)
    upscale_node_map: NodeMapConfig = Field(default_factory=NodeMapConfig)

    @property
    def effective_draft_path(self) -> str:
        return self.path or self.draft_path


class FloatBound(BaseModel):
    min: float = 2.0
    max: float = 10.0
    max_step_delta: float = Field(default=1.5, gt=0)

    @model_validator(mode="after")
    def _validate_range(self) -> FloatBound:
        if self.min > self.max:
            raise ValueError(f"min ({self.min}) must be <= max ({self.max})")
        return self


class IntBound(BaseModel):
    min: int = 15
    max: int = 50
    max_step_delta: int = Field(default=8, gt=0)

    @model_validator(mode="after")
    def _validate_range(self) -> IntBound:
        if self.min > self.max:
            raise ValueError(f"min ({self.min}) must be <= max ({self.max})")
        return self


class BoundsConfig(BaseModel):
    cfg: FloatBound = Field(default_factory=FloatBound)
    steps: IntBound = Field(default_factory=IntBound)
    lora_strength: FloatBound = Field(
        default_factory=lambda: FloatBound(min=0.3, max=1.4, max_step_delta=0.2)
    )
    max_negative_additions: int = Field(default=12, ge=0, le=50)


class LoopConfig(BaseModel):
    max_rounds: int = Field(default=4, ge=1, le=20)
    pass_score: float = Field(default=8.0, ge=0.0, le=10.0)
    min_reference_similarity: float = Field(default=7.0, ge=0.0, le=10.0)
    preset: str = "anime_character"
    reference_image: str | None = None
    output_dir: str = "outputs"
    embed_images_in_report: bool = False


class BatchConfig(BaseModel):
    default_count: int = Field(default=6, ge=1, le=100)
    default_top_k: int = Field(default=2, ge=1, le=50)
    upscale_top_k: bool = False


class PresetConfig(BaseModel):
    description: str = ""
    focus_dimensions: list[str] = Field(
        default_factory=lambda: ["prompt_adherence", "composition", "clarity", "artifacts", "aesthetics"]
    )
    extra_instructions: str = ""


class PixloopConfig(BaseModel):
    comfyui: ComfyUIConfig = Field(default_factory=ComfyUIConfig)
    vlm: VLMConfig = Field(default_factory=VLMConfig)
    workflow: WorkflowConfig = Field(default_factory=WorkflowConfig)
    bounds: BoundsConfig = Field(default_factory=BoundsConfig)
    loop: LoopConfig = Field(default_factory=LoopConfig)
    batch: BatchConfig = Field(default_factory=BatchConfig)
    presets: dict[str, PresetConfig] = Field(default_factory=dict)

    def get_preset(self, name: str | None = None) -> PresetConfig:
        preset_name = name or self.loop.preset
        if preset_name in self.presets:
            return self.presets[preset_name]
        return PresetConfig(
            description="Default general visual quality inspection",
            extra_instructions="Evaluate prompt adherence, visual fidelity, and absence of artifacts.",
        )


def load_config(config_path: str | Path) -> PixloopConfig:
    """Load PixloopConfig from a YAML file with ${ENV} expansion."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    raw_text = path.read_text(encoding="utf-8")
    raw_data = yaml.safe_load(raw_text) or {}
    expanded = expand_env_vars(raw_data)
    return PixloopConfig.model_validate(expanded)
