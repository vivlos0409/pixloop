"""Core Pydantic data models for pixloop (v0.2.0)."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class LoopState(str, Enum):
    """Execution state of the refinement controller."""

    INIT = "init"
    GENERATING = "generating"
    INSPECTING = "inspecting"
    ADJUSTING = "adjusting"
    UPSCALING = "upscaling"
    PASSED = "passed"
    MAX_ROUNDS_REACHED = "max_rounds_reached"
    FAILED = "failed"


class GenerationParams(BaseModel):
    """Editable ComfyUI generation parameters for a single round."""

    seed: int = Field(..., ge=0)
    cfg: float = Field(..., gt=0.0)
    steps: int = Field(..., ge=1)
    positive_prompt: str = ""
    negative_prompt: str = ""
    lora_strength: float | None = None
    denoise: float | None = None
    width: int | None = None
    height: int | None = None


class DefectItem(BaseModel):
    """Single visual defect identified by the VLM."""

    category: str = Field(..., description="Defect category, e.g. hands, anatomy, face, consistency")
    severity: Literal["low", "medium", "high"] = "medium"
    description: str = ""


class SuggestedAdjustments(BaseModel):
    """Structured parameter adjustment suggestions returned by the VLM."""

    change_seed: bool = True
    cfg_delta: float = 0.0
    steps_delta: int = 0
    lora_delta: float = 0.0
    add_negative_tags: list[str] = Field(default_factory=list)
    reason: str = ""


class TokenUsage(BaseModel):
    """Token consumption reported by the OpenAI-compatible VLM endpoint."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class InspectionResult(BaseModel):
    """Structured visual inspection result from the VLM."""

    passed: bool
    overall_score: float = Field(..., ge=0.0, le=10.0)
    reference_similarity: float | None = Field(default=None, ge=0.0, le=10.0)
    dimension_scores: dict[str, float] = Field(default_factory=dict)
    defects: list[DefectItem] = Field(default_factory=list)
    summary: str = ""
    suggested_adjustments: SuggestedAdjustments = Field(default_factory=SuggestedAdjustments)
    token_usage: TokenUsage | None = None
    raw_response: str | None = Field(default=None, exclude=True)


class AdjustmentDecision(BaseModel):
    """Actual parameter adjustments applied after bounds protection."""

    previous_params: GenerationParams
    next_params: GenerationParams
    applied_changes: list[str] = Field(default_factory=list)
    clamped_notes: list[str] = Field(default_factory=list)
    reason: str = ""


class RoundRecord(BaseModel):
    """Complete record of one generation + inspection iteration."""

    round_index: int
    stage: Literal["draft", "upscale"] = "draft"
    image_path: Path
    prompt_id: str
    params: GenerationParams
    inspection: InspectionResult | None = None
    generation_seconds: float = 0.0
    inspection_seconds: float = 0.0
    adjustment_to_next: AdjustmentDecision | None = None
    timestamp: datetime = Field(default_factory=datetime.now)


class LoopSummary(BaseModel):
    """Final and resumable persisted state of a pixloop refinement run."""

    run_id: str
    final_state: LoopState
    workflow_path: Path
    upscale_workflow_path: Path | None = None
    upscale_enabled: bool = False
    reference_image: Path | None = None
    output_dir: Path
    report_path: Path | None = None
    vlm_model: str
    preset: str
    pass_score: float
    min_reference_similarity: float = 7.0
    max_rounds: int
    rounds: list[RoundRecord] = Field(default_factory=list)
    upscaled_round: RoundRecord | None = None
    best_round_index: int | None = None
    # Resumable state fields
    next_params: GenerationParams | None = None
    used_seeds: list[int] = Field(default_factory=list)
    added_negative_count: int = 0
    started_at: datetime = Field(default_factory=datetime.now)
    finished_at: datetime | None = None

    @property
    def total_token_usage(self) -> TokenUsage:
        prompt_t = 0
        comp_t = 0
        total_t = 0
        for cand in self.candidates:
            for insp in (cand.inspection, cand.upscaled_inspection):
                if insp and insp.token_usage:
                    prompt_t += insp.token_usage.prompt_tokens
                    comp_t += insp.token_usage.completion_tokens
                    total_t += insp.token_usage.total_tokens
        return TokenUsage(
            prompt_tokens=prompt_t,
            completion_tokens=comp_t,
            total_tokens=total_t or (prompt_t + comp_t),
        )
    error_message: str | None = None

    @property
    def best_round(self) -> RoundRecord | None:
        if self.best_round_index is None:
            return None
        for record in self.rounds:
            if record.round_index == self.best_round_index:
                return record
        return None

    @property
    def total_token_usage(self) -> TokenUsage:
        prompt_t = 0
        comp_t = 0
        total_t = 0
        records = list(self.rounds) + ([self.upscaled_round] if self.upscaled_round else [])
        for rec in records:
            if rec.inspection and rec.inspection.token_usage:
                prompt_t += rec.inspection.token_usage.prompt_tokens
                comp_t += rec.inspection.token_usage.completion_tokens
                total_t += rec.inspection.token_usage.total_tokens
        return TokenUsage(
            prompt_tokens=prompt_t,
            completion_tokens=comp_t,
            total_tokens=total_t or (prompt_t + comp_t),
        )


class BatchCandidate(BaseModel):
    """Single candidate image generated and scored during a batch draw."""

    candidate_index: int
    image_path: Path
    prompt_id: str
    params: GenerationParams
    inspection: InspectionResult
    generation_seconds: float = 0.0
    inspection_seconds: float = 0.0
    rank: int | None = None
    selected_top_k: bool = False
    top_k_copy_path: Path | None = None
    upscaled_image_path: Path | None = None
    upscaled_inspection: InspectionResult | None = None
    error_message: str | None = None


class BatchSummary(BaseModel):
    """Complete result of a batch draw + Top-K selection run."""

    batch_id: str
    workflow_path: Path
    upscale_workflow_path: Path | None = None
    reference_image: Path | None = None
    output_dir: Path
    top_k_dir: Path
    report_path: Path | None = None
    vlm_model: str
    preset: str
    pass_score: float
    total_requested: int
    top_k: int
    candidates: list[BatchCandidate] = Field(default_factory=list)
    failed_count: int = 0
    started_at: datetime = Field(default_factory=datetime.now)
    finished_at: datetime | None = None

    @property
    def total_token_usage(self) -> TokenUsage:
        prompt_t = 0
        comp_t = 0
        total_t = 0
        for cand in self.candidates:
            for insp in (cand.inspection, cand.upscaled_inspection):
                if insp and insp.token_usage:
                    prompt_t += insp.token_usage.prompt_tokens
                    comp_t += insp.token_usage.completion_tokens
                    total_t += insp.token_usage.total_tokens
        return TokenUsage(
            prompt_tokens=prompt_t,
            completion_tokens=comp_t,
            total_tokens=total_t or (prompt_t + comp_t),
        )
