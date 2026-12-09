"""Core Pydantic data models for pixloop."""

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
    width: int | None = None
    height: int | None = None


class DefectItem(BaseModel):
    """Single visual defect identified by the VLM."""

    category: str = Field(..., description="Defect category, e.g. hands, anatomy, face, artifacts")
    severity: Literal["low", "medium", "high"] = "medium"
    description: str = ""


class SuggestedAdjustments(BaseModel):
    """Structured parameter adjustment suggestions returned by the VLM."""

    change_seed: bool = True
    cfg_delta: float = 0.0
    steps_delta: int = 0
    add_negative_tags: list[str] = Field(default_factory=list)
    reason: str = ""


class InspectionResult(BaseModel):
    """Structured visual inspection result from the VLM."""

    passed: bool
    overall_score: float = Field(..., ge=0.0, le=10.0)
    dimension_scores: dict[str, float] = Field(default_factory=dict)
    defects: list[DefectItem] = Field(default_factory=list)
    summary: str = ""
    suggested_adjustments: SuggestedAdjustments = Field(default_factory=SuggestedAdjustments)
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
    image_path: Path
    prompt_id: str
    params: GenerationParams
    inspection: InspectionResult
    generation_seconds: float = 0.0
    inspection_seconds: float = 0.0
    adjustment_to_next: AdjustmentDecision | None = None
    timestamp: datetime = Field(default_factory=datetime.now)


class LoopSummary(BaseModel):
    """Final outcome of a complete pixloop run."""

    run_id: str
    final_state: LoopState
    workflow_path: Path
    output_dir: Path
    report_path: Path | None = None
    vlm_model: str
    preset: str
    pass_score: float
    max_rounds: int
    rounds: list[RoundRecord] = Field(default_factory=list)
    best_round_index: int | None = None
    started_at: datetime = Field(default_factory=datetime.now)
    finished_at: datetime | None = None
    error_message: str | None = None

    @property
    def best_round(self) -> RoundRecord | None:
        if self.best_round_index is None:
            return None
        for record in self.rounds:
            if record.round_index == self.best_round_index:
                return record
        return None
