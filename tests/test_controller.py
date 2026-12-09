"""Unit tests for ParameterTuner, RefinementController, and HTML reporter."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from pixloop.comfy_client import ComfyImageRef, GenerationOutput
from pixloop.config import BoundsConfig, FloatBound, IntBound, PixloopConfig, PresetConfig
from pixloop.controller import ParameterTuner, RefinementController
from pixloop.models import (
    DefectItem,
    GenerationParams,
    InspectionResult,
    LoopState,
    SuggestedAdjustments,
)
from pixloop.workflow_patcher import resolve_nodes


def test_parameter_tuner_enforces_bounds_and_deduplicates_tags() -> None:
    bounds = BoundsConfig(
        cfg=FloatBound(min=3.0, max=8.0, max_step_delta=1.0),
        steps=IntBound(min=20, max=40, max_step_delta=5),
        max_negative_additions=2,
    )
    tuner = ParameterTuner(bounds=bounds, rng=random.Random(123))

    current = GenerationParams(
        seed=42,
        cfg=7.5,
        steps=38,
        positive_prompt="1girl",
        negative_prompt="bad hands, blurry",
    )
    inspection = InspectionResult(
        passed=False,
        overall_score=5.5,
        defects=[DefectItem(category="hands", severity="high", description="extra fingers")],
        suggested_adjustments=SuggestedAdjustments(
            change_seed=False,
            cfg_delta=4.0,  # exceeds max_step_delta (1.0) and global max (8.0)
            steps_delta=10,  # exceeds max_step_delta (5) and global max (40)
            add_negative_tags=["bad hands", "extra fingers", "fused fingers", "mutated hands"],
            reason="修复手部变形",
        ),
    )

    decision = tuner.compute_next(current, inspection)
    assert decision.next_params.cfg == 8.0
    assert decision.next_params.steps == 40
    # High severity hands defect forces seed change
    assert decision.next_params.seed != 42
    # "bad hands" deduplicated, capped at 2 new tags
    assert decision.next_params.negative_prompt == "bad hands, blurry, extra fingers, fused fingers"
    assert len(decision.clamped_notes) >= 3


class _FakeComfy:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        workflow: dict[str, Any],
        dest_path: Path,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> GenerationOutput:
        self.calls.append(workflow)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (128, 128), color=(60, 120, 180)).save(dest_path)
        return GenerationOutput(
            prompt_id=f"prompt-{len(self.calls)}",
            image_path=dest_path,
            image_ref=ComfyImageRef(
                filename=dest_path.name, subfolder="", image_type="output", node_id="9"
            ),
            elapsed_seconds=0.2,
        )


class _FakeInspector:
    def __init__(self, results: list[InspectionResult]) -> None:
        self._results = results
        self.index = 0

    def inspect(
        self,
        image_path: Path,
        preset: PresetConfig,
        pass_score: float = 8.0,
        params: GenerationParams | None = None,
    ) -> InspectionResult:
        res = self._results[self.index]
        self.index += 1
        return res


def test_controller_loop_passes_on_second_round_and_writes_report(tmp_path: Path) -> None:
    cfg = PixloopConfig()
    cfg.loop.output_dir = str(tmp_path / "outputs")
    cfg.loop.max_rounds = 4
    cfg.loop.pass_score = 8.0

    workflow = {
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": 111,
                "steps": 25,
                "cfg": 6.0,
                "positive": ["6", 0],
                "negative": ["7", 0],
            },
        },
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "1girl, fan"}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "lowres"}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "pix"}},
    }
    node_map = resolve_nodes(workflow)
    initial = GenerationParams(
        seed=111, cfg=6.0, steps=25, positive_prompt="1girl, fan", negative_prompt="lowres"
    )

    comfy = _FakeComfy()
    inspector = _FakeInspector(
        [
            InspectionResult(
                passed=False,
                overall_score=6.0,
                dimension_scores={"hands": 5.0, "aesthetics": 7.0},
                defects=[DefectItem(category="hands", severity="high", description="claw hand")],
                summary="第一轮手部异常",
                suggested_adjustments=SuggestedAdjustments(
                    change_seed=True,
                    cfg_delta=-0.5,
                    steps_delta=5,
                    add_negative_tags=["bad hands"],
                    reason="降低 CFG 并增加步数重绘",
                ),
            ),
            InspectionResult(
                passed=True,
                overall_score=8.7,
                dimension_scores={"hands": 8.5, "aesthetics": 9.0},
                defects=[],
                summary="第二轮手部正常，达到交付标准。",
            ),
        ]
    )

    controller = RefinementController(
        config=cfg,
        comfy_client=comfy,
        vlm_inspector=inspector,
        tuner=ParameterTuner(cfg.bounds, rng=random.Random(7)),
    )
    summary = controller.run(
        workflow=workflow,
        node_map=node_map,
        initial_params=initial,
        workflow_path=Path("workflows/workflow_api.json"),
        run_id="test_run_01",
    )

    assert summary.final_state == LoopState.PASSED
    assert len(summary.rounds) == 2
    assert summary.best_round_index == 2
    assert summary.rounds[1].params.cfg == 5.5
    assert summary.rounds[1].params.steps == 30
    assert "bad hands" in summary.rounds[1].params.negative_prompt
    assert summary.report_path is not None and summary.report_path.exists()
    html_text = summary.report_path.read_text(encoding="utf-8")
    assert "test_run_01" in html_text
    assert "Round #2" in html_text
    assert "PASSED" in html_text
