"""Unit tests for ParameterTuner, two-stage RefinementController, resume, and BatchRunner."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Callable

import httpx
from PIL import Image

from pixloop.batch_runner import BatchRunner
from pixloop.comfy_client import ComfyImageRef, ComfyUIClient, GenerationOutput
from pixloop.config import (
    BoundsConfig,
    ComfyUIConfig,
    FloatBound,
    IntBound,
    PixloopConfig,
    PresetConfig,
)
from pixloop.controller import ParameterTuner, RefinementController
from pixloop.models import (
    DefectItem,
    GenerationParams,
    InspectionResult,
    LoopState,
    SuggestedAdjustments,
)
from pixloop.workflow_patcher import load_workflow, resolve_nodes


def test_parameter_tuner_enforces_lora_and_cfg_bounds() -> None:
    bounds = BoundsConfig(
        cfg=FloatBound(min=3.0, max=8.0, max_step_delta=1.0),
        steps=IntBound(min=20, max=40, max_step_delta=5),
        lora_strength=FloatBound(min=0.4, max=1.2, max_step_delta=0.15),
        max_negative_additions=2,
    )
    tuner = ParameterTuner(bounds=bounds, rng=random.Random(123))

    current = GenerationParams(
        seed=42,
        cfg=7.5,
        steps=38,
        lora_strength=1.1,
        positive_prompt="1girl",
        negative_prompt="bad hands, blurry",
    )
    inspection = InspectionResult(
        passed=False,
        overall_score=5.5,
        defects=[DefectItem(category="hands", severity="high", description="extra fingers")],
        suggested_adjustments=SuggestedAdjustments(
            change_seed=False,
            cfg_delta=4.0,
            steps_delta=10,
            lora_delta=-0.5,  # clamped to -0.15 -> 0.95
            add_negative_tags=["bad hands", "extra fingers", "fused fingers", "mutated hands"],
            reason="修复手部并降低 LoRA 权重",
        ),
    )

    decision = tuner.compute_next(current, inspection)
    assert decision.next_params.cfg == 8.0
    assert decision.next_params.steps == 40
    assert decision.next_params.lora_strength == 0.95
    assert decision.next_params.seed != 42
    assert decision.next_params.negative_prompt == "bad hands, blurry, extra fingers, fused fingers"
    assert any("lora_delta clamped" in note for note in decision.clamped_notes)


class _FakeComfy:
    def __init__(self, fail_on_call: int | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.uploaded: list[Path] = []
        self.fail_on_call = fail_on_call

    def upload_image(
        self,
        image_path: Path,
        subfolder: str = "",
        image_type: str = "input",
        overwrite: bool = True,
    ) -> str:
        self.uploaded.append(image_path)
        return image_path.name

    def generate(
        self,
        workflow: dict[str, Any],
        dest_path: Path,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> GenerationOutput:
        self.calls.append(workflow)
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            raise RuntimeError("Simulated ComfyUI crash")
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (128, 128), color=(60, 120, 180)).save(dest_path)
        return GenerationOutput(
            prompt_id=f"prompt-{len(self.calls)}",
            image_path=dest_path,
            image_ref=ComfyImageRef(
                filename=dest_path.name, subfolder="", image_type="output", node_id="9"
            ),
            elapsed_seconds=0.1,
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
        reference_image_path: Path | None = None,
        min_reference_similarity: float = 7.0,
    ) -> InspectionResult:
        res = self._results[min(self.index, len(self._results) - 1)]
        self.index += 1
        return res


def test_two_stage_upscale_and_report(tmp_path: Path) -> None:
    cfg = PixloopConfig()
    cfg.loop.output_dir = str(tmp_path / "outputs")
    cfg.loop.max_rounds = 3
    cfg.workflow.upscale_enabled = True

    draft_wf = load_workflow(Path("/data/pixloop/workflows/draft_workflow.json"))
    draft_map = resolve_nodes(draft_wf)
    up_wf = load_workflow(Path("/data/pixloop/workflows/upscale_workflow.json"))
    up_map = resolve_nodes(up_wf)

    initial = GenerationParams(
        seed=111, cfg=5.0, steps=28, lora_strength=0.9, positive_prompt="1girl", negative_prompt="lowres"
    )
    comfy = _FakeComfy()
    inspector = _FakeInspector(
        [
            InspectionResult(passed=True, overall_score=8.6, summary="初稿达标"),
            InspectionResult(passed=True, overall_score=9.1, summary="高清放大终检通过"),
        ]
    )

    controller = RefinementController(cfg, comfy, inspector, ParameterTuner(cfg.bounds, random.Random(1)))
    summary = controller.run(
        workflow=draft_wf,
        node_map=draft_map,
        initial_params=initial,
        workflow_path=Path("/data/pixloop/workflows/draft_workflow.json"),
        run_id="two_stage_test",
        upscale_workflow=up_wf,
        upscale_node_map=up_map,
        upscale_workflow_path=Path("/data/pixloop/workflows/upscale_workflow.json"),
    )

    assert summary.final_state == LoopState.PASSED
    assert len(summary.rounds) == 1
    assert summary.upscaled_round is not None
    assert summary.upscaled_round.stage == "upscale"
    assert summary.upscaled_round.image_path.exists()
    assert len(comfy.uploaded) == 1
    assert summary.report_path is not None
    html_text = summary.report_path.read_text(encoding="utf-8")
    assert "STAGE 2" in html_text


def test_resume_from_interrupted_run(tmp_path: Path) -> None:
    cfg = PixloopConfig()
    cfg.loop.output_dir = str(tmp_path / "outputs")
    cfg.loop.max_rounds = 3

    draft_path = Path("/data/pixloop/workflows/draft_workflow.json")
    draft_wf = load_workflow(draft_path)
    draft_map = resolve_nodes(draft_wf)
    initial = GenerationParams(
        seed=111, cfg=5.0, steps=28, lora_strength=0.9, positive_prompt="1girl", negative_prompt="lowres"
    )

    # First run fails on round 2
    comfy_crash = _FakeComfy(fail_on_call=2)
    insp_1 = _FakeInspector(
        [
            InspectionResult(
                passed=False,
                overall_score=6.2,
                summary="第一轮不达标",
                suggested_adjustments=SuggestedAdjustments(change_seed=True, cfg_delta=-0.5),
            )
        ]
    )
    ctrl_1 = RefinementController(cfg, comfy_crash, insp_1, ParameterTuner(cfg.bounds, random.Random(9)))
    failed_summary = ctrl_1.run(
        workflow=draft_wf,
        node_map=draft_map,
        initial_params=initial,
        workflow_path=draft_path,
        run_id="resume_test",
    )
    assert failed_summary.final_state == LoopState.FAILED
    assert len(failed_summary.rounds) == 1

    # Resume continues from round 2 and passes
    comfy_ok = _FakeComfy()
    insp_2 = _FakeInspector([InspectionResult(passed=True, overall_score=8.9, summary="续跑达标")])
    ctrl_2 = RefinementController(cfg, comfy_ok, insp_2, ParameterTuner(cfg.bounds, random.Random(9)))
    resumed = ctrl_2.resume(failed_summary.output_dir)

    assert resumed.final_state == LoopState.PASSED
    assert len(resumed.rounds) == 2
    assert resumed.rounds[1].params.cfg == 4.5
    assert resumed.best_round_index == 2


def test_batch_runner_top_k_selection(tmp_path: Path) -> None:
    cfg = PixloopConfig()
    cfg.loop.output_dir = str(tmp_path / "outputs")
    draft_path = Path("/data/pixloop/workflows/draft_workflow.json")
    draft_wf = load_workflow(draft_path)
    draft_map = resolve_nodes(draft_wf)
    base = GenerationParams(seed=10, cfg=5.0, steps=25, positive_prompt="1girl", negative_prompt="lowres")

    comfy = _FakeComfy()
    inspector = _FakeInspector(
        [
            InspectionResult(passed=False, overall_score=6.0, summary="c1"),
            InspectionResult(passed=True, overall_score=8.9, summary="c2"),
            InspectionResult(passed=False, overall_score=7.4, summary="c3"),
            InspectionResult(passed=True, overall_score=8.2, summary="c4"),
        ]
    )
    runner = BatchRunner(cfg, comfy, inspector, rng=random.Random(42))
    batch_summary = runner.run(
        workflow=draft_wf,
        node_map=draft_map,
        base_params=base,
        workflow_path=draft_path,
        count=4,
        top_k=2,
        batch_id="batch_test_01",
    )

    assert len(batch_summary.candidates) == 4
    selected = [c for c in batch_summary.candidates if c.selected_top_k]
    assert len(selected) == 2
    assert [c.candidate_index for c in sorted(selected, key=lambda x: x.rank or 99)] == [2, 4]
    assert all(c.top_k_copy_path and c.top_k_copy_path.exists() for c in selected)
    assert batch_summary.report_path is not None and batch_summary.report_path.exists()


def test_comfy_client_upload_image(tmp_path: Path) -> None:
    img = tmp_path / "draft.png"
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(img)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/upload/image"
        return httpx.Response(200, json={"name": "draft.png", "subfolder": "pixloop", "type": "input"})

    http = httpx.Client(base_url="http://127.0.0.1:8188", transport=httpx.MockTransport(handler))
    with ComfyUIClient(ComfyUIConfig(), http_client=http) as client:
        uploaded_name = client.upload_image(img, subfolder="pixloop")
    assert uploaded_name == "pixloop/draft.png"
