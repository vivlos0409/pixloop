"""Core refinement state machine and bounded parameter tuning engine."""

from __future__ import annotations

import logging
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Protocol

from pixloop.comfy_client import GenerationOutput
from pixloop.config import BoundsConfig, PixloopConfig, PresetConfig
from pixloop.models import (
    AdjustmentDecision,
    GenerationParams,
    InspectionResult,
    LoopState,
    LoopSummary,
    RoundRecord,
)
from pixloop.reporter import generate_html_report
from pixloop.workflow_patcher import ResolvedNodeMap, patch_workflow

logger = logging.getLogger(__name__)

_DEFECT_FALLBACK_NEGATIVE_TAGS: dict[str, list[str]] = {
    "hands": ["bad hands", "extra fingers", "fused fingers", "mutated hands"],
    "anatomy": ["bad anatomy", "extra limbs", "malformed limbs"],
    "face": ["deformed face", "asymmetric eyes", "bad eyes"],
    "artifacts": ["jpeg artifacts", "watermark", "text", "blurry"],
}


class ImageGeneratorProtocol(Protocol):
    def generate(
        self,
        workflow: dict[str, Any],
        dest_path: Path,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> GenerationOutput: ...


class InspectorProtocol(Protocol):
    def inspect(
        self,
        image_path: Path,
        preset: PresetConfig,
        pass_score: float = 8.0,
        params: GenerationParams | None = None,
    ) -> InspectionResult: ...


def _split_tags(prompt: str) -> list[str]:
    return [part.strip() for part in prompt.split(",") if part.strip()]


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class ParameterTuner:
    """Applies VLM adjustment suggestions while strictly enforcing configured safety bounds."""

    def __init__(
        self,
        bounds: BoundsConfig,
        rng: random.Random | None = None,
    ) -> None:
        self.bounds = bounds
        self._rng = rng or random.SystemRandom()
        self._used_seeds: set[int] = set()
        self._added_negative_count: int = 0

    def register_seed(self, seed: int) -> None:
        self._used_seeds.add(seed)

    def _next_unique_seed(self) -> int:
        for _ in range(32):
            candidate = self._rng.randint(1, 2**32 - 1)
            if candidate not in self._used_seeds:
                self._used_seeds.add(candidate)
                return candidate
        fallback = max(self._used_seeds, default=0) + 1
        self._used_seeds.add(fallback)
        return fallback

    def compute_next(
        self,
        current: GenerationParams,
        inspection: InspectionResult,
    ) -> AdjustmentDecision:
        """Compute bounded next-round GenerationParams from current params and VLM feedback."""
        self.register_seed(current.seed)
        suggestion = inspection.suggested_adjustments
        applied_changes: list[str] = []
        clamped_notes: list[str] = []

        # 1. CFG adjustment with per-step delta limit and global [min, max] clamp
        raw_cfg_delta = float(suggestion.cfg_delta)
        max_cfg_delta = self.bounds.cfg.max_step_delta
        clamped_cfg_delta = _clamp(raw_cfg_delta, -max_cfg_delta, max_cfg_delta)
        if clamped_cfg_delta != raw_cfg_delta:
            clamped_notes.append(
                f"cfg_delta clamped from {raw_cfg_delta:+.2f} to {clamped_cfg_delta:+.2f}"
            )
        target_cfg = round(current.cfg + clamped_cfg_delta, 2)
        new_cfg = round(_clamp(target_cfg, self.bounds.cfg.min, self.bounds.cfg.max), 2)
        if new_cfg != target_cfg:
            clamped_notes.append(
                f"cfg clamped from {target_cfg} to [{self.bounds.cfg.min}, {self.bounds.cfg.max}] -> {new_cfg}"
            )
        if new_cfg != current.cfg:
            applied_changes.append(f"cfg: {current.cfg} -> {new_cfg}")

        # 2. Steps adjustment with per-step delta limit and global [min, max] clamp
        raw_steps_delta = int(suggestion.steps_delta)
        max_steps_delta = self.bounds.steps.max_step_delta
        clamped_steps_delta = int(_clamp(raw_steps_delta, -max_steps_delta, max_steps_delta))
        if clamped_steps_delta != raw_steps_delta:
            clamped_notes.append(
                f"steps_delta clamped from {raw_steps_delta:+d} to {clamped_steps_delta:+d}"
            )
        target_steps = current.steps + clamped_steps_delta
        new_steps = int(_clamp(target_steps, self.bounds.steps.min, self.bounds.steps.max))
        if new_steps != target_steps:
            clamped_notes.append(
                f"steps clamped from {target_steps} to [{self.bounds.steps.min}, {self.bounds.steps.max}] -> {new_steps}"
            )
        if new_steps != current.steps:
            applied_changes.append(f"steps: {current.steps} -> {new_steps}")

        # 3. Negative prompt tag additions (deduplicated + capped)
        candidate_tags: list[str] = [t.strip() for t in suggestion.add_negative_tags if t and t.strip()]
        # If high-severity defects exist but VLM suggested no negative tags, add targeted fallbacks
        if not candidate_tags:
            for defect in inspection.defects:
                if defect.severity == "high":
                    cat = defect.category.lower().strip()
                    candidate_tags.extend(_DEFECT_FALLBACK_NEGATIVE_TAGS.get(cat, []))

        existing_tags = _split_tags(current.negative_prompt)
        existing_lower = {t.lower() for t in existing_tags}
        added_this_round: list[str] = []

        for tag in candidate_tags:
            clean_tag = tag.strip().strip(",")
            if not clean_tag:
                continue
            if clean_tag.lower() in existing_lower:
                continue
            if self._added_negative_count >= self.bounds.max_negative_additions:
                clamped_notes.append(
                    f"negative tag cap ({self.bounds.max_negative_additions}) reached; skipped '{clean_tag}'"
                )
                break
            existing_tags.append(clean_tag)
            existing_lower.add(clean_tag.lower())
            added_this_round.append(clean_tag)
            self._added_negative_count += 1

        new_negative = ", ".join(existing_tags)
        if added_this_round:
            applied_changes.append(f"negative += {', '.join(added_this_round)}")

        # 4. Seed update: change if requested, if high-severity structural defect, or if no other param changed
        has_structural_high = any(
            d.severity == "high" and d.category.lower() in ("hands", "anatomy", "face", "composition")
            for d in inspection.defects
        )
        should_change_seed = suggestion.change_seed or has_structural_high or not applied_changes
        new_seed = self._next_unique_seed() if should_change_seed else current.seed
        if new_seed != current.seed:
            applied_changes.insert(0, f"seed: {current.seed} -> {new_seed}")

        next_params = current.model_copy(
            update={
                "seed": new_seed,
                "cfg": new_cfg,
                "steps": new_steps,
                "negative_prompt": new_negative,
            }
        )

        reason = suggestion.reason.strip()
        if not reason:
            if inspection.defects:
                top = inspection.defects[0]
                reason = f"针对 {top.category}({top.severity}) 缺陷进行参数调整与重绘"
            else:
                reason = "评分未达阈值，更换参数重绘"

        return AdjustmentDecision(
            previous_params=current,
            next_params=next_params,
            applied_changes=applied_changes,
            clamped_notes=clamped_notes,
            reason=reason,
        )


class RefinementController:
    """State-machine orchestrator for ComfyUI generation + VLM inspection loop."""

    def __init__(
        self,
        config: PixloopConfig,
        comfy_client: ImageGeneratorProtocol,
        vlm_inspector: InspectorProtocol,
        tuner: ParameterTuner | None = None,
    ) -> None:
        self.config = config
        self.comfy_client = comfy_client
        self.vlm_inspector = vlm_inspector
        self.tuner = tuner or ParameterTuner(config.bounds)
        self.state: LoopState = LoopState.INIT

    def run(
        self,
        workflow: dict[str, Any],
        node_map: ResolvedNodeMap,
        initial_params: GenerationParams,
        workflow_path: Path,
        run_id: str | None = None,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> LoopSummary:
        """Execute the generate -> inspect -> adjust loop until pass or max_rounds."""
        resolved_run_id = run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")
        run_dir = Path(self.config.loop.output_dir) / resolved_run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        preset_name = self.config.loop.preset
        preset = self.config.get_preset(preset_name)
        pass_score = self.config.loop.pass_score
        max_rounds = self.config.loop.max_rounds

        summary = LoopSummary(
            run_id=resolved_run_id,
            final_state=LoopState.INIT,
            workflow_path=workflow_path,
            output_dir=run_dir,
            vlm_model=self.config.vlm.model,
            preset=preset_name,
            pass_score=pass_score,
            max_rounds=max_rounds,
        )

        current_params = initial_params.model_copy(deep=True)
        self.tuner.register_seed(current_params.seed)

        try:
            for round_idx in range(1, max_rounds + 1):
                logger.info(
                    "=== Round %d/%d | seed=%d cfg=%.2f steps=%d ===",
                    round_idx,
                    max_rounds,
                    current_params.seed,
                    current_params.cfg,
                    current_params.steps,
                )

                # 1. GENERATING
                self.state = LoopState.GENERATING
                patched_wf = patch_workflow(
                    workflow=workflow,
                    node_map=node_map,
                    params=current_params,
                    filename_prefix=f"pixloop_{resolved_run_id}_r{round_idx:02d}",
                )
                image_path = run_dir / f"round_{round_idx:02d}.png"
                gen_out = self.comfy_client.generate(
                    workflow=patched_wf,
                    dest_path=image_path,
                    on_progress=on_progress,
                )

                # 2. INSPECTING
                self.state = LoopState.INSPECTING
                inspect_start = time.monotonic()
                inspection = self.vlm_inspector.inspect(
                    image_path=gen_out.image_path,
                    preset=preset,
                    pass_score=pass_score,
                    params=current_params,
                )
                inspect_elapsed = time.monotonic() - inspect_start

                logger.info(
                    "Round %d inspection: score=%.2f passed=%s defects=%d (%.2fs)",
                    round_idx,
                    inspection.overall_score,
                    inspection.passed,
                    len(inspection.defects),
                    inspect_elapsed,
                )

                record = RoundRecord(
                    round_index=round_idx,
                    image_path=gen_out.image_path,
                    prompt_id=gen_out.prompt_id,
                    params=current_params,
                    inspection=inspection,
                    generation_seconds=gen_out.elapsed_seconds,
                    inspection_seconds=inspect_elapsed,
                )
                summary.rounds.append(record)
                self._update_best_round(summary)

                # 3. DECISION
                if inspection.passed:
                    self.state = LoopState.PASSED
                    summary.final_state = LoopState.PASSED
                    logger.info("Round %d PASSED quality gate (score=%.2f).", round_idx, inspection.overall_score)
                    break

                if round_idx < max_rounds:
                    self.state = LoopState.ADJUSTING
                    decision = self.tuner.compute_next(current_params, inspection)
                    record.adjustment_to_next = decision
                    logger.info("Adjusting for next round: %s", "; ".join(decision.applied_changes))
                    current_params = decision.next_params
                else:
                    self.state = LoopState.MAX_ROUNDS_REACHED
                    summary.final_state = LoopState.MAX_ROUNDS_REACHED
                    logger.info("Reached max_rounds (%d) without passing quality gate.", max_rounds)

                self._write_metadata(summary, run_dir)

        except Exception as exc:
            self.state = LoopState.FAILED
            summary.final_state = LoopState.FAILED
            summary.error_message = str(exc)
            logger.exception("pixloop run failed: %s", exc)

        summary.finished_at = datetime.now()
        report_path = run_dir / "report.html"
        generate_html_report(
            summary=summary,
            output_path=report_path,
            embed_images=self.config.loop.embed_images_in_report,
        )
        summary.report_path = report_path
        self._write_metadata(summary, run_dir)
        logger.info("Saved HTML report to %s", report_path)
        return summary

    @staticmethod
    def _update_best_round(summary: LoopSummary) -> None:
        if not summary.rounds:
            summary.best_round_index = None
            return
        best = max(
            summary.rounds,
            key=lambda r: (1 if r.inspection.passed else 0, r.inspection.overall_score, r.round_index),
        )
        summary.best_round_index = best.round_index

    @staticmethod
    def _write_metadata(summary: LoopSummary, run_dir: Path) -> None:
        meta_path = run_dir / "run_summary.json"
        meta_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
