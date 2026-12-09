"""Core refinement state machine, bounded parameter tuning, two-stage upscale, and resume."""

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
from pixloop.workflow_patcher import (
    ResolvedNodeMap,
    extract_params,
    load_workflow,
    patch_workflow,
    resolve_nodes,
)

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

    def upload_image(
        self,
        image_path: Path,
        subfolder: str = "",
        image_type: str = "input",
        overwrite: bool = True,
    ) -> str: ...


class InspectorProtocol(Protocol):
    def inspect(
        self,
        image_path: Path,
        preset: PresetConfig,
        pass_score: float = 8.0,
        params: GenerationParams | None = None,
        reference_image_path: Path | None = None,
        min_reference_similarity: float = 7.0,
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

    @property
    def used_seeds(self) -> list[int]:
        return sorted(self._used_seeds)

    @property
    def added_negative_count(self) -> int:
        return self._added_negative_count

    def restore_state(self, used_seeds: list[int], added_negative_count: int) -> None:
        self._used_seeds.update(used_seeds)
        self._added_negative_count = max(0, int(added_negative_count))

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

        # 1. CFG adjustment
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

        # 2. Steps adjustment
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

        # 3. LoRA strength adjustment (only if current workflow exposes LoRA strength)
        new_lora = current.lora_strength
        if current.lora_strength is not None and suggestion.lora_delta != 0.0:
            raw_lora_delta = float(suggestion.lora_delta)
            max_lora_delta = self.bounds.lora_strength.max_step_delta
            clamped_lora_delta = _clamp(raw_lora_delta, -max_lora_delta, max_lora_delta)
            if clamped_lora_delta != raw_lora_delta:
                clamped_notes.append(
                    f"lora_delta clamped from {raw_lora_delta:+.2f} to {clamped_lora_delta:+.2f}"
                )
            target_lora = round(current.lora_strength + clamped_lora_delta, 3)
            new_lora = round(
                _clamp(target_lora, self.bounds.lora_strength.min, self.bounds.lora_strength.max),
                3,
            )
            if new_lora != target_lora:
                clamped_notes.append(
                    f"lora_strength clamped from {target_lora} to "
                    f"[{self.bounds.lora_strength.min}, {self.bounds.lora_strength.max}] -> {new_lora}"
                )
            if new_lora != current.lora_strength:
                applied_changes.append(f"lora: {current.lora_strength} -> {new_lora}")

        # 4. Negative prompt tag additions
        candidate_tags: list[str] = [
            t.strip() for t in suggestion.add_negative_tags if t and t.strip()
        ]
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
            if not clean_tag or clean_tag.lower() in existing_lower:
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

        # 5. Seed update
        has_structural_high = any(
            d.severity == "high"
            and d.category.lower() in ("hands", "anatomy", "face", "composition", "consistency")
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
                "lora_strength": new_lora,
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
    """State-machine orchestrator supporting draft loop, two-stage upscale, and resume."""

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
        reference_image: Path | None = None,
        upscale_workflow: dict[str, Any] | None = None,
        upscale_node_map: ResolvedNodeMap | None = None,
        upscale_workflow_path: Path | None = None,
        on_progress: Callable[[int, int], None] | None = None,
        on_round_complete: Callable[[RoundRecord], None] | None = None,
    ) -> LoopSummary:
        """Start a fresh refinement run."""
        resolved_run_id = run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")
        run_dir = Path(self.config.loop.output_dir) / resolved_run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        summary = LoopSummary(
            run_id=resolved_run_id,
            final_state=LoopState.INIT,
            workflow_path=workflow_path,
            upscale_workflow_path=upscale_workflow_path,
            upscale_enabled=bool(upscale_workflow is not None),
            reference_image=reference_image,
            output_dir=run_dir,
            vlm_model=self.config.vlm.model,
            preset=self.config.loop.preset,
            pass_score=self.config.loop.pass_score,
            min_reference_similarity=self.config.loop.min_reference_similarity,
            max_rounds=self.config.loop.max_rounds,
            next_params=initial_params.model_copy(deep=True),
        )
        self._write_metadata(summary, run_dir)

        return self._execute_from_summary(
            summary=summary,
            workflow=workflow,
            node_map=node_map,
            upscale_workflow=upscale_workflow,
            upscale_node_map=upscale_node_map,
            on_progress=on_progress,
            on_round_complete=on_round_complete,
        )

    def resume(
        self,
        run_dir: Path,
        on_progress: Callable[[int, int], None] | None = None,
        on_round_complete: Callable[[RoundRecord], None] | None = None,
    ) -> LoopSummary:
        """Resume an interrupted or failed run from run_summary.json."""
        meta_path = run_dir / "run_summary.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"No resumable run_summary.json found in {run_dir}")

        summary = LoopSummary.model_validate_json(meta_path.read_text(encoding="utf-8"))
        summary.error_message = None

        workflow = load_workflow(summary.workflow_path)
        node_map = resolve_nodes(workflow, explicit_map=self.config.workflow.node_map)

        upscale_wf: dict[str, Any] | None = None
        upscale_map: ResolvedNodeMap | None = None
        if summary.upscale_enabled and summary.upscale_workflow_path is not None:
            upscale_wf = load_workflow(summary.upscale_workflow_path)
            upscale_map = resolve_nodes(
                upscale_wf, explicit_map=self.config.workflow.upscale_node_map
            )

        self.tuner.restore_state(summary.used_seeds, summary.added_negative_count)
        for rec in summary.rounds:
            self.tuner.register_seed(rec.params.seed)

        if summary.next_params is None:
            if summary.rounds:
                last = summary.rounds[-1]
                if last.adjustment_to_next is not None:
                    summary.next_params = last.adjustment_to_next.next_params
                else:
                    summary.next_params = last.params
            else:
                summary.next_params = extract_params(workflow, node_map)

        logger.info(
            "Resuming run_id=%s from round %d/%d (previous state=%s)",
            summary.run_id,
            len(summary.rounds) + 1,
            summary.max_rounds,
            summary.final_state.value,
        )
        return self._execute_from_summary(
            summary=summary,
            workflow=workflow,
            node_map=node_map,
            upscale_workflow=upscale_wf,
            upscale_node_map=upscale_map,
            on_progress=on_progress,
            on_round_complete=on_round_complete,
        )

    def _execute_from_summary(
        self,
        summary: LoopSummary,
        workflow: dict[str, Any],
        node_map: ResolvedNodeMap,
        upscale_workflow: dict[str, Any] | None = None,
        upscale_node_map: ResolvedNodeMap | None = None,
        on_progress: Callable[[int, int], None] | None = None,
        on_round_complete: Callable[[RoundRecord], None] | None = None,
    ) -> LoopSummary:
        run_dir = summary.output_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        preset = self.config.get_preset(summary.preset)

        already_passed = any(
            r.inspection is not None and r.inspection.passed for r in summary.rounds
        )
        current_params = summary.next_params or extract_params(workflow, node_map)
        self.tuner.register_seed(current_params.seed)

        try:
            # Stage 1: Draft generation + VLM inspection + bounded tuning
            if not already_passed:
                start_round = len(summary.rounds) + 1
                for round_idx in range(start_round, summary.max_rounds + 1):
                    logger.info(
                        "=== [Draft] Round %d/%d | seed=%d cfg=%.2f steps=%d lora=%s ===",
                        round_idx,
                        summary.max_rounds,
                        current_params.seed,
                        current_params.cfg,
                        current_params.steps,
                        current_params.lora_strength,
                    )

                    self.state = LoopState.GENERATING
                    patched_wf = patch_workflow(
                        workflow=workflow,
                        node_map=node_map,
                        params=current_params,
                        filename_prefix=f"pixloop_{summary.run_id}_r{round_idx:02d}",
                    )
                    image_path = run_dir / f"round_{round_idx:02d}.png"
                    gen_out = self.comfy_client.generate(
                        workflow=patched_wf,
                        dest_path=image_path,
                        on_progress=on_progress,
                    )

                    self.state = LoopState.INSPECTING
                    inspect_start = time.monotonic()
                    inspection = self.vlm_inspector.inspect(
                        image_path=gen_out.image_path,
                        preset=preset,
                        pass_score=summary.pass_score,
                        params=current_params,
                        reference_image_path=summary.reference_image,
                        min_reference_similarity=summary.min_reference_similarity,
                    )
                    inspect_elapsed = time.monotonic() - inspect_start

                    logger.info(
                        "Round %d inspection: score=%.2f ref_sim=%s passed=%s defects=%d (%.2fs)",
                        round_idx,
                        inspection.overall_score,
                        inspection.reference_similarity,
                        inspection.passed,
                        len(inspection.defects),
                        inspect_elapsed,
                    )

                    record = RoundRecord(
                        round_index=round_idx,
                        stage="draft",
                        image_path=gen_out.image_path,
                        prompt_id=gen_out.prompt_id,
                        params=current_params,
                        inspection=inspection,
                        generation_seconds=gen_out.elapsed_seconds,
                        inspection_seconds=inspect_elapsed,
                    )
                    summary.rounds.append(record)
                    self._update_best_round(summary)

                    if inspection.passed:
                        already_passed = True
                        self.state = LoopState.PASSED
                        summary.final_state = LoopState.PASSED
                        summary.next_params = current_params
                        summary.used_seeds = self.tuner.used_seeds
                        summary.added_negative_count = self.tuner.added_negative_count
                        self._write_metadata(summary, run_dir)
                        if on_round_complete:
                            on_round_complete(record)
                        break

                    if round_idx < summary.max_rounds:
                        self.state = LoopState.ADJUSTING
                        decision = self.tuner.compute_next(current_params, inspection)
                        record.adjustment_to_next = decision
                        current_params = decision.next_params
                        summary.next_params = current_params
                        logger.info("Next round adjustments: %s", "; ".join(decision.applied_changes))
                    else:
                        self.state = LoopState.MAX_ROUNDS_REACHED
                        summary.final_state = LoopState.MAX_ROUNDS_REACHED

                    summary.used_seeds = self.tuner.used_seeds
                    summary.added_negative_count = self.tuner.added_negative_count
                    self._write_metadata(summary, run_dir)
                    if on_round_complete:
                        on_round_complete(record)

            # Stage 2: Optional HiRes Upscale / Refine
            should_upscale = (
                summary.upscale_enabled
                and upscale_workflow is not None
                and upscale_node_map is not None
                and summary.upscaled_round is None
                and summary.best_round is not None
                and (already_passed or self.config.workflow.upscale_on_best_if_not_passed)
            )
            if should_upscale:
                assert upscale_workflow is not None and upscale_node_map is not None
                source_round = summary.best_round
                assert source_round is not None

                self.state = LoopState.UPSCALING
                logger.info(
                    "=== [Upscale] Stage 2 from Round #%d (%s) ===",
                    source_round.round_index,
                    source_round.image_path.name,
                )
                uploaded_name = self.comfy_client.upload_image(source_round.image_path)
                upscale_params = extract_params(upscale_workflow, upscale_node_map).model_copy(
                    update={
                        "seed": source_round.params.seed,
                        "positive_prompt": source_round.params.positive_prompt,
                        "negative_prompt": source_round.params.negative_prompt,
                    }
                )
                patched_upscale = patch_workflow(
                    workflow=upscale_workflow,
                    node_map=upscale_node_map,
                    params=upscale_params,
                    filename_prefix=f"pixloop_{summary.run_id}_upscaled",
                    input_image_name=uploaded_name,
                )
                upscale_dest = run_dir / "upscaled.png"
                up_out = self.comfy_client.generate(
                    workflow=patched_upscale,
                    dest_path=upscale_dest,
                    on_progress=on_progress,
                )

                up_inspection: InspectionResult | None = None
                up_inspect_elapsed = 0.0
                if self.config.workflow.inspect_upscaled:
                    inspect_start = time.monotonic()
                    up_inspection = self.vlm_inspector.inspect(
                        image_path=up_out.image_path,
                        preset=preset,
                        pass_score=summary.pass_score,
                        params=upscale_params,
                        reference_image_path=summary.reference_image,
                        min_reference_similarity=summary.min_reference_similarity,
                    )
                    up_inspect_elapsed = time.monotonic() - inspect_start

                summary.upscaled_round = RoundRecord(
                    round_index=source_round.round_index,
                    stage="upscale",
                    image_path=up_out.image_path,
                    prompt_id=up_out.prompt_id,
                    params=upscale_params,
                    inspection=up_inspection,
                    generation_seconds=up_out.elapsed_seconds,
                    inspection_seconds=up_inspect_elapsed,
                )
                summary.final_state = LoopState.PASSED if already_passed else LoopState.MAX_ROUNDS_REACHED
                self.state = summary.final_state
                self._write_metadata(summary, run_dir)
                if on_round_complete:
                    on_round_complete(summary.upscaled_round)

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
        scored = [r for r in summary.rounds if r.inspection is not None]
        if not scored:
            summary.best_round_index = None
            return
        best = max(
            scored,
            key=lambda r: (
                1 if (r.inspection and r.inspection.passed) else 0,
                r.inspection.overall_score if r.inspection else 0.0,
                r.inspection.reference_similarity or 0.0 if r.inspection else 0.0,
                r.round_index,
            ),
        )
        summary.best_round_index = best.round_index

    @staticmethod
    def _write_metadata(summary: LoopSummary, run_dir: Path) -> None:
        meta_path = run_dir / "run_summary.json"
        meta_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
