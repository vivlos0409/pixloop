"""Batch draw + Top-K automated selection engine."""

from __future__ import annotations

import logging
import random
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from pixloop.config import PixloopConfig
from pixloop.controller import ImageGeneratorProtocol, InspectorProtocol
from pixloop.models import BatchCandidate, BatchSummary, GenerationParams
from pixloop.reporter import generate_batch_html_report
from pixloop.workflow_patcher import ResolvedNodeMap, extract_params, patch_workflow

logger = logging.getLogger(__name__)


class BatchRunner:
    """Draws N candidate images across distinct seeds, scores with VLM, and selects Top-K."""

    def __init__(
        self,
        config: PixloopConfig,
        comfy_client: ImageGeneratorProtocol,
        vlm_inspector: InspectorProtocol,
        rng: random.Random | None = None,
    ) -> None:
        self.config = config
        self.comfy_client = comfy_client
        self.vlm_inspector = vlm_inspector
        self._rng = rng or random.SystemRandom()

    def run(
        self,
        workflow: dict[str, Any],
        node_map: ResolvedNodeMap,
        base_params: GenerationParams,
        workflow_path: Path,
        count: int,
        top_k: int,
        batch_id: str | None = None,
        reference_image: Path | None = None,
        upscale_workflow: dict[str, Any] | None = None,
        upscale_node_map: ResolvedNodeMap | None = None,
        upscale_workflow_path: Path | None = None,
        on_candidate_done: Callable[[int, int, BatchCandidate | None], None] | None = None,
    ) -> BatchSummary:
        resolved_batch_id = batch_id or datetime.now().strftime("batch_%Y%m%d_%H%M%S")
        batch_dir = Path(self.config.loop.output_dir) / resolved_batch_id
        cand_dir = batch_dir / "candidates"
        top_k_dir = batch_dir / "top_k"
        cand_dir.mkdir(parents=True, exist_ok=True)
        top_k_dir.mkdir(parents=True, exist_ok=True)

        preset = self.config.get_preset(self.config.loop.preset)
        pass_score = self.config.loop.pass_score
        min_ref_sim = self.config.loop.min_reference_similarity

        summary = BatchSummary(
            batch_id=resolved_batch_id,
            workflow_path=workflow_path,
            upscale_workflow_path=upscale_workflow_path,
            reference_image=reference_image,
            output_dir=batch_dir,
            top_k_dir=top_k_dir,
            vlm_model=self.config.vlm.model,
            preset=self.config.loop.preset,
            pass_score=pass_score,
            total_requested=count,
            top_k=min(top_k, count),
        )

        used_seeds: set[int] = set()
        for idx in range(1, count + 1):
            if idx == 1:
                seed = base_params.seed
            else:
                seed = self._rng.randint(1, 2**32 - 1)
                while seed in used_seeds:
                    seed = self._rng.randint(1, 2**32 - 1)
            used_seeds.add(seed)

            cand_params = base_params.model_copy(update={"seed": seed})
            logger.info("[Batch %d/%d] Generating seed=%d", idx, count, seed)

            try:
                patched = patch_workflow(
                    workflow=workflow,
                    node_map=node_map,
                    params=cand_params,
                    filename_prefix=f"pixloop_{resolved_batch_id}_c{idx:02d}",
                )
                dest = cand_dir / f"cand_{idx:02d}_seed_{seed}.png"
                gen_out = self.comfy_client.generate(workflow=patched, dest_path=dest)

                t0 = time.monotonic()
                inspection = self.vlm_inspector.inspect(
                    image_path=gen_out.image_path,
                    preset=preset,
                    pass_score=pass_score,
                    params=cand_params,
                    reference_image_path=reference_image,
                    min_reference_similarity=min_ref_sim,
                )
                insp_sec = time.monotonic() - t0

                candidate = BatchCandidate(
                    candidate_index=idx,
                    image_path=gen_out.image_path,
                    prompt_id=gen_out.prompt_id,
                    params=cand_params,
                    inspection=inspection,
                    generation_seconds=gen_out.elapsed_seconds,
                    inspection_seconds=insp_sec,
                )
                summary.candidates.append(candidate)
                if on_candidate_done:
                    on_candidate_done(idx, count, candidate)
            except Exception as exc:
                summary.failed_count += 1
                logger.error("[Batch %d/%d] Candidate failed: %s", idx, count, exc)
                if on_candidate_done:
                    on_candidate_done(idx, count, None)

            self._write_metadata(summary, batch_dir)

        # Rank candidates by (passed, overall_score, reference_similarity)
        ranked = sorted(
            summary.candidates,
            key=lambda c: (
                1 if c.inspection.passed else 0,
                c.inspection.overall_score,
                c.inspection.reference_similarity or 0.0,
            ),
            reverse=True,
        )

        for rank_idx, cand in enumerate(ranked, start=1):
            cand.rank = rank_idx
            if rank_idx <= summary.top_k:
                cand.selected_top_k = True
                score_tag = f"{cand.inspection.overall_score:.1f}".replace(".", "_")
                copy_name = f"rank_{rank_idx:02d}_score_{score_tag}_seed_{cand.params.seed}.png"
                copy_path = top_k_dir / copy_name
                shutil.copy2(cand.image_path, copy_path)
                cand.top_k_copy_path = copy_path

                # Optional Stage 2 upscale for Top-K winners
                if upscale_workflow is not None and upscale_node_map is not None:
                    try:
                        uploaded_name = self.comfy_client.upload_image(cand.image_path)
                        up_params = extract_params(upscale_workflow, upscale_node_map).model_copy(
                            update={
                                "seed": cand.params.seed,
                                "positive_prompt": cand.params.positive_prompt,
                                "negative_prompt": cand.params.negative_prompt,
                            }
                        )
                        patched_up = patch_workflow(
                            workflow=upscale_workflow,
                            node_map=upscale_node_map,
                            params=up_params,
                            filename_prefix=f"pixloop_{resolved_batch_id}_top{rank_idx:02d}_up",
                            input_image_name=uploaded_name,
                        )
                        up_dest = top_k_dir / f"rank_{rank_idx:02d}_upscaled.png"
                        up_out = self.comfy_client.generate(workflow=patched_up, dest_path=up_dest)
                        cand.upscaled_image_path = up_out.image_path
                    except Exception as exc:
                        logger.error("Upscale failed for Top #%d: %s", rank_idx, exc)

        summary.finished_at = datetime.now()
        report_path = batch_dir / "batch_report.html"
        generate_batch_html_report(
            summary=summary,
            output_path=report_path,
            embed_images=self.config.loop.embed_images_in_report,
        )
        summary.report_path = report_path
        self._write_metadata(summary, batch_dir)
        return summary

    @staticmethod
    def _write_metadata(summary: BatchSummary, batch_dir: Path) -> None:
        meta_path = batch_dir / "batch_summary.json"
        meta_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
