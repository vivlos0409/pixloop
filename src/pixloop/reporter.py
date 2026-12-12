"""Self-contained HTML comparison report generators for single-run and batch Top-K."""

from __future__ import annotations

import base64
import html
from pathlib import Path

from pixloop.models import BatchCandidate, BatchSummary, LoopState, LoopSummary, RoundRecord


def _escape(text: object) -> str:
    return html.escape(str(text), quote=True)


def _image_src(image_path: Path, report_dir: Path, embed: bool) -> str:
    if embed and image_path.exists():
        suffix = image_path.suffix.lower().lstrip(".") or "png"
        mime = "jpeg" if suffix in ("jpg", "jpeg") else suffix
        b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        return f"data:image/{mime};base64,{b64}"
    try:
        rel = image_path.relative_to(report_dir)
        return rel.as_posix()
    except ValueError:
        return image_path.as_posix()


def _status_badge_class(state: LoopState) -> str:
    if state == LoopState.PASSED:
        return "badge-pass"
    if state == LoopState.MAX_ROUNDS_REACHED:
        return "badge-warn"
    return "badge-fail"


def _render_dimension_bars(scores: dict[str, float]) -> str:
    if not scores:
        return '<p class="muted">无分项评分</p>'
    rows: list[str] = []
    for dim, score in scores.items():
        pct = max(0.0, min(100.0, score * 10.0))
        rows.append(
            '<div class="dim-row">'
            f'<span class="dim-name">{_escape(dim)}</span>'
            '<div class="dim-bar-track">'
            f'<div class="dim-bar-fill" style="width:{pct:.1f}%"></div>'
            "</div>"
            f'<span class="dim-val">{score:.1f}</span>'
            "</div>"
        )
    return "\n".join(rows)


def _render_defects(defects: list) -> str:
    if not defects:
        return '<p class="muted">未检测到明显缺陷</p>'
    items: list[str] = []
    for defect in defects:
        sev = _escape(defect.severity)
        items.append(
            f'<li class="defect-item sev-{sev}">'
            f'<span class="sev-tag sev-{sev}">{sev.upper()}</span> '
            f'<strong>{_escape(defect.category)}</strong>: {_escape(defect.description)}'
            "</li>"
        )
    return f'<ul class="defect-list">{"".join(items)}</ul>'


def _render_adjustment(record: RoundRecord) -> str:
    adj = record.adjustment_to_next
    if adj is None:
        return ""
    changes_html = "".join(f"<li>{_escape(c)}</li>" for c in adj.applied_changes)
    clamped_html = ""
    if adj.clamped_notes:
        notes = "".join(f"<li>{_escape(n)}</li>" for n in adj.clamped_notes)
        clamped_html = f'<div class="clamped-box"><strong>边界保护:</strong><ul>{notes}</ul></div>'
    reason_html = f"<p><strong>调参理由:</strong> {_escape(adj.reason)}</p>" if adj.reason else ""
    return (
        '<div class="section adj-box">'
        "<h4>下一轮调参决策</h4>"
        f"{reason_html}"
        f'<ul class="change-list">{changes_html}</ul>'
        f"{clamped_html}"
        "</div>"
    )


def _render_round_card(
    record: RoundRecord,
    is_best: bool,
    report_dir: Path,
    embed_images: bool,
) -> str:
    img_src = _image_src(record.image_path, report_dir, embed_images)
    insp = record.inspection
    if insp is not None:
        pass_cls = "badge-pass" if insp.passed else "badge-fail"
        pass_label = "PASS" if insp.passed else "RETRY"
        score_text = f"{pass_label} · {insp.overall_score:.1f}/10"
        ref_badge = (
            f'<span class="badge badge-ref">REF {insp.reference_similarity:.1f}/10</span>'
            if insp.reference_similarity is not None
            else ""
        )
    else:
        pass_cls = "badge-warn"
        score_text = "NO INSPECT"
        ref_badge = ""

    best_badge = '<span class="badge badge-best">BEST</span>' if is_best else ""
    stage_badge = (
        '<span class="badge badge-upscale">STAGE 2 · UPSCALE</span>'
        if record.stage == "upscale"
        else ""
    )
    card_cls = "round-card is-best" if (is_best or record.stage == "upscale") else "round-card"
    title = (
        f"Stage 2 · Upscaled (from Round #{record.round_index})"
        if record.stage == "upscale"
        else f"Round #{record.round_index}"
    )

    lora_box = (
        f'<div><span class="k">LoRA</span><span class="v">{record.params.lora_strength}</span></div>'
        if record.params.lora_strength is not None
        else ""
    )

    dim_html = _render_dimension_bars(insp.dimension_scores) if insp else '<p class="muted">未执行质检</p>'
    summary_text = insp.summary if insp else "阶段二放大图（已跳过终检）"
    defects_html = _render_defects(insp.defects) if insp else '<p class="muted">-</p>'

    return f"""
    <article class="{card_cls}">
      <header class="card-header">
        <div>
          <h3>{_escape(title)}</h3>
          <span class="muted">Prompt ID: {_escape(record.prompt_id[:12])} · 生图 {record.generation_seconds:.1f}s · 质检 {record.inspection_seconds:.1f}s</span>
        </div>
        <div class="badges">
          {stage_badge}
          {best_badge}
          {ref_badge}
          <span class="badge {pass_cls}">{_escape(score_text)}</span>
        </div>
      </header>

      <div class="img-wrap">
        <img src="{_escape(img_src)}" alt="{_escape(title)}" loading="lazy" onclick="openLightbox(this.src)" />
      </div>

      <div class="section">
        <h4>核心参数</h4>
        <div class="param-grid">
          <div><span class="k">Seed</span><span class="v">{record.params.seed}</span></div>
          <div><span class="k">CFG</span><span class="v">{record.params.cfg}</span></div>
          <div><span class="k">Steps</span><span class="v">{record.params.steps}</span></div>
          {lora_box}
        </div>
        <details class="prompt-details">
          <summary>查看 Positive / Negative Prompt</summary>
          <p><strong>Positive:</strong> {_escape(record.params.positive_prompt)}</p>
          <p><strong>Negative:</strong> {_escape(record.params.negative_prompt)}</p>
        </details>
      </div>

      <div class="section">
        <h4>分项评分</h4>
        {dim_html}
      </div>

      <div class="section">
        <h4>VLM 评语</h4>
        <p>{_escape(summary_text or "无评语")}</p>
      </div>

      <div class="section">
        <h4>缺陷清单</h4>
        {defects_html}
      </div>

      {_render_adjustment(record)}
    </article>
    """


_BASE_CSS = """
    :root {
      --bg: #0f1117;
      --surface: #171b24;
      --surface-2: #1f2533;
      --border: #2c3548;
      --text: #e6ebf5;
      --muted: #98a4bc;
      --accent: #6ea8fe;
      --pass: #2ecc71;
      --warn: #f39c12;
      --fail: #e74c3c;
      --best: #a78bfa;
      --upscale: #38bdf8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 24px;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
      line-height: 1.5;
    }
    .container { max-width: 1480px; margin: 0 auto; }
    .hero {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px 24px;
      margin-bottom: 24px;
    }
    .hero-top {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
    }
    .hero h1 { margin: 0; font-size: 1.4rem; }
    .meta-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 12px;
      margin-top: 16px;
    }
    .meta-box {
      background: var(--surface-2);
      border-radius: 8px;
      padding: 10px 14px;
    }
    .meta-box .k { display: block; font-size: 0.78rem; color: var(--muted); }
    .meta-box .v { font-weight: 600; font-size: 0.96rem; }
    .badges { display: flex; flex-wrap: wrap; gap: 6px; justify-content: flex-end; }
    .badge {
      display: inline-block;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 0.76rem;
      font-weight: 700;
      letter-spacing: 0.03em;
    }
    .badge-pass { background: rgba(46, 204, 113, 0.18); color: var(--pass); border: 1px solid var(--pass); }
    .badge-warn { background: rgba(243, 156, 18, 0.18); color: var(--warn); border: 1px solid var(--warn); }
    .badge-fail { background: rgba(231, 76, 60, 0.18); color: var(--fail); border: 1px solid var(--fail); }
    .badge-best { background: rgba(167, 139, 250, 0.2); color: var(--best); border: 1px solid var(--best); }
    .badge-ref { background: rgba(110, 168, 254, 0.18); color: var(--accent); border: 1px solid var(--accent); }
    .badge-upscale { background: rgba(56, 189, 248, 0.18); color: var(--upscale); border: 1px solid var(--upscale); }
    .error-banner {
      background: rgba(231, 76, 60, 0.15);
      border: 1px solid var(--fail);
      color: #ffb3ab;
      padding: 12px 16px;
      border-radius: 8px;
      margin-bottom: 20px;
    }
    .ref-panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px 18px;
      margin-bottom: 22px;
      display: flex;
      align-items: center;
      gap: 16px;
      flex-wrap: wrap;
    }
    .ref-panel img {
      width: 110px;
      height: 110px;
      object-fit: cover;
      border-radius: 8px;
      border: 1px solid var(--border);
      cursor: zoom-in;
    }
    .section-title {
      margin: 24px 0 12px 0;
      font-size: 1.08rem;
      color: var(--accent);
    }
    .rounds-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));
      gap: 20px;
    }
    .round-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .round-card.is-best {
      border-color: var(--best);
      box-shadow: 0 0 0 1px rgba(167, 139, 250, 0.35);
    }
    .card-header {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 10px;
    }
    .card-header h3 { margin: 0; font-size: 1.08rem; }
    .muted { color: var(--muted); font-size: 0.84rem; }
    .img-wrap {
      background: #0a0c10;
      border-radius: 8px;
      overflow: hidden;
      text-align: center;
      border: 1px solid var(--border);
    }
    .img-wrap img {
      width: 100%;
      max-height: 460px;
      object-fit: contain;
      cursor: zoom-in;
      display: block;
    }
    .section h4 {
      margin: 0 0 8px 0;
      font-size: 0.86rem;
      color: var(--accent);
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .param-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(85px, 1fr));
      gap: 8px;
    }
    .param-grid > div {
      background: var(--surface-2);
      border-radius: 6px;
      padding: 6px 10px;
    }
    .param-grid .k { display: block; font-size: 0.72rem; color: var(--muted); }
    .param-grid .v { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.9rem; }
    .prompt-details { margin-top: 8px; font-size: 0.84rem; color: var(--muted); }
    .prompt-details summary { cursor: pointer; color: var(--text); }
    .dim-row {
      display: grid;
      grid-template-columns: 120px 1fr 36px;
      align-items: center;
      gap: 8px;
      margin-bottom: 6px;
      font-size: 0.84rem;
    }
    .dim-bar-track {
      height: 8px;
      background: var(--surface-2);
      border-radius: 999px;
      overflow: hidden;
    }
    .dim-bar-fill {
      height: 100%;
      background: linear-gradient(90deg, #4f8cff, #6ee7b7);
    }
    .dim-val { text-align: right; font-family: ui-monospace, monospace; }
    .defect-list, .change-list { margin: 0; padding-left: 18px; font-size: 0.86rem; }
    .defect-item { margin-bottom: 6px; }
    .sev-tag {
      display: inline-block;
      padding: 1px 6px;
      border-radius: 4px;
      font-size: 0.7rem;
      font-weight: 700;
    }
    .sev-tag.sev-high { background: rgba(231, 76, 60, 0.2); color: var(--fail); }
    .sev-tag.sev-medium { background: rgba(243, 156, 18, 0.2); color: var(--warn); }
    .sev-tag.sev-low { background: rgba(110, 168, 254, 0.2); color: var(--accent); }
    .adj-box {
      background: var(--surface-2);
      border-radius: 8px;
      padding: 10px 12px;
    }
    .clamped-box {
      margin-top: 8px;
      font-size: 0.8rem;
      color: var(--warn);
    }
    .lightbox {
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(0, 0, 0, 0.88);
      z-index: 999;
      align-items: center;
      justify-content: center;
      padding: 24px;
      cursor: zoom-out;
    }
    .lightbox.open { display: flex; }
    .lightbox img { max-width: 95vw; max-height: 95vh; border-radius: 8px; }
"""

_LIGHTBOX_HTML = """
  <div id="lightbox" class="lightbox" onclick="closeLightbox()">
    <img id="lightbox-img" src="" alt="Preview" />
  </div>
  <script>
    function openLightbox(src) {
      document.getElementById('lightbox-img').src = src;
      document.getElementById('lightbox').classList.add('open');
    }
    function closeLightbox() {
      document.getElementById('lightbox').classList.remove('open');
    }
    document.addEventListener('keydown', function(e) {
      if (e.key === 'Escape') closeLightbox();
    });
  </script>
"""


def _render_reference_panel(ref_path: Path | None, report_dir: Path, embed_images: bool) -> str:
    if ref_path is None:
        return ""
    ref_src = _image_src(ref_path, report_dir, embed_images)
    return (
        '<section class="ref-panel">'
        f'<img src="{_escape(ref_src)}" alt="Reference" onclick="openLightbox(this.src)" />'
        "<div>"
        "<strong>参考图一致性基准</strong>"
        f'<p class="muted" style="margin:4px 0 0 0">{_escape(ref_path)}</p>'
        "</div>"
        "</section>"
    )


def generate_html_report(
    summary: LoopSummary,
    output_path: Path,
    embed_images: bool = False,
) -> Path:
    """Render a self-contained HTML comparison report for a pixloop run."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_dir = output_path.parent

    best = summary.best_round
    best_info = (
        f"Round #{best.round_index} ({best.inspection.overall_score:.1f}/10)"
        if best is not None and best.inspection is not None
        else "N/A"
    )
    total_seconds = 0.0
    if summary.finished_at is not None:
        total_seconds = max(0.0, (summary.finished_at - summary.started_at).total_seconds())

    draft_cards_html = "\n".join(
        _render_round_card(
            record=r,
            is_best=(r.round_index == summary.best_round_index),
            report_dir=report_dir,
            embed_images=embed_images,
        )
        for r in summary.rounds
    )

    upscale_section = ""
    if summary.upscaled_round is not None:
        upscale_card = _render_round_card(
            record=summary.upscaled_round,
            is_best=True,
            report_dir=report_dir,
            embed_images=embed_images,
        )
        upscale_section = (
            '<h2 class="section-title">阶段二 · 高清放大 / 细节修复成果</h2>'
            f'<section class="rounds-grid">{upscale_card}</section>'
        )

    error_banner = ""
    if summary.error_message:
        error_banner = (
            f'<div class="error-banner"><strong>运行异常:</strong> {_escape(summary.error_message)}</div>'
        )

    ref_panel = _render_reference_panel(summary.reference_image, report_dir, embed_images)
    token_usage = summary.total_token_usage
    token_str = (
        f"{token_usage.total_tokens:,} (in {token_usage.prompt_tokens:,} / out {token_usage.completion_tokens:,})"
        if token_usage.total_tokens > 0
        else "-"
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>pixloop Report - {_escape(summary.run_id)}</title>
  <style>{_BASE_CSS}</style>
</head>
<body>
  <div class="container">
    <section class="hero">
      <div class="hero-top">
        <h1>pixloop 视觉质检对比报告 · {_escape(summary.run_id)}</h1>
        <span class="badge {_status_badge_class(summary.final_state)}">{_escape(summary.final_state.value.upper())}</span>
      </div>
      <div class="meta-grid">
        <div class="meta-box"><span class="k">最佳轮次</span><span class="v">{_escape(best_info)}</span></div>
        <div class="meta-box"><span class="k">执行轮数</span><span class="v">{len(summary.rounds)} / {summary.max_rounds}</span></div>
        <div class="meta-box"><span class="k">达标阈值</span><span class="v">{summary.pass_score:.1f} / 10</span></div>
        <div class="meta-box"><span class="k">两阶段放大</span><span class="v">{"已启用" if summary.upscale_enabled else "关闭"}</span></div>
        <div class="meta-box"><span class="k">VLM 模型</span><span class="v">{_escape(summary.vlm_model)}</span></div>
        <div class="meta-box"><span class="k">VLM Token</span><span class="v">{_escape(token_str)}</span></div>
        <div class="meta-box"><span class="k">质检预设</span><span class="v">{_escape(summary.preset)}</span></div>
        <div class="meta-box"><span class="k">总耗时</span><span class="v">{total_seconds:.1f}s</span></div>
      </div>
    </section>

    {error_banner}
    {ref_panel}
    {upscale_section}

    <h2 class="section-title">阶段一 · 抽卡与自动调参轨迹</h2>
    <section class="rounds-grid">
      {draft_cards_html}
    </section>
  </div>
  {_LIGHTBOX_HTML}
</body>
</html>
"""
    output_path.write_text(html_doc, encoding="utf-8")
    return output_path


def _render_batch_candidate_card(
    cand: BatchCandidate,
    report_dir: Path,
    embed_images: bool,
) -> str:
    display_path = cand.upscaled_image_path or cand.image_path
    img_src = _image_src(display_path, report_dir, embed_images)
    insp = cand.inspection
    pass_cls = "badge-pass" if insp.passed else "badge-warn"
    top_badge = (
        f'<span class="badge badge-best">TOP #{cand.rank}</span>'
        if cand.selected_top_k and cand.rank is not None
        else f'<span class="badge">RANK #{cand.rank or "-"}</span>'
    )
    up_badge = '<span class="badge badge-upscale">UPSCALED</span>' if cand.upscaled_image_path else ""
    ref_badge = (
        f'<span class="badge badge-ref">REF {insp.reference_similarity:.1f}/10</span>'
        if insp.reference_similarity is not None
        else ""
    )
    card_cls = "round-card is-best" if cand.selected_top_k else "round-card"

    return f"""
    <article class="{card_cls}">
      <header class="card-header">
        <div>
          <h3>Candidate #{cand.candidate_index}</h3>
          <span class="muted">Seed: {cand.params.seed} · 生图 {cand.generation_seconds:.1f}s · 质检 {cand.inspection_seconds:.1f}s</span>
        </div>
        <div class="badges">
          {top_badge}
          {up_badge}
          {ref_badge}
          <span class="badge {pass_cls}">{insp.overall_score:.1f}/10</span>
        </div>
      </header>
      <div class="img-wrap">
        <img src="{_escape(img_src)}" alt="Candidate {cand.candidate_index}" loading="lazy" onclick="openLightbox(this.src)" />
      </div>
      <div class="section">
        <h4>分项评分</h4>
        {_render_dimension_bars(insp.dimension_scores)}
      </div>
      <div class="section">
        <h4>VLM 评语</h4>
        <p>{_escape(insp.summary or "无评语")}</p>
      </div>
      <div class="section">
        <h4>缺陷清单</h4>
        {_render_defects(insp.defects)}
      </div>
    </article>
    """


def generate_batch_html_report(
    summary: BatchSummary,
    output_path: Path,
    embed_images: bool = False,
) -> Path:
    """Render a self-contained HTML comparison report for a batch Top-K selection run."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_dir = output_path.parent

    total_seconds = 0.0
    if summary.finished_at is not None:
        total_seconds = max(0.0, (summary.finished_at - summary.started_at).total_seconds())

    ordered = sorted(summary.candidates, key=lambda c: c.rank or 9999)
    top_cards = "\n".join(
        _render_batch_candidate_card(c, report_dir, embed_images)
        for c in ordered
        if c.selected_top_k
    )
    other_cards = "\n".join(
        _render_batch_candidate_card(c, report_dir, embed_images)
        for c in ordered
        if not c.selected_top_k
    )
    ref_panel = _render_reference_panel(summary.reference_image, report_dir, embed_images)
    token_usage = summary.total_token_usage
    token_str = (
        f"{token_usage.total_tokens:,} (in {token_usage.prompt_tokens:,} / out {token_usage.completion_tokens:,})"
        if token_usage.total_tokens > 0
        else "-"
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>pixloop Batch Top-K Report - {_escape(summary.batch_id)}</title>
  <style>{_BASE_CSS}</style>
</head>
<body>
  <div class="container">
    <section class="hero">
      <div class="hero-top">
        <h1>pixloop 批量抽卡 Top-{summary.top_k} 精选报告 · {_escape(summary.batch_id)}</h1>
        <span class="badge badge-pass">COMPLETED</span>
      </div>
      <div class="meta-grid">
        <div class="meta-box"><span class="k">抽卡总数</span><span class="v">{len(summary.candidates)} / {summary.total_requested}</span></div>
        <div class="meta-box"><span class="k">精选 Top-K</span><span class="v">{summary.top_k}</span></div>
        <div class="meta-box"><span class="k">失败数</span><span class="v">{summary.failed_count}</span></div>
        <div class="meta-box"><span class="k">VLM 模型</span><span class="v">{_escape(summary.vlm_model)}</span></div>
        <div class="meta-box"><span class="k">VLM Token</span><span class="v">{_escape(token_str)}</span></div>
        <div class="meta-box"><span class="k">质检预设</span><span class="v">{_escape(summary.preset)}</span></div>
        <div class="meta-box"><span class="k">总耗时</span><span class="v">{total_seconds:.1f}s</span></div>
      </div>
    </section>

    {ref_panel}

    <h2 class="section-title">Top-{summary.top_k} 自动精选</h2>
    <section class="rounds-grid">
      {top_cards}
    </section>

    <h2 class="section-title">其余候选图</h2>
    <section class="rounds-grid">
      {other_cards}
    </section>
  </div>
  {_LIGHTBOX_HTML}
</body>
</html>
"""
    output_path.write_text(html_doc, encoding="utf-8")
    return output_path
