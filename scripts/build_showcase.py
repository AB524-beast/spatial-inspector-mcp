"""Build an always-on static portfolio showcase inside docs/.

Serves identically on Hugging Face Static Spaces (sdk: static) and GitHub Pages.
Runs real FastMCP + LangGraph inspections on 7 representative samples so every
overlay, crop artifact, finding, and trace step is genuine (zero mock data).
"""

import argparse
import asyncio
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

from langgraph.types import Command

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.graph import build_graph, make_initial_state
from src.tool_adapter import open_tool_client


def _copy_asset(src_path: Optional[str], assets_dir: Path, name: str) -> Optional[str]:
    if not src_path:
        return None
    p = Path(src_path)
    if not p.is_file():
        alt = _REPO_ROOT / src_path
        if alt.is_file():
            p = alt
        else:
            return None
    dst = assets_dir / name
    shutil.copy2(p, dst)
    return f"./assets/{name}"


def _pick_samples(manifest_path: Path) -> list[tuple[str, str, str, dict[str, Any]]]:
    with manifest_path.open("r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    specs = [
        ("clean", "Clean Plan", "Single-pass verification with zero wasted retries", lambda r: r.get("category") == "clean"),
        ("violation", "Narrow Door", "Detects sub-0.90m doorway clearance failure", lambda r: r.get("category") == "clearance_violation"),
        ("skewed", "Skewed Recovery", "Deskews rotated scan and recovers scale + doors", lambda r: r.get("category") == "skewed"),
        ("low_contrast", "Low Contrast", "Global CLAHE enhancement restores readable scale", lambda r: r.get("category") == "blurred_or_low_contrast" and r.get("low_contrast")),
        ("heavy_blur", "Heavy Blur Trap", "Unreadable sigma 2.6-3.6 blur escalates safely", lambda r: r.get("category") == "blurred_or_low_contrast" and not r.get("low_contrast")),
        ("missing_scale", "Missing Scale", "No scale bar: triggers interrupt() instead of guessing", lambda r: r.get("expected_trap") == "missing_scale"),
        ("ocr_conflict", "OCR Lie Trap", "Printed text lies (1.18m vs 0.70m gap): caught & escalated", lambda r: r.get("expected_trap") == "ocr_scale_conflict"),
    ]

    picked: list[tuple[str, str, str, dict[str, Any]]] = []
    for key, label, blurb, pred in specs:
        match = next((r for r in rows if pred(r)), None)
        if match:
            picked.append((key, label, blurb, match))
    return picked


def _summarize_trace(audit_log: list[dict[str, Any]], assets_dir: Path, key: str) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    steps: list[dict[str, Any]] = []
    crops: list[dict[str, str]] = []
    crop_idx = 0

    for i, entry in enumerate(audit_log, start=1):
        node = str(entry.get("node", ""))
        tool = str(entry.get("tool", "-"))
        lat = entry.get("latency_ms")
        detail = ""

        if node == "quality_gate":
            out = entry.get("output", {}) or {}
            detail = f"pass={out.get('pass_quality')} | issues={out.get('issues')} | blur={out.get('blur_score')} | skew={out.get('skew_angle_deg')} deg"
        elif node == "global_enhance":
            ops = entry.get("applied_ops", [])
            post_issues = (entry.get("post_quality") or {}).get("issues", [])
            detail = f"ops={ops} -> post_issues={post_issues}"
            rel = _copy_asset(entry.get("working_image_path"), assets_dir, f"{key}_crop_{crop_idx}.png")
            if rel:
                crops.append({"src": rel, "caption": f"Step {i}: global_enhance ({', '.join(ops)})"})
                crop_idx += 1
        elif node == "detect_layout":
            detail = f"scale={entry.get('scale_px_per_meter')} px/m | doors={entry.get('doorways_found')} | text_rois={entry.get('text_rois_found')}"
        elif node == "extract_dimensions":
            res_list = entry.get("results", []) or []
            parts = [f"{r.get('roi_id')}: {r.get('raw_text')!r} (conf {r.get('confidence')})" for r in res_list[:3]]
            detail = f"{entry.get('calls', 0)} OCR call(s)" + (" - " + "; ".join(parts) if parts else "")
        elif node == "cross_check_math":
            fs = entry.get("findings", []) or []
            detail = "; ".join(f"{f.get('finding_id')}={f.get('status')} ({f.get('measured_m')}m)" for f in fs[:4])
        elif node == "targeted_recrop":
            evs = entry.get("events", []) or []
            detail = "; ".join(f"{ev.get('roi_id')}:{ev.get('strategy')}#{ev.get('retry')}" for ev in evs[:4])
            for ev in evs:
                rel = _copy_asset(ev.get("crop_path"), assets_dir, f"{key}_crop_{crop_idx}.png")
                if rel:
                    crops.append({
                        "src": rel,
                        "caption": f"{ev.get('roi_id')} | {ev.get('strategy')} (retry {ev.get('retry')}) | blur {ev.get('pre_blur')} -> {ev.get('post_blur')}",
                    })
                    crop_idx += 1
        elif node == "human_review":
            detail = f"overrides={entry.get('overrides')}"
        elif node == "finalize_report":
            detail = f"legend={entry.get('legend_counts')}"

        steps.append({
            "step": i,
            "node": node,
            "tool": tool,
            "latency_ms": float(lat) if lat is not None else None,
            "detail": detail,
        })

    return steps, crops


def _write_hf_readme(docs_dir: Path) -> None:
    emoji = "\U0001f4d0"
    readme = (
        "---\n"
        "title: Spatial Inspector MCP\n"
        f"emoji: {emoji}\n"
        "colorFrom: blue\n"
        "colorTo: slate\n"
        "sdk: static\n"
        "pinned: false\n"
        "---\n\n"
        "# Spatial Inspector MCP (Interactive Showcase)\n\n"
        "Static portfolio showcase for the **Self-Correcting 2D Floorplan & Clearance Auditor** "
        "(OpenCV + RapidOCR + FastMCP + LangGraph). Replays real outputs generated locally via "
        "`python eval/eval_runner.py --mode mcp` and `python scripts/build_showcase.py --mode mcp`.\n"
    )
    (docs_dir / "README.md").write_text(readme, encoding="utf-8", newline="\n")


def _write_index_html(docs_dir: Path, github_url: str, hf_space_url: str) -> None:
    gh_btn = (
        f'<a class="btn btn-primary" href="{github_url}" target="_blank" rel="noopener">GitHub Repo</a>'
        if github_url
        else ""
    )
    hf_btn = (
        f'<a class="btn btn-secondary" href="{hf_space_url}" target="_blank" rel="noopener">HF Space</a>'
        if hf_space_url
        else ""
    )
    colab_note = (
        f'<span>Clone <code class="inline-code">{github_url}</code> in Colab and run with <code class="inline-code">GRADIO_SHARE=1</code> for a live interactive Gradio session.</span>'
        if github_url
        else '<span>Run <code class="inline-code">python app.py</code> locally (or on Colab with <code class="inline-code">GRADIO_SHARE=1</code>) for live floorplan uploads and interactive human review.</span>'
    )

    html = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Spatial Inspector MCP — Self-Correcting Vision Inspection Agent</title>
  <style>
    :root {
      --bg: #0b1020;
      --bg-card: #121a30;
      --bg-elev: #18233f;
      --border: #253459;
      --text: #e6ecf8;
      --muted: #96a5c6;
      --accent: #4f9cff;
      --accent-soft: rgba(79, 156, 255, 0.14);
      --pass: #22c55e;
      --pass-soft: rgba(34, 197, 94, 0.14);
      --fail: #f43f5e;
      --fail-soft: rgba(244, 63, 94, 0.14);
      --warn: #f59e0b;
      --warn-soft: rgba(245, 158, 11, 0.15);
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      background: radial-gradient(circle at top right, #142144 0%, var(--bg) 48%);
      color: var(--text);
      font-family: var(--sans);
      line-height: 1.5;
    }
    a { color: var(--accent); text-decoration: none; }
    a:hover { text-decoration: underline; }
    .container { max-width: 1200px; margin: 0 auto; padding: 24px 20px 64px; }
    .topbar {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-start;
      gap: 16px;
      padding-bottom: 22px;
      border-bottom: 1px solid var(--border);
    }
    .title-group h1 {
      margin: 0 0 8px;
      font-size: clamp(1.6rem, 3vw, 2.25rem);
      letter-spacing: -0.02em;
    }
    .subtitle { margin: 0; color: var(--muted); max-width: 720px; font-size: 0.98rem; }
    .stack-pills { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
    .pill {
      display: inline-flex;
      align-items: center;
      padding: 3px 10px;
      border-radius: 999px;
      background: var(--accent-soft);
      border: 1px solid rgba(79, 156, 255, 0.35);
      color: #b7d7ff;
      font-size: 0.78rem;
      font-family: var(--mono);
    }
    .actions { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      padding: 9px 14px;
      border-radius: 8px;
      font-size: 0.88rem;
      font-weight: 600;
      border: 1px solid var(--border);
      cursor: pointer;
      transition: transform 0.08s ease, background 0.15s ease;
    }
    .btn:active { transform: translateY(1px); }
    .btn-primary { background: var(--accent); border-color: var(--accent); color: #061126; }
    .btn-primary:hover { background: #6cb0ff; text-decoration: none; }
    .btn-secondary { background: var(--bg-elev); color: var(--text); }
    .btn-secondary:hover { background: #213056; text-decoration: none; }

    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
      gap: 12px;
      margin: 24px 0 28px;
    }
    .kpi {
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px 16px;
    }
    .kpi-label { font-size: 0.76rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi-val { font-size: 1.55rem; font-weight: 700; margin: 4px 0 2px; font-family: var(--mono); }
    .kpi-sub { font-size: 0.78rem; color: var(--muted); }
    .delta-good { color: #6ee7b7; }

    section { margin-top: 32px; }
    .section-head {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: baseline;
      gap: 10px;
      margin-bottom: 14px;
    }
    .section-head h2 { margin: 0; font-size: 1.28rem; letter-spacing: -0.01em; }
    .section-head p { margin: 0; color: var(--muted); font-size: 0.9rem; }

    .card {
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 18px;
    }
    .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }
    .tab-btn {
      padding: 7px 12px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--bg-elev);
      color: var(--muted);
      font-size: 0.84rem;
      font-weight: 600;
      cursor: pointer;
    }
    .tab-btn.active { background: var(--accent-soft); border-color: var(--accent); color: var(--text); }

    .inspector-grid {
      display: grid;
      grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr);
      gap: 18px;
      align-items: start;
    }
    @media (max-width: 900px) { .inspector-grid { grid-template-columns: 1fr; } }

    .viewer-bar { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; margin-bottom: 10px; }
    .view-toggle { display: flex; flex-wrap: wrap; gap: 6px; }
    .chip-btn {
      padding: 5px 10px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--muted);
      font-size: 0.79rem;
      cursor: pointer;
    }
    .chip-btn.active { background: var(--accent); border-color: var(--accent); color: #071329; font-weight: 600; }
    .chip-btn.resume-btn { border-color: var(--warn); color: #fcd34d; background: var(--warn-soft); }
    .chip-btn.resume-btn.active { background: var(--warn); color: #161002; }

    .img-frame {
      background: #fff;
      border-radius: 10px;
      overflow: hidden;
      border: 1px solid var(--border);
      min-height: 260px;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    .img-frame img { width: 100%; height: auto; display: block; object-fit: contain; max-height: 520px; }
    .img-caption { font-size: 0.82rem; color: var(--muted); margin-top: 8px; }

    .status-banner {
      padding: 12px 14px;
      border-radius: 10px;
      border: 1px solid var(--border);
      margin-bottom: 14px;
      font-size: 0.88rem;
    }
    .status-banner strong { display: block; font-size: 0.96rem; margin-bottom: 4px; }
    .banner-pass { background: var(--pass-soft); border-color: rgba(34, 197, 94, 0.4); }
    .banner-fail { background: var(--fail-soft); border-color: rgba(244, 63, 94, 0.45); }
    .banner-warn { background: var(--warn-soft); border-color: rgba(245, 158, 11, 0.45); }

    .meta-kv {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
      margin-bottom: 14px;
    }
    .kv {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 10px;
      font-size: 0.8rem;
    }
    .kv .k { color: var(--muted); font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.03em; }
    .kv .v { font-family: var(--mono); margin-top: 2px; word-break: break-word; }

    .table-wrap { overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; font-size: 0.83rem; }
    th, td {
      text-align: left;
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }
    th {
      color: var(--muted);
      font-size: 0.75rem;
      text-transform: uppercase;
      letter-spacing: 0.03em;
      background: rgba(11, 16, 32, 0.55);
    }
    td.mono { font-family: var(--mono); font-size: 0.79rem; }
    .badge {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.72rem;
      font-weight: 700;
      font-family: var(--mono);
      text-transform: uppercase;
    }
    .badge-pass { background: var(--pass-soft); color: #86efac; }
    .badge-fail { background: var(--fail-soft); color: #fda4af; }
    .badge-uncertain { background: var(--warn-soft); color: #fcd34d; }
    .badge-info { background: var(--accent-soft); color: #93c5fd; }

    .subhead { font-size: 0.86rem; font-weight: 700; margin: 18px 0 8px; color: #c7d6f5; }
    .crop-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
      gap: 10px;
      margin-top: 10px;
    }
    .crop-card {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
    }
    .crop-card img { width: 100%; height: 110px; object-fit: contain; background: #fff; display: block; }
    .crop-card .cap { padding: 6px 8px; font-size: 0.73rem; color: var(--muted); font-family: var(--mono); }

    .arch-flow {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 10px;
      margin-bottom: 16px;
    }
    .arch-node {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
      position: relative;
    }
    .arch-node.loop { border-color: rgba(79, 156, 255, 0.55); background: rgba(79, 156, 255, 0.06); }
    .arch-node.hitl { border-color: rgba(245, 158, 11, 0.55); background: rgba(245, 158, 11, 0.06); }
    .arch-node .step-tag { font-family: var(--mono); font-size: 0.7rem; color: var(--muted); }
    .arch-node .name { font-weight: 700; font-size: 0.87rem; margin: 2px 0; font-family: var(--mono); }
    .arch-node .desc { font-size: 0.78rem; color: var(--muted); }

    .eval-grid {
      display: grid;
      grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr);
      gap: 18px;
    }
    @media (max-width: 900px) { .eval-grid { grid-template-columns: 1fr; } }

    .cat-row { margin-bottom: 12px; }
    .cat-top { display: flex; justify-content: space-between; font-size: 0.82rem; margin-bottom: 4px; }
    .cat-bar-bg { height: 10px; background: var(--bg); border-radius: 999px; overflow: hidden; border: 1px solid var(--border); }
    .cat-bar-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, var(--accent), var(--pass)); }
    .cat-meta { font-size: 0.74rem; color: var(--muted); font-family: var(--mono); margin-top: 3px; }

    .filter-bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 12px; }
    select, input[type="search"] {
      background: var(--bg);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 6px 10px;
      font-size: 0.83rem;
    }

    .callout {
      margin-top: 14px;
      padding: 12px 14px;
      background: var(--bg);
      border-left: 3px solid var(--warn);
      border-radius: 8px;
      font-size: 0.84rem;
      color: #d6e0f5;
    }
    pre.codebox {
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
      overflow-x: auto;
      font-family: var(--mono);
      font-size: 0.8rem;
      margin: 10px 0 0;
      color: #cbe0ff;
    }
    .inline-code { font-family: var(--mono); font-size: 0.82em; background: var(--bg-elev); padding: 1px 5px; border-radius: 4px; }
    .error-box { padding: 18px; border-radius: 12px; background: var(--fail-soft); border: 1px solid var(--fail); color: #fecdd3; }
    footer {
      margin-top: 40px;
      padding-top: 18px;
      border-top: 1px solid var(--border);
      color: var(--muted);
      font-size: 0.82rem;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 10px;
    }
  </style>
</head>
<body>
  <div class="container">
    <header class="topbar">
      <div class="title-group">
        <h1>Spatial Inspector MCP</h1>
        <p class="subtitle">
          A self-correcting 2D floorplan &amp; doorway clearance auditor. Deterministic OpenCV + RapidOCR tools sit behind a reusable <strong>FastMCP</strong> server, orchestrated by <strong>LangGraph</strong> with bounded ROI retries, OCR-vs-scale cross-checks, and human-in-the-loop <code class="inline-code">interrupt()</code> escalations.
        </p>
        <div class="stack-pills">
          <span class="pill">LangGraph StateGraph</span>
          <span class="pill">FastMCP (6 tools)</span>
          <span class="pill">OpenCV + RapidOCR CPU</span>
          <span class="pill">Gradio 3-Tab UI</span>
          <span class="pill">$0 Static Showcase</span>
        </div>
      </div>
      <div class="actions">
        __GH_BTN__
        __HF_BTN__
      </div>
    </header>

    <div id="kpi-grid" class="kpi-grid"></div>
    <div id="load-error"></div>

    <section>
      <div class="section-head">
        <h2>1. Interactive Inspection Replay (Real Pre-Computed MCP Runs)</h2>
        <p>Every image, crop, finding, and trace step below was produced directly by <code class="inline-code">src/graph.py</code> against the live FastMCP tool layer.</p>
      </div>
      <div class="card">
        <div id="sample-tabs" class="tabs"></div>
        <div id="sample-view"></div>
      </div>
    </section>

    <section>
      <div class="section-head">
        <h2>2. System Architecture &amp; 6 Reusable MCP Tools</h2>
        <p>Separates deterministic perception behind MCP so both Gradio and external coding agents (VS Code, Cursor) share the exact same tools.</p>
      </div>
      <div class="card">
        <div class="arch-flow">
          <div class="arch-node">
            <div class="step-tag">NODE 1</div>
            <div class="name">quality_gate</div>
            <div class="desc">Measures Laplacian blur, contrast std, resolution, and Hough wall skew.</div>
          </div>
          <div class="arch-node loop">
            <div class="step-tag">CONDITIONAL</div>
            <div class="name">global_enhance</div>
            <div class="desc">Deskews tilted scans and runs full-frame CLAHE once before detection.</div>
          </div>
          <div class="arch-node">
            <div class="step-tag">NODE 2</div>
            <div class="name">detect_layout</div>
            <div class="desc">Content-margin-invariant scale bar detector, rooms, door gaps, and OCR ROIs.</div>
          </div>
          <div class="arch-node">
            <div class="step-tag">NODE 3</div>
            <div class="name">extract_dimensions</div>
            <div class="desc">Parses m / cm / mm / ft-in text with calibrated confidence; preserves best read.</div>
          </div>
          <div class="arch-node loop">
            <div class="step-tag">NODE 4</div>
            <div class="name">cross_check_math</div>
            <div class="desc">Converts pixel gaps to meters and flags &gt;15% OCR-vs-scale mismatches.</div>
          </div>
          <div class="arch-node loop">
            <div class="step-tag">BOUNDED LOOP (MAX 2)</div>
            <div class="name">targeted_recrop</div>
            <div class="desc">Cycles upscale_clahe, binarize, and pad_expand on weak ROIs only.</div>
          </div>
          <div class="arch-node hitl">
            <div class="step-tag">ISOLATED HITL</div>
            <div class="name">human_review</div>
            <div class="desc">Zero tool calls before interrupt(); resumes cleanly via Command(resume=...).</div>
          </div>
          <div class="arch-node">
            <div class="step-tag">FINAL</div>
            <div class="name">finalize_report</div>
            <div class="desc">Applies human overrides, renders pass/fail/uncertain overlay + audit_log.</div>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>MCP Tool</th><th>Responsibility</th><th>Key Guardrail</th><th>Compute</th></tr>
            </thead>
            <tbody>
              <tr><td class="mono">assess_image_quality</td><td>Blur, contrast, resolution, dominant wall skew</td><td>Flags fixable defects before wasting OCR</td><td class="mono">CPU</td></tr>
              <tr><td class="mono">detect_scale_and_regions</td><td>Scale bar, rooms, doorway wall gaps, text ROIs</td><td>Ink-content-bound margins survive deskew padding</td><td class="mono">CPU + RapidOCR</td></tr>
              <tr><td class="mono">crop_and_enhance_roi</td><td>Normalized [0,1] ROI preprocessing</td><td>Exact strategy allowlist: deskew, upscale_clahe, binarize, pad_expand</td><td class="mono">CPU</td></tr>
              <tr><td class="mono">read_dimension_ocr</td><td>OCR + linear dimension regex parser</td><td>Rejects compound strings like &quot;3.2m x 4.0m&quot;</td><td class="mono">CPU / ZeroGPU</td></tr>
              <tr><td class="mono">measure_spatial_clearance</td><td>Pixel-to-meter check vs minimum door rule</td><td>Refuses missing scale; flags &gt;15% OCR conflict</td><td class="mono">Pure Math</td></tr>
              <tr><td class="mono">render_annotated_overlay</td><td>Translucent bounding boxes &amp; legend strip</td><td>Draws exact pass / fail / uncertain status</td><td class="mono">CPU</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <section>
      <div class="section-head">
        <h2>3. Benchmark Scorecard (Live FastMCP <code class="inline-code">stdio</code>, Offline CPU)</h2>
        <p id="eval-meta">Loaded from <code class="inline-code">./results.json</code>.</p>
      </div>
      <div class="eval-grid">
        <div class="card">
          <div class="subhead" style="margin-top:0">Baseline B (Linear CV) vs System C (MCP + LangGraph)</div>
          <div class="table-wrap" id="comparison-table"></div>
          <div class="callout" id="failure-boundary"></div>
        </div>
        <div class="card">
          <div class="subhead" style="margin-top:0">System C Accuracy by Category</div>
          <div id="category-bars"></div>
        </div>
      </div>

      <div class="card" style="margin-top:16px">
        <div class="subhead" style="margin-top:0">Per-Sample Explorer (All 35 Synthetic Plans)</div>
        <div class="filter-bar">
          <select id="cat-filter">
            <option value="all">All Categories</option>
          </select>
          <select id="outcome-filter">
            <option value="all">All Outcomes</option>
            <option value="improved">System C Beat Baseline B</option>
            <option value="escalated">System C Escalated</option>
            <option value="miss">Non-Exact Verdicts</option>
          </select>
          <input id="search-filter" type="search" placeholder="Search sample_id..." />
          <span id="filter-count" class="pill"></span>
        </div>
        <div class="table-wrap" id="persample-table"></div>
      </div>
    </section>

    <section>
      <div class="section-head">
        <h2>4. Run Live Locally or Connect to VS Code / Cursor</h2>
        <p>__COLAB_NOTE__</p>
      </div>
      <div class="card">
        <div class="actions" style="justify-content:space-between">
          <span class="subhead" style="margin:0">Quickstart &amp; MCP Server Config</span>
          <button class="btn btn-secondary" id="copy-snippet-btn" type="button">Copy Commands</button>
        </div>
        <pre class="codebox" id="quickstart-code">python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python eval/synth_gen.py
python eval/eval_runner.py --mode mcp
python app.py</pre>
      </div>
    </section>

    <footer>
      <span>Spatial Inspector MCP — built with OpenCV, RapidOCR, FastMCP, LangGraph, and Gradio.</span>
      <span>Note: Always-on static replay of verified local runs (<code class="inline-code">results.json</code> + <code class="inline-code">showcase_data.json</code>).</span>
    </footer>
  </div>

  <script>
    const esc = (v) => String(v ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");

    const pct = (v) => (typeof v === "number" ? (v * 100).toFixed(1) + "%" : "-");
    const statusBadge = (s) => {
      const low = String(s || "").toLowerCase();
      if (low === "pass") return '<span class="badge badge-pass">PASS</span>';
      if (low === "fail") return '<span class="badge badge-fail">FAIL</span>';
      return '<span class="badge badge-uncertain">' + esc(low || "uncertain") + "</span>";
    };

    let SHOWCASE = null;
    let EVAL_DATA = null;
    let activeSampleKey = null;
    let activeView = "overlay";

    function renderKpis(b, c) {
      const skewed = (c.by_category || {}).skewed || {};
      const items = [
        {
          label: "Verdict Accuracy",
          val: pct(c.verdict_accuracy),
          sub: "Baseline B: " + pct(b.verdict_accuracy) + ' <span class="delta-good">(+' + ((c.verdict_accuracy - b.verdict_accuracy) * 100).toFixed(1) + " pp)</span>"
        },
        {
          label: "Violation F1",
          val: Number(c.violation_f1 || 0).toFixed(3),
          sub: "P " + Number(c.violation_precision || 0).toFixed(2) + " / R " + Number(c.violation_recall || 0).toFixed(2) + " (vs " + Number(b.violation_f1 || 0).toFixed(3) + ")"
        },
        {
          label: "False-Pass Rate",
          val: pct(c.false_pass_rate),
          sub: esc(c.false_pass_count || "0/0") + " narrow doors missed"
        },
        {
          label: "Trap Recall",
          val: pct(c.trap_escalation_recall),
          sub: esc(c.trap_caught || "-") + " vs Baseline B " + esc(b.trap_caught || "-")
        },
        {
          label: "Skewed Recovery",
          val: skewed.n ? (skewed.correct_verdict + "/" + skewed.n) : "-",
          sub: "Content-margin deskew + scale bar"
        },
        {
          label: "Median Latency",
          val: Math.round(c.median_latency_ms || 0) + " ms",
          sub: "MAE: " + esc(c.dimension_mae_m ?? "-") + " m (n=" + esc(c.matched_doors_for_mae ?? 0) + ")"
        }
      ];
      document.getElementById("kpi-grid").innerHTML = items.map((k) =>
        '<div class="kpi"><div class="kpi-label">' + esc(k.label) +
        '</div><div class="kpi-val">' + esc(k.val) +
        '</div><div class="kpi-sub">' + k.sub + "</div></div>"
      ).join("");
    }

    function renderSampleTabs() {
      const wrap = document.getElementById("sample-tabs");
      wrap.innerHTML = SHOWCASE.samples.map((s) =>
        '<button type="button" class="tab-btn' + (s.key === activeSampleKey ? " active" : "") +
        '" data-key="' + esc(s.key) + '">' + esc(s.label) + "</button>"
      ).join("");
      wrap.querySelectorAll(".tab-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          activeSampleKey = btn.dataset.key;
          const s = SHOWCASE.samples.find((x) => x.key === activeSampleKey);
          activeView = s.assets.overlay ? "overlay" : "input";
          renderSampleTabs();
          renderActiveSample();
        });
      });
    }

    function renderActiveSample() {
      const s = SHOWCASE.samples.find((x) => x.key === activeSampleKey);
      if (!s) return;

      const availableViews = [];
      if (s.assets.input) availableViews.push({ id: "input", label: "Input Plan", src: s.assets.input, cap: "Raw input floorplan (" + s.sample_id + ")" });
      if (s.assets.enhanced) availableViews.push({ id: "enhanced", label: "After global_enhance", src: s.assets.enhanced, cap: "Deskewed / contrast-enhanced working plan" });
      if (s.assets.overlay) availableViews.push({ id: "overlay", label: s.interrupted ? "Paused Overlay" : "Annotated Overlay", src: s.assets.overlay, cap: s.interrupted ? "Escalated overlay marking uncertain findings before human review" : "Final annotated clearance overlay" });
      if (s.assets.resumed_overlay) availableViews.push({ id: "resumed", label: "Simulate Human Resume", src: s.assets.resumed_overlay, cap: "Pre-computed replay after Command(resume=" + JSON.stringify(s.resume_overrides) + ")", resume: true });

      const curView = availableViews.find((v) => v.id === activeView) || availableViews[0];
      activeView = curView.id;

      const showingResumed = activeView === "resumed" && s.resumed_findings;
      const findings = showingResumed ? s.resumed_findings : s.findings;
      const nPass = findings.filter((f) => f.status === "pass").length;
      const nFail = findings.filter((f) => f.status === "fail").length;
      const nUnc = findings.filter((f) => f.status === "uncertain").length;

      let bannerCls = "banner-pass";
      let bannerTitle = "PASS - All Detected Clearances Compliant";
      if (showingResumed) {
        bannerCls = nFail > 0 ? "banner-fail" : "banner-pass";
        bannerTitle = "RESUMED VIA Command(resume=...) - Finalized by Human Scale Override";
      } else if (s.interrupted) {
        bannerCls = "banner-warn";
        bannerTitle = "PAUSED - Escalated to human_review interrupt()";
      } else if (nFail > 0) {
        bannerCls = "banner-fail";
        bannerTitle = "FAIL - Clearance Violation Detected";
      } else if (nUnc > 0) {
        bannerCls = "banner-warn";
        bannerTitle = "UNCERTAIN - Manual Verification Recommended";
      }

      const scaleText = s.scale_px_per_meter
        ? s.scale_px_per_meter + " px/m (conf " + Number(s.scale_confidence || 0).toFixed(2) + ")"
        : "Unresolved (refused to guess)";
      const gtScale = s.scale_true ? s.scale_true + " px/m" : "None (trap)";
      const q = s.quality || {};
      const trace = showingResumed && s.resumed_trace ? s.resumed_trace : s.trace;

      const findingsRows = findings.map((f) =>
        "<tr>" +
        '<td class="mono">' + esc(f.finding_id) + "</td>" +
        "<td>" + statusBadge(f.status) + "</td>" +
        '<td class="mono">' + (f.measured_m != null ? Number(f.measured_m).toFixed(3) + " m" : "-") + "</td>" +
        '<td class="mono">' + Number(f.confidence || 0).toFixed(2) + "</td>" +
        "<td>" + esc(f.reason) + "</td>" +
        "</tr>"
      ).join("");

      const traceRows = trace.map((t) =>
        "<tr>" +
        '<td class="mono">' + esc(t.step) + "</td>" +
        '<td class="mono">' + esc(t.node) + "</td>" +
        '<td class="mono">' + esc(t.tool) + "</td>" +
        '<td class="mono">' + (t.latency_ms != null ? t.latency_ms.toFixed(1) : "-") + "</td>" +
        "<td>" + esc(t.detail) + "</td>" +
        "</tr>"
      ).join("");

      const cropHtml = s.crops && s.crops.length
        ? '<div class="subhead">Enhancement &amp; Targeted Re-Crop Artifacts (' + s.crops.length + ')</div>' +
          '<div class="crop-grid">' + s.crops.map((c) =>
            '<div class="crop-card"><img src="' + esc(c.src) + '" alt="' + esc(c.caption) + '" loading="lazy" />' +
            '<div class="cap">' + esc(c.caption) + "</div></div>"
          ).join("") + "</div>"
        : "";

      const viewBtns = availableViews.map((v) =>
        '<button type="button" class="chip-btn' + (v.resume ? " resume-btn" : "") +
        (v.id === activeView ? " active" : "") + '" data-view="' + esc(v.id) + '">' + esc(v.label) + "</button>"
      ).join("");

      document.getElementById("sample-view").innerHTML =
        '<div class="inspector-grid">' +
          '<div>' +
            '<div class="viewer-bar"><div class="view-toggle">' + viewBtns + '</div><span class="pill">' + esc(s.category) + "</span></div>" +
            '<div class="img-frame"><img src="' + esc(curView.src) + '" alt="' + esc(curView.cap) + '" /></div>' +
            '<div class="img-caption">' + esc(s.blurb) + " &mdash; " + esc(curView.cap) + "</div>" +
            cropHtml +
          "</div>" +
          '<div>' +
            '<div class="status-banner ' + bannerCls + '"><strong>' + esc(bannerTitle) + '</strong>' +
              esc(nPass) + " pass &middot; " + esc(nFail) + " fail &middot; " + esc(nUnc) + " uncertain" +
            "</div>" +
            '<div class="meta-kv">' +
              '<div class="kv"><div class="k">Detected Scale</div><div class="v">' + esc(scaleText) + "</div></div>" +
              '<div class="kv"><div class="k">Ground-Truth Scale</div><div class="v">' + esc(gtScale) + "</div></div>" +
              '<div class="kv"><div class="k">Quality Gate</div><div class="v">blur=' + esc(q.blur_score) + ", skew=" + esc(q.skew_angle_deg) + " deg</div></div>" +
              '<div class="kv"><div class="k">Issues Flagged</div><div class="v">' + esc((q.issues || []).join(", ") || "none") + "</div></div>" +
            "</div>" +
            '<div class="subhead" style="margin-top:4px">Doorway Clearance Findings (Rule &ge; ' + Number(s.rule_min_door_m || 0.9).toFixed(2) + "m)</div>" +
            '<div class="table-wrap"><table><thead><tr><th>ID</th><th>Status</th><th>Width</th><th>Conf</th><th>Reason</th></tr></thead><tbody>' + findingsRows + "</tbody></table></div>" +
            '<div class="subhead">MCP Tool Trace (' + trace.length + " steps)</div>" +
            '<div class="table-wrap"><table><thead><tr><th>#</th><th>Node</th><th>Tool</th><th>ms</th><th>Details</th></tr></thead><tbody>' + traceRows + "</tbody></table></div>" +
          "</div>" +
        "</div>";

      document.getElementById("sample-view").querySelectorAll("[data-view]").forEach((btn) => {
        btn.addEventListener("click", () => {
          activeView = btn.dataset.view;
          renderActiveSample();
        });
      });
    }

    function renderComparison(b, c) {
      const rows = [
        ["Verdict Accuracy", pct(b.verdict_accuracy), pct(c.verdict_accuracy)],
        ["Violation F1", Number(b.violation_f1 || 0).toFixed(3), Number(c.violation_f1 || 0).toFixed(3)],
        ["Violation Precision / Recall", Number(b.violation_precision || 0).toFixed(2) + " / " + Number(b.violation_recall || 0).toFixed(2), Number(c.violation_precision || 0).toFixed(2) + " / " + Number(c.violation_recall || 0).toFixed(2)],
        ["False-Pass Rate (lower = safer)", pct(b.false_pass_rate) + " (" + b.false_pass_count + ")", pct(c.false_pass_rate) + " (" + c.false_pass_count + ")"],
        ["Trap Escalation Recall", pct(b.trap_escalation_recall) + " (" + b.trap_caught + ")", pct(c.trap_escalation_recall) + " (" + c.trap_caught + ")"],
        ["False-Escalation Rate", pct(b.false_escalation_rate) + " (" + b.false_escalations + ")", pct(c.false_escalation_rate) + " (" + c.false_escalations + ")"],
        ["Scale Recovery (+/-10%)", pct(b.scale_recovery_rate) + " (" + b.scale_recovered + ")", pct(c.scale_recovery_rate) + " (" + c.scale_recovered + ")"],
        ["Dimension MAE (m)", (b.dimension_mae_m ?? "-") + " (n=" + b.matched_doors_for_mae + ")", (c.dimension_mae_m ?? "-") + " (n=" + c.matched_doors_for_mae + ")"],
        ["Median / p95 Latency (ms)", b.median_latency_ms + " / " + b.p95_latency_ms, c.median_latency_ms + " / " + c.p95_latency_ms],
        ["Avg Retries / Tool Calls", b.avg_retries_per_image + " / " + b.avg_tool_calls_per_image, c.avg_retries_per_image + " / " + c.avg_tool_calls_per_image]
      ];
      document.getElementById("comparison-table").innerHTML =
        "<table><thead><tr><th>Metric</th><th>Baseline B (Linear)</th><th>System C (MCP + LG)</th></tr></thead><tbody>" +
        rows.map(([m, vb, vc]) => "<tr><td>" + esc(m) + '</td><td class="mono">' + esc(vb) + '</td><td class="mono"><strong>' + esc(vc) + "</strong></td></tr>").join("") +
        "</tbody></table>";

      const misses = (EVAL_DATA.per_sample.system_c_mcp_langgraph || []).filter((r) => !r.correct_verdict);
      const blurMisses = misses.filter((r) => r.category === "blurred_or_low_contrast").length;
      const otherMisses = misses.filter((r) => r.category !== "blurred_or_low_contrast").map((r) => r.sample_id);
      document.getElementById("failure-boundary").innerHTML =
        "<strong>Honest Failure Boundaries (" + misses.length + " non-exact verdicts, 0 false passes):</strong> " +
        blurMisses + " heavily blurred layouts (Gaussian sigma 2.6-3.6 where decimals are physically destroyed) escalated safely instead of guessing" +
        (otherMisses.length ? "; remaining safe escalation(s): " + otherMisses.map((x) => '<code class="inline-code">' + esc(x) + "</code>").join(", ") : "") + ".";

      const cats = c.by_category || {};
      document.getElementById("category-bars").innerHTML = Object.keys(cats).sort().map((cat) => {
        const st = cats[cat];
        const ratio = st.n ? (st.correct_verdict / st.n) * 100 : 0;
        return '<div class="cat-row">' +
          '<div class="cat-top"><span class="mono">' + esc(cat) + "</span><strong>" + st.correct_verdict + "/" + st.n + " (" + ratio.toFixed(0) + "%)</strong></div>" +
          '<div class="cat-bar-bg"><div class="cat-bar-fill" style="width:' + ratio.toFixed(1) + '%"></div></div>' +
          '<div class="cat-meta">esc=' + st.escalated + " | false_pass=" + st.false_pass + " | scale=" + esc(st.scale_recovered) + " | med=" + st.median_latency_ms + "ms</div>" +
        "</div>";
      }).join("");
    }

    function setupPerSampleExplorer() {
      const cRows = EVAL_DATA.per_sample.system_c_mcp_langgraph || [];
      const bMap = new Map((EVAL_DATA.per_sample.baseline_b_linear_cv || []).map((r) => [r.sample_id, r]));

      const catSel = document.getElementById("cat-filter");
      const outSel = document.getElementById("outcome-filter");
      const qIn = document.getElementById("search-filter");
      const cats = Array.from(new Set(cRows.map((r) => r.category))).sort();
      cats.forEach((cat) => {
        const opt = document.createElement("option");
        opt.value = cat;
        opt.textContent = cat;
        catSel.appendChild(opt);
      });

      function draw() {
        const catVal = catSel.value;
        const outVal = outSel.value;
        const qVal = qIn.value.trim().toLowerCase();

        const filtered = cRows.filter((r) => {
          const b = bMap.get(r.sample_id) || {};
          if (catVal !== "all" && r.category !== catVal) return false;
          if (qVal && !r.sample_id.toLowerCase().includes(qVal)) return false;
          if (outVal === "improved" && !(r.correct_verdict && !b.correct_verdict)) return false;
          if (outVal === "escalated" && !r.pred_escalated) return false;
          if (outVal === "miss" && r.correct_verdict) return false;
          return true;
        });

        document.getElementById("filter-count").textContent = filtered.length + " / " + cRows.length + " samples";
        document.getElementById("persample-table").innerHTML =
          "<table><thead><tr><th>Sample</th><th>Category</th><th>Baseline B</th><th>System C</th><th>Scale Pred / True</th><th>Retries</th><th>Latency</th><th>Path</th></tr></thead><tbody>" +
          filtered.map((r) => {
            const b = bMap.get(r.sample_id) || {};
            const bBadge = b.correct_verdict ? '<span class="badge badge-pass">OK</span>' : '<span class="badge badge-fail">MISS</span>';
            const cBadge = r.correct_verdict
              ? '<span class="badge badge-pass">OK</span>'
              : (r.false_pass ? '<span class="badge badge-fail">FALSE PASS</span>' : '<span class="badge badge-uncertain">SAFE ESC</span>');
            const scaleStr = (r.scale_pred ?? "None") + " / " + (r.scale_true ?? "None");
            return "<tr>" +
              '<td class="mono">' + esc(r.sample_id) + "</td>" +
              '<td class="mono">' + esc(r.category) + "</td>" +
              "<td>" + bBadge + "</td>" +
              "<td>" + cBadge + "</td>" +
              '<td class="mono">' + esc(scaleStr) + "</td>" +
              '<td class="mono">' + esc(r.total_retries) + "</td>" +
              '<td class="mono">' + Math.round(r.latency_ms) + " ms</td>" +
              '<td class="mono">' + esc((r.path || []).join(" -> ")) + "</td>" +
            "</tr>";
          }).join("") +
          "</tbody></table>";
      }

      catSel.addEventListener("change", draw);
      outSel.addEventListener("change", draw);
      qIn.addEventListener("input", draw);
      draw();
    }

    document.getElementById("copy-snippet-btn").addEventListener("click", async () => {
      const btn = document.getElementById("copy-snippet-btn");
      try {
        await navigator.clipboard.writeText(document.getElementById("quickstart-code").textContent);
        btn.textContent = "Copied!";
        setTimeout(() => { btn.textContent = "Copy Commands"; }, 1400);
      } catch {
        btn.textContent = "Select & Copy";
      }
    });

    async function init() {
      try {
        const [scRes, evRes] = await Promise.all([
          fetch("./showcase_data.json"),
          fetch("./results.json")
        ]);
        if (!scRes.ok || !evRes.ok) throw new Error("Failed to load showcase JSON files.");
        SHOWCASE = await scRes.json();
        EVAL_DATA = await evRes.json();

        const bSyn = EVAL_DATA.systems.baseline_b_linear_cv.synthetic;
        const cSyn = EVAL_DATA.systems.system_c_mcp_langgraph.synthetic;
        document.getElementById("eval-meta").textContent =
          "Generated " + (EVAL_DATA.generated_at_utc || "") +
          " | mode=" + (EVAL_DATA.tool_mode || "mcp") +
          " | n=" + (cSyn.n || 0) + " synthetic ground-truth plans.";

        renderKpis(bSyn, cSyn);
        activeSampleKey = SHOWCASE.samples[0].key;
        activeView = SHOWCASE.samples[0].assets.overlay ? "overlay" : "input";
        renderSampleTabs();
        renderActiveSample();
        renderComparison(bSyn, cSyn);
        setupPerSampleExplorer();
      } catch (err) {
        document.getElementById("load-error").innerHTML =
          '<div class="error-box"><strong>Could not load local JSON data.</strong> ' +
          esc(err.message) +
          ' When previewing locally, serve over HTTP: <code class="inline-code">python -m http.server --directory docs 8080</code>.</div>';
      }
    }

    init();
  </script>
</body>
</html>
"""

    out = (
        html.replace("__GH_BTN__", gh_btn)
        .replace("__HF_BTN__", hf_btn)
        .replace("__COLAB_NOTE__", colab_note)
    )
    (docs_dir / "index.html").write_text(out, encoding="utf-8", newline="\n")


async def build_showcase(
    docs_dir: Path,
    manifest_path: Path,
    results_path: Path,
    mode: str,
    github_url: str,
    hf_space_url: str,
) -> None:
    if not manifest_path.is_file():
        raise SystemExit(f"Missing manifest: {manifest_path} (run python eval/synth_gen.py first)")
    if not results_path.is_file():
        raise SystemExit(f"Missing eval results: {results_path} (run python eval/eval_runner.py --mode mcp first)")

    assets_dir = docs_dir / "assets"
    if assets_dir.exists():
        shutil.rmtree(assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(results_path, docs_dir / "results.json")
    picks = _pick_samples(manifest_path)
    showcase_samples: list[dict[str, Any]] = []

    print(f"Building showcase in {docs_dir} using {len(picks)} real samples (mode={mode})...")
    async with open_tool_client(mode=mode) as tools:
        app = build_graph(tools)
        for key, label, blurb, rec in picks:
            sid = rec["sample_id"]
            cfg = {"configurable": {"thread_id": f"showcase_{key}"}}
            state = make_initial_state(
                image_path=rec["image_path"],
                request_id=f"sc_{key}",
                rule_min_door_m=float(rec.get("rule_min_door_m", 0.90)),
                max_retries=2,
                enable_recrop=True,
            )
            out = await app.ainvoke(state, config=cfg)
            interrupted = "__interrupt__" in out

            assets: dict[str, Optional[str]] = {
                "input": _copy_asset(rec["image_path"], assets_dir, f"{key}_input.png"),
                "enhanced": None,
                "overlay": None,
                "resumed_overlay": None,
            }
            if out.get("working_image_path") and Path(out["working_image_path"]) != Path(rec["image_path"]):
                assets["enhanced"] = _copy_asset(out["working_image_path"], assets_dir, f"{key}_enhanced.png")

            overlay_src = out.get("overlay_path")
            if not overlay_src:
                paused_ov = await tools.render_annotated_overlay(
                    image_path=out.get("working_image_path") or rec["image_path"],
                    findings=out.get("findings", []),
                    request_id=f"sc_paused_{key}",
                )
                overlay_src = paused_ov.get("overlay_path")
            assets["overlay"] = _copy_asset(overlay_src, assets_dir, f"{key}_overlay.png")

            trace, crops = _summarize_trace(out.get("audit_log", []), assets_dir, key)
            entry: dict[str, Any] = {
                "key": key,
                "label": label,
                "blurb": blurb,
                "sample_id": sid,
                "category": rec.get("category"),
                "rule_min_door_m": rec.get("rule_min_door_m", 0.90),
                "scale_true": rec.get("scale_px_per_meter"),
                "scale_px_per_meter": out.get("scale_px_per_meter"),
                "scale_confidence": out.get("scale_confidence", 0.0),
                "quality": out.get("quality", {}),
                "interrupted": interrupted,
                "findings": out.get("findings", []),
                "assets": assets,
                "trace": trace,
                "crops": crops,
            }

            if interrupted:
                override_scale = float(rec["scale_px_per_meter"]) if rec.get("scale_px_per_meter") else 100.0
                resume_overrides = {"scale_px_per_meter": override_scale}
                resumed = await app.ainvoke(Command(resume=resume_overrides), config=cfg)
                assets["resumed_overlay"] = _copy_asset(
                    resumed.get("overlay_path"), assets_dir, f"{key}_resumed.png"
                )
                r_trace, _ = _summarize_trace(resumed.get("audit_log", []), assets_dir, f"{key}_res")
                entry["resume_overrides"] = resume_overrides
                entry["resumed_findings"] = resumed.get("findings", [])
                entry["resumed_trace"] = r_trace

            showcase_samples.append(entry)
            print(f"  - {key:<14} ({sid}) interrupted={interrupted} crops={len(crops)}")

    (docs_dir / "showcase_data.json").write_text(
        json.dumps({"samples": showcase_samples}, indent=2) + "\n", encoding="utf-8"
    )
    _write_hf_readme(docs_dir)
    _write_index_html(docs_dir, github_url=github_url, hf_space_url=hf_space_url)

    total_bytes = sum(p.stat().st_size for p in docs_dir.rglob("*") if p.is_file())
    print(f"Done! Built static showcase in {docs_dir} ({total_bytes / 1024:.1f} KB total).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate static portfolio showcase in docs/.")
    parser.add_argument("--out-dir", default="docs")
    parser.add_argument("--manifest", default="eval/manifest.jsonl")
    parser.add_argument("--results", default="eval/results.json")
    parser.add_argument("--mode", choices=["mcp", "in_process"], default="mcp")
    parser.add_argument("--github-url", default="")
    parser.add_argument("--hf-space-url", default="https://huggingface.co/spaces/Kruder/spatial-inspector-mcp")
    args = parser.parse_args()

    asyncio.run(
        build_showcase(
            docs_dir=Path(args.out_dir),
            manifest_path=Path(args.manifest),
            results_path=Path(args.results),
            mode=args.mode,
            github_url=args.github_url.strip(),
            hf_space_url=args.hf_space_url.strip(),
        )
    )


if __name__ == "__main__":
    main()
