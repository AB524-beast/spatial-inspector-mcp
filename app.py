"""3-Tab Gradio UI for the Self-Correcting Spatial Inspector MCP Agent.

Tab 1: Spatial Inspector (upload/samples, live overlay, HITL interrupt & resume)
Tab 2: MCP Tool Trace (per-node timeline, latency, ROI retry crop gallery, raw JSON)
Tab 3: Eval Scorecard (offline Baseline B vs System C tables from eval/results.json)
"""

import json
import os
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Optional

import gradio as gr
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.graph import build_graph, make_initial_state  # noqa: E402
from src.tool_adapter import open_tool_client, resolve_mode  # noqa: E402

_BASE_TMP_DIR = Path(
    os.getenv("SPATIAL_TMP_DIR", str(Path(tempfile.gettempdir()) / "spatial_inspector"))
)
_BASE_TMP_DIR.mkdir(parents=True, exist_ok=True)

_EVAL_RESULTS_PATH = _REPO_ROOT / "eval" / "results.json"
_MANIFEST_PATH = _REPO_ROOT / "eval" / "manifest.jsonl"
_GENERATED_DIR = _REPO_ROOT / "eval" / "generated"

# Shared checkpointer keeps paused interrupt() threads alive across Gradio button clicks.
# Each browser session uses its own unique thread_id stored in gr.State().
_CHECKPOINTER = MemorySaver()


def _safe_unlink(paths: list[str]) -> None:
    """Remove session artifacts strictly inside _BASE_TMP_DIR."""
    root = _BASE_TMP_DIR.resolve()
    for raw in paths:
        if not raw:
            continue
        try:
            p = Path(raw).resolve()
            if p.is_file() and (root in p.parents):
                p.unlink(missing_ok=True)
        except Exception:
            pass


def _collect_artifact_paths(state: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    for key in ("overlay_path", "working_image_path"):
        val = state.get(key)
        if val:
            paths.append(str(val))
    for entry in state.get("audit_log", []):
        if entry.get("working_image_path"):
            paths.append(str(entry["working_image_path"]))
        if entry.get("overlay_path"):
            paths.append(str(entry["overlay_path"]))
        for ev in entry.get("events", []):
            if ev.get("crop_path"):
                paths.append(str(ev["crop_path"]))
        for res in entry.get("results", []):
            if res.get("crop_path"):
                paths.append(str(res["crop_path"]))
    seen: set[str] = set()
    return [p for p in paths if not (p in seen or seen.add(p))]


def _ensure_samples() -> dict[str, str]:
    """Locate demo floorplans; regenerate eval/generated/ automatically if missing."""
    if not _MANIFEST_PATH.is_file() or not any(_GENERATED_DIR.glob("synth_*.png")):
        try:
            from eval.synth_gen import generate_suite

            generate_suite(_GENERATED_DIR, _MANIFEST_PATH, seed=42)
        except Exception:
            return {}

    samples: dict[str, str] = {}
    with _MANIFEST_PATH.open("r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    pickers = [
        ("Clean Plan", lambda r: r.get("category") == "clean"),
        ("Narrow Door Violation", lambda r: r.get("category") == "clearance_violation"),
        ("Skewed (Deskew Loop)", lambda r: r.get("category") == "skewed"),
        ("Low Contrast", lambda r: r.get("category") == "blurred_or_low_contrast" and r.get("low_contrast")),
        ("Heavy Blur (Escalate)", lambda r: r.get("category") == "blurred_or_low_contrast" and not r.get("low_contrast")),
        ("Missing Scale (Interrupt)", lambda r: r.get("expected_trap") == "missing_scale"),
        ("OCR Lie Trap", lambda r: r.get("expected_trap") == "ocr_scale_conflict"),
    ]
    for label, predicate in pickers:
        match = next((r for r in rows if predicate(r)), None)
        if match:
            p = _REPO_ROOT / match["image_path"]
            if not p.is_file():
                p = Path(match["image_path"])
            if p.is_file():
                samples[label] = str(p)
    return samples


def _findings_to_table(findings: list[dict[str, Any]]) -> list[list[Any]]:
    return [
        [
            f.get("finding_id", ""),
            str(f.get("status", "")).upper(),
            f.get("measured_m"),
            f.get("threshold_m"),
            f.get("confidence"),
            f.get("reason", ""),
        ]
        for f in findings
    ]


def _build_hitl_table(items: list[dict[str, Any]]) -> list[list[Any]]:
    return [
        [
            item.get("finding_id", ""),
            str(item.get("status", "uncertain")).upper(),
            item.get("measured_m"),
            "",
            item.get("reason", ""),
        ]
        for item in items
    ]


def _df_to_rows(df_val: Any) -> list[list[Any]]:
    """Normalize Gradio Dataframe input across pandas DataFrame, dict, or list."""
    if df_val is None:
        return []
    if hasattr(df_val, "values"):
        return df_val.values.tolist()
    if isinstance(df_val, dict):
        return list(df_val.get("data", []))
    if isinstance(df_val, list):
        return df_val
    return []


def _format_status_md(
    state: dict[str, Any],
    mode: str,
    thread_id: str,
    interrupted: bool,
    interrupt_payload: Optional[dict[str, Any]] = None,
) -> str:
    findings = state.get("findings", [])
    n_pass = sum(1 for f in findings if f.get("status") == "pass")
    n_fail = sum(1 for f in findings if f.get("status") == "fail")
    n_unc = sum(1 for f in findings if f.get("status") == "uncertain")

    if interrupted:
        headline = "### Status: PAUSED — Human Review Required (`interrupt()`)"
    elif n_fail > 0:
        headline = "### Status: FAIL — Clearance Violation Detected"
    elif n_unc > 0:
        headline = "### Status: UNCERTAIN — Partial Manual Review Recommended"
    elif n_pass > 0:
        headline = "### Status: PASS — All Detected Clearances Compliant"
    else:
        headline = "### Status: COMPLETED"

    q = state.get("quality", {}) or {}
    issues = ", ".join(q.get("issues", [])) or "none"
    scale_val = state.get("scale_px_per_meter")
    scale_str = (
        f"{scale_val} px/m (conf {state.get('scale_confidence', 0.0):.2f}, label `{state.get('scale_label', '')}`)"
        if scale_val
        else "Unresolved (escalated rather than guessing)"
    )

    lines = [
        headline,
        f"* **Runtime:** `{mode}` tool adapter | **Thread:** `{thread_id}`",
        f"* **Quality Gate:** pass=`{q.get('pass_quality')}` | blur=`{q.get('blur_score')}` | contrast=`{q.get('contrast_std')}` | skew=`{q.get('skew_angle_deg')}°` | issues=`{issues}`",
        f"* **Scale Bar:** {scale_str}",
        f"* **Summary:** `{n_pass}` pass · `{n_fail}` fail · `{n_unc}` uncertain",
    ]
    if interrupted and interrupt_payload:
        msg = interrupt_payload.get("message", "Manual verification required.")
        lines.append(f"\n> {msg} Enter a scale override or door width override below and click **Resume Graph**.")
    return "\n".join(lines)


def _format_trace_outputs(
    audit_log: list[dict[str, Any]],
) -> tuple[str, list[tuple[str, str]], list[dict[str, Any]]]:
    if not audit_log:
        return "*Run an inspection in Tab 1 to view the MCP tool trace.*", [], []

    total_ms = sum(float(e.get("latency_ms", 0.0)) for e in audit_log)
    md_lines = [
        f"**Total Logged Node Time:** `{total_ms:.1f} ms` across `{len(audit_log)}` steps\n",
        "| # | Node | Tool | Latency (ms) | Key Details |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    gallery: list[tuple[str, str]] = []

    for idx, e in enumerate(audit_log, start=1):
        node = e.get("node", "")
        tool = e.get("tool", "—")
        lat = f"{float(e.get('latency_ms', 0.0)):.1f}" if "latency_ms" in e else "—"
        detail = ""
        if node == "quality_gate":
            out = e.get("output", {})
            detail = f"pass={out.get('pass_quality')}, issues={out.get('issues')}, skew={out.get('skew_angle_deg')}°"
        elif node == "global_enhance":
            detail = f"ops={e.get('applied_ops')} -> post_issues={e.get('post_quality', {}).get('issues')}"
            wp = e.get("working_image_path")
            if wp and Path(wp).is_file():
                gallery.append((wp, f"Step {idx}: global_enhance ({', '.join(e.get('applied_ops', []))})"))
        elif node == "detect_layout":
            detail = (
                f"scale={e.get('scale_px_per_meter')}, doors={e.get('doorways_found')}, "
                f"text_rois={e.get('text_rois_found')}"
            )
        elif node == "extract_dimensions":
            res_list = e.get("results", [])
            snippets = [f"{r.get('roi_id')}:{r.get('raw_text')!r}({r.get('confidence')})" for r in res_list]
            detail = f"{e.get('calls', 0)} call(s): " + "; ".join(snippets[:3])
        elif node == "cross_check_math":
            fs = e.get("findings", [])
            detail = "; ".join(f"{f.get('finding_id')}={f.get('status')}({f.get('measured_m')})" for f in fs[:4])
        elif node == "targeted_recrop":
            evs = e.get("events", [])
            detail = "; ".join(f"{ev.get('roi_id')}:{ev.get('strategy')}#{ev.get('retry')}" for ev in evs[:4])
            for ev in evs:
                cp = ev.get("crop_path")
                if cp and Path(cp).is_file():
                    cap = (
                        f"{ev.get('roi_id')} | {ev.get('strategy')} (retry {ev.get('retry')}) | "
                        f"blur {ev.get('pre_blur')}->{ev.get('post_blur')}"
                    )
                    gallery.append((cp, cap))
        elif node == "human_review":
            detail = f"overrides={e.get('overrides')}"
        elif node == "finalize_report":
            detail = f"legend={e.get('legend_counts')}"

        safe_detail = detail.replace("|", "/").replace("\n", " ")
        md_lines.append(f"| {idx} | `{node}` | `{tool}` | {lat} | {safe_detail} |")

    return "\n".join(md_lines), gallery, audit_log


def _load_eval_scorecard() -> tuple[str, str, str, dict[str, Any]]:
    """Build Tab 3 Markdown tables from eval/results.json with zero GPU usage."""
    if not _EVAL_RESULTS_PATH.is_file():
        msg = "No `eval/results.json` found. Run `python eval/eval_runner.py --mode mcp` to generate it."
        return msg, "", "", {}
    try:
        data = json.loads(_EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        return f"Failed to parse `eval/results.json`: {exc}", "", "", {}

    systems = data.get("systems", {})
    if not systems:
        return "`eval/results.json` is empty. Run `python eval/eval_runner.py --mode mcp`.", "", "", {}

    b_syn = systems.get("baseline_b_linear_cv", {}).get("synthetic", {})
    c_syn = systems.get("system_c_mcp_langgraph", {}).get("synthetic", {})
    c_real = systems.get("system_c_mcp_langgraph", {}).get("real", {})
    b_real = systems.get("baseline_b_linear_cv", {}).get("real", {})
    a_info = systems.get("baseline_a_single_shot_vlm", {})

    def _fmt_pct(val: Any) -> str:
        return f"{float(val):.1%}" if isinstance(val, (int, float)) else "—"

    def _build_comp_md(title: str, b: dict[str, Any], c: dict[str, Any]) -> str:
        if not b.get("n") and not c.get("n"):
            return f"### {title}\n*No samples evaluated in this tier yet.*"
        lines = [
            f"### {title} (n={c.get('n', b.get('n', 0))})",
            "| Metric | Baseline B (Linear CV) | System C (MCP + LangGraph) |",
            "| :--- | :--- | :--- |",
            f"| Verdict Accuracy | {_fmt_pct(b.get('verdict_accuracy'))} | **{_fmt_pct(c.get('verdict_accuracy'))}** |",
            f"| Violation F1 | {b.get('violation_f1', '—')} | **{c.get('violation_f1', '—')}** |",
            f"| Violation P / R | {b.get('violation_precision', '—')} / {b.get('violation_recall', '—')} | **{c.get('violation_precision', '—')} / {c.get('violation_recall', '—')}** |",
            f"| False-Pass Rate *(lower = safer)* | {_fmt_pct(b.get('false_pass_rate'))} ({b.get('false_pass_count', '—')}) | **{_fmt_pct(c.get('false_pass_rate'))} ({c.get('false_pass_count', '—')})** |",
            f"| Trap Escalation Recall | {_fmt_pct(b.get('trap_escalation_recall'))} ({b.get('trap_caught', '—')}) | **{_fmt_pct(c.get('trap_escalation_recall'))} ({c.get('trap_caught', '—')})** |",
            f"| False-Escalation Rate | {_fmt_pct(b.get('false_escalation_rate'))} ({b.get('false_escalations', '—')}) | **{_fmt_pct(c.get('false_escalation_rate'))} ({c.get('false_escalations', '—')})** |",
            f"| Scale Recovery (±10%) | {_fmt_pct(b.get('scale_recovery_rate'))} ({b.get('scale_recovered', '—')}) | **{_fmt_pct(c.get('scale_recovery_rate'))} ({c.get('scale_recovered', '—')})** |",
            f"| Dimension MAE (m) | {b.get('dimension_mae_m', '—')} (n={b.get('matched_doors_for_mae', 0)}) | **{c.get('dimension_mae_m', '—')} (n={c.get('matched_doors_for_mae', 0)})** |",
            f"| Median / p95 Latency (ms) | {b.get('median_latency_ms', '—')} / {b.get('p95_latency_ms', '—')} | {c.get('median_latency_ms', '—')} / {c.get('p95_latency_ms', '—')} |",
            f"| Avg Retries / Tool Calls | {b.get('avg_retries_per_image', '—')} / {b.get('avg_tool_calls_per_image', '—')} | {c.get('avg_retries_per_image', '—')} / {c.get('avg_tool_calls_per_image', '—')} |",
        ]
        return "\n".join(lines)

    header = (
        f"*Generated:* `{data.get('generated_at_utc', 'unknown')}` | "
        f"*Tool mode:* `{data.get('tool_mode', 'unknown')}` | "
        f"*Baseline A (VLM):* `{a_info.get('status', 'skipped')}` — {a_info.get('note', '')}\n\n"
        + _build_comp_md("Tier 1 — Synthetic Ground-Truth Suite", b_syn, c_syn)
    )
    if c_real.get("n", 0) > 0:
        header += "\n\n" + _build_comp_md("Tier 2 — Real-World Holdout", b_real, c_real)
    else:
        header += "\n\n*Tier 2 (real-world holdout) has 0 rows in `eval/manifest.jsonl` so far — add labeled plans under `eval/holdout_real/` to report separately.*"

    cat_dict = c_syn.get("by_category", {})
    cat_lines = [
        "### System C Breakdown by Category (Synthetic Tier)",
        "| Category | n | Exact Verdicts | Escalated | False Pass | Scale Recovered | Median Latency (ms) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for cat, stats in sorted(cat_dict.items()):
        cat_lines.append(
            f"| `{cat}` | {stats.get('n')} | {stats.get('correct_verdict')}/{stats.get('n')} | "
            f"{stats.get('escalated')} | {stats.get('false_pass')} | "
            f"{stats.get('scale_recovered')} | {stats.get('median_latency_ms')} |"
        )

    c_rows = data.get("per_sample", {}).get("system_c_mcp_langgraph", [])
    misses = [r for r in c_rows if not r.get("correct_verdict")]
    if misses:
        miss_lines = [
            f"### Non-Exact Verdicts / Honest Failure Boundaries ({len(misses)})",
            "| Sample ID | Category | Escalated | False Pass | Predicted Scale | True Scale |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
        for m in misses:
            miss_lines.append(
                f"| `{m.get('sample_id')}` | `{m.get('category')}` | `{m.get('pred_escalated')}` | "
                f"`{m.get('false_pass')}` | `{m.get('scale_pred')}` | `{m.get('scale_true')}` |"
            )
        miss_md = "\n".join(miss_lines)
    else:
        miss_md = "### Non-Exact Verdicts\nNone."

    meta_json = {
        "generated_at_utc": data.get("generated_at_utc"),
        "manifest_path": data.get("manifest_path"),
        "tool_mode": data.get("tool_mode"),
        "systems": systems,
    }
    return header, "\n".join(cat_lines), miss_md, meta_json


async def run_inspection(
    image_path: Optional[str],
    rule_min_door_m: float,
    enable_recrop: bool,
    max_retries: int,
    session_state: dict[str, Any],
):
    if not image_path or not Path(image_path).is_file():
        return (
            "### Please upload a floorplan image or pick one of the bundled samples first.",
            None,
            [],
            gr.update(visible=False),
            [],
            None,
            "*No run executed.*",
            [],
            [],
            session_state,
        )

    # Clean up previous session artifacts before starting a fresh thread
    _safe_unlink(session_state.get("artifacts", []))

    req_id = f"ui_{uuid.uuid4().hex[:10]}"
    mode = resolve_mode()
    init_state = make_initial_state(
        image_path=image_path,
        request_id=req_id,
        rule_min_door_m=float(rule_min_door_m),
        max_retries=int(max_retries),
        enable_recrop=bool(enable_recrop),
    )
    cfg = {"configurable": {"thread_id": req_id}}

    try:
        async with open_tool_client(mode=mode) as tools:
            graph = build_graph(tools, checkpointer=_CHECKPOINTER)
            out = await graph.ainvoke(init_state, config=cfg)
    except Exception as exc:
        return (
            f"### Inspection Error\n`{type(exc).__name__}: {exc}`",
            image_path,
            [],
            gr.update(visible=False),
            [],
            None,
            f"Error running graph in `{mode}` mode.",
            [],
            [],
            {"thread_id": None, "artifacts": [], "interrupted": False},
        )

    interrupted = "__interrupt__" in out
    interrupt_payload: Optional[dict[str, Any]] = None
    if interrupted:
        raw_int = out["__interrupt__"]
        if isinstance(raw_int, (list, tuple)) and raw_int:
            val = getattr(raw_int[0], "value", raw_int[0])
            if isinstance(val, dict):
                interrupt_payload = val

    artifacts = _collect_artifact_paths(out)
    new_session = {
        "thread_id": req_id,
        "mode": mode,
        "artifacts": artifacts,
        "interrupted": interrupted,
    }

    status_md = _format_status_md(out, mode, req_id, interrupted, interrupt_payload)
    overlay_or_src = out.get("overlay_path") or out.get("working_image_path") or image_path
    if not (overlay_or_src and Path(overlay_or_src).is_file()):
        overlay_or_src = image_path
    findings_rows = _findings_to_table(out.get("findings", []))

    hitl_items = (
        interrupt_payload.get("items", [])
        if interrupt_payload
        else [f for f in out.get("findings", []) if f.get("status") == "uncertain"]
    )
    hitl_rows = _build_hitl_table(hitl_items) if interrupted else []
    trace_md, crop_gallery, raw_log = _format_trace_outputs(out.get("audit_log", []))

    return (
        status_md,
        overlay_or_src,
        findings_rows,
        gr.update(visible=interrupted),
        hitl_rows,
        out.get("scale_px_per_meter"),
        trace_md,
        crop_gallery,
        raw_log,
        new_session,
    )


async def resume_inspection(
    scale_override: Optional[float],
    hitl_df: Any,
    session_state: dict[str, Any],
):
    thread_id = session_state.get("thread_id")
    if not thread_id or not session_state.get("interrupted"):
        return (
            "### No paused inspection thread to resume.",
            None,
            [],
            gr.update(visible=False),
            [],
            "*Nothing resumed.*",
            [],
            [],
            session_state,
        )

    overrides: dict[str, float] = {}
    if scale_override is not None:
        try:
            s_val = float(scale_override)
            if s_val > 0:
                overrides["scale_px_per_meter"] = s_val
        except (TypeError, ValueError):
            pass

    for row in _df_to_rows(hitl_df):
        if len(row) < 4:
            continue
        fid = str(row[0]).strip()
        raw_ov = str(row[3]).strip() if row[3] is not None else ""
        if not fid or raw_ov.lower() in ("", "none", "nan"):
            continue
        try:
            ov_val = float(raw_ov)
            if ov_val <= 0:
                return (
                    f"### Invalid override for `{fid}`: enter a positive width in meters.",
                    None,
                    [],
                    gr.update(visible=True),
                    _df_to_rows(hitl_df),
                    "*Waiting for valid override.*",
                    [],
                    [],
                    session_state,
                )
            overrides[fid] = ov_val
        except ValueError:
            return (
                f"### Invalid number for `{fid}`: `{raw_ov}` (enter meters, e.g. `0.95`).",
                None,
                [],
                gr.update(visible=True),
                _df_to_rows(hitl_df),
                "*Waiting for valid override.*",
                [],
                [],
                session_state,
            )

    if not overrides:
        return (
            "### Enter at least one override (`scale_px_per_meter` or `override_width_m`) before resuming.",
            None,
            [],
            gr.update(visible=True),
            _df_to_rows(hitl_df),
            "*Still paused at human_review.*",
            [],
            [],
            session_state,
        )

    mode = session_state.get("mode") or resolve_mode()
    cfg = {"configurable": {"thread_id": thread_id}}
    try:
        async with open_tool_client(mode=mode) as tools:
            graph = build_graph(tools, checkpointer=_CHECKPOINTER)
            out = await graph.ainvoke(Command(resume=overrides), config=cfg)
    except Exception as exc:
        return (
            f"### Resume Error\n`{type(exc).__name__}: {exc}`",
            None,
            [],
            gr.update(visible=True),
            _df_to_rows(hitl_df),
            f"Error resuming thread `{thread_id}`.",
            [],
            [],
            session_state,
        )

    artifacts = list(set(session_state.get("artifacts", []) + _collect_artifact_paths(out)))
    updated_session = {
        "thread_id": thread_id,
        "mode": mode,
        "artifacts": artifacts,
        "interrupted": False,
    }
    status_md = _format_status_md(out, mode, thread_id, interrupted=False)
    overlay_path = out.get("overlay_path") or out.get("working_image_path")
    findings_rows = _findings_to_table(out.get("findings", []))
    trace_md, crop_gallery, raw_log = _format_trace_outputs(out.get("audit_log", []))

    return (
        status_md,
        overlay_path,
        findings_rows,
        gr.update(visible=False),
        [],
        trace_md,
        crop_gallery,
        raw_log,
        updated_session,
    )


def reset_session(session_state: dict[str, Any]):
    _safe_unlink(session_state.get("artifacts", []))
    return (
        None,
        "### Ready\nUpload a floorplan or click a sample layout to run the inspector.",
        None,
        [],
        gr.update(visible=False),
        [],
        None,
        "*Run an inspection in Tab 1 to view the MCP tool trace.*",
        [],
        [],
        {"thread_id": None, "artifacts": [], "interrupted": False},
    )


def build_ui() -> gr.Blocks:
    samples = _ensure_samples()
    eval_comp_md, eval_cat_md, eval_miss_md, eval_meta = _load_eval_scorecard()
    runtime_mode = resolve_mode()

    with gr.Blocks(title="Spatial Inspector MCP") as demo:
        session_state = gr.State({"thread_id": None, "artifacts": [], "interrupted": False})

        gr.Markdown(
            f"# Spatial Inspector — Self-Correcting Vision MCP Agent\n"
            f"Pure OpenCV + RapidOCR perception exposed via **FastMCP** and orchestrated by **LangGraph** "
            f"(bounded ROI retries, OCR-vs-scale cross-check, and `interrupt()` escalation). "
            f"Active tool mode: **`{runtime_mode}`**."
        )

        with gr.Tabs():
            # ---------------- Tab 1: Spatial Inspector ----------------
            with gr.Tab("1. Spatial Inspector"):
                with gr.Row():
                    with gr.Column(scale=5):
                        image_input = gr.Image(type="filepath", label="Floorplan Image")
                        if samples:
                            gr.Markdown("**Quick Samples** *(synthetic Tier 1 demos)*")
                            with gr.Row():
                                for label, path in list(samples.items())[:4]:
                                    btn = gr.Button(label, size="sm")
                                    btn.click(fn=lambda p=path: p, outputs=image_input)
                            with gr.Row():
                                for label, path in list(samples.items())[4:]:
                                    btn = gr.Button(label, size="sm")
                                    btn.click(fn=lambda p=path: p, outputs=image_input)

                        rule_slider = gr.Slider(
                            minimum=0.75,
                            maximum=1.20,
                            step=0.01,
                            value=0.90,
                            label="Minimum Door Clearance Rule (m)",
                        )
                        with gr.Row():
                            recrop_toggle = gr.Checkbox(
                                value=True,
                                label="Enable Self-Correction Loop",
                            )
                            retry_slider = gr.Slider(
                                minimum=0,
                                maximum=3,
                                step=1,
                                value=2,
                                label="Max Retries per ROI",
                            )
                        with gr.Row():
                            run_btn = gr.Button("Run Inspection", variant="primary")
                            reset_btn = gr.Button("Reset Session")

                    with gr.Column(scale=7):
                        status_md = gr.Markdown(
                            "### Ready\nUpload a floorplan or click a sample layout to run the inspector."
                        )
                        overlay_out = gr.Image(
                            type="filepath",
                            label="Annotated Overlay (or working plan while paused)",
                        )
                        findings_out = gr.Dataframe(
                            headers=["finding_id", "status", "measured_m", "threshold_m", "confidence", "reason"],
                            interactive=False,
                            label="Findings",
                        )

                        with gr.Group(visible=False) as hitl_panel:
                            gr.Markdown(
                                "#### Human Review Required (`human_review` interrupt)\n"
                                "Provide a **Scale Override** (recomputes all doors from pixel widths) "
                                "and/or enter **override_width_m** values for specific doors, then resume."
                            )
                            scale_override_in = gr.Number(
                                value=None,
                                label="Optional Scale Override (px / meter)",
                            )
                            hitl_df = gr.Dataframe(
                                headers=["finding_id", "current_status", "measured_m", "override_width_m", "reason"],
                                interactive=True,
                                label="Per-Door Override Table (edit override_width_m in meters)",
                            )
                            resume_btn = gr.Button("Resume Graph & Finalize Overlay", variant="primary")

            # ---------------- Tab 2: MCP Tool Trace ----------------
            with gr.Tab("2. MCP Tool Trace"):
                trace_md = gr.Markdown("*Run an inspection in Tab 1 to view the MCP tool trace.*")
                crop_gallery = gr.Gallery(
                    label="Enhancement & Re-Crop Artifacts (Deskew / CLAHE / Binarize / Pad)",
                    columns=3,
                    object_fit="contain",
                )
                with gr.Accordion("Raw audit_log JSON", open=False):
                    raw_log_json = gr.JSON(label="Graph audit_log")

            # ---------------- Tab 3: Eval Scorecard ----------------
            with gr.Tab("3. Eval Scorecard"):
                gr.Markdown(eval_comp_md)
                gr.Markdown(eval_cat_md)
                gr.Markdown(eval_miss_md)
                with gr.Accordion("Raw Scorecard Metadata (eval/results.json)", open=False):
                    gr.JSON(value=eval_meta, label="Eval Summary JSON")

        run_btn.click(
            fn=run_inspection,
            inputs=[image_input, rule_slider, recrop_toggle, retry_slider, session_state],
            outputs=[
                status_md,
                overlay_out,
                findings_out,
                hitl_panel,
                hitl_df,
                scale_override_in,
                trace_md,
                crop_gallery,
                raw_log_json,
                session_state,
            ],
        )
        resume_btn.click(
            fn=resume_inspection,
            inputs=[scale_override_in, hitl_df, session_state],
            outputs=[
                status_md,
                overlay_out,
                findings_out,
                hitl_panel,
                hitl_df,
                trace_md,
                crop_gallery,
                raw_log_json,
                session_state,
            ],
        )
        reset_btn.click(
            fn=reset_session,
            inputs=[session_state],
            outputs=[
                image_input,
                status_md,
                overlay_out,
                findings_out,
                hitl_panel,
                hitl_df,
                scale_override_in,
                trace_md,
                crop_gallery,
                raw_log_json,
                session_state,
            ],
        )

    return demo


demo = build_ui()

if __name__ == "__main__":
    allowed = [str(_BASE_TMP_DIR.resolve())]
    if _GENERATED_DIR.exists():
        allowed.append(str(_GENERATED_DIR.resolve()))
    server_name = os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
    port_raw = os.getenv("PORT") or os.getenv("GRADIO_SERVER_PORT")
    server_port = int(port_raw) if port_raw else None
    share = os.getenv("GRADIO_SHARE", "").lower() in ("1", "true", "yes")
    demo.launch(
        server_name=server_name,
        server_port=server_port,
        share=share,
        allowed_paths=allowed,
    )
