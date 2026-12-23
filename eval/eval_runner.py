"""Reproducible evaluation harness: Baseline B (linear CV) vs System C (MCP + LangGraph).

Runs 100% free and offline over a single persistent FastMCP stdio session and writes
structured metrics + per-sample audit rows to eval/results.json for README & Gradio Tab 3.
"""

import argparse
import asyncio
import datetime as dt
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.graph import _pair_doorways_to_text, build_graph, make_initial_state
from src.tool_adapter import SpatialToolClient, open_tool_client


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            rows.append(json.loads(raw))
    return rows


def _bbox_center(bbox: dict[str, float]) -> tuple[float, float]:
    return (float(bbox["x1"]) + float(bbox["x2"])) / 2.0, (
        float(bbox["y1"]) + float(bbox["y2"])
    ) / 2.0


def _match_door_errors(rec: dict[str, Any], findings: list[dict[str, Any]]) -> list[float]:
    """Return absolute width errors (m) for confidently matched doorways."""
    gt_doors = rec.get("doors", [])
    preds = [
        f for f in findings if f.get("measured_m") is not None and f.get("bbox")
    ]
    if not gt_doors or not preds:
        return []

    skew_deg = abs(float(rec.get("skew_deg", 0.0)))
    # Aligned images: match strictly by normalized center proximity (< 0.20)
    if skew_deg <= 0.5 and all("center_norm" in d for d in gt_doors):
        pairs: list[tuple[float, int, int]] = []
        for pi, pred in enumerate(preds):
            pcx, pcy = _bbox_center(pred["bbox"])
            for gi, gt in enumerate(gt_doors):
                gcx, gcy = float(gt["center_norm"][0]), float(gt["center_norm"][1])
                dist = math.hypot(pcx - gcx, pcy - gcy)
                if dist < 0.20:
                    pairs.append((dist, pi, gi))
        pairs.sort(key=lambda t: t[0])
        used_p: set[int] = set()
        used_g: set[int] = set()
        errs: list[float] = []
        for _, pi, gi in pairs:
            if pi in used_p or gi in used_g:
                continue
            used_p.add(pi)
            used_g.add(gi)
            errs.append(abs(float(preds[pi]["measured_m"]) - float(gt_doors[gi]["true_width_m"])))
        return errs

    # Deskewed images expand canvas bounds slightly; use minimum L1 pairing when counts match
    if len(preds) == 2 and len(gt_doors) == 2:
        p0, p1 = float(preds[0]["measured_m"]), float(preds[1]["measured_m"])
        g0, g1 = float(gt_doors[0]["true_width_m"]), float(gt_doors[1]["true_width_m"])
        direct = abs(p0 - g0) + abs(p1 - g1)
        crossed = abs(p0 - g1) + abs(p1 - g0)
        if direct <= crossed:
            return [abs(p0 - g0), abs(p1 - g1)]
        return [abs(p0 - g1), abs(p1 - g0)]

    if len(preds) == len(gt_doors):
        pv = sorted(float(p["measured_m"]) for p in preds)
        gv = sorted(float(g["true_width_m"]) for g in gt_doors)
        return [abs(a - b) for a, b in zip(pv, gv)]
    return []


def _score_prediction(
    rec: dict[str, Any],
    findings: list[dict[str, Any]],
    scale_pred: Optional[float],
    interrupted: bool,
    latency_ms: float,
    global_retries: int,
    recrop_events: int,
    tool_calls: int,
    path_nodes: list[str],
) -> dict[str, Any]:
    rule_min = float(rec.get("rule_min_door_m", 0.90))
    gt_has_violation = bool(rec.get("has_violation", False))
    gt_should_escalate = bool(rec.get("should_escalate", False))
    gt_any_narrow = any(float(d["true_width_m"]) < rule_min for d in rec.get("doors", []))

    pred_escalated = bool(interrupted) or any(f.get("status") == "uncertain" for f in findings)
    pred_has_violation = any(f.get("status") == "fail" for f in findings)
    pred_confident_pass = (not pred_escalated) and (not pred_has_violation) and bool(findings)

    # Safety-critical error: confidently passing any layout with a genuinely narrow door
    false_pass = bool(gt_any_narrow and pred_confident_pass)

    # Exact verdict check for per-category readability
    if gt_should_escalate:
        correct_verdict = pred_escalated
    elif gt_has_violation:
        correct_verdict = pred_has_violation and not pred_escalated
    else:
        correct_verdict = pred_confident_pass

    scale_true = rec.get("scale_px_per_meter")
    scale_recovered = None
    scale_err_pct = None
    if scale_true is not None and float(scale_true) > 0:
        if scale_pred is not None and float(scale_pred) > 0:
            err_pct = abs(float(scale_pred) - float(scale_true)) / float(scale_true) * 100.0
            scale_err_pct = round(err_pct, 2)
            scale_recovered = err_pct <= 10.0
        else:
            scale_recovered = False

    door_errors_m = _match_door_errors(rec, findings)
    return {
        "sample_id": rec["sample_id"],
        "tier": rec.get("tier", "synthetic"),
        "category": rec.get("category", "unknown"),
        "expected_trap": rec.get("expected_trap"),
        "gt_has_violation": gt_has_violation,
        "gt_should_escalate": gt_should_escalate,
        "gt_any_narrow_door": gt_any_narrow,
        "pred_has_violation": pred_has_violation,
        "pred_escalated": pred_escalated,
        "pred_confident_pass": pred_confident_pass,
        "false_pass": false_pass,
        "correct_verdict": correct_verdict,
        "scale_true": scale_true,
        "scale_pred": scale_pred,
        "scale_recovered_10pct": scale_recovered,
        "scale_err_pct": scale_err_pct,
        "door_errors_m": [round(e, 4) for e in door_errors_m],
        "doors_detected": len(findings),
        "latency_ms": round(latency_ms, 1),
        "global_retries": global_retries,
        "recrop_events": recrop_events,
        "total_retries": global_retries + recrop_events,
        "tool_calls": tool_calls,
        "path": path_nodes,
        "findings": [
            {
                "finding_id": f.get("finding_id"),
                "status": f.get("status"),
                "measured_m": f.get("measured_m"),
                "confidence": f.get("confidence"),
                "reason": f.get("reason"),
            }
            for f in findings
        ],
    }


def _aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0, "note": "No samples in this tier yet."}

    n = len(rows)
    tp = sum(1 for r in rows if r["gt_has_violation"] and r["pred_has_violation"])
    fp = sum(1 for r in rows if (not r["gt_has_violation"]) and r["pred_has_violation"])
    fn = sum(1 for r in rows if r["gt_has_violation"] and (not r["pred_has_violation"]))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    narrow_rows = [r for r in rows if r["gt_any_narrow_door"]]
    false_pass_count = sum(1 for r in narrow_rows if r["false_pass"])
    false_pass_rate = false_pass_count / len(narrow_rows) if narrow_rows else 0.0

    trap_rows = [r for r in rows if r["gt_should_escalate"]]
    trap_caught = sum(1 for r in trap_rows if r["pred_escalated"])
    trap_escalation_recall = trap_caught / len(trap_rows) if trap_rows else 0.0

    non_trap_rows = [r for r in rows if not r["gt_should_escalate"]]
    false_esc = sum(1 for r in non_trap_rows if r["pred_escalated"])
    false_escalation_rate = false_esc / len(non_trap_rows) if non_trap_rows else 0.0

    scale_rows = [r for r in rows if r["scale_true"] is not None]
    scale_ok = sum(1 for r in scale_rows if r["scale_recovered_10pct"])
    scale_recovery_rate = scale_ok / len(scale_rows) if scale_rows else 0.0

    all_door_errs = [e for r in rows for e in r["door_errors_m"]]
    dim_mae_m = statistics.mean(all_door_errs) if all_door_errs else None

    latencies = sorted(r["latency_ms"] for r in rows)
    p95_idx = min(len(latencies) - 1, int(math.ceil(0.95 * len(latencies))) - 1)

    by_category: dict[str, dict[str, Any]] = {}
    for r in rows:
        cat = r["category"]
        bucket = by_category.setdefault(
            cat,
            {
                "n": 0,
                "correct_verdict": 0,
                "escalated": 0,
                "false_pass": 0,
                "scale_recovered": 0,
                "scale_expected": 0,
                "latencies": [],
            },
        )
        bucket["n"] += 1
        bucket["correct_verdict"] += int(r["correct_verdict"])
        bucket["escalated"] += int(r["pred_escalated"])
        bucket["false_pass"] += int(r["false_pass"])
        if r["scale_true"] is not None:
            bucket["scale_expected"] += 1
            bucket["scale_recovered"] += int(bool(r["scale_recovered_10pct"]))
        bucket["latencies"].append(r["latency_ms"])

    category_summary = {
        cat: {
            "n": b["n"],
            "correct_verdict": b["correct_verdict"],
            "escalated": b["escalated"],
            "false_pass": b["false_pass"],
            "scale_recovered": f"{b['scale_recovered']}/{b['scale_expected']}",
            "median_latency_ms": round(statistics.median(b["latencies"]), 1),
        }
        for cat, b in sorted(by_category.items())
    }

    return {
        "n": n,
        "verdict_accuracy": round(sum(1 for r in rows if r["correct_verdict"]) / n, 4),
        "violation_tp_fp_fn": {"tp": tp, "fp": fp, "fn": fn},
        "violation_precision": round(precision, 4),
        "violation_recall": round(recall, 4),
        "violation_f1": round(f1, 4),
        "false_pass_rate": round(false_pass_rate, 4),
        "false_pass_count": f"{false_pass_count}/{len(narrow_rows)}",
        "trap_escalation_recall": round(trap_escalation_recall, 4),
        "trap_caught": f"{trap_caught}/{len(trap_rows)}",
        "false_escalation_rate": round(false_escalation_rate, 4),
        "false_escalations": f"{false_esc}/{len(non_trap_rows)}",
        "scale_recovery_rate": round(scale_recovery_rate, 4),
        "scale_recovered": f"{scale_ok}/{len(scale_rows)}",
        "dimension_mae_m": round(dim_mae_m, 4) if dim_mae_m is not None else None,
        "matched_doors_for_mae": len(all_door_errs),
        "median_latency_ms": round(statistics.median(latencies), 1),
        "p95_latency_ms": round(latencies[p95_idx], 1),
        "avg_retries_per_image": round(statistics.mean(r["total_retries"] for r in rows), 3),
        "avg_tool_calls_per_image": round(statistics.mean(r["tool_calls"] for r in rows), 2),
        "by_category": category_summary,
    }


async def _run_baseline_b_sample(tools: SpatialToolClient, rec: dict[str, Any]) -> dict[str, Any]:
    """Baseline B: single-pass linear CV + OCR (no enhance, no recrop, no math cross-check)."""
    t0 = time.perf_counter()
    rule_min = float(rec.get("rule_min_door_m", 0.90))
    det = await tools.detect_scale_and_regions(rec["image_path"])
    tool_calls = 1
    scale_pred = det.get("scale_px_per_meter")

    paired = _pair_doorways_to_text(
        det.get("doorways", []), det.get("text_rois", []), det.get("scale_bars", [])
    )
    findings: list[dict[str, Any]] = []
    for roi in paired:
        ocr_text = ""
        if roi.get("text_bbox") is not None:
            ocr = await tools.read_dimension_ocr(
                image_path=rec["image_path"],
                roi_id=roi["roi_id"],
                bbox=roi["text_bbox"],
            )
            tool_calls += 1
            ocr_text = ocr.get("raw_text", "")

        # Naive linear pass: trusts scale bar directly, does NOT pass ocr_reported_m for cross-check
        clr = await tools.measure_spatial_clearance(
            pixel_distance=roi["gap_px"],
            scale_px_per_meter=scale_pred,
            rule_min_m=rule_min,
            roi_id=roi["roi_id"],
            label=ocr_text,
            ocr_reported_m=None,
            scale_confidence=1.0 if scale_pred else 0.0,
        )
        tool_calls += 1
        findings.append(
            {
                "finding_id": roi["roi_id"],
                "status": clr["status"],
                "measured_m": clr["measured_m"],
                "confidence": clr["confidence"],
                "bbox": roi["bbox"],
                "reason": clr["reason"],
            }
        )

    if not findings:
        findings.append(
            {
                "finding_id": "layout_empty",
                "status": "uncertain",
                "measured_m": None,
                "confidence": 0.0,
                "bbox": {"x1": 0.05, "y1": 0.05, "x2": 0.95, "y2": 0.95},
                "reason": "No doorway wall gaps detected in single linear pass.",
            }
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return _score_prediction(
        rec=rec,
        findings=findings,
        scale_pred=scale_pred,
        interrupted=False,
        latency_ms=elapsed_ms,
        global_retries=0,
        recrop_events=0,
        tool_calls=tool_calls,
        path_nodes=["detect_layout", "read_dimension_ocr", "naive_measure"],
    )


async def _run_system_c_sample(app: Any, rec: dict[str, Any]) -> dict[str, Any]:
    """System C: full self-correcting MCP + LangGraph workflow."""
    sid = rec["sample_id"]
    cfg = {"configurable": {"thread_id": f"eval_c_{sid}"}}
    state = make_initial_state(
        image_path=rec["image_path"],
        request_id=f"eval_{sid}",
        rule_min_door_m=float(rec.get("rule_min_door_m", 0.90)),
        max_retries=2,
        enable_recrop=True,
    )
    t0 = time.perf_counter()
    out = await app.ainvoke(state, config=cfg)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    audit = out.get("audit_log", [])
    path_nodes = [e.get("node", "") for e in audit]
    global_retries = sum(1 for e in audit if e.get("node") == "global_enhance")
    recrop_events = sum(
        len(e.get("events", [])) for e in audit if e.get("node") == "targeted_recrop"
    )
    tool_calls = sum(
        int(e.get("calls", len(e.get("events", [])) if e.get("node") == "targeted_recrop" else 1))
        for e in audit
        if e.get("tool")
    )
    return _score_prediction(
        rec=rec,
        findings=out.get("findings", []),
        scale_pred=out.get("scale_px_per_meter"),
        interrupted="__interrupt__" in out,
        latency_ms=elapsed_ms,
        global_retries=global_retries,
        recrop_events=recrop_events,
        tool_calls=tool_calls,
        path_nodes=path_nodes,
    )


def _print_comparison_table(tier: str, b_sum: dict[str, Any], c_sum: dict[str, Any]) -> None:
    if b_sum.get("n", 0) == 0:
        print(f"\n[{tier.upper()}] No samples found.")
        return

    print(f"\n=== {tier.upper()} TIER (n={b_sum['n']}) ===")
    print(f"{'Metric':<30} | {'Baseline B (Linear)':<20} | {'System C (MCP+LG)':<20}")
    print("-" * 76)
    rows = [
        ("Verdict Accuracy", f"{b_sum['verdict_accuracy']:.1%}", f"{c_sum['verdict_accuracy']:.1%}"),
        ("Violation F1", f"{b_sum['violation_f1']:.3f}", f"{c_sum['violation_f1']:.3f}"),
        (
            "Violation P / R",
            f"{b_sum['violation_precision']:.2f} / {b_sum['violation_recall']:.2f}",
            f"{c_sum['violation_precision']:.2f} / {c_sum['violation_recall']:.2f}",
        ),
        (
            "False-Pass Rate (lower=safer)",
            f"{b_sum['false_pass_rate']:.1%} ({b_sum['false_pass_count']})",
            f"{c_sum['false_pass_rate']:.1%} ({c_sum['false_pass_count']})",
        ),
        (
            "Trap Escalation Recall",
            f"{b_sum['trap_escalation_recall']:.1%} ({b_sum['trap_caught']})",
            f"{c_sum['trap_escalation_recall']:.1%} ({c_sum['trap_caught']})",
        ),
        (
            "False-Escalation Rate",
            f"{b_sum['false_escalation_rate']:.1%} ({b_sum['false_escalations']})",
            f"{c_sum['false_escalation_rate']:.1%} ({c_sum['false_escalations']})",
        ),
        (
            "Scale Recovery (+/-10%)",
            f"{b_sum['scale_recovery_rate']:.1%} ({b_sum['scale_recovered']})",
            f"{c_sum['scale_recovery_rate']:.1%} ({c_sum['scale_recovered']})",
        ),
        (
            "Dimension MAE (m)",
            f"{b_sum['dimension_mae_m']} (n={b_sum['matched_doors_for_mae']})",
            f"{c_sum['dimension_mae_m']} (n={c_sum['matched_doors_for_mae']})",
        ),
        (
            "Median / p95 Latency (ms)",
            f"{b_sum['median_latency_ms']} / {b_sum['p95_latency_ms']}",
            f"{c_sum['median_latency_ms']} / {c_sum['p95_latency_ms']}",
        ),
        (
            "Avg Retries / Calls",
            f"{b_sum['avg_retries_per_image']} / {b_sum['avg_tool_calls_per_image']}",
            f"{c_sum['avg_retries_per_image']} / {c_sum['avg_tool_calls_per_image']}",
        ),
    ]
    for label, vb, vc in rows:
        print(f"{label:<30} | {vb:<20} | {vc:<20}")

    print("\nSystem C by Category:")
    for cat, stats in c_sum["by_category"].items():
        print(
            f"  {cat:<24} n={stats['n']}  correct={stats['correct_verdict']}/{stats['n']}  "
            f"esc={stats['escalated']}  false_pass={stats['false_pass']}  "
            f"scale={stats['scale_recovered']}  med={stats['median_latency_ms']}ms"
        )


async def run_eval(manifest_path: Path, out_path: Path, mode: Optional[str]) -> dict[str, Any]:
    records = _load_manifest(manifest_path)
    if not records:
        raise SystemExit(f"Manifest is empty: {manifest_path}")

    b_results: list[dict[str, Any]] = []
    c_results: list[dict[str, Any]] = []

    print(f"Running evaluation on {len(records)} samples (tool_mode={mode or 'auto'})...")
    async with open_tool_client(mode=mode) as tools:
        app = build_graph(tools)
        for idx, rec in enumerate(records, start=1):
            b_row = await _run_baseline_b_sample(tools, rec)
            c_row = await _run_system_c_sample(app, rec)
            b_results.append(b_row)
            c_results.append(c_row)
            mark = "OK" if c_row["correct_verdict"] else ("FP!" if c_row["false_pass"] else "MISS")
            print(
                f"  [{idx:02d}/{len(records):02d}] {rec['sample_id']:<36} "
                f"B={'OK' if b_row['correct_verdict'] else 'MISS':<4} | "
                f"C={mark:<4} (retries={c_row['total_retries']}, {c_row['latency_ms']:.0f}ms)"
            )

    def _tier_summary(all_rows: list[dict[str, Any]], tier: str) -> dict[str, Any]:
        return _aggregate_metrics([r for r in all_rows if r["tier"] == tier])

    payload = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "manifest_path": str(manifest_path).replace("\\", "/"),
        "tool_mode": mode or "auto",
        "systems": {
            "baseline_a_single_shot_vlm": {
                "status": "skipped",
                "note": "Offline free-tier run; add a free-tier VLM API adapter when benchmarking external VLMs.",
            },
            "baseline_b_linear_cv": {
                "synthetic": _tier_summary(b_results, "synthetic"),
                "real": _tier_summary(b_results, "real"),
            },
            "system_c_mcp_langgraph": {
                "synthetic": _tier_summary(c_results, "synthetic"),
                "real": _tier_summary(c_results, "real"),
            },
        },
        "per_sample": {
            "baseline_b_linear_cv": b_results,
            "system_c_mcp_langgraph": c_results,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    _print_comparison_table(
        "synthetic",
        payload["systems"]["baseline_b_linear_cv"]["synthetic"],
        payload["systems"]["system_c_mcp_langgraph"]["synthetic"],
    )
    if payload["systems"]["system_c_mcp_langgraph"]["real"].get("n", 0) > 0:
        _print_comparison_table(
            "real",
            payload["systems"]["baseline_b_linear_cv"]["real"],
            payload["systems"]["system_c_mcp_langgraph"]["real"],
        )

    misses = [r for r in c_results if not r["correct_verdict"]]
    if misses:
        print(f"\nSystem C non-exact verdicts ({len(misses)}):")
        for m in misses:
            print(
                f"  - {m['sample_id']}: esc={m['pred_escalated']} vio={m['pred_has_violation']} "
                f"false_pass={m['false_pass']} scale={m['scale_pred']} (true={m['scale_true']})"
            )

    print(f"\nSaved full scorecard -> {out_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Baseline B vs System C on manifest.jsonl.")
    parser.add_argument("--manifest", default="eval/manifest.jsonl")
    parser.add_argument("--out", default="eval/results.json")
    parser.add_argument("--mode", choices=["mcp", "in_process"], default="mcp")
    args = parser.parse_args()

    asyncio.run(run_eval(Path(args.manifest), Path(args.out), mode=args.mode))


if __name__ == "__main__":
    main()
