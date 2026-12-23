"""Self-correcting spatial inspection graph built on LangGraph."""

import math
import operator
import time
from typing import Annotated, Any, Literal, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import interrupt

from src.schemas import Finding
from src.tool_adapter import SpatialToolClient
from src.vision_core import parse_dimension_to_meters

RETRY_STRATEGIES = ["upscale_clahe", "binarize", "pad_expand"]
CONF_THRESHOLD = 0.78
SCALE_CONF_THRESHOLD = 0.65


class InspectorState(TypedDict):
    request_id: str
    image_path: str
    working_image_path: str
    rule_min_door_m: float
    quality: dict[str, Any]
    scale_px_per_meter: Optional[float]
    scale_confidence: float
    scale_label: str
    scale_bar_roi: Optional[dict[str, Any]]
    rois: list[dict[str, Any]]
    findings: list[dict[str, Any]]
    global_retries: int
    max_retries: int
    enable_recrop: bool
    human_overrides: dict[str, float]
    overlay_path: str
    audit_log: Annotated[list[dict[str, Any]], operator.add]


def make_initial_state(
    image_path: str,
    request_id: str = "req_001",
    rule_min_door_m: float = 0.90,
    max_retries: int = 2,
    enable_recrop: bool = True,
) -> InspectorState:
    return {
        "request_id": request_id,
        "image_path": image_path,
        "working_image_path": image_path,
        "rule_min_door_m": float(rule_min_door_m),
        "quality": {},
        "scale_px_per_meter": None,
        "scale_confidence": 0.0,
        "scale_label": "",
        "scale_bar_roi": None,
        "rois": [],
        "findings": [],
        "global_retries": 0,
        "max_retries": int(max_retries),
        "enable_recrop": bool(enable_recrop),
        "human_overrides": {},
        "overlay_path": "",
        "audit_log": [],
    }


def _bbox_center(b: dict[str, float]) -> tuple[float, float]:
    return (b["x1"] + b["x2"]) / 2.0, (b["y1"] + b["y2"]) / 2.0


def _point_in_bbox(px: float, py: float, b: dict[str, float], pad: float = 0.015) -> bool:
    return (b["x1"] - pad) <= px <= (b["x2"] + pad) and (b["y1"] - pad) <= py <= (b["y2"] + pad)


def _pair_doorways_to_text(
    doorways: list[dict[str, Any]],
    text_rois: list[dict[str, Any]],
    scale_bars: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    scale_boxes = [sb["bbox"] for sb in scale_bars]
    usable_text = []
    for t in text_rois:
        cx, cy = _bbox_center(t["bbox"])
        if any(_point_in_bbox(cx, cy, sb) for sb in scale_boxes):
            continue
        usable_text.append(t)

    paired: list[dict[str, Any]] = []
    for d in doorways:
        dcx, dcy = _bbox_center(d["bbox"])
        best_t: Optional[dict[str, Any]] = None
        best_score = float("inf")
        for t in usable_text:
            tcx, tcy = _bbox_center(t["bbox"])
            dist = math.hypot(tcx - dcx, tcy - dcy)
            if dist > 0.16:
                continue
            parsed_m, _ = parse_dimension_to_meters(t.get("label", ""))
            # Slight distance preference for text already resembling a linear dimension
            score = dist * (0.7 if parsed_m is not None else 1.0)
            if score < best_score:
                best_score = score
                best_t = t

        gap_px = max(float(d["pixel_width"]), float(d["pixel_height"]))
        text_bbox_list = (
            [
                best_t["bbox"]["x1"],
                best_t["bbox"]["y1"],
                best_t["bbox"]["x2"],
                best_t["bbox"]["y2"],
            ]
            if best_t
            else None
        )
        seed_text = best_t.get("label", "") if best_t else ""
        seed_conf = float(best_t.get("confidence", 0.0)) if best_t else 0.0
        seed_m, _ = parse_dimension_to_meters(seed_text)
        has_strong_seed = (seed_m is not None) and (seed_conf >= CONF_THRESHOLD)
        paired.append(
            {
                "roi_id": d["region_id"],
                "bbox": d["bbox"],
                "gap_px": gap_px,
                "text_bbox": text_bbox_list,
                "crop_path": None,
                "ocr_text": seed_text if seed_m is not None else "",
                "ocr_meters": seed_m,
                "confidence": seed_conf if seed_m is not None else 0.0,
                "retry_count": 0,
                "strategy_used": "full_image_ocr" if has_strong_seed else "raw",
                "attempted_ops": [],
                "needs_ocr": (text_bbox_list is not None) and (not has_strong_seed),
            }
        )
    return paired


def build_graph(tools: SpatialToolClient, checkpointer=None):
    """Compile the self-correcting spatial inspector StateGraph bound to tools."""

    async def quality_gate_node(state: InspectorState) -> dict[str, Any]:
        t0 = time.perf_counter()
        q = await tools.assess_image_quality(state["working_image_path"])
        return {
            "quality": q,
            "audit_log": [
                {
                    "node": "quality_gate",
                    "tool": "assess_image_quality",
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "output": q,
                }
            ],
        }

    async def global_enhance_node(state: InspectorState) -> dict[str, Any]:
        t0 = time.perf_counter()
        issues = set(state["quality"].get("issues", []))
        working = state["working_image_path"]
        ops_applied: list[str] = []

        if "skewed" in issues:
            res = await tools.crop_and_enhance_roi(
                working, [0.0, 0.0, 1.0, 1.0], strategy="deskew"
            )
            if res.get("ok") and res.get("crop_path"):
                working = res["crop_path"]
                ops_applied.extend(res.get("applied_ops", ["deskew"]))

        if "blurry" in issues or "low_contrast" in issues:
            res = await tools.crop_and_enhance_roi(
                working, [0.0, 0.0, 1.0, 1.0], strategy="upscale_clahe"
            )
            if res.get("ok") and res.get("crop_path"):
                working = res["crop_path"]
                ops_applied.extend(res.get("applied_ops", ["upscale_clahe"]))

        post_q = await tools.assess_image_quality(working)
        return {
            "working_image_path": working,
            "quality": post_q,
            "global_retries": state["global_retries"] + 1,
            "audit_log": [
                {
                    "node": "global_enhance",
                    "tool": "crop_and_enhance_roi",
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "applied_ops": ops_applied,
                    "pre_issues": sorted(issues),
                    "post_quality": {
                        "pass_quality": post_q.get("pass_quality"),
                        "issues": post_q.get("issues"),
                        "blur_score": post_q.get("blur_score"),
                        "contrast_std": post_q.get("contrast_std"),
                        "skew_angle_deg": post_q.get("skew_angle_deg"),
                    },
                    "working_image_path": working,
                }
            ],
        }

    async def detect_layout_node(state: InspectorState) -> dict[str, Any]:
        t0 = time.perf_counter()
        det = await tools.detect_scale_and_regions(state["working_image_path"])
        scale_bars = det.get("scale_bars", [])
        scale_bar_roi: Optional[dict[str, Any]] = None
        if scale_bars:
            sb = scale_bars[0]
            scale_bar_roi = {
                "roi_id": sb["region_id"],
                "bbox": [
                    sb["bbox"]["x1"],
                    sb["bbox"]["y1"],
                    sb["bbox"]["x2"],
                    sb["bbox"]["y2"],
                ],
                "pixel_width": float(sb["pixel_width"]),
                "crop_path": None,
                "retry_count": 0,
                "attempted_ops": [],
                "needs_ocr": False,
            }

        rois = _pair_doorways_to_text(
            det.get("doorways", []), det.get("text_rois", []), scale_bars
        )
        return {
            "scale_px_per_meter": det.get("scale_px_per_meter"),
            "scale_confidence": float(det.get("scale_confidence", 0.0)),
            "scale_label": det.get("scale_label", ""),
            "scale_bar_roi": scale_bar_roi,
            "rois": rois,
            "audit_log": [
                {
                    "node": "detect_layout",
                    "tool": "detect_scale_and_regions",
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "scale_px_per_meter": det.get("scale_px_per_meter"),
                    "scale_confidence": det.get("scale_confidence"),
                    "scale_label": det.get("scale_label"),
                    "doorways_found": len(rois),
                    "text_rois_found": len(det.get("text_rois", [])),
                    "scale_bars_found": len(scale_bars),
                    "notes": det.get("notes", []),
                }
            ],
        }

    async def extract_dimensions_node(state: InspectorState) -> dict[str, Any]:
        t0 = time.perf_counter()
        scale_px_per_m = state["scale_px_per_meter"]
        scale_conf = state["scale_confidence"]
        scale_label = state["scale_label"]
        scale_bar_roi = dict(state["scale_bar_roi"]) if state["scale_bar_roi"] else None
        ocr_events: list[dict[str, Any]] = []

        # Retry OCR on scale bar ROI if targeted_recrop queued it
        if scale_bar_roi and scale_bar_roi.get("needs_ocr"):
            sb_res = await tools.read_dimension_ocr(
                image_path=state["working_image_path"],
                crop_path=scale_bar_roi.get("crop_path"),
                roi_id=scale_bar_roi["roi_id"],
                bbox=None if scale_bar_roi.get("crop_path") else scale_bar_roi["bbox"],
            )
            ocr_events.append(sb_res)
            parsed_m = sb_res.get("parsed_meters")
            conf = float(sb_res.get("confidence", 0.0))
            if parsed_m and parsed_m > 0 and conf >= 0.45 and conf >= scale_conf:
                scale_px_per_m = round(scale_bar_roi["pixel_width"] / parsed_m, 3)
                scale_conf = conf
                scale_label = sb_res.get("raw_text", "")
            scale_bar_roi["needs_ocr"] = False

        updated_rois: list[dict[str, Any]] = []
        for roi in state["rois"]:
            cur = dict(roi)
            if cur.get("needs_ocr"):
                res = await tools.read_dimension_ocr(
                    image_path=state["working_image_path"],
                    crop_path=cur.get("crop_path"),
                    roi_id=cur["roi_id"],
                    bbox=None if cur.get("crop_path") else cur.get("text_bbox"),
                )
                ocr_events.append(res)
                new_conf = float(res.get("confidence", 0.0))
                new_m = res.get("parsed_meters")
                # Preserve a stronger parsed reading if a retry degraded OCR quality
                if cur.get("ocr_meters") is None or (new_m is not None and new_conf >= cur["confidence"]):
                    cur["ocr_text"] = res.get("raw_text", "")
                    cur["ocr_meters"] = new_m
                    cur["confidence"] = new_conf
                cur["needs_ocr"] = False
            updated_rois.append(cur)

        return {
            "scale_px_per_meter": scale_px_per_m,
            "scale_confidence": scale_conf,
            "scale_label": scale_label,
            "scale_bar_roi": scale_bar_roi,
            "rois": updated_rois,
            "audit_log": [
                {
                    "node": "extract_dimensions",
                    "tool": "read_dimension_ocr",
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "calls": len(ocr_events),
                    "results": [
                        {
                            "roi_id": e.get("roi_id"),
                            "raw_text": e.get("raw_text"),
                            "parsed_meters": e.get("parsed_meters"),
                            "confidence": e.get("confidence"),
                            "crop_path": e.get("crop_path"),
                        }
                        for e in ocr_events
                    ],
                }
            ],
        }

    async def cross_check_math_node(state: InspectorState) -> dict[str, Any]:
        t0 = time.perf_counter()
        findings: list[dict[str, Any]] = []
        rule_text = f"min_door_width >= {state['rule_min_door_m']:.2f}m"

        for roi in state["rois"]:
            clr = await tools.measure_spatial_clearance(
                pixel_distance=roi["gap_px"],
                scale_px_per_meter=state["scale_px_per_meter"],
                rule_min_m=state["rule_min_door_m"],
                roi_id=roi["roi_id"],
                label=roi.get("ocr_text", ""),
                ocr_reported_m=roi.get("ocr_meters"),
                scale_confidence=state["scale_confidence"],
            )
            finding = Finding(
                finding_id=roi["roi_id"],
                rule=rule_text,
                status=clr["status"],
                measured_m=clr["measured_m"],
                threshold_m=state["rule_min_door_m"],
                confidence=clr["confidence"],
                bbox=roi["bbox"],
                reason=clr["reason"],
            )
            findings.append(finding.model_dump(mode="json"))

        if not findings:
            findings.append(
                Finding(
                    finding_id="layout_empty",
                    rule=rule_text,
                    status="uncertain",
                    measured_m=None,
                    threshold_m=state["rule_min_door_m"],
                    confidence=0.0,
                    bbox={"x1": 0.05, "y1": 0.05, "x2": 0.95, "y2": 0.95},
                    reason="No doorway wall gaps detected; escalate for manual inspection.",
                ).model_dump(mode="json")
            )

        return {
            "findings": findings,
            "audit_log": [
                {
                    "node": "cross_check_math",
                    "tool": "measure_spatial_clearance",
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "findings": findings,
                }
            ],
        }

    async def targeted_recrop_node(state: InspectorState) -> dict[str, Any]:
        t0 = time.perf_counter()
        recrop_events: list[dict[str, Any]] = []
        scale_bar_roi = dict(state["scale_bar_roi"]) if state["scale_bar_roi"] else None

        if (
            scale_bar_roi
            and (
                state["scale_px_per_meter"] is None
                or state["scale_confidence"] < SCALE_CONF_THRESHOLD
            )
            and scale_bar_roi["retry_count"] < state["max_retries"]
        ):
            attempted = list(scale_bar_roi.get("attempted_ops", []))
            strategy = next((s for s in RETRY_STRATEGIES if s not in attempted), "binarize")
            res = await tools.crop_and_enhance_roi(
                state["working_image_path"], scale_bar_roi["bbox"], strategy=strategy
            )
            if res.get("ok") and res.get("crop_path"):
                scale_bar_roi["crop_path"] = res["crop_path"]
                scale_bar_roi["needs_ocr"] = True
            attempted.append(strategy)
            scale_bar_roi["attempted_ops"] = attempted
            scale_bar_roi["retry_count"] += 1
            recrop_events.append(
                {
                    "roi_id": scale_bar_roi["roi_id"],
                    "strategy": strategy,
                    "retry": scale_bar_roi["retry_count"],
                    "crop_path": res.get("crop_path"),
                    "pre_blur": res.get("pre_blur_score"),
                    "post_blur": res.get("post_blur_score"),
                }
            )

        finding_map = {f["finding_id"]: f for f in state["findings"]}
        updated_rois: list[dict[str, Any]] = []
        for roi in state["rois"]:
            cur = dict(roi)
            f = finding_map.get(cur["roi_id"], {})
            mismatch = "mismatch" in f.get("reason", "").lower()
            weak_ocr = cur["text_bbox"] is not None and (
                cur["confidence"] < CONF_THRESHOLD or cur["ocr_meters"] is None or mismatch
            )
            if weak_ocr and cur["retry_count"] < state["max_retries"]:
                attempted = list(cur.get("attempted_ops", []))
                strategy = next((s for s in RETRY_STRATEGIES if s not in attempted), "binarize")
                res = await tools.crop_and_enhance_roi(
                    state["working_image_path"], cur["text_bbox"], strategy=strategy
                )
                if res.get("ok") and res.get("crop_path"):
                    cur["crop_path"] = res["crop_path"]
                    cur["strategy_used"] = strategy
                    cur["needs_ocr"] = True
                attempted.append(strategy)
                cur["attempted_ops"] = attempted
                cur["retry_count"] += 1
                recrop_events.append(
                    {
                        "roi_id": cur["roi_id"],
                        "strategy": strategy,
                        "retry": cur["retry_count"],
                        "crop_path": res.get("crop_path"),
                        "pre_blur": res.get("pre_blur_score"),
                        "post_blur": res.get("post_blur_score"),
                    }
                )
            updated_rois.append(cur)

        return {
            "scale_bar_roi": scale_bar_roi,
            "rois": updated_rois,
            "audit_log": [
                {
                    "node": "targeted_recrop",
                    "tool": "crop_and_enhance_roi",
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "events": recrop_events,
                }
            ],
        }

    def human_review_node(state: InspectorState) -> dict[str, Any]:
        """Isolated interrupt node: zero tool calls before interrupt()."""
        unresolved = [f for f in state["findings"] if f["status"] == "uncertain"]
        decision = interrupt(
            {
                "message": "Low-confidence or missing-scale findings require human verification.",
                "scale_px_per_meter": state["scale_px_per_meter"],
                "items": unresolved,
            }
        )
        overrides = decision if isinstance(decision, dict) else {}
        return {
            "human_overrides": overrides,
            "audit_log": [{"node": "human_review", "overrides": overrides}],
        }

    async def finalize_report_node(state: InspectorState) -> dict[str, Any]:
        t0 = time.perf_counter()
        overrides = state.get("human_overrides", {}) or {}
        rule_min = state["rule_min_door_m"]
        scale_override = overrides.get("scale_px_per_meter")

        final_findings: list[dict[str, Any]] = []
        roi_map = {r["roi_id"]: r for r in state["rois"]}
        for raw_f in state["findings"]:
            f = dict(raw_f)
            fid = f["finding_id"]
            if fid in overrides and overrides[fid] is not None:
                val = float(overrides[fid])
                f["measured_m"] = round(val, 4)
                f["status"] = "pass" if val >= rule_min else "fail"
                f["confidence"] = 1.0
                f["reason"] = f"Human override: {val:.2f}m vs min {rule_min:.2f}m."
            elif scale_override and fid in roi_map:
                clr = await tools.measure_spatial_clearance(
                    pixel_distance=roi_map[fid]["gap_px"],
                    scale_px_per_meter=float(scale_override),
                    rule_min_m=rule_min,
                    roi_id=fid,
                    scale_confidence=1.0,
                )
                f["measured_m"] = clr["measured_m"]
                f["status"] = clr["status"]
                f["confidence"] = 1.0
                f["reason"] = f"Human scale override ({scale_override} px/m): {clr['reason']}"
            final_findings.append(f)

        overlay = await tools.render_annotated_overlay(
            image_path=state["working_image_path"],
            findings=final_findings,
            request_id=state["request_id"],
        )
        return {
            "findings": final_findings,
            "overlay_path": overlay.get("overlay_path", ""),
            "audit_log": [
                {
                    "node": "finalize_report",
                    "tool": "render_annotated_overlay",
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "overlay_path": overlay.get("overlay_path", ""),
                    "legend_counts": overlay.get("legend_counts", {}),
                }
            ],
        }

    def route_after_quality(state: InspectorState) -> Literal["global_enhance", "detect_layout"]:
        q = state["quality"]
        fixable = {"skewed", "blurry", "low_contrast"} & set(q.get("issues", []))
        if (
            state["enable_recrop"]
            and not q.get("pass_quality", True)
            and fixable
            and state["global_retries"] < 1
        ):
            return "global_enhance"
        return "detect_layout"

    def route_after_check(
        state: InspectorState,
    ) -> Literal["targeted_recrop", "human_review", "finalize_report"]:
        if state["enable_recrop"]:
            sb = state["scale_bar_roi"]
            if (
                sb
                and (
                    state["scale_px_per_meter"] is None
                    or state["scale_confidence"] < SCALE_CONF_THRESHOLD
                )
                and sb["retry_count"] < state["max_retries"]
            ):
                return "targeted_recrop"

            # If no scale bar exists at all, do not burn retries on doorways
            if state["scale_px_per_meter"] is not None:
                finding_map = {f["finding_id"]: f for f in state["findings"]}
                for r in state["rois"]:
                    f = finding_map.get(r["roi_id"], {})
                    mismatch = "mismatch" in f.get("reason", "").lower()
                    weak = r["text_bbox"] is not None and (
                        r["confidence"] < CONF_THRESHOLD or r["ocr_meters"] is None or mismatch
                    )
                    if weak and r["retry_count"] < state["max_retries"]:
                        return "targeted_recrop"

        if any(f["status"] == "uncertain" for f in state["findings"]):
            return "human_review"
        return "finalize_report"

    builder = StateGraph(InspectorState)
    builder.add_node("quality_gate", quality_gate_node)
    builder.add_node("global_enhance", global_enhance_node)
    builder.add_node("detect_layout", detect_layout_node)
    builder.add_node("extract_dimensions", extract_dimensions_node)
    builder.add_node("cross_check_math", cross_check_math_node)
    builder.add_node("targeted_recrop", targeted_recrop_node)
    builder.add_node("human_review", human_review_node)
    builder.add_node("finalize_report", finalize_report_node)

    builder.set_entry_point("quality_gate")
    builder.add_conditional_edges("quality_gate", route_after_quality)
    builder.add_edge("global_enhance", "detect_layout")
    builder.add_edge("detect_layout", "extract_dimensions")
    builder.add_edge("extract_dimensions", "cross_check_math")
    builder.add_conditional_edges("cross_check_math", route_after_check)
    builder.add_edge("targeted_recrop", "extract_dimensions")
    builder.add_edge("human_review", "finalize_report")
    builder.add_edge("finalize_report", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())
