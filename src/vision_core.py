import contextlib
import logging
import math
import os
import re
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.schemas import (
    BBox,
    ClearanceResult,
    CropEnhanceResult,
    DetectedRegion,
    DimensionOCRResult,
    EnhanceStrategy,
    Finding,
    ImageQualityReport,
    LayoutDetectionResult,
    OverlayResult,
)

logger = logging.getLogger("spatial_inspector.vision_core")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)
logger.propagate = False

_DEFAULT_ARTIFACT_DIR = Path(
    os.getenv("SPATIAL_TMP_DIR", str(Path(tempfile.gettempdir()) / "spatial_inspector"))
)

# Lazily initialized OCR singleton: (engine_name, engine_obj)
_OCR_BACKEND: Optional[tuple[str, object]] = None
_OCR_INIT_ATTEMPTED = False


def _zero_gpu_if_available(duration: int = 30):
    """Apply @spaces.GPU only when running inside a Hugging Face ZeroGPU Space."""
    if os.getenv("SPACE_ID"):
        try:
            import spaces  # type: ignore

            return spaces.GPU(duration=duration)
        except Exception as exc:
            logger.warning("ZeroGPU decorator unavailable (%s); running on CPU.", exc)

    def _identity(fn):
        return fn

    return _identity


def _sanitize_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", raw.strip())
    return cleaned[:64] or "default"


def _ensure_dir(out_dir: Optional[str]) -> Path:
    target = Path(out_dir) if out_dir else _DEFAULT_ARTIFACT_DIR
    target.mkdir(parents=True, exist_ok=True)
    return target


def _load_image(image_path: str) -> tuple[Optional[np.ndarray], Optional[str]]:
    if not image_path:
        return None, "Empty image_path provided."
    path = Path(image_path)
    if not path.is_file():
        return None, f"Image file not found: {image_path}"
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None, f"OpenCV failed to decode image: {image_path}"
    return img, None


def _compute_blur_score(gray: np.ndarray) -> float:
    if gray.size == 0:
        return 0.0
    return round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)


def _estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate dominant floorplan wall tilt relative to nearest cardinal axis (deg)."""
    h, w = gray.shape[:2]
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    min_len = max(35, int(0.08 * min(h, w)))
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=60,
        minLineLength=min_len,
        maxLineGap=10,
    )
    if lines is None or lines.size == 0:
        return 0.0

    angles: list[float] = []
    for raw_line in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = (int(v) for v in raw_line)
        dx = x2 - x1
        dy = y2 - y1
        if math.hypot(dx, dy) < min_len:
            continue
        angle = math.degrees(math.atan2(dy, dx))
        # Wrap to [-45, +45] relative to horizontal or vertical axis
        while angle > 45.0:
            angle -= 90.0
        while angle < -45.0:
            angle += 90.0
        if abs(angle) <= 25.0:
            angles.append(angle)

    if not angles:
        return 0.0
    return round(float(np.median(angles)), 2)


def _rotate_keep_bounds(img: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate image by angle_deg (CCW positive) expanding canvas with white border."""
    if abs(angle_deg) < 0.25:
        return img.copy()
    h, w = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos_a = abs(mat[0, 0])
    sin_a = abs(mat[0, 1])
    new_w = int(math.ceil(h * sin_a + w * cos_a))
    new_h = int(math.ceil(h * cos_a + w * sin_a))
    mat[0, 2] += (new_w / 2.0) - cx
    mat[1, 2] += (new_h / 2.0) - cy
    return cv2.warpAffine(
        img,
        mat,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def _bbox_iou(a: BBox, b: BBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (a.x2 - a.x1) * (a.y2 - a.y1)
    area_b = (b.x2 - b.x1) * (b.y2 - b.y1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def _dedupe_regions(
    regions: list[DetectedRegion], iou_thresh: float = 0.4
) -> list[DetectedRegion]:
    kept: list[DetectedRegion] = []
    ordered = sorted(regions, key=lambda r: (r.confidence, r.area_px), reverse=True)
    for cand in ordered:
        if all(_bbox_iou(cand.bbox, prev.bbox) < iou_thresh for prev in kept):
            kept.append(cand)
    return kept


def _binarize_walls(gray: np.ndarray) -> np.ndarray:
    """Return binary mask where dark structural ink is 255 and background is 0."""
    denoised = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary_inv = cv2.threshold(
        denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    return binary_inv


# ---------------------------------------------------------------------------
# OCR backend loader (redirecting stdout -> stderr to protect MCP stdio)
# ---------------------------------------------------------------------------


def _get_ocr_backend() -> tuple[str, Optional[object]]:
    global _OCR_BACKEND, _OCR_INIT_ATTEMPTED
    if _OCR_INIT_ATTEMPTED:
        return _OCR_BACKEND if _OCR_BACKEND is not None else ("none", None)
    _OCR_INIT_ATTEMPTED = True

    with contextlib.redirect_stdout(sys.stderr):
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            engine = RapidOCR()
            _OCR_BACKEND = ("rapidocr", engine)
            logger.info("Initialized RapidOCR backend (ONNX CPU).")
            return _OCR_BACKEND
        except Exception:
            pass

        try:
            import easyocr  # type: ignore

            use_gpu = bool(os.getenv("SPATIAL_USE_GPU", "0") == "1")
            engine = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)
            _OCR_BACKEND = ("easyocr", engine)
            logger.info("Initialized EasyOCR backend (gpu=%s).", use_gpu)
            return _OCR_BACKEND
        except Exception:
            pass

        try:
            import pytesseract  # type: ignore

            _ = pytesseract.get_tesseract_version()
            _OCR_BACKEND = ("tesseract", pytesseract)
            logger.info("Initialized Tesseract OCR backend.")
            return _OCR_BACKEND
        except Exception:
            pass

    logger.warning(
        "No OCR backend found. Install rapidocr-onnxruntime, easyocr, or pytesseract."
    )
    _OCR_BACKEND = ("none", None)
    return _OCR_BACKEND


@_zero_gpu_if_available(duration=30)
def _run_ocr_boxes(
    img_bgr: np.ndarray,
) -> tuple[str, list[tuple[tuple[int, int, int, int], str, float]]]:
    """Return (engine_name, list of ((x1,y1,x2,y2), text, confidence))."""
    name, engine = _get_ocr_backend()
    if engine is None or name == "none":
        return "none", []

    h, w = img_bgr.shape[:2]
    items: list[tuple[tuple[int, int, int, int], str, float]] = []

    with contextlib.redirect_stdout(sys.stderr):
        try:
            if name == "rapidocr":
                result, _ = engine(img_bgr)  # type: ignore[operator]
                if result:
                    for entry in result:
                        pts, text, conf = entry[0], str(entry[1]).strip(), float(entry[2])
                        if not text:
                            continue
                        xs = [float(p[0]) for p in pts]
                        ys = [float(p[1]) for p in pts]
                        box = (
                            max(0, int(min(xs))),
                            max(0, int(min(ys))),
                            min(w, int(math.ceil(max(xs)))),
                            min(h, int(math.ceil(max(ys)))),
                        )
                        items.append((box, text, max(0.0, min(1.0, conf))))

            elif name == "easyocr":
                result = engine.readtext(img_bgr)  # type: ignore[attr-defined]
                for pts, text, conf in result:
                    clean = str(text).strip()
                    if not clean:
                        continue
                    xs = [float(p[0]) for p in pts]
                    ys = [float(p[1]) for p in pts]
                    box = (
                        max(0, int(min(xs))),
                        max(0, int(min(ys))),
                        min(w, int(math.ceil(max(xs)))),
                        min(h, int(math.ceil(max(ys)))),
                    )
                    items.append((box, clean, max(0.0, min(1.0, float(conf)))))

            elif name == "tesseract":
                rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                data = engine.image_to_data(  # type: ignore[attr-defined]
                    rgb, output_type=engine.Output.DICT, config="--psm 6"
                )
                n = len(data.get("text", []))
                for i in range(n):
                    txt = str(data["text"][i]).strip()
                    conf_raw = float(data["conf"][i])
                    if not txt or conf_raw < 0:
                        continue
                    x, y = int(data["left"][i]), int(data["top"][i])
                    bw, bh = int(data["width"][i]), int(data["height"][i])
                    box = (max(0, x), max(0, y), min(w, x + bw), min(h, y + bh))
                    items.append((box, txt, max(0.0, min(1.0, conf_raw / 100.0))))
        except Exception as exc:
            logger.exception("OCR inference error (%s): %s", name, exc)
            return name, []

    return name, items


def parse_dimension_to_meters(text: str) -> tuple[Optional[float], Optional[str]]:
    """Parse a single linear dimension string (m, cm, mm, ft, in) into meters.

    Returns (None, None) for unparseable text or room-area pairs like '3.2m x 4.0m'.
    """
    if not text:
        return None, None

    norm = (
        text.strip()
        .replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("″", '"')
        .replace("′", "'")
        .replace("×", "x")
    )
    # Normalize decimal commas inside numbers (e.g., "0,92 m" -> "0.92 m")
    norm = re.sub(r"(\d),(\d)", r"\1.\2", norm)

    # Reject compound room dimensions like "3.2m x 4.0m" or "10' x 12'"
    if re.search(
        r"\b\d+(?:\.\d+)?\s*(?:m|cm|mm|ft|in|['\"])?\s*[xX]\s*\d+(?:\.\d+)?", norm
    ):
        return None, None

    # Feet + inches with explicit unit or hyphen: e.g., 12'-6", 3 ft 4 in, 10'-6
    m_ft_in = re.search(
        r"(?<!\d)(\d+)\s*(?:'|ft\.?|feet)\s*[- ]?\s*(\d+(?:\.\d+)?)\s*(?:\"|in\.?|inch(?:es)?)",
        norm,
        re.IGNORECASE,
    ) or re.search(r"(?<!\d)(\d+)\s*'\s*-\s*(\d+(?:\.\d+)?)(?!\d)", norm)
    if m_ft_in:
        feet = float(m_ft_in.group(1))
        inches = float(m_ft_in.group(2))
        meters = feet * 0.3048 + inches * 0.0254
        return (round(meters, 4), "ft_in") if 0.05 <= meters <= 200.0 else (None, None)

    patterns = [
        (r"(?<!\d)(\d+(?:\.\d+)?)\s*mm\b", 0.001, "mm"),
        (r"(?<!\d)(\d+(?:\.\d+)?)\s*cm\b", 0.01, "cm"),
        (r"(?<!\d)(\d+(?:\.\d+)?)\s*(?:meters?|metres?|m)\b", 1.0, "m"),
        (r"(?<!\d)(\d+(?:\.\d+)?)\s*(?:'|ft\.?|feet)\b", 0.3048, "ft"),
        (r"(?<!\d)(\d+(?:\.\d+)?)\s*(?:\"|in\.?|inch(?:es)?)\b", 0.0254, "in"),
    ]
    for pattern, scale, unit in patterns:
        match = re.search(pattern, norm, re.IGNORECASE)
        if match:
            meters = float(match.group(1)) * scale
            if 0.05 <= meters <= 200.0:
                return round(meters, 4), unit

    return None, None


# ---------------------------------------------------------------------------
# Public Tool 1: assess_image_quality
# ---------------------------------------------------------------------------


def assess_image_quality(image_path: str) -> dict:
    img, err = _load_image(image_path)
    if err or img is None:
        return ImageQualityReport(
            ok=False, image_path=image_path, error=err or "Unknown read error."
        ).model_dump(mode="json")

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur_score = _compute_blur_score(gray)
    contrast_std = round(float(np.std(gray)), 2)
    skew_angle_deg = _estimate_skew_angle(gray)

    issues: list[str] = []
    if min(w, h) < 400:
        issues.append("low_resolution")
    if blur_score < 80.0:
        issues.append("blurry")
    if contrast_std < 28.0:
        issues.append("low_contrast")
    if abs(skew_angle_deg) > 3.0:
        issues.append("skewed")

    return ImageQualityReport(
        ok=True,
        image_path=image_path,
        width=w,
        height=h,
        blur_score=blur_score,
        contrast_std=contrast_std,
        skew_angle_deg=skew_angle_deg,
        pass_quality=(len(issues) == 0),
        issues=issues,
    ).model_dump(mode="json")


# ---------------------------------------------------------------------------
# Internal geometry detectors for Tool 2
# ---------------------------------------------------------------------------


def _detect_rooms(wall_mask: np.ndarray, w: int, h: int) -> list[DetectedRegion]:
    close_sz = max(9, min(25, int(0.025 * min(w, h))))
    if close_sz % 2 == 0:
        close_sz += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_sz, close_sz))
    sealed = cv2.morphologyEx(wall_mask, cv2.MORPH_CLOSE, kernel)
    interior = cv2.bitwise_not(sealed)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(interior, connectivity=4)
    total_area = float(w * h)
    rooms: list[DetectedRegion] = []
    idx = 0
    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        touches_border = x <= 1 or y <= 1 or (x + bw) >= w - 1 or (y + bh) >= h - 1
        if touches_border:
            continue
        area_ratio = area / total_area
        if 0.015 <= area_ratio <= 0.65:
            idx += 1
            rooms.append(
                DetectedRegion(
                    region_id=f"room_{idx}",
                    kind="room",
                    bbox=BBox.from_pixels(x, y, x + bw, y + bh, w, h),
                    pixel_width=float(bw),
                    pixel_height=float(bh),
                    area_px=area,
                    confidence=0.82,
                )
            )
    return _dedupe_regions(rooms, iou_thresh=0.5)


def _find_1d_wall_gaps(
    active_1d: np.ndarray, min_gap: int, max_gap: int
) -> list[tuple[int, int]]:
    """Find False-runs strictly bounded by True wall runs on both sides."""
    true_idx = np.flatnonzero(active_1d)
    if true_idx.size < 2:
        return []
    first_wall, last_wall = int(true_idx[0]), int(true_idx[-1])
    gaps: list[tuple[int, int]] = []
    in_gap = False
    gap_start = 0
    for pos in range(first_wall, last_wall + 1):
        val = bool(active_1d[pos])
        if not val and not in_gap:
            in_gap = True
            gap_start = pos
        elif val and in_gap:
            gap_len = pos - gap_start
            if min_gap <= gap_len <= max_gap:
                gaps.append((gap_start, pos))
            in_gap = False
    return gaps


def _group_active_indices(indices: np.ndarray, merge_dist: int = 8) -> list[tuple[int, int]]:
    if indices.size == 0:
        return []
    groups: list[tuple[int, int]] = []
    start = prev = int(indices[0])
    for idx in indices[1:]:
        cur = int(idx)
        if cur - prev <= merge_dist:
            prev = cur
        else:
            groups.append((start, prev))
            start = prev = cur
    groups.append((start, prev))
    return groups


def _detect_doorway_gaps(wall_mask: np.ndarray, w: int, h: int) -> list[DetectedRegion]:
    min_dim = min(w, h)
    min_gap = max(14, int(0.02 * min_dim))
    max_gap = max(min_gap + 10, int(0.20 * min_dim))
    pad = max(10, int(0.015 * min_dim))

    h_len = max(20, int(0.05 * w))
    v_len = max(20, int(0.05 * h))
    h_walls = cv2.morphologyEx(
        wall_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
    )
    v_walls = cv2.morphologyEx(
        wall_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
    )

    candidates: list[DetectedRegion] = []
    idx = 0

    # Horizontal wall bands
    h_rows = np.flatnonzero(np.count_nonzero(h_walls, axis=1) >= int(0.12 * w))
    for y0, y1 in _group_active_indices(h_rows):
        strip = np.any(h_walls[y0 : y1 + 1, :] > 0, axis=0)
        for gx1, gx2 in _find_1d_wall_gaps(strip, min_gap, max_gap):
            patch = wall_mask[max(0, y0 - 2) : min(h, y1 + 3), gx1:gx2]
            ink_ratio = float(np.count_nonzero(patch)) / max(1, patch.size)
            if ink_ratio > 0.35:
                continue
            idx += 1
            candidates.append(
                DetectedRegion(
                    region_id=f"door_{idx}",
                    kind="doorway",
                    bbox=BBox.from_pixels(gx1 - pad, y0 - pad, gx2 + pad, y1 + pad, w, h),
                    pixel_width=float(gx2 - gx1),
                    pixel_height=float(max(1, y1 - y0)),
                    area_px=float((gx2 - gx1) * max(1, y1 - y0)),
                    confidence=0.72,
                )
            )

    # Vertical wall bands
    v_cols = np.flatnonzero(np.count_nonzero(v_walls, axis=0) >= int(0.12 * h))
    for x0, x1 in _group_active_indices(v_cols):
        strip = np.any(v_walls[:, x0 : x1 + 1] > 0, axis=1)
        for gy1, gy2 in _find_1d_wall_gaps(strip, min_gap, max_gap):
            patch = wall_mask[gy1:gy2, max(0, x0 - 2) : min(w, x1 + 3)]
            ink_ratio = float(np.count_nonzero(patch)) / max(1, patch.size)
            if ink_ratio > 0.35:
                continue
            idx += 1
            candidates.append(
                DetectedRegion(
                    region_id=f"door_{idx}",
                    kind="doorway",
                    bbox=BBox.from_pixels(x0 - pad, gy1 - pad, x1 + pad, gy2 + pad, w, h),
                    pixel_width=float(max(1, x1 - x0)),
                    pixel_height=float(gy2 - gy1),
                    area_px=float(max(1, x1 - x0) * (gy2 - gy1)),
                    confidence=0.72,
                )
            )

    return _dedupe_regions(candidates, iou_thresh=0.35)


def _detect_scale_bar(
    img_bgr: np.ndarray, wall_mask: np.ndarray, w: int, h: int
) -> tuple[list[DetectedRegion], Optional[float], float, str]:
    """Detect a solid horizontal scale bar in the bottom 22% / top 12% margins."""
    ys, xs = np.nonzero(wall_mask)
    if ys.size > 0 and xs.size > 0:
        cy0, cy1 = int(ys.min()), int(ys.max()) + 1
        cx0, cx1 = int(xs.min()), int(xs.max()) + 1
        ch = max(1, cy1 - cy0)
        cw = max(1, cx1 - cx0)
    else:
        cy0, ch, cw = 0, h, w

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(wall_mask, connectivity=8)
    raw_bars: list[tuple[int, int, int, int, float]] = []
    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        in_margin = (y >= cy0 + int(0.78 * ch)) or (y + bh <= cy0 + int(0.12 * ch))
        if not in_margin:
            continue
        aspect = bw / max(1.0, float(bh))
        fill = area / max(1.0, float(bw * bh))
        if (
            0.05 * cw <= bw <= 0.45 * cw
            and 2 <= bh <= max(20, int(0.03 * ch))
            and 6.0 <= aspect <= 60.0
            and fill >= 0.60
        ):
            raw_bars.append((x, y, bw, bh, fill))

    scale_regions: list[DetectedRegion] = []
    best_px_per_m: Optional[float] = None
    best_conf = 0.0
    best_label = ""

    for idx, (x, y, bw, bh, fill) in enumerate(
        sorted(raw_bars, key=lambda b: b[4], reverse=True)[:3], start=1
    ):
        pad_x = max(16, int(0.2 * bw))
        pad_y_top = max(32, int(0.055 * h))
        pad_y_bot = max(24, int(0.04 * h))
        lx1, ly1 = max(0, x - pad_x), max(0, y - pad_y_top)
        lx2, ly2 = min(w, x + bw + pad_x), min(h, y + bh + pad_y_bot)
        label_crop = img_bgr[ly1:ly2, lx1:lx2]
        _, ocr_items = _run_ocr_boxes(label_crop)
        joined = " ".join(t for _, t, _ in ocr_items).strip()
        meters, _ = parse_dimension_to_meters(joined)
        avg_conf = (
            float(np.mean([c for _, _, c in ocr_items])) if ocr_items else 0.0
        )

        region_conf = round(min(0.99, avg_conf * 0.95), 3) if meters else round(fill * 0.35, 3)
        scale_regions.append(
            DetectedRegion(
                region_id=f"scale_bar_{idx}",
                kind="scale_bar",
                bbox=BBox.from_pixels(lx1, ly1, lx2, ly2, w, h),
                label=joined,
                pixel_width=float(bw),
                pixel_height=float(bh),
                area_px=float(bw * bh),
                confidence=region_conf,
            )
        )
        if meters and avg_conf >= 0.45 and region_conf > best_conf:
            best_px_per_m = round(bw / meters, 3)
            best_conf = region_conf
            best_label = joined

    return scale_regions, best_px_per_m, best_conf, best_label


def _detect_text_rois_morph(wall_mask: np.ndarray, w: int, h: int) -> list[DetectedRegion]:
    """Lightweight morphological fallback to propose text ROIs without an OCR engine."""
    k_w = max(9, int(0.02 * w))
    dilated = cv2.dilate(
        wall_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 3)), iterations=1
    )
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(dilated, connectivity=8)
    rois: list[DetectedRegion] = []
    idx = 0
    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if 20 <= bw <= int(0.28 * w) and 8 <= bh <= int(0.07 * h):
            aspect = bw / max(1.0, float(bh))
            if 1.2 <= aspect <= 12.0:
                idx += 1
                rois.append(
                    DetectedRegion(
                        region_id=f"text_{idx}",
                        kind="text_roi",
                        bbox=BBox.from_pixels(x - 4, y - 4, x + bw + 4, y + bh + 4, w, h),
                        pixel_width=float(bw),
                        pixel_height=float(bh),
                        area_px=float(bw * bh),
                        confidence=0.40,
                    )
                )
    return _dedupe_regions(rois, iou_thresh=0.45)[:20]


# ---------------------------------------------------------------------------
# Public Tool 2: detect_scale_and_regions
# ---------------------------------------------------------------------------


def detect_scale_and_regions(image_path: str) -> dict:
    img, err = _load_image(image_path)
    if err or img is None:
        return LayoutDetectionResult(
            ok=False, image_path=image_path, error=err or "Unknown read error."
        ).model_dump(mode="json")

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    wall_mask = _binarize_walls(gray)

    rooms = _detect_rooms(wall_mask, w, h)
    doorways = _detect_doorway_gaps(wall_mask, w, h)
    scale_bars, scale_px_per_m, scale_conf, scale_label = _detect_scale_bar(
        img, wall_mask, w, h
    )

    notes: list[str] = []
    engine_name, ocr_items = _run_ocr_boxes(img)
    text_rois: list[DetectedRegion] = []
    if ocr_items:
        pad = 6
        for idx, ((x1, y1, x2, y2), txt, conf) in enumerate(ocr_items, start=1):
            text_rois.append(
                DetectedRegion(
                    region_id=f"text_{idx}",
                    kind="text_roi",
                    bbox=BBox.from_pixels(x1 - pad, y1 - pad, x2 + pad, y2 + pad, w, h),
                    label=txt,
                    pixel_width=float(max(1, x2 - x1)),
                    pixel_height=float(max(1, y2 - y1)),
                    area_px=float(max(1, (x2 - x1) * (y2 - y1))),
                    confidence=round(conf, 3),
                )
            )
        notes.append(f"text_rois populated via {engine_name} ({len(text_rois)} hits).")
    else:
        text_rois = _detect_text_rois_morph(wall_mask, w, h)
        notes.append(
            f"OCR returned no boxes (engine={engine_name}); used morphological text ROI fallback."
        )

    if scale_px_per_m is None:
        notes.append("Scale bar not confidently resolved; do not assume a default scale.")

    return LayoutDetectionResult(
        ok=True,
        image_path=image_path,
        width=w,
        height=h,
        scale_px_per_meter=scale_px_per_m,
        scale_confidence=scale_conf,
        scale_label=scale_label,
        rooms=rooms,
        doorways=doorways,
        scale_bars=scale_bars,
        text_rois=text_rois,
        notes=notes,
    ).model_dump(mode="json")


# ---------------------------------------------------------------------------
# Public Tool 3: crop_and_enhance_roi
# ---------------------------------------------------------------------------


def crop_and_enhance_roi(
    image_path: str,
    bbox: list[float],
    strategy: EnhanceStrategy,
    out_dir: Optional[str] = None,
) -> dict:
    valid_strategies = {"upscale_clahe", "deskew", "binarize", "pad_expand"}
    if strategy not in valid_strategies:
        return CropEnhanceResult(
            ok=False,
            source_path=image_path,
            strategy="upscale_clahe",
            error=f"Unsupported strategy '{strategy}'. Expected one of {sorted(valid_strategies)}.",
        ).model_dump(mode="json")

    img, err = _load_image(image_path)
    if err or img is None:
        return CropEnhanceResult(
            ok=False, source_path=image_path, strategy=strategy, error=err or "Read error."
        ).model_dump(mode="json")

    if len(bbox) != 4:
        return CropEnhanceResult(
            ok=False,
            source_path=image_path,
            strategy=strategy,
            error="bbox must contain exactly 4 normalized floats [x1, y1, x2, y2].",
        ).model_dump(mode="json")

    h, w = img.shape[:2]
    try:
        box = BBox(
            x1=max(0.0, min(1.0, float(bbox[0]))),
            y1=max(0.0, min(1.0, float(bbox[1]))),
            x2=max(0.0, min(1.0, float(bbox[2]))),
            y2=max(0.0, min(1.0, float(bbox[3]))),
        )
    except Exception as exc:
        return CropEnhanceResult(
            ok=False, source_path=image_path, strategy=strategy, error=str(exc)
        ).model_dump(mode="json")

    px1, py1, px2, py2 = box.to_pixels(w, h)
    applied_ops: list[str] = []

    if strategy == "pad_expand":
        pad_x = max(12, int(0.25 * (px2 - px1)))
        pad_y = max(12, int(0.25 * (py2 - py1)))
        px1, py1 = max(0, px1 - pad_x), max(0, py1 - pad_y)
        px2, py2 = min(w, px2 + pad_x), min(h, py2 + pad_y)
        box = BBox.from_pixels(px1, py1, px2, py2, w, h)
        applied_ops.append("pad_expand_25pct")

    crop = img[py1:py2, px1:px2].copy()
    if crop.size == 0:
        return CropEnhanceResult(
            ok=False, source_path=image_path, strategy=strategy, error="Empty ROI crop."
        ).model_dump(mode="json")

    pre_blur = _compute_blur_score(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))

    if strategy == "pad_expand":
        if min(crop.shape[:2]) < 64:
            crop = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            applied_ops.append("cubic_upscale_2x")

    elif strategy == "upscale_clahe":
        min_side = max(1, min(crop.shape[:2]))
        scale = 1.0 if min_side >= 500 else min(4.0, max(2.0, 96.0 / min_side))
        if scale > 1.01:
            crop = cv2.resize(
                crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
            )
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        crop = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        blurred = cv2.GaussianBlur(crop, (0, 0), sigmaX=1.2)
        crop = cv2.addWeighted(crop, 1.4, blurred, -0.4, 0)
        applied_ops.extend([f"cubic_upscale_{scale:.2f}x", "clahe_lab", "unsharp_mask"])

    elif strategy == "deskew":
        gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        skew = _estimate_skew_angle(gray_crop)
        if abs(skew) >= 0.3:
            crop = _rotate_keep_bounds(crop, skew)
            applied_ops.append(f"deskew_{skew:.2f}deg")
        else:
            applied_ops.append("deskew_noop_below_threshold")
        if min(crop.shape[:2]) < 64:
            crop = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            applied_ops.append("cubic_upscale_2x")

    elif strategy == "binarize":
        if min(crop.shape[:2]) < 64:
            crop = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            applied_ops.append("cubic_upscale_2x")
        gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray_crop = cv2.bilateralFilter(gray_crop, d=5, sigmaColor=50, sigmaSpace=50)
        block = min(21, max(3, (min(gray_crop.shape[:2]) // 2) * 2 - 1))
        if block % 2 == 0:
            block = max(3, block - 1)
        bw = cv2.adaptiveThreshold(
            gray_crop,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block,
            10,
        )
        crop = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)
        applied_ops.extend(["bilateral_denoise", f"adaptive_threshold_b{block}"])

    post_blur = _compute_blur_score(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
    target_dir = _ensure_dir(out_dir)
    crop_path = target_dir / f"crop_{strategy}_{uuid.uuid4().hex[:8]}.png"
    cv2.imwrite(str(crop_path), crop)

    return CropEnhanceResult(
        ok=True,
        source_path=image_path,
        crop_path=str(crop_path),
        bbox=box,
        strategy=strategy,
        applied_ops=applied_ops,
        pre_blur_score=pre_blur,
        post_blur_score=post_blur,
        width=crop.shape[1],
        height=crop.shape[0],
    ).model_dump(mode="json")


# ---------------------------------------------------------------------------
# Public Tool 4: read_dimension_ocr
# ---------------------------------------------------------------------------


def read_dimension_ocr(
    image_path: str,
    crop_path: Optional[str] = None,
    roi_id: str = "",
    bbox: Optional[list[float]] = None,
) -> dict:
    active_path = crop_path if (crop_path and Path(crop_path).is_file()) else image_path
    img, err = _load_image(active_path)
    if err or img is None:
        return DimensionOCRResult(
            ok=False,
            roi_id=roi_id,
            image_path=image_path,
            crop_path=crop_path,
            error=err or "Read error.",
        ).model_dump(mode="json")

    if active_path == image_path and bbox and len(bbox) == 4:
        h, w = img.shape[:2]
        box = BBox(
            x1=max(0.0, min(1.0, float(bbox[0]))),
            y1=max(0.0, min(1.0, float(bbox[1]))),
            x2=max(0.0, min(1.0, float(bbox[2]))),
            y2=max(0.0, min(1.0, float(bbox[3]))),
        )
        px1, py1, px2, py2 = box.to_pixels(w, h)
        img = img[py1:py2, px1:px2]

    engine_name, items = _run_ocr_boxes(img)
    if engine_name == "none":
        return DimensionOCRResult(
            ok=False,
            roi_id=roi_id,
            image_path=image_path,
            crop_path=crop_path,
            engine_used="none",
            error="No OCR backend installed (install rapidocr-onnxruntime, easyocr, or pytesseract).",
        ).model_dump(mode="json")

    if not items:
        return DimensionOCRResult(
            ok=True,
            roi_id=roi_id,
            image_path=image_path,
            crop_path=crop_path,
            raw_text="",
            parsed_meters=None,
            parsed_unit=None,
            confidence=0.0,
            engine_used=engine_name,
        ).model_dump(mode="json")

    # Sort tokens roughly in reading order (top-to-bottom, left-to-right)
    ordered = sorted(items, key=lambda it: (it[0][1] // 16, it[0][0]))
    raw_text = " ".join(txt for _, txt, _ in ordered).strip()
    raw_conf = float(np.mean([conf for _, _, conf in ordered]))

    parsed_m, parsed_unit = parse_dimension_to_meters(raw_text)
    # Down-weight confidence if OCR output cannot be parsed as a valid linear dimension
    calibrated_conf = round(raw_conf if parsed_m is not None else raw_conf * 0.45, 3)

    return DimensionOCRResult(
        ok=True,
        roi_id=roi_id,
        image_path=image_path,
        crop_path=crop_path,
        raw_text=raw_text,
        parsed_meters=parsed_m,
        parsed_unit=parsed_unit,
        confidence=calibrated_conf,
        engine_used=engine_name,
    ).model_dump(mode="json")


# ---------------------------------------------------------------------------
# Public Tool 5: measure_spatial_clearance
# ---------------------------------------------------------------------------


def measure_spatial_clearance(
    pixel_distance: float,
    scale_px_per_meter: Optional[float],
    rule_min_m: float,
    roi_id: str = "",
    label: str = "",
    ocr_reported_m: Optional[float] = None,
    scale_confidence: float = 1.0,
) -> dict:
    if scale_px_per_meter is None or scale_px_per_meter <= 0:
        return ClearanceResult(
            ok=True,
            roi_id=roi_id,
            label=label,
            pixel_distance=round(float(pixel_distance), 2),
            scale_px_per_meter=scale_px_per_meter,
            measured_m=None,
            rule_min_m=rule_min_m,
            margin_m=None,
            status="uncertain",
            confidence=0.0,
            reason="Missing or non-positive scale_px_per_meter; escalating rather than guessing.",
        ).model_dump(mode="json")

    if pixel_distance <= 0:
        return ClearanceResult(
            ok=True,
            roi_id=roi_id,
            label=label,
            pixel_distance=round(float(pixel_distance), 2),
            scale_px_per_meter=scale_px_per_meter,
            measured_m=None,
            rule_min_m=rule_min_m,
            margin_m=None,
            status="uncertain",
            confidence=0.0,
            reason="Non-positive pixel distance provided.",
        ).model_dump(mode="json")

    measured_m = round(float(pixel_distance) / float(scale_px_per_meter), 4)
    margin_m = round(measured_m - float(rule_min_m), 4)

    if scale_confidence < 0.60:
        return ClearanceResult(
            ok=True,
            roi_id=roi_id,
            label=label,
            pixel_distance=round(float(pixel_distance), 2),
            scale_px_per_meter=scale_px_per_meter,
            measured_m=measured_m,
            rule_min_m=rule_min_m,
            margin_m=margin_m,
            status="uncertain",
            confidence=round(scale_confidence, 3),
            reason=f"Low scale confidence ({scale_confidence:.2f} below 0.60).",
        ).model_dump(mode="json")

    if ocr_reported_m is not None and ocr_reported_m > 0:
        rel_err = abs(measured_m - ocr_reported_m) / ocr_reported_m
        if rel_err > 0.15:
            return ClearanceResult(
                ok=True,
                roi_id=roi_id,
                label=label,
                pixel_distance=round(float(pixel_distance), 2),
                scale_px_per_meter=scale_px_per_meter,
                measured_m=measured_m,
                rule_min_m=rule_min_m,
                margin_m=margin_m,
                status="uncertain",
                confidence=round(max(0.1, scale_confidence * (1.0 - rel_err)), 3),
                reason=(
                    f"Scale-vs-OCR mismatch of {rel_err * 100:.1f}% "
                    f"(geometry={measured_m:.2f}m vs OCR={ocr_reported_m:.2f}m)."
                ),
            ).model_dump(mode="json")

    passed = measured_m >= rule_min_m
    return ClearanceResult(
        ok=True,
        roi_id=roi_id,
        label=label,
        pixel_distance=round(float(pixel_distance), 2),
        scale_px_per_meter=scale_px_per_meter,
        measured_m=measured_m,
        rule_min_m=rule_min_m,
        margin_m=margin_m,
        status="pass" if passed else "fail",
        confidence=round(min(0.99, scale_confidence), 3),
        reason=(
            f"Measured {measured_m:.2f}m meets minimum {rule_min_m:.2f}m (+{margin_m:.2f}m)."
            if passed
            else f"Measured {measured_m:.2f}m below minimum {rule_min_m:.2f}m ({margin_m:.2f}m)."
        ),
    ).model_dump(mode="json")


# ---------------------------------------------------------------------------
# Public Tool 6: render_annotated_overlay
# ---------------------------------------------------------------------------


def render_annotated_overlay(
    image_path: str,
    findings: list[dict],
    request_id: str = "default",
    out_dir: Optional[str] = None,
) -> dict:
    img, err = _load_image(image_path)
    if err or img is None:
        return OverlayResult(
            ok=False, error=err or "Could not load source image for overlay."
        ).model_dump(mode="json")

    canvas = img.copy()
    tint = img.copy()
    h, w = canvas.shape[:2]
    colors_bgr = {
        "pass": (67, 160, 46),
        "fail": (38, 38, 220),
        "uncertain": (11, 158, 245),
    }
    legend_counts = {"pass": 0, "fail": 0, "uncertain": 0}

    for raw in findings:
        finding = Finding.model_validate(raw)
        legend_counts[finding.status] += 1
        color = colors_bgr[finding.status]
        px1, py1, px2, py2 = finding.bbox.to_pixels(w, h)
        cv2.rectangle(tint, (px1, py1), (px2, py2), color, thickness=-1)
        cv2.rectangle(canvas, (px1, py1), (px2, py2), color, thickness=3)

        val_str = f"{finding.measured_m:.2f}m" if finding.measured_m is not None else "?"
        tag = f"{finding.finding_id} {finding.status.upper()} ({val_str})"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.50
        (tw, th), _ = cv2.getTextSize(tag, font, font_scale, 1)
        ty = max(th + 8, py1)
        tx = max(0, min(w - tw - 8, px1))
        cv2.rectangle(canvas, (tx, ty - th - 8), (tx + tw + 8, ty), color, thickness=-1)
        cv2.putText(
            canvas,
            tag,
            (tx + 4, ty - 4),
            font,
            font_scale,
            (255, 255, 255),
            thickness=1,
            lineType=cv2.LINE_AA,
        )

    cv2.addWeighted(tint, 0.14, canvas, 0.86, 0, canvas)

    # Compact legend strip at top-left
    legend_text = (
        f"PASS: {legend_counts['pass']}  |  "
        f"FAIL: {legend_counts['fail']}  |  "
        f"UNCERTAIN: {legend_counts['uncertain']}"
    )
    (lw, lh), _ = cv2.getTextSize(legend_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(canvas, (8, 8), (lw + 24, lh + 22), (24, 24, 24), thickness=-1)
    cv2.putText(
        canvas,
        legend_text,
        (16, lh + 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        thickness=1,
        lineType=cv2.LINE_AA,
    )

    safe_id = _sanitize_id(request_id)
    target_dir = _ensure_dir(out_dir)
    out_path = target_dir / f"{safe_id}_overlay.png"
    cv2.imwrite(str(out_path), canvas)

    return OverlayResult(
        ok=True,
        overlay_path=str(out_path),
        legend_counts=legend_counts,
    ).model_dump(mode="json")
