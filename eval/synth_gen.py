"""Deterministic synthetic floorplan generator for Tier 1 evaluation."""

import argparse
import json
import math
import random
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

W, H = 1000, 800
WALL_COLOR = (18, 18, 18)
WALL_T = 12
RULE_MIN_DOOR_M = 0.90

# Exterior room box leaves bottom 240 px clear for labels & scale bar (y >= 624)
X0, Y0, X1, Y1 = 120, 100, 880, 560
DIV_X = 500


def _rotate_image_and_point(
    img: np.ndarray, angle_deg: float, pts: list[tuple[float, float]]
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Rotate image CCW expanding white canvas, returning transformed points."""
    if abs(angle_deg) < 0.1:
        return img, pts
    h, w = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos_a = abs(mat[0, 0])
    sin_a = abs(mat[0, 1])
    new_w = int(math.ceil(h * sin_a + w * cos_a))
    new_h = int(math.ceil(h * cos_a + w * sin_a))
    mat[0, 2] += (new_w / 2.0) - cx
    mat[1, 2] += (new_h / 2.0) - cy
    rotated = cv2.warpAffine(
        img,
        mat,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    new_pts: list[tuple[float, float]] = []
    for px, py in pts:
        nx = float(mat[0, 0] * px + mat[0, 1] * py + mat[0, 2])
        ny = float(mat[1, 0] * px + mat[1, 1] * py + mat[1, 2])
        new_pts.append((nx, ny))
    return rotated, new_pts


def _draw_floorplan(
    scale_px_per_m: float,
    scale_bar_m: Optional[float],
    door1_true_m: float,
    door1_label: str,
    door2_true_m: float,
    door2_label: str,
    room_a_name: str,
    room_b_name: str,
) -> tuple[np.ndarray, list[dict], list[tuple[float, float]]]:
    """Render a clean two-room floorplan and return image + door metadata + centers."""
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)

    # Exterior walls and central vertical divider
    cv2.rectangle(canvas, (X0, Y0), (X1, Y1), WALL_COLOR, thickness=WALL_T)
    cv2.line(canvas, (DIV_X, Y0), (DIV_X, Y1), WALL_COLOR, thickness=WALL_T)

    half_t = WALL_T // 2 + 4

    # Door 1: horizontal opening in bottom exterior wall (left room)
    d1_gap = int(round(door1_true_m * scale_px_per_m))
    d1_cx = (X0 + DIV_X) // 2
    d1_x1 = d1_cx - d1_gap // 2
    d1_x2 = d1_x1 + d1_gap
    cv2.rectangle(
        canvas, (d1_x1, Y1 - half_t), (d1_x2, Y1 + half_t), (255, 255, 255), thickness=-1
    )
    # Place legible label cleanly below the opening (outside wall band)
    cv2.putText(
        canvas,
        door1_label,
        (d1_cx - 42, Y1 + 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (25, 25, 25),
        thickness=2,
        lineType=cv2.LINE_AA,
    )

    # Door 2: vertical opening in interior divider wall
    d2_gap = int(round(door2_true_m * scale_px_per_m))
    d2_cy = (Y0 + Y1) // 2
    d2_y1 = d2_cy - d2_gap // 2
    d2_y2 = d2_y1 + d2_gap
    cv2.rectangle(
        canvas, (DIV_X - half_t, d2_y1), (DIV_X + half_t, d2_y2), (255, 255, 255), thickness=-1
    )
    cv2.putText(
        canvas,
        door2_label,
        (DIV_X + 26, d2_cy + 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (25, 25, 25),
        thickness=2,
        lineType=cv2.LINE_AA,
    )

    # Room titles (well away from walls so morphology ignores them)
    cv2.putText(
        canvas,
        room_a_name,
        (X0 + 70, Y0 + 95),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (75, 75, 75),
        thickness=2,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        room_b_name,
        (DIV_X + 95, Y0 + 95),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.78,
        (75, 75, 75),
        thickness=2,
        lineType=cv2.LINE_AA,
    )

    # Optional crisp scale bar in bottom 22% margin (y >= 624)
    if scale_bar_m is not None:
        bar_w = int(round(scale_bar_m * scale_px_per_m))
        bar_h = 10
        bx1, by1 = 140, 695
        bx2, by2 = bx1 + bar_w, by1 + bar_h
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), WALL_COLOR, thickness=-1)
        scale_text = f"{scale_bar_m:.1f} m"
        (tw, _), _ = cv2.getTextSize(scale_text, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
        tx = bx1 + max(0, (bar_w - tw) // 2)
        cv2.putText(
            canvas,
            scale_text,
            (tx, by1 - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            WALL_COLOR,
            thickness=2,
            lineType=cv2.LINE_AA,
        )

    doors = [
        {
            "door_id": "door_bottom",
            "orientation": "horizontal",
            "true_width_m": round(door1_true_m, 3),
            "true_gap_px": d1_gap,
            "printed_label": door1_label,
            "expected_status": "pass" if door1_true_m >= RULE_MIN_DOOR_M else "fail",
        },
        {
            "door_id": "door_interior",
            "orientation": "vertical",
            "true_width_m": round(door2_true_m, 3),
            "true_gap_px": d2_gap,
            "printed_label": door2_label,
            "expected_status": "pass" if door2_true_m >= RULE_MIN_DOOR_M else "fail",
        },
    ]
    centers = [(float(d1_cx), float(Y1)), (float(DIV_X), float(d2_cy))]
    return canvas, doors, centers


def _fmt_label(rng: random.Random, meters: float) -> str:
    """Randomize unit notation so unit-parsing regex gets exercised too."""
    unit_choice = rng.choice(["m", "cm", "mm"])
    if unit_choice == "mm":
        return f"{int(round(meters * 1000))} mm"
    if unit_choice == "cm":
        return f"{int(round(meters * 100))} cm"
    return f"{meters:.2f} m"


def _apply_degradation(
    img: np.ndarray, mode: str, rng: random.Random
) -> tuple[np.ndarray, float, bool]:
    if mode == "blur":
        sigma = round(rng.uniform(2.6, 3.6), 2)
        ksize = 15
        out = cv2.GaussianBlur(img, (ksize, ksize), sigmaX=sigma)
        return out, sigma, False
    if mode == "low_contrast":
        # Compress black/white into pale mid-gray band so contrast_std < 28
        out = np.clip(img.astype(np.float32) * 0.28 + 165.0, 0, 255).astype(np.uint8)
        return out, 0.0, True
    return img, 0.0, False


def generate_suite(out_dir: Path, manifest_path: Path, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    # Clear previously generated PNGs only (never touch holdout_real/)
    for old_png in out_dir.glob("synth_*.png"):
        old_png.unlink()

    room_pairs = [
        ("LIVING", "BEDROOM"),
        ("HALL", "KITCHEN"),
        ("OFFICE", "ARCHIVE"),
        ("STUDIO", "LOUNGE"),
    ]

    # Exact 35-sample breakdown matching Tier 1 eval plan
    specs = (
        [("clean", i) for i in range(8)]
        + [("clearance_violation", i) for i in range(8)]
        + [("skewed", i) for i in range(7)]
        + [("blurred_or_low_contrast", i) for i in range(7)]
        + [("escalate_trap", i) for i in range(5)]
    )

    records: list[dict] = []
    for global_idx, (category, cat_idx) in enumerate(specs, start=1):
        sample_id = f"synth_{global_idx:03d}_{category}"
        scale_px_per_m = round(rng.uniform(92.0, 112.0), 2)
        scale_bar_m: Optional[float] = rng.choice([1.5, 2.0, 2.5])
        skew_deg = 0.0
        blur_sigma = 0.0
        low_contrast = False
        expected_issues: list[str] = []
        should_escalate = False
        expected_trap: Optional[str] = None

        # Default compliant doors
        d1_m = round(rng.uniform(0.96, 1.16), 2)
        d2_m = round(rng.uniform(0.96, 1.16), 2)

        if category == "clearance_violation":
            if cat_idx % 3 == 0:
                d1_m = round(rng.uniform(0.66, 0.80), 2)
                d2_m = round(rng.uniform(0.68, 0.82), 2)
            elif cat_idx % 2 == 0:
                d1_m = round(rng.uniform(0.66, 0.81), 2)
            else:
                d2_m = round(rng.uniform(0.66, 0.81), 2)

        elif category == "skewed":
            sign = -1.0 if cat_idx % 2 else 1.0
            skew_deg = round(sign * rng.uniform(5.0, 11.5), 2)
            expected_issues.append("skewed")
            if cat_idx % 2 == 0:
                d1_m = round(rng.uniform(0.68, 0.80), 2)

        elif category == "blurred_or_low_contrast":
            if cat_idx % 2 == 0:
                expected_issues.append("blurry")
            else:
                expected_issues.append("low_contrast")
            if cat_idx >= 4:
                d2_m = round(rng.uniform(0.68, 0.80), 2)

        elif category == "escalate_trap":
            should_escalate = True
            if cat_idx < 3:
                scale_bar_m = None
                expected_trap = "missing_scale"
                if cat_idx == 1:
                    d1_m = 0.72
            else:
                expected_trap = "ocr_scale_conflict"
                d1_m = 0.70  # visually narrow, but printed label deliberately lies wide

        d1_label = (
            "1.18 m"
            if expected_trap == "ocr_scale_conflict"
            else _fmt_label(rng, d1_m)
        )
        d2_label = _fmt_label(rng, d2_m)
        room_a, room_b = rng.choice(room_pairs)

        img, doors, centers = _draw_floorplan(
            scale_px_per_m=scale_px_per_m,
            scale_bar_m=scale_bar_m,
            door1_true_m=d1_m,
            door1_label=d1_label,
            door2_true_m=d2_m,
            door2_label=d2_label,
            room_a_name=room_a,
            room_b_name=room_b,
        )

        if abs(skew_deg) > 0.1:
            img, centers = _rotate_image_and_point(img, skew_deg, centers)

        if category == "blurred_or_low_contrast":
            deg_mode = "blur" if "blurry" in expected_issues else "low_contrast"
            img, blur_sigma, low_contrast = _apply_degradation(img, deg_mode, rng)

        img_h, img_w = img.shape[:2]
        for door, (cx, cy) in zip(doors, centers):
            door["center_norm"] = [round(cx / img_w, 4), round(cy / img_h, 4)]
            if should_escalate:
                door["expected_status"] = "uncertain"

        img_path = out_dir / f"{sample_id}.png"
        cv2.imwrite(str(img_path), img)

        has_violation = (not should_escalate) and any(
            d["true_width_m"] < RULE_MIN_DOOR_M for d in doors
        )
        records.append(
            {
                "sample_id": sample_id,
                "tier": "synthetic",
                "category": category,
                "image_path": str(img_path).replace("\\", "/"),
                "width": img_w,
                "height": img_h,
                "rule_min_door_m": RULE_MIN_DOOR_M,
                "scale_px_per_meter": None if scale_bar_m is None else scale_px_per_m,
                "scale_bar_m": scale_bar_m,
                "skew_deg": skew_deg,
                "blur_sigma": blur_sigma,
                "low_contrast": low_contrast,
                "doors": doors,
                "has_violation": has_violation,
                "should_escalate": should_escalate,
                "expected_issues": expected_issues,
                "expected_trap": expected_trap,
            }
        )

    with manifest_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Tier 1 synthetic floorplans.")
    parser.add_argument("--out-dir", default="eval/generated")
    parser.add_argument("--manifest", default="eval/manifest.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = generate_suite(Path(args.out_dir), Path(args.manifest), seed=args.seed)
    counts: dict[str, int] = {}
    for rec in records:
        counts[rec["category"]] = counts.get(rec["category"], 0) + 1
    print(f"Generated {len(records)} synthetic floorplans -> {args.out_dir}")
    print(f"Manifest written -> {args.manifest}")
    print("Breakdown:", counts)


if __name__ == "__main__":
    main()
