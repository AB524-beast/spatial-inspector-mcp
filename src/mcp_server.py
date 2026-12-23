import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

# Ensure repo root is importable whether run as `python src/mcp_server.py`
# or `python -m src.mcp_server`
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Route all server logging strictly to stderr so stdio JSON-RPC stays clean
logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="[%(levelname)s] %(name)s: %(message)s",
)

from mcp.server.fastmcp import FastMCP  # noqa: E402
from src import vision_core  # noqa: E402

mcp = FastMCP("spatial-inspector")


@mcp.tool()
def assess_image_quality(image_path: str) -> dict:
    """Measure blur (Laplacian variance), contrast, resolution, and wall skew angle."""
    return vision_core.assess_image_quality(image_path)


@mcp.tool()
def detect_scale_and_regions(image_path: str) -> dict:
    """Detect rooms, doorway wall gaps, scale bar candidates, and text ROIs."""
    return vision_core.detect_scale_and_regions(image_path)


@mcp.tool()
def crop_and_enhance_roi(
    image_path: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    strategy: str = "upscale_clahe",
) -> dict:
    """Crop a normalized [0,1] ROI and apply targeted preprocessing.

    Valid strategies: 'upscale_clahe', 'deskew', 'binarize', 'pad_expand'.
    """
    return vision_core.crop_and_enhance_roi(
        image_path=image_path,
        bbox=[x1, y1, x2, y2],
        strategy=strategy,  # type: ignore[arg-type]
    )


@mcp.tool()
def read_dimension_ocr(
    image_path: str,
    crop_path: Optional[str] = None,
    roi_id: str = "",
    x1: Optional[float] = None,
    y1: Optional[float] = None,
    x2: Optional[float] = None,
    y2: Optional[float] = None,
) -> dict:
    """Run OCR and parse linear dimensions (m, cm, mm, ft, in) with calibrated confidence."""
    bbox = None
    if None not in (x1, y1, x2, y2):
        bbox = [float(x1), float(y1), float(x2), float(y2)]  # type: ignore[arg-type]
    return vision_core.read_dimension_ocr(
        image_path=image_path,
        crop_path=crop_path,
        roi_id=roi_id,
        bbox=bbox,
    )


@mcp.tool()
def measure_spatial_clearance(
    pixel_distance: float,
    scale_px_per_meter: Optional[float],
    rule_min_m: float,
    roi_id: str = "",
    label: str = "",
    ocr_reported_m: Optional[float] = None,
    scale_confidence: float = 1.0,
) -> dict:
    """Convert pixel span to meters and evaluate against minimum clearance and OCR consistency."""
    return vision_core.measure_spatial_clearance(
        pixel_distance=pixel_distance,
        scale_px_per_meter=scale_px_per_meter,
        rule_min_m=rule_min_m,
        roi_id=roi_id,
        label=label,
        ocr_reported_m=ocr_reported_m,
        scale_confidence=scale_confidence,
    )


@mcp.tool()
def render_annotated_overlay(
    image_path: str,
    findings: list[dict],
    request_id: str = "default",
) -> dict:
    """Render pass/fail/uncertain bounding boxes and legend strip onto the floorplan."""
    return vision_core.render_annotated_overlay(
        image_path=image_path,
        findings=findings,
        request_id=request_id,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Spatial Inspector FastMCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="MCP transport mode (default: stdio for VS Code/Cursor/LangGraph).",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.transport == "streamable-http":
        if hasattr(mcp, "settings"):
            mcp.settings.host = args.host
            mcp.settings.port = args.port
            mcp.run(transport="streamable-http")
        else:
            mcp.run(transport="streamable-http", host=args.host, port=args.port)
    else:
        mcp.run()


if __name__ == "__main__":
    main()
