from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator

EnhanceStrategy = Literal["upscale_clahe", "deskew", "binarize", "pad_expand"]
FindingStatus = Literal["pass", "fail", "uncertain"]
RegionKind = Literal["room", "doorway", "scale_bar", "text_roi"]


class BBox(BaseModel):
    """Normalized bounding box with coordinates in [0.0, 1.0]."""

    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_order(self) -> "BBox":
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError(
                f"Invalid bbox ordering: ({self.x1}, {self.y1}, {self.x2}, {self.y2})"
            )
        return self

    @classmethod
    def from_pixels(
        cls, px1: float, py1: float, px2: float, py2: float, width: int, height: int
    ) -> "BBox":
        if width <= 0 or height <= 0:
            raise ValueError("Image width and height must be positive.")
        x1 = max(0.0, min(1.0, px1 / width))
        y1 = max(0.0, min(1.0, py1 / height))
        x2 = max(0.0, min(1.0, px2 / width))
        y2 = max(0.0, min(1.0, py2 / height))
        # Ensure strictly positive extent after clamping
        if x2 <= x1:
            x2 = min(1.0, x1 + 1.0 / width)
            x1 = max(0.0, x2 - 1.0 / width)
        if y2 <= y1:
            y2 = min(1.0, y1 + 1.0 / height)
            y1 = max(0.0, y2 - 1.0 / height)
        return cls(
            x1=round(x1, 5),
            y1=round(y1, 5),
            x2=round(x2, 5),
            y2=round(y2, 5),
        )

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        px1 = max(0, min(width - 1, int(round(self.x1 * width))))
        py1 = max(0, min(height - 1, int(round(self.y1 * height))))
        px2 = max(px1 + 1, min(width, int(round(self.x2 * width))))
        py2 = max(py1 + 1, min(height, int(round(self.y2 * height))))
        return px1, py1, px2, py2


class ImageQualityReport(BaseModel):
    ok: bool
    image_path: str
    width: int = 0
    height: int = 0
    blur_score: float = 0.0
    contrast_std: float = 0.0
    skew_angle_deg: float = 0.0
    pass_quality: bool = False
    issues: list[str] = Field(default_factory=list)
    error: Optional[str] = None


class DetectedRegion(BaseModel):
    region_id: str
    kind: RegionKind
    bbox: BBox
    label: str = ""
    pixel_width: float = 0.0
    pixel_height: float = 0.0
    area_px: float = 0.0
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class LayoutDetectionResult(BaseModel):
    ok: bool
    image_path: str
    width: int = 0
    height: int = 0
    scale_px_per_meter: Optional[float] = None
    scale_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    scale_label: str = ""
    rooms: list[DetectedRegion] = Field(default_factory=list)
    doorways: list[DetectedRegion] = Field(default_factory=list)
    scale_bars: list[DetectedRegion] = Field(default_factory=list)
    text_rois: list[DetectedRegion] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    error: Optional[str] = None


class CropEnhanceResult(BaseModel):
    ok: bool
    source_path: str
    crop_path: str = ""
    bbox: Optional[BBox] = None
    strategy: EnhanceStrategy
    applied_ops: list[str] = Field(default_factory=list)
    pre_blur_score: float = 0.0
    post_blur_score: float = 0.0
    width: int = 0
    height: int = 0
    error: Optional[str] = None


class ToolEvidence(BaseModel):
    roi_id: str
    bbox: BBox
    value: Optional[float] = None
    raw_label: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    crop_path: Optional[str] = None
    strategy_used: str = "raw"


class DimensionOCRResult(BaseModel):
    ok: bool
    roi_id: str = ""
    image_path: str
    crop_path: Optional[str] = None
    raw_text: str = ""
    parsed_meters: Optional[float] = None
    parsed_unit: Optional[str] = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    engine_used: str = "none"
    error: Optional[str] = None


class ClearanceResult(BaseModel):
    ok: bool
    roi_id: str = ""
    label: str = ""
    pixel_distance: float = 0.0
    scale_px_per_meter: Optional[float] = None
    measured_m: Optional[float] = None
    rule_min_m: float
    margin_m: Optional[float] = None
    status: FindingStatus
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str


class Finding(BaseModel):
    finding_id: str
    rule: str
    status: FindingStatus
    measured_m: Optional[float] = None
    threshold_m: float
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    bbox: BBox
    reason: str


class OverlayResult(BaseModel):
    ok: bool
    overlay_path: str = ""
    legend_counts: dict[str, int] = Field(default_factory=dict)
    error: Optional[str] = None
