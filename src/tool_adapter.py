"""Unified tool adapter switching between persistent FastMCP stdio and in-process ZeroGPU."""

from contextlib import asynccontextmanager
import json
import os
import sys
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from src import vision_core

_SERVER_SCRIPT = Path(__file__).resolve().parent / "mcp_server.py"


def _extract_dict(raw: Any) -> dict[str, Any]:
    """Normalize MCP tool outputs across dict, JSON string, or content-block list."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
        raise ValueError(f"Expected JSON object from MCP tool, got {type(parsed).__name__}")
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and item.get("type") == "text" and "text" in item:
                parsed = json.loads(item["text"])
                if isinstance(parsed, dict):
                    return parsed
            elif isinstance(item, str):
                parsed = json.loads(item)
                if isinstance(parsed, dict):
                    return parsed
        if len(raw) == 1 and isinstance(raw[0], dict):
            return raw[0]
    raise ValueError(f"Unsupported MCP tool response format: {type(raw).__name__}")


class SpatialToolClient:
    """Async facade over the 6 spatial CV tools."""

    def __init__(self, mode: str, tool_map: Optional[dict[str, Any]] = None) -> None:
        self.mode = mode
        self._tool_map = tool_map or {}

    async def _call(self, name: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        if self.mode == "mcp":
            tool = self._tool_map.get(name)
            if tool is None:
                raise KeyError(f"MCP tool '{name}' not found. Available: {sorted(self._tool_map)}")
            raw = await tool.ainvoke(kwargs)
            return _extract_dict(raw)

        # In-process mode (used on Hugging Face ZeroGPU so @spaces.GPU stays in main process)
        fn = getattr(vision_core, name)
        return fn(**kwargs)

    async def assess_image_quality(self, image_path: str) -> dict[str, Any]:
        return await self._call("assess_image_quality", {"image_path": image_path})

    async def detect_scale_and_regions(self, image_path: str) -> dict[str, Any]:
        return await self._call("detect_scale_and_regions", {"image_path": image_path})

    async def crop_and_enhance_roi(
        self, image_path: str, bbox: list[float], strategy: str = "upscale_clahe"
    ) -> dict[str, Any]:
        if self.mode == "mcp":
            return await self._call(
                "crop_and_enhance_roi",
                {
                    "image_path": image_path,
                    "x1": float(bbox[0]),
                    "y1": float(bbox[1]),
                    "x2": float(bbox[2]),
                    "y2": float(bbox[3]),
                    "strategy": strategy,
                },
            )
        return await self._call(
            "crop_and_enhance_roi",
            {"image_path": image_path, "bbox": [float(v) for v in bbox], "strategy": strategy},
        )

    async def read_dimension_ocr(
        self,
        image_path: str,
        crop_path: Optional[str] = None,
        roi_id: str = "",
        bbox: Optional[list[float]] = None,
    ) -> dict[str, Any]:
        if self.mode == "mcp":
            args: dict[str, Any] = {"image_path": image_path, "roi_id": roi_id}
            if crop_path:
                args["crop_path"] = crop_path
            if bbox is not None and len(bbox) == 4:
                args["x1"] = float(bbox[0])
                args["y1"] = float(bbox[1])
                args["x2"] = float(bbox[2])
                args["y2"] = float(bbox[3])
            return await self._call("read_dimension_ocr", args)
        return await self._call(
            "read_dimension_ocr",
            {
                "image_path": image_path,
                "crop_path": crop_path,
                "roi_id": roi_id,
                "bbox": bbox,
            },
        )

    async def measure_spatial_clearance(
        self,
        pixel_distance: float,
        scale_px_per_meter: Optional[float],
        rule_min_m: float,
        roi_id: str = "",
        label: str = "",
        ocr_reported_m: Optional[float] = None,
        scale_confidence: float = 1.0,
    ) -> dict[str, Any]:
        return await self._call(
            "measure_spatial_clearance",
            {
                "pixel_distance": float(pixel_distance),
                "scale_px_per_meter": scale_px_per_meter,
                "rule_min_m": float(rule_min_m),
                "roi_id": roi_id,
                "label": label,
                "ocr_reported_m": ocr_reported_m,
                "scale_confidence": float(scale_confidence),
            },
        )

    async def render_annotated_overlay(
        self, image_path: str, findings: list[dict[str, Any]], request_id: str = "default"
    ) -> dict[str, Any]:
        return await self._call(
            "render_annotated_overlay",
            {"image_path": image_path, "findings": findings, "request_id": request_id},
        )


def resolve_mode(requested: Optional[str] = None) -> str:
    """Use in_process on HF ZeroGPU (SPACE_ID set); otherwise persistent MCP stdio."""
    if requested in ("mcp", "in_process"):
        return requested
    if os.getenv("SPATIAL_TOOL_MODE") in ("mcp", "in_process"):
        return os.environ["SPATIAL_TOOL_MODE"]
    return "in_process" if os.getenv("SPACE_ID") else "mcp"


@asynccontextmanager
async def open_tool_client(mode: Optional[str] = None) -> AsyncIterator[SpatialToolClient]:
    """Yield a SpatialToolClient holding ONE warm MCP subprocess when mode='mcp'."""
    active_mode = resolve_mode(mode)
    if active_mode == "in_process":
        yield SpatialToolClient(mode="in_process")
        return

    from langchain_mcp_adapters.client import MultiServerMCPClient
    from langchain_mcp_adapters.tools import load_mcp_tools

    client = MultiServerMCPClient(
        {
            "spatial": {
                "command": sys.executable,
                "args": [str(_SERVER_SCRIPT)],
                "transport": "stdio",
            }
        }
    )
    async with client.session("spatial") as session:
        tools = await load_mcp_tools(session)
        tool_map = {t.name: t for t in tools}
        yield SpatialToolClient(mode="mcp", tool_map=tool_map)
