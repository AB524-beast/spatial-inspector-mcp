---
title: Spatial Inspector MCP
emoji: 📐
colorFrom: blue
colorTo: slate
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
pinned: false
---

# Spatial Inspector MCP ? Self-Correcting Vision Inspection Agent

A **100% free, local-first Computer Vision + MCP + LangGraph** agent that audits 2D floorplan doorway clearances against minimum width rules.

Instead of calling a single-shot VLM prompt and trusting noisy OCR, it separates **deterministic CV tools** (`src/vision_core.py`) behind a reusable **Model Context Protocol (MCP) server** (`src/mcp_server.py`) and orchestrates **bounded self-correction loops, OCR-vs-scale cross-checks, and human-in-the-loop `interrupt()` escalations** in **LangGraph** (`src/graph.py`).

## Architecture

```text
User / Gradio UI (app.py)          External MCP Client (VS Code / Cursor / Claude)
          |                                         |
          v                                         v
  src/tool_adapter.py <-- persistent stdio --> src/mcp_server.py (6 MCP Tools)
   (auto-switches to in-process                     |
    when SPACE_ID is set for HF ZeroGPU)            v
          |                                  src/vision_core.py
          v                                  (OpenCV + NumPy + RapidOCR CPU)
  src/graph.py (LangGraph StateGraph)
   quality_gate -> [global_enhance] -> detect_layout
     -> extract_dimensions -> cross_check_math
     -> [targeted_recrop loop (max 2 retries)]
     -> [human_review interrupt() / resume]
     -> finalize_report (annotated overlay + audit_log)
```

### Dual-Mode Execution (Local MCP & HF ZeroGPU)
* **Local / VS Code / Colab (`mcp` mode):** Runs one persistent `stdio` MCP subprocess via `MultiServerMCPClient.session("spatial")` so OCR weights load once per run and any MCP-compatible IDE/agent can reuse the exact same tools.
* **Hugging Face Spaces ZeroGPU (`in_process` mode):** Automatically activates when `SPACE_ID` is present, calling the same `vision_core.py` functions in-process so `@spaces.GPU` never crosses a spawned child-process boundary.

### 6 Reusable MCP Tools (`src/mcp_server.py`)
| Tool | Role | Compute |
| :--- | :--- | :--- |
| `assess_image_quality` | Blur (Laplacian variance), contrast std, resolution, dominant wall skew | CPU |
| `detect_scale_and_regions` | Content-margin-invariant scale bar detection, room components, doorway wall gaps, text ROIs | CPU + RapidOCR |
| `crop_and_enhance_roi` | Normalized `[0,1]` ROI preprocessing (`deskew`, `upscale_clahe`, `binarize`, `pad_expand`) | CPU |
| `read_dimension_ocr` | OCR + regex unit parsing (`m`, `cm`, `mm`, `ft`, `in`, `ft-in`) with calibrated confidence | CPU / `@spaces.GPU` |
| `measure_spatial_clearance` | Deterministic pixel-to-meter math, missing-scale guard, 15% OCR-vs-scale conflict detector | Pure math |
| `render_annotated_overlay` | Pass / fail / uncertain translucent boxes + legend strip | CPU |

## Evaluation Results (Live FastMCP `stdio`, Offline CPU)

Evaluated via `python eval/eval_runner.py --mode mcp` on **Tier 1 Synthetic Ground-Truth Suite (`n=35`)** (`clean: 8`, `clearance_violation: 8`, `skewed: 7`, `blurred_or_low_contrast: 7`, `escalate_trap: 5`).

| Metric | Baseline B (Linear CV, No Retry) | System C (MCP + LangGraph) |
| :--- | :--- | :--- |
| **Verdict Accuracy** | 62.9% | **85.7%** |
| **Violation F1** (P / R) | 0.692 (0.82 / 0.60) | **0.929 (1.00 / 0.87)** |
| **False-Pass Rate** *(lower = safer)* | 0.0% (0/18) | **0.0% (0/18)** |
| **Trap Escalation Recall** | 60.0% (3/5) | **100.0% (5/5)** |
| **False-Escalation Rate** | 36.7% (11/30) | **16.7% (5/30)** |
| **Scale Recovery (+/-10%)** | 65.6% (21/32) | **87.5% (28/32)** |
| **Dimension MAE (m)** | 0.0048 m (n=42) | **0.0051 m (n=56)** |
| **Median / p95 Latency (ms)** | 2054.9 / 3806.8 ms | 2420.5 / 4982.4 ms |
| **Avg Retries / Tool Calls** | 0 / 4.09 | 1.229 / 8.26 |

*(Baseline A ? single-shot external VLM ? is skipped in offline free-tier runs. Tier 2 real-world holdout lives under `eval/holdout_real/` and is reported separately once labeled rows are added to `eval/manifest.jsonl`.)*

### Engineering Failure Boundaries (System C by Category)
* **`clearance_violation` (8/8) & `escalate_trap` (5/5):** Caught every narrow doorway and escalated all 3 missing-scale layouts plus both OCR-vs-scale lie traps.
* **`skewed` (7/7):** Recovered from **2/7 -> 7/7** after switching scale-bar margin detection from canvas bounds to **ink-content bounds**, preventing rotation padding from pushing scale bars outside the bottom margin window.
* **`blurred_or_low_contrast` (3/7):** Recovered **3/3** low-contrast layouts. All **4/4** heavily blurred plans (`Gaussian blur sigma 2.6-3.6`, where decimal points are physically destroyed) returned unreadable OCR across all preprocessing strategies and **escalated cleanly with 0 false passes**.
* **`clean` (7/8):** `synth_004_clean` escalated safely after tight-crop OCR read `11.30 m` against `1.14 m` geometry (`89.9%` mismatch).

## Quickstart (Windows / Linux / Colab)

Use **Python 3.12** (`onnxruntime` lacks prebuilt wheels for Python 3.15).

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 1. Generate 35 synthetic floorplans + manifest.jsonl
python eval/synth_gen.py

# 2. Run benchmark over live FastMCP stdio -> eval/results.json
python eval/eval_runner.py --mode mcp

# 3. Launch 3-tab Gradio UI
python app.py
```

### Connecting an External MCP Client (e.g., VS Code / Cursor)
Point your client configuration to the project venv Python and `src/mcp_server.py`:

```json
{
  "mcpServers": {
    "spatial-inspector": {
      "command": "D:/projects/spatial-inspector-mcp/.venv/Scripts/python.exe",
      "args": ["D:/projects/spatial-inspector-mcp/src/mcp_server.py"]
    }
  }
}
```

### Deploying to Hugging Face Spaces
1. Push this repo (excluding `.venv/` and `eval/generated/` ? `app.py` auto-generates sample plans on startup).
2. `packages.txt` installs `libgl1` and `libglib2.0-0` for OpenCV/RapidOCR on Linux containers.
3. `SPACE_ID` is detected automatically so `tool_adapter.py` switches to `in_process` mode for ZeroGPU compatibility.

## Repository Layout
```text
spatial-inspector-mcp/
|-- app.py                # 3-tab Gradio UI (Inspector, MCP Tool Trace, Eval Scorecard)
|-- requirements.txt      # Pinned dependencies (mcp <2.0 + langchain-mcp-adapters 0.3.2)
|-- packages.txt          # Linux OpenCV libs for HF Spaces
|-- src/
|   |-- schemas.py        # Shared Pydantic v2 contracts
|   |-- vision_core.py    # Pure OpenCV + RapidOCR + geometry + ZeroGPU decorator hook
|   |-- mcp_server.py     # FastMCP server exposing all 6 tools (stdio / streamable-http)
|   |-- tool_adapter.py   # Dual-mode adapter (persistent MCP session vs in-process)
|   `-- graph.py          # LangGraph StateGraph + bounded retry loop + interrupt()
`-- eval/
    |-- synth_gen.py      # Deterministic Tier 1 generator + manifest.jsonl
    |-- eval_runner.py    # Baseline B vs System C harness -> results.json
    |-- holdout_real/     # Drop labeled CC/public real floorplans here for Tier 2
    `-- results.json      # Pre-computed scorecard read by Tab 3
```
