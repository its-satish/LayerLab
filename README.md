# LayerLab — Local-First Visual Neural-Architecture Studio

**LayerLab** is a local-first visual neural-architecture studio for designing, validating, training, evaluating, and exporting PyTorch, Keras, and Flax models interactively in both a **2D DAG Canvas** and a **3D Three.js Volumetric Tensor Studio** (`2D DAG | Split | 3D Studio`), backed by a FastAPI + SQLite + PyTorch runtime.

---

## Live Studio Preview

### 1. 3D Volumetric Tensor Studio (Focus View — Sidebars & Bottom Drawer Collapsed)
Real-time 3D architecture visualization with `[C × H × W]` / sequence slab scaling, wrapped stage layout, animated forward propagation flow, and error highlighting:

![LayerLab 3D Studio Focus View](docs/images/studio-3d.png)

### 2. Training Setup, Live Telemetry & Experiment Registry
Configurable optimizer, learning rate, epochs, batch size, class-imbalance strategy, LoRA / Head-Only / Freeze-N presets, live loss/accuracy curves, VRAM estimate, and run comparison registry:

![LayerLab Training Setup and Live Curves](docs/images/training-setup.png)

### 3. Validation Ladder (L1–L5/L6) & Multi-Target Codegen (`PyTorch` / `Keras` / `Flax`)
Live shape verification (`L1`), PyTorch instantiation, forward-pass shape parity, finite-gradient verification (`L2–L5`), smoke training (`L6`), and synced multi-target codegen with tier caps (`PyTorch L1–L6`, `Keras L1–L4`, `Flax L1–L4`):

![LayerLab Validation Ladder and Synced Codegen](docs/images/validation-setup.png)

### 4. Pretrained Import Options — Model Zoo & Sandboxed Checkpoint Parsers
Import architectures and weights from the built-in offline **Model Zoo** with automatic head adaptation and round-trip numeric verification, or upload local **`safetensors` / HuggingFace sharded / PyTorch (`weights_only=True`) / ONNX / Keras `.keras`** files:

![LayerLab Pretrained Model Zoo Import](docs/images/import-model-zoo.png)

![LayerLab Local Checkpoint ONNX Keras Import](docs/images/import-local-file.png)

---

## Key Capabilities

### 1. Visual 2D + 3D Architecture Studio
- **72-Layer Catalog (`@layerlab/protocol`):** Typed layer schemas, parameter definitions, ports, and symbolic tensor formulas shared across TypeScript and Python.
- **2D DAG Canvas & 3D Three.js Volumetric Viewport:** Real-time tensor block sizing proportional to `[C, H, W]` / sequence dimensions, animated forward data-flow pulses, error/mismatch highlighting, and synchronized selection across 2D, 3D, Inspector, and Code panels.
- **Responsive Workspace & Themes:** Collapsible panels and persistent **Dark / Light** themes.
- **20+ Validated Template Architectures:** Vision, sequence/text, tabular, and residual templates ready to inspect or customize.

### 2. Dual Incremental Symbolic Shape Engine & Inverse Solver
- **Parity-Verified Math Engine (`packages/shape-engine` & `layerlab_api.engine`):** Incremental topological propagation with dirty-subgraph caching across TypeScript (Web Worker) and Python, backed by **500+ golden parity checks**.
- **Symbolic Dimensions & Constraint Diagnostics:** Exact parameter counts, FLOPs, activation memory estimates, and actionable `ERR_*` diagnostics.
- **Inverse Solver:** Suggests/solves compatible parameter values when connecting mismatched layers.

### 3. Code Generation, Validation Ladder & Reproducible Export
- **Typed IR + LibCST PyTorch Emitter (`layerlab_api.codegen`):** Emits clean, readable `model.py` (`nn.Module`) and a shared `preprocess.py` contract used identically in smoke validation, training, evaluation, test bench, and export.
- **Synced PyTorch Code & Diff Viewer:** Inspect emitted PyTorch source live alongside graph edits.
- **L1–L6 Validation Ladder (`layerlab_api.validation`):**
  - `L1`: Shape & symbolic engine verification
  - `L2`–`L5`: Real PyTorch model instantiation, forward pass, finite-loss & gradient checks, determinism & serialization verification
  - `L6`: Opt-in 1–3 step real/synthetic smoke training loop
- **Portable Export Bundle (`.zip`):** Packages emitted `model.py`, `preprocess.py`, `safetensors` weights (no pickle), evaluation report, and graph spec.

### 4. Dataset Studio, Training Runner, Evaluation & Test Bench
- **Dataset Studio (`layerlab_api.datasets`):** Multipart archive/folder upload with zip-bomb and path-traversal guards, automatic `image` / `text` / `tabular` modality detection, Pillow image verification, SHA-256 deduplication, cross-split leakage detection, stratified/random/temporal splits, bundled sample datasets, and Swap Cascade compatibility checks.
- **Ranked Baselines (`layerlab_api.baselines`):** Suggests architecture baselines tailored to the active Dataset Profile and Task Card.
- **Subprocess Training Runner (`layerlab_api.training`):** VRAM estimator, deterministic CPU/GPU seeds, Win32 Job Object process-tree cleanup on cancel, OOM recovery ladder, `safetensors`-only checkpoints, SQLite crash recovery, and live `/ws/runs/{run_id}` WebSocket telemetry.
- **Evaluation & Test Bench (`layerlab_api.evaluation`, `layerlab_api.testbench`):** 15-bin Expected Calibration Error (ECE), confusion matrix, 1,000-resample bootstrap 95% confidence intervals, error gallery, held-out test reuse guard (>3 runs warning), batch/quick inference, CSV export, and persistent user corrections.

---

## Monorepo Layout

```text
.
├── apps/
│   ├── api/                 # FastAPI backend, shape engine, codegen, L1–L6 validator, training & eval runner
│   └── web/                 # React + TypeScript + Vite + Three.js visual studio frontend
├── packages/
│   ├── protocol/            # Canonical layer catalog (v1), JSON schemas, task cards, error codes, OpenAPI spec
│   └── shape-engine/        # TypeScript incremental symbolic shape propagator & Web Worker
├── scripts/                 # Bootstrap & protocol schema generators
└── tests/
    └── parity/              # 500+ TS <-> Python golden parity test suite
```

---

## Tech Stack

- **Frontend:** React, TypeScript, Vite, Three.js (`2D DAG`, `Split`, `3D Studio`)
- **Backend:** Python 3.12, FastAPI, Uvicorn, Pydantic v2, SQLite, WebSockets
- **ML & Codegen:** PyTorch, LibCST, Safetensors, Pillow, NumPy
- **Tooling & QA:** pnpm workspaces, `uv`, Vitest, Pytest, Hypothesis, Ruff

---

## Quick Start (Local Development)

### Prerequisites
- **Node.js** + **pnpm** (`10+`)
- **Python 3.12** + **uv**

### 1. One-Command Bootstrap (Windows PowerShell)
```powershell
./scripts/bootstrap.ps1
```
This verifies tools, installs Python & JS dependencies, builds `@layerlab/protocol` and `@layerlab/shape-engine`, generates the OpenAPI schema, runs system diagnostics, and starts both servers:
- **API:** `http://127.0.0.1:8420`
- **Web Studio:** `http://127.0.0.1:5173`

### 2. Manual Run
```powershell
# Install dependencies
uv sync --project apps/api
pnpm install
pnpm --filter @layerlab/protocol build
pnpm --filter @layerlab/shape-engine build

# Terminal 1 — Backend API
pnpm dev:api

# Terminal 2 — Frontend Studio
pnpm dev:web
```

---

## Running Tests

```powershell
# TypeScript shape-engine tests + build
pnpm test:ts
pnpm build

# Backend API, Phase 2, Phase 3 & cross-language parity tests
uv run --project apps/api pytest apps/api/tests/ tests/parity/test_parity.py -v

# Python linter
uv run --project apps/api ruff check apps/api/src apps/api/tests
```
