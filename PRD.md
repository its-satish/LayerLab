# LayerLab (working title) — Product Requirements Document

| Field | Value |
|---|---|
| Version | 1.0 |
| Date | 2026-11-27 |
| Status | Approved for build (P0) |
| Product owner | Project owner |
| Engineering | Qoder agent + build team |
| Deployment | Local web app on a single GPU host; multi-user LAN |
| Companion artifacts | `.layerlab` project schema v1, OpenAPI contract, catalog descriptors |

**Change log**

| Version | Date | Change |
|---|---|---|
| 1.0 | 2026-11-27 | Initial PRD. Scope locked through 18 decisions (see §26.2). |

**Conventions.** Requirement IDs use `FR-M<module>-<n>`. Acceptance criteria (AC) are testable statements. MUST/SHOULD follow RFC 2119. Phase tags P0–P8 map to §24.

---

## 1. Vision

LayerLab is a local-first **visual neural-architecture studio**. A user selects a dataset, receives a profiled problem definition, and designs a model by dragging layers onto a canvas where every connection is checked by a real shape-math engine. They can start blank, start from a ranked baseline, or import a pretrained checkpoint and adapt it. A local LLM assists with explanation and patch proposals but never decides facts about shapes. Every validated graph can be trained, tested on uploaded files, and exported as readable source code.

The differentiator is **provable validity**: the same artifact is validated, trained, and exported. The canvas is fast and legible; the math is authoritative; nothing reaches training that has not passed the validation ladder.

---

## 2. Product principles

1. **Shape math is law.** The engine is the only authority on tensor shapes and compatibility. The LLM proposes; the engine disposes.
2. **Dataset defines the problem.** A Dataset Profile and Task Card lock input, head, losses, and metrics before architecture work begins. A metadata-only Dataset Draft satisfies this requirement.
3. **What you validate is what you train is what you export.** The training runner executes the emitted module, not a parallel internal model.
4. **Every suggestion is provably valid.** Suggestions are hard-filtered by the shape engine; ghost chains are revalidated at commit.
5. **Progressive rigor.** Client-side engine for sub-frame previews; server-side engine for authoritative gates; tiered validation per target.
6. **Local-first and private.** No telemetry, no cloud dependency. LAN deployment is first-class.

---

## 3. Goals, non-goals, success metrics

### 3.1 Goals and success metrics

| ID | Goal | Success metric | Target |
|---|---|---|---|
| G1 | Fast path from data to a valid model | Median time from dataset selection to L4-validated graph | ≤ 10 min |
| G2 | No undetected shape errors | Invalid graphs reaching training or export | 0 |
| G3 | Export fidelity | PyTorch exports that instantiate and forward | 100% |
| G3 | Export fidelity | Keras/Flax exports that construct and forward | ≥ 95% |
| G4 | Safe pretrained reuse | Forward-match max abs diff after weight round-trip (float32, supported families) | ≤ 1e-4 |
| G5 | Reproducibility | Same seed, config, environment → metric delta | ≤ 1e-6 (CPU); documented tolerance on CUDA |
| G6 | Multi-user safety | Cross-user data access in security test matrix | 0 |
| G7 | Responsive canvas | Pan/zoom frame rate at 300 nodes | 60 fps |
| G7 | Responsive canvas | Pan/zoom frame rate at 1000 nodes | ≥ 30 fps |
| G8 | Fast suggestions | Depth-3 suggestion p95 on graphs ≤ 200 nodes | < 50 ms |
| G8 | Fast suggestions | Server L1+L3 validation for 100 nodes | < 2 s |

### 3.2 Non-goals (v1 through P8)

- Distributed or multi-GPU training.
- Hyperparameter sweep orchestration (backlog after P8).
- Real-time collaborative editing (coarse lock + fork instead).
- Hand-edited code round-trip (code panel is read-only; custom logic only via Custom Module nodes).
- Cloud hosting, SaaS, or telemetry.
- Automated dataset labeling or annotation tooling.
- AutoML or unbounded architecture search (bounded depth-3 suggestions only).
- Pickle-based checkpoint loading.
- Detection, segmentation, or audio *training* before P8 (schemas and 1-D catalog ops land earlier).
- Internationalization (English UI only in v1).

---

## 4. Personas and jobs to be done

| ID | Persona | Primary job | Needs |
|---|---|---|---|
| P1 | ML researcher | Iterate architectures quickly with rigorous shapes and reproducible runs | Fast canvas, symbolic shapes, import, experiment comparison |
| P2 | Applied engineer | Fine-tune a pretrained model on in-house data and ship code | Import, head adaptation, LoRA, export |
| P3 | Learner | Understand what layers do and why they fit | Derivation panel, disabled-with-reason catalog, suggestions |
| P4 | Lab admin | Keep a shared GPU host usable and safe | Accounts, quotas, queue fairness, audit log |

---

## 5. Release map

| Phase | Release | Contents |
|---|---|---|
| P0 | R0.1 | Foundation, single local account, canvas viewer, projects, autosave |
| P1 | R0.1 | Catalog v1, dual shape engines + parity, Dataset Draft, Task Card, soft gate, L1/L3 |
| P2 | R0.2 | PyTorch codegen, validation L2/L4/L5, diff viewer, export bundle |
| P3 | R1.0 (MVP) | Dataset studio, training runner, evaluation, Test Bench, baselines, L6 |
| P4 | R1.0 (MVP) | Suggestion engine, ghost tree, canvas interactions, performance |
| P5 | R1.1 | Import (HF, timm, ONNX, Keras), head adaptation, fine-tuning presets, LoRA |
| P6 | R1.2 | LAN multi-user: accounts, ACLs, locks, queue, path jail, audit |
| P7 | R1.3 | Copilot, Keras/Flax emitters, ONNX/HF export, accessibility, OS-account hardening |
| P8 | R2.0 | Detection, segmentation, audio tasks end-to-end |

---

## 6. Core flows

**Flow A — Dataset-first new project**
```text
Create project -> Dataset step (upload | sample | draft)
  -> Profile + Task Card + Feasibility report
  -> Baseline options (ranked) | Blank | Import
  -> Canvas authoring with suggestions -> Validate (L1-L5)
  -> Train -> Evaluate -> Test Bench -> Export
```

**Flow B — Import and fine-tune**
```text
Import checkpoint -> CIG -> shape-annotated canvas -> weight-impact review
  -> Head adaptation (num_classes) -> strategy (head-only | freeze-N | full | LoRA)
  -> Validate -> Train -> Test Bench -> Export (code + weights + adapters)
```

**Flow C — Blank exploration (soft gate)**
```text
Open canvas with warning -> define Dataset Draft (metadata) -> input/head lock
  -> author -> bind real files later -> Validate
```

**Flow D — Dataset swap**
```text
Swap dataset -> diff profile -> block if task/modality changes (fork required)
  -> re-lock head, cascade shape validation -> fix suggestions -> commit new version
  -> prior runs marked stale
```

---

## 7. Functional requirements

### 7.1 M00 — Foundation and shell

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-M00-01 | Monorepo with pnpm (web) and uv (api), shared protocol package, Windows CI | Clean clone builds and tests on Windows 10/11 with one command |
| FR-M00-02 | Single source of API schema (OpenAPI) with generated TS client and runtime validation on both sides | Removing a field breaks TS compile and API tests |
| FR-M00-03 | One-click bootstrap: Node, Python 3.12 venv, dependencies, device detection, API+UI launch | Fresh machine reaches login without manual steps |
| FR-M00-04 | Diagnostics: Python, CUDA/ROCm, VRAM, disk, ffmpeg (audio), package versions | Values reflect the real environment; failures are actionable |
| FR-M00-05 | `.layerlab` project file with schema version and migration registry | v1 files load in later versions via migrations; unknown versions show a clear error |

### 7.2 M01 — Canvas and graph UX

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-M01-01 | Layer cards show category accent, name, key params, shape line, status badge, freeze/lock icons | All fields readable at 100% zoom; tooltips show full text |
| FR-M01-02 | Typed ports; multi-input (e.g., cross-attention KV) and multi-output nodes | Type-incompatible ports cannot connect; reason shown |
| FR-M01-03 | Edges colored by tensor family, 2 px, inline shape label, draw-on animation | Legend available; labels readable at 75–200% zoom |
| FR-M01-04 | Drag-to-connect with live validity: valid ports pulse, invalid dim with hover reason | Invalid drop rejected client-side and re-checked server-side |
| FR-M01-05 | Ghost tree: depth 3, 3 branches, dims and param delta per ghost, hover-deepen, click-to-commit | Commit revalidates on server; rollback on failure |
| FR-M01-06 | Edge splitting: dropping a node on an edge inserts it into the chain | Shapes re-propagate; conflicts reported before commit |
| FR-M01-07 | Multi-select, marquee, copy/paste, duplicate, delete | Undo restores the exact prior state |
| FR-M01-08 | Frames and annotations; fold a subgraph into a composite node and expand back | Fold preserves shapes and codegen equivalence |
| FR-M01-09 | Auto-layout (layered, left-to-right) with snap and alignment guides | Layout is deterministic for identical graphs |
| FR-M01-10 | Undo/redo via patch log; async results never pollute history | 100 sequential operations undo and redo correctly |
| FR-M01-11 | Keyboard-first operation plus a structural outline view mirroring the graph | A full model can be built and inspected without a mouse |
| FR-M01-12 | Virtualization and level-of-detail for large graphs | 60 fps at 300 nodes; at least 30 fps at 1000 nodes on reference hardware |
| FR-M01-13 | Inline validity badges on nodes and edges; click opens the explanation | Every server error appears on the correct node or edge |
| FR-M01-14 | Inspector: selected node shows input/output shapes, derivation, and valid next layers with dims | Panel updates within 100 ms of selection |
| FR-M01-15 | Read-only code side panel synced to selection, with per-module validation state | Panel never diverges from the last server-validated emit |

### 7.3 M02 — Layer catalog

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-M02-01 | Descriptor schema (JSON Schema): params, shape rule ref, constraints, task tags, docs, per-target code refs | Invalid descriptor fails catalog load with a precise error |
| FR-M02-02 | Launch catalog of at least 60 layers across input, conv, pool, norm, activation, attention, recurrent (activate in P8), linear, embedding, positional, merge, reshape, regularization, heads | Every layer has an inference rule, docs, and codegen refs |
| FR-M02-03 | Task and domain tags (vision, text, tabular, audio) drive filtering and suggestion priors | Filtering by task returns only tagged layers |
| FR-M02-04 | Show-all catalog; incompatible entries are disabled with the exact failing rule | Disabled entries are never draggable; reasons include math |
| FR-M02-05 | Docs and derivation templates per layer | Derivation renders with substituted numbers for the current node |
| FR-M02-06 | Catalog version pinned per project; migrations for saved graphs | Old projects map retired layers or explain why not |
| FR-M02-07 | Custom Module descriptor: name, declared input/output specs, code snippet, AST allowlist | Unsafe or invalid code is rejected with the rule cited |
| FR-M02-08 | Search, filters, favorites, recents | Local search responds in under 50 ms |

### 7.4 M03 — Shape-math engine

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-M03-01 | Symbolic dimensions: integers, batch symbol, optional sequence symbol, add/mul/floor-div expressions with simplification and unification | Property-based tests hold for generated expressions |
| FR-M03-02 | Canonical internal layout NCHW (and BTD for sequences); target layouts annotated at emit | Engine never silently assumes a target-specific axis |
| FR-M03-03 | Layer rules declared once and evaluated by TypeScript (worker) and Python (server) | A single rule table; no duplicated logic |
| FR-M03-04 | Graph propagation over a validated DAG with multi-input support | Fan-out allowed; cycles rejected; deterministic order |
| FR-M03-05 | Typed error taxonomy with fix hints (see §9.4) | Every error includes code, node, rule, and at least one fix when available |
| FR-M03-06 | Parity suite of at least 500 golden cases plus generated cases; CI fails on divergence | 100% parity on all cases |
| FR-M03-07 | Derivation strings for inspector and docs | Formula shows substituted values |
| FR-M03-08 | Runtime-dim annotations: masks, sequence lengths, packing, interpolation by size or scale | Runtime-dependent shapes are flagged and constrained |

### 7.5 M04 — Constraints and parameter solving

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-M04-01 | Constraint propagation along edges; compatible parameters auto-filled | Auto-filled values are marked as derived |
| FR-M04-02 | "Locked by upstream" indicators with source node | Unlocking requires explicit action and warns about consequences |
| FR-M04-03 | Output shape pinning with inverse solve returning ranked solutions | Ambiguity surfaced; never a silent pick; no-solution state is explicit |
| FR-M04-04 | Merge reconciliation for Add/Concat/skip connections with broadcast rules | Mismatch lists both shapes and the offending axes |
| FR-M04-05 | Head lock from Task Card (num_classes and task-specific head) | Changing class count updates the head or flags incompatibility |
| FR-M04-06 | Parameters classified as shape-affecting or train-time; only shape-affecting trigger revalidation | Changing dropout p does not invalidate shapes; changing stride does |

### 7.6 M05 — Suggestion engine

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-M05-01 | Beam search over valid next layers: depth 3, up to 3 visible branches per level, hard shape filter | No invalid layer appears in any ghost |
| FR-M05-02 | Scoring profiles per task and domain, weights stored in catalog config | Changing profile changes ranking without code changes |
| FR-M05-03 | Anti-pattern penalties and canonical dedupe (e.g., consecutive duplicate activations collapsed) | Ranked results contain no duplicate chains after canonicalization |
| FR-M05-04 | Ghost payload includes layer, params, resulting shapes, param delta, FLOPs delta, warnings | Ghost labels show shapes and deltas, not just layer names |
| FR-M05-05 | Commit protocol: client preview, server revalidation, atomic patch application, rollback on failure, single undo entry | A failed commit leaves the graph byte-identical to before |
| FR-M05-06 | Performance: p95 under 50 ms for depth-3 on graphs of 200 nodes or fewer | Benchmarked in CI on reference hardware |
| FR-M05-07 | Budget-aware ranking when target constraints (params, FLOPs, VRAM) are set | Over-budget branches are down-ranked and labeled |
| FR-M05-08 | Baseline recommendation after profiling: 2–3 ranked templates plus blank start, with rationale | Baselines instantiate and validate against the profile |
| FR-M05-09 | Context-aware insertion: suggestions for a selected node, a free port, and an edge (insert-in-middle) | Insert-in-middle suggestions preserve chain validity |

### 7.7 M06 — Code generation

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-M06-01 | Typed intermediate representation with explicit layout handling and weight metadata | IR round-trips to graph without semantic loss |
| FR-M06-02 | PyTorch emitter: `nn.Module` classes, `forward`, typing, docstrings, libcst formatting | Emitted module instantiates and forwards (L4) |
| FR-M06-03 | Keras emitter: functional API with explicit input and NHWC transposes where required | Emitted model constructs and forwards on golden graphs |
| FR-M06-04 | Flax emitter: module with functional forward and NHWC handling | Emitted module constructs and forwards on golden graphs |
| FR-M06-05 | ONNX export from the validated PyTorch module at a pinned opset; HF folder emitter for supported families | ONNX loads and shape-matches the source graph |
| FR-M06-06 | Deterministic output: byte-identical for identical graph, catalog, and target | CI diff on repeated generation is empty |
| FR-M06-07 | Node annotations and docs become comments; Custom Modules emitted with a doc header | Annotations survive regeneration |
| FR-M06-08 | PEFT emission: LoRA injection on Linear and Attention, merged or adapter-only export | Adapter-aware L4 passes; merged export matches unmerged output within tolerance |
| FR-M06-09 | Emit training harness and preprocessing module from run config and preprocessing contract | Exported `train.py` runs against exported `preprocess.py` without edits |
| FR-M06-10 | Golden snapshot tests per target; CI blocks unintended drift | Snapshots reviewed and versioned |
| FR-M06-11 | Emit-time layout conversion is explicit and tested; no implicit axis assumptions | Cross-target shape tests pass on NHWC targets |

### 7.8 M07 — Validation ladder

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-M07-01 | L1 static shape validation on client (fast) and server (authoritative) | Client under 50 ms; server under 200 ms per 100 nodes |
| FR-M07-02 | L2 syntax validation via AST parse, no execution | Invalid generated syntax is reported with line and column |
| FR-M07-03 | L3 instantiation plus parameter and FLOP summary in a sandbox | Parameter count matches engine prediction |
| FR-M07-04 | L4 forward pass with seeded inputs; actual shapes diffed against engine prediction | Any mismatch fails the gate and shows both shapes |
| FR-M07-05 | L5 numerical sanity: finiteness, dtype, device consistency | NaN or Inf outputs fail with the offending node |
| FR-M07-06 | L6 smoke training of 1–3 steps (optional flag) | Loss is finite and training step completes |
| FR-M07-07 | Tiering: PyTorch L1–L6; Keras and Flax L1–L4 construct and forward; ONNX export-only from validated PyTorch | Tier shown next to every result |
| FR-M07-08 | Training and export are gated on the required tier; failures block with a report | No run or export starts without a passing gate |
| FR-M07-09 | Sandboxed execution: per-target venv, time and memory caps, process-tree kill, network off by default | Sandbox escape and timeout tests pass |
| FR-M07-10 | Validation report persisted per version and run: checks, diffs, environment, hashes | Reports reproducible from stored artifacts |

### 7.9 M08 — Pretrained import

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-M08-01 | Hugging Face import: `config.json` plus safetensors (including sharded index) to CIG with a weight map | Supported families import, validate, and round-trip |
| FR-M08-02 | timm and torchvision import via model construction and module introspection, weights loaded with `weights_only=True` | ResNet-50 imports and round-trips |
| FR-M08-03 | ONNX import: size-limited parse, known ops mapped to catalog, unknown ops as opaque Custom Modules with declared shapes | Editing is allowed with warnings; no weight round-trip claim |
| FR-M08-04 | Keras `.keras` import in sandbox: best-effort CIG with documented limitations | Unsupported constructs reported as opaque modules |
| FR-M08-05 | CIG normalization: canonical node types, explicit layout, shape annotation required before the canvas opens | Canvas never renders an unannotated imported graph |
| FR-M08-06 | Weight map: per-node parameter counts, tensor keys, and edit impact (discard, reuse, reshape) | Every destructive edit shows its impact before commit |
| FR-M08-07 | Head adaptation: detect the classifier head, propose a replacement sized to the Task Card, show shape and weight impact | One-click head swap with before/after shapes |
| FR-M08-08 | Round-trip proof for supported families: emit, load imported weights, forward seeded inputs against the original | Max abs diff at most 1e-4 (float32); failure blocks the "weights preserved" claim |
| FR-M08-09 | Model cache manager: local cache, optional token, offline mode, integrity checks, prune UI | Offline mode works from cache with no network calls |
| FR-M08-10 | License metadata captured at import and surfaced in the model card | Export includes the license and source provenance |
| FR-M08-11 | Secure parsing: no pickle, size caps, decompression ratio limits, parser timeouts, sandboxing | Malicious-file test corpus is rejected without execution |
| FR-M08-12 | Model zoo browser: local cache plus optional remote search when network is enabled | Search results show fidelity tier and license before download |

### 7.10 M09 — AI copilot

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-M09-01 | Provider settings: base URL, model, key, context window, temperature; connection test | Misconfigured endpoint shows a clear error, not a hang |
| FR-M09-02 | Streaming responses with cancel | Tokens stream in under 2 s on reference hardware |
| FR-M09-03 | Tool calling with strict schemas; unknown layer IDs or malformed arguments are rejected | Tool calls are logged with inputs and outputs |
| FR-M09-04 | RAG over catalog docs and app docs via full-text search; embeddings optional | Answers cite the catalog entries used |
| FR-M09-05 | Patch proposals as typed JSON patches with diff view; accept applies through the commit protocol | Rejected patches leave the graph untouched |
| FR-M09-06 | No direct mutation; every proposed change passes engine validation | A patch that fails validation cannot be accepted |
| FR-M09-07 | Graceful degradation: without an LLM, all deterministic features work; copilot shows setup guidance | Offline E2E passes with copilot disabled |
| FR-M09-08 | Context budgeting: graph summarization and node relevance pruning to fit the model window | Large graphs never overflow the context silently |
| FR-M09-09 | Prompt presets: explain block, why invalid, convert target, suggest next layers, draft training script | Presets are available from the node context menu |
| FR-M09-10 | Local audit log of prompts and patches, opt-out per project | Audit entries are user-scoped and deletable |
| FR-M09-11 | Prompt-injection defenses: dataset text is never auto-injected, only explicit user paste; tool output sanitized; no secret access | Injection test suite passes |

### 7.11 M10 — Dataset studio

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-M10-01 | Upload via multipart with progress; safe archive extraction (size and ratio caps, path sanitization) | Zip-bomb and traversal corpus rejected |
| FR-M10-02 | Detectors for image folders, CSV/TSV, Parquet, JSONL, TXT, and WAV, with manual override | Misdetection is correctable without re-upload |
| FR-M10-03 | Schema inference: columns, dtypes, label column, image paths, tokenizer need, audio sample rate | Inferred schema is editable and validated |
| FR-M10-04 | Preview: sample grid or table, per-class examples, list of corrupt files | Preview renders within 2 s for 10k-file datasets |
| FR-M10-05 | Splits by ratio or count; stratified, grouped, or temporal strategies; seeded and reproducible | Same seed reproduces identical splits |
| FR-M10-06 | Integrity checks: duplicate detection by content hash, cross-split leakage, corrupt files | Leakage blocks split commit until resolved or auto-removed |
| FR-M10-07 | Distribution statistics and warnings: imbalance, rare classes, classes missing from splits | Warnings name the affected classes and splits |
| FR-M10-08 | Profile and Task Card generation: input spec, label schema, transforms or tokenizer, losses, metrics | Task Card drives head, loss, and metric configuration |
| FR-M10-09 | Feasibility report with recommendations (see §15.4) | Report generated before architecture step |
| FR-M10-10 | Dataset Draft: metadata-only profile (no files) that satisfies the soft gate | Canvas input and head lock from a draft; files bind later |
| FR-M10-11 | Snapshot manifest: per-file hash, stable snapshot hash, documented sampling policy for very large sets | Runs pin a snapshot hash and detect file changes |
| FR-M10-12 | Preprocessing contract shared by training, Test Bench, and export: resize or letterbox with pad mask, normalization, tokenizer, audio (P8) | Identical transforms applied in all three paths |
| FR-M10-13 | Swap cascade: diff profiles, block on task or modality change (fork required), re-lock head, re-propagate, classify fixes, mark runs stale | Swap E2E scenario passes (T3) |
| FR-M10-14 | Schema readiness for P8: annotation formats (COCO, YOLO, VOC), groups, temporal splits, audio metadata | P8 fields do not require a breaking migration |

### 7.12 M11 — Training and evaluation

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-M11-01 | Run configuration: device, epochs, batch size, optimizer, learning rate, scheduler, weight decay, AMP, gradient accumulation, early stopping, seed, checkpoint and eval intervals | Every field is validated against the Task Card and device |
| FR-M11-02 | Device detection and VRAM estimator; auto batch-size suggestion with a safety margin | Estimator within 20% of observed peak on reference workloads |
| FR-M11-03 | One worker process per run; cancellation kills the process tree (Windows job objects); orphan cleanup on restart | Cancelled runs leave no child processes |
| FR-M11-04 | Live metrics over WebSocket (loss, LR, throughput, GPU memory and utilization, ETA) plus structured logs | Metrics dashboard reflects within 1 s |
| FR-M11-05 | Checkpoints and resume; best-checkpoint selection policy | Resume continues at the recorded step |
| FR-M11-06 | Determinism toggle and run manifest (library versions, CUDA, seeds, dataset hash, graph and catalog versions) | T10 passes on CPU and repeats within documented CUDA tolerance |
| FR-M11-07 | Fine-tune presets: head-only, freeze-by-depth, full; differential learning-rate groups | Freezing is reflected in parameter counts and optimizer groups |
| FR-M11-08 | LoRA/PEFT: rank, alpha, dropout, target modules; optional merge; adapter-aware validation and export | LoRA run trains, merges, and exports (T5) |
| FR-M11-09 | Imbalance toolkit: class weights, focal loss, weighted sampler, label smoothing | Options are exposed per task card and recorded in the run manifest |
| FR-M11-10 | Metrics per task (see §16.5) | Metrics match an independent reference computation |
| FR-M11-11 | Confusion matrix, per-class metrics, error gallery with confidence and file links | Gallery filters by class and confidence |
| FR-M11-12 | Test-set holdout policy: lock after first use; warn on repeated test evaluation | Repeated evaluation triggers a visible warning and manifest flag |
| FR-M11-13 | Experiment registry: run list, side-by-side comparison, bootstrap confidence intervals, metrics export | Comparisons render within 2 s for 50 runs |
| FR-M11-14 | Queue: per-user concurrency limit, fair ordering, admin priority, VRAM reservation; no preemption in v1 (documented) | Queue E2E with two users passes |
| FR-M11-15 | OOM recovery: auto batch downscale or gradient-accumulation escalation, with user notification | OOM scenario completes or fails with a clear, actionable error |
| FR-M11-16 | Training executes the emitted module from M06, including PEFT transforms | Exported code equals trained code at the module level |

### 7.13 M12 — Test Bench

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-M12-01 | Batch upload of a few files with mixed extensions, validated against the Dataset Profile | Mismatched extensions are rejected with the expected list |
| FR-M12-02 | Apply the exact preprocessing contract used in training | Preprocess parity test passes on shared fixtures |
| FR-M12-03 | Per-file prediction, confidence, and latency; sortable results | 50 images score in under 10 s on reference GPU |
| FR-M12-04 | Batch results export to CSV; labeled files link into the error gallery | CSV matches the on-screen table |
| FR-M12-05 | Quick single-sample inference with immediate result | Result in under 2 s on warm model |
| FR-M12-06 | Optional human corrections stored locally and linked to the run | Corrections survive reload and export with the report |

### 7.14 M13 — Export

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-M13-01 | Code bundle archive (see tree in §18) | Bundle unpacks and runs without edits |
| FR-M13-02 | `.layerlab` project export and import | Round-trip preserves graph and provenance |
| FR-M13-03 | ONNX export from the validated module at a pinned opset | ONNX loads and matches source shapes |
| FR-M13-04 | HF folder layout for supported families | Folder loads with `from_pretrained` in a clean venv |
| FR-M13-05 | Model card: architecture summary, params and FLOPs, dataset card, metrics, license, limitations, intended use | Card contains no placeholder text |
| FR-M13-06 | Reproducibility manifest: versions, seeds, hashes, hardware | A third party can reproduce the run from the manifest plus artifacts |
| FR-M13-07 | Static HTML snapshot of graph plus selected run results | Snapshot opens offline with no server |
| FR-M13-08 | Pinned requirements and `preprocess.py` included | Exported preprocessing matches the contract |

### 7.15 M14 — Projects, auth, multi-user, storage

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-M14-01 | Accounts with Argon2id hashing, short-lived JWT, refresh tokens, admin bootstrap user on first launch | Auth E2E passes; expired tokens are rejected |
| FR-M14-02 | Per-user workspace directories | User B cannot enumerate or read user A paths |
| FR-M14-03 | Project ACLs: owner, editor, viewer; sharing UI | Permissions enforced on every endpoint |
| FR-M14-04 | Coarse edit lock with lease and heartbeat; others read-only; fork action; stale-lock reclaim | Lock E2E passes (T7) |
| FR-M14-05 | Per-user storage quotas; GC for unreferenced datasets, checkpoints, and artifacts with retention policy | Quota exceeded blocks new uploads with a clear message |
| FR-M14-06 | Path jail: canonical resolution, symlink checks, traversal denial on every file operation | Traversal test corpus denied |
| FR-M14-07 | Audit log: auth, project access, locks, runs, exports, admin actions | Audit is queryable by admin with filters |
| FR-M14-08 | Settings: LLM endpoint, model, key (encrypted at rest), cache paths, device defaults, quotas (admin) | Secrets never appear in logs or API responses |
| FR-M14-09 | Autosave within 1 s of idle; named version snapshots | Crash loses at most one autosave interval |
| FR-M14-10 | Crash recovery: restore last autosave; mark in-flight runs interrupted | Recovery state visible and correct |
| FR-M14-11 | Optional TLS; CSRF tokens for state-changing endpoints; rate limiting | Security checklist passes |
| FR-M14-12 | Tiered isolation: application-level enforcement now; per-user OS accounts or containers scheduled in P7 with a documented residual-risk statement | Isolation roadmap reviewed at P6 exit |

### 7.16 M15 — Design system and accessibility

| ID | Requirement | Acceptance criteria |
|---|---|---|
| FR-M15-01 | Design tokens for color, spacing, radius, elevation, typography (§22) | No hard-coded colors in components |
| FR-M15-02 | Dark theme default plus a light theme via token swap | Both themes meet contrast targets |
| FR-M15-03 | Density modes: compact and comfortable | Layout adapts without clipping |
| FR-M15-04 | Motion timings and `prefers-reduced-motion` handling | Reduced motion disables non-essential animation |
| FR-M15-05 | WCAG 2.1 AA contrast; color-blind-safe encoding (icon, shape, text, never color alone) | Automated and manual audits pass |
| FR-M15-06 | Typography: UI sans plus monospace; tabular numerals for shapes and metrics | Metrics align in columns |
| FR-M15-07 | Onboarding: sample projects, bundled license-safe sample datasets, guided tour | New user reaches a validated baseline in under 5 min |
| FR-M15-08 | Command palette and global shortcut map | All primary actions reachable from the palette |
| FR-M15-09 | Structural outline view equivalent to the canvas for keyboard and screen-reader users | Full graph inspectable in the outline |
| FR-M15-10 | Legend for edge families and categories; tooltips with math | Legend toggleable; no ambiguity in screenshots |
| FR-M15-11 | Empty, loading, and error states specified for every panel | UX review checklist complete |

---

## 8. Canvas and interaction specification

### 8.1 Node anatomy

- Header: category icon, layer name, catalog version badge.
- 4 px accent strip keyed to layer category.
- Parameter chips (`k=3`, `s=1`, `p=1`) truncated with tooltip.
- Shape line in monospace with tabular numerals, e.g. `B×64×56×56`.
- Status badge: valid, warning, error; plus freeze, lock, and weight-count icons.
- Ports: inputs on the left, outputs on the right; additional top/bottom ports for KV or auxiliary inputs.
- Hover quick actions: duplicate, delete, fold, open docs.

### 8.2 Gestures

| Gesture | Action |
|---|---|
| Space-drag or middle-drag | Pan |
| Wheel or pinch | Zoom (25–200%) |
| Click | Select |
| Shift-click or marquee | Multi-select |
| Drag from port | Connect, with live validity |
| Drop node on edge | Insert into chain |
| Double-click | Open inspector |
| Alt-click | Fold or expand block |
| Right-click | Context menu (suggest, duplicate, docs, validate) |

### 8.3 Edge families

| Family | Color | Style | Meaning |
|---|---|---|---|
| Spatial (rank ≥ 4) | `#2DD4BF` | solid | Feature maps |
| Sequence (rank 3) | `#818CF8` | solid | Tokens |
| Vector (rank 2) | `#D6A756` | solid | Embeddings and features |
| Logits (rank 2, terminal) | `#E8835A` | solid | Class scores |
| Mask or auxiliary | `#64748B` | dashed | Masks, auxiliary tensors |

Rules: 2 px stroke, 60–85% opacity gradient along the path; selected edge gets a primary ring; wire colors are deliberately distinct from, and less saturated than, node category accents so wires read as "wires".

### 8.4 Ghost tree rendering

- Ghost fill `rgba(124,92,255,0.08)`, dashed `#7C5CFF` at 40%, text in `--text-mid`.
- Each ghost shows layer name, resulting shape chip, and param delta.
- Hover deepens a branch; click commits the full chain with a spring insertion animation.
- Suppressed motion under reduced-motion settings.

### 8.5 Motion

| Event | Duration | Easing |
|---|---|---|
| Node spawn | 160 ms | cubic-bezier(0.2, 0.8, 0.2, 1) |
| Edge draw-on | 200 ms | same |
| Ghost expand | 140 ms | same |
| Hover | 120 ms | ease-out |
| Auto-layout | 300 ms | same |

Data-pulse animation is optional and off by default. `prefers-reduced-motion` sets durations to 0 ms.

---

## 9. Shape-math engine specification

### 9.1 Dimension algebra

`Dim = int | Sym(B) | Sym(T) | Add(a,b) | Mul(a,b) | FloorDiv(a,b)` with constant folding and simplification. `B` (batch) is allowed only on axis 0. `T` (sequence) is optional and marked runtime. Unification solves for a single symbol when all other terms are known. Runtime dims are annotated, never guessed.

### 9.2 Rule declaration

Each layer rule is data, not code, so TypeScript and Python evaluate the same table.

```json
{
  "layer": "conv2d",
  "inputs": ["NCHW"],
  "outputs": ["NCHW"],
  "params": { "k": [3, 3], "s": [1, 1], "p": [0, 0], "d": [1, 1], "groups": 1 },
  "derive": {
    "H": "floor((H + 2*p_h - d_h*(k_h - 1) - 1) / s_h) + 1",
    "W": "floor((W + 2*p_w - d_w*(k_w - 1) - 1) / s_w) + 1",
    "C": "c_out"
  },
  "constraints": ["C_in % groups == 0", "H_out > 0", "W_out > 0"]
}
```

### 9.3 Core formulas

| Layer | Output | Notes |
|---|---|---|
| Conv2d | `H' = floor((H + 2p − d(k−1) − 1)/s) + 1`; `C' = C_out` | Same for W; padding asymmetry rejected |
| ConvTranspose2d | `H' = (H − 1)s − 2p + d(k−1) + o + 1` | Output padding `o` explicit |
| Pool2d / AveragePool | Same as conv, `C` unchanged | `ceil_mode` explicit |
| AdaptivePool | Target size fixed | Independent of input |
| Linear | `(..., in) → (..., out)` | Last-axis semantics; layout-aware |
| Embedding | `(...) → (..., D)` | Vocab bound checked |
| BatchNorm2d | Shape unchanged | Channel axis must equal `num_features` |
| LayerNorm | Shape unchanged | Normalized axes recorded |
| MultiheadAttention | `(B,T,D) → (B,T,D)` | `D % heads == 0`; mask shapes checked |
| Flatten | `(B, ...) → (B, prod(...))` | Start-dim explicit |
| Reshape | Same element count | `-1` allowed once |
| Concat | All dims equal except the concat axis | Axis resolved by layout |
| Add / Multiply | Broadcast to a common shape | Incompatibility shows axes |
| Interpolate | By size or scale | Runtime scale marked |
| PositionalEncoding | `(B,T,D)` unchanged | Learned embeddings require `T ≤ max_len` |

### 9.4 Error taxonomy

| Code | Meaning | Example fix |
|---|---|---|
| SHAPE-001 | Rank mismatch | "Add Flatten or reshape to 4-D" |
| SHAPE-002 | Non-broadcastable dims | "8×8 vs 7×7 at add_3; use stride 1 or padding 1" |
| SHAPE-003 | Channel or feature mismatch | "BatchNorm expects 512, receives 256" |
| SHAPE-004 | Divisibility failure | "D=768 is not divisible by heads=10" |
| SHAPE-005 | Invalid padding or stride | "Output would be 0×0" |
| SHAPE-006 | Layout or axis mismatch | "Concat axis 1 is channels under NCHW but not under NHWC" |
| SHAPE-007 | Sequence limit exceeded | "T=1024 exceeds learned positional max 512" |
| SHAPE-008 | Reshape element mismatch | "Product 100352 vs 100000" |
| DATA-001 | Head is incompatible with class count | "Head outputs 1000, dataset has 10; replace head" |
| DATA-002 | Input spec differs from dataset | "Dataset C=1, model expects C=3" |
| DATA-003 | Class missing from a split | "Class 'cat' absent from val" |
| SOLVE-001 | Ambiguous inverse solve | "Two (stride, padding) pairs reach 8×8; choose one" |
| SOLVE-002 | No solution | "No integer padding reaches 5×5 from 7×7 with k=3, s=2" |
| MEM-001 | Estimated memory over budget | "Estimate 9.2 GB, budget 8 GB; reduce batch size" |
| TARGET-001 | Operation unsupported on target | "Dynamic op cannot lower to ONNX opset 17" |
| CUSTOM-001 | Custom Module missing shape declaration | "Declare output shape to enable validation" |

### 9.5 Inverse solve

When the user pins an output shape, the engine enumerates integer solutions inside bounded ranges (stride 1–4, padding 0–8, dilation 1–2), ranks them by distance from defaults, and returns at most three. Equal-ranked multiple solutions produce SOLVE-001; zero solutions produce SOLVE-002 with the nearest reachable sizes.

### 9.6 Parity and testing

- One JSON rule table, two evaluators (TypeScript worker, Python server).
- At least 500 hand-written golden cases plus generated cases.
- Property tests (fast-check and Hypothesis): output positivity, conv monotonicity in input size, reshape/round-trip identity, layout-axis consistency, and error-code stability.
- CI blocks on any parity divergence or regression.

### 9.7 Performance

Catalog index precomputed at load; propagation is incremental from the dirty node; subexpressions memoized; client evaluation runs in a worker so the canvas never blocks.

---

## 10. Suggestion engine specification

### 10.1 Algorithm

1. Anchor: selected node, free port, or edge; context = Task Card, target budget, pretrained provenance.
2. Candidates: catalog entries tagged for the task and domain, hard-filtered by shape validity.
3. Expand: beam search to depth 3 with beam width 3; each expansion reuses cached inferred shapes.
4. Score and dedupe: canonicalize chains, apply anti-pattern penalties, drop duplicates.
5. Serialize ghost payload: layer, params, shapes, param and FLOP deltas, warnings, score.

### 10.2 Scoring

`score = w_task·affinity + w_prior·pattern + w_budget·fit + w_pretrained·availability + w_history·familiarity − w_anti·penalty`

Weights live in catalog config so profiles can evolve without code changes. Hard errors (shape, task, terminal-head misplacement) exclude a candidate entirely.

### 10.3 Anti-patterns

| Pattern | Severity | Behavior |
|---|---|---|
| Consecutive identical activations | Medium | Penalized and collapsed in dedupe |
| Conv without norm or activation nearby | Low | Down-ranked with a hint |
| More than two consecutive Dropout | Medium | Penalized |
| More than one Softmax | Medium | Penalized |
| Attention on padded sequences without mask | High | Warning attached to ghost |
| Terminal head mid-graph | Critical | Excluded |

### 10.4 Commit protocol

1. Client builds a typed patch from the ghost chain and shows the diff.
2. Server revalidates the full graph against the authoritative engine.
3. On success, apply atomically as a new versioned patch; one undo entry.
4. On failure, no mutation; the ghost is replaced by a precise error and fix options.

---

## 11. Code generation specification

### 11.1 Pipeline

```text
Graph -> typed IR -> target emitter -> source -> parse (L2) -> construct (L3)
      -> forward (L4) -> numerical checks (L5) -> optional smoke train (L6)
```

### 11.2 Targets

| Target | Tier | Layout handling | Limitations |
|---|---|---|---|
| PyTorch | Full ladder plus training and PEFT | Native NCHW and BTD | None within catalog |
| Keras | Construct plus forward | Emit explicit NHWC transposes | No training harness in v1 |
| Flax | Construct plus forward | Emit explicit NHWC transposes | No training harness in v1 |
| ONNX | Export from validated PyTorch | Source layout preserved | No authoring; pinned opset |
| HF folder | Export for supported families | Model-specific config | Unsupported architectures emit code plus weights only |

### 11.3 Determinism rules

Sorted module emission, stable names derived from node IDs, no timestamps inside source files, canonical libcst formatting, and metadata only in the manifest. Identical inputs produce byte-identical output.

### 11.4 PEFT rules

Adapters are injectable on Linear and Attention projections. Validation runs with adapters applied. Export offers merged weights or an adapter folder; merged export must match unmerged output within float tolerance on seeded inputs.

### 11.5 Harness emission

`train.py` is generated from the run config and imports the emitted model and `preprocess.py`. It pins seeds, configures device and AMP, builds dataloaders from the dataset manifest, logs structured metrics, checkpoints, and optionally exports ONNX. The in-app runner executes this same module code through the IR, not a separate implementation.

---

## 12. Validation ladder specification

| Tier | Method | Budget | Availability |
|---|---|---|---|
| L1 | Static inference, client plus server | < 50 ms client; < 200 ms per 100 nodes server | All targets |
| L2 | AST parse | < 500 ms | All targets |
| L3 | Instantiate, count params and FLOPs | < 5 s cold; < 1.5 s warm | All targets |
| L4 | Seeded forward, shape diff | < 10 s small models; queued for large | PyTorch, Keras, Flax |
| L5 | Finiteness, dtype, device | < 2 s | PyTorch, Keras, Flax |
| L6 | 1–3 training steps | < 120 s, configurable | PyTorch |

Gate rules: training requires L1–L4 success on PyTorch; export requires L1–L5; L6 is opt-in. Reports store checks, shape diffs, environment, and artifact hashes. Results are cached by graph hash, catalog version, and target.

---

## 13. Pretrained import specification

### 13.1 Fidelity tiers

| Format | Graph | Weights | Round-trip guarantee |
|---|---|---|---|
| HF safetensors | Yes | Yes | Yes for supported families |
| timm / torchvision | Yes | Yes | Yes for the tested model list |
| ONNX | Yes, with opaque nodes | Optional | No |
| Keras `.keras` | Best-effort | Best-effort | No |

### 13.2 CIG

Canonical node kinds mirror the catalog; layout is explicit; every node carries provenance, weight keys, and parameter counts. Unknown operations become opaque Custom Modules whose declared input and output shapes are user-confirmed before validation can pass.

### 13.3 Round-trip procedure

1. Emit PyTorch code for the imported graph.
2. Load the original checkpoint with `weights_only=True` through the weight map.
3. Forward seeded inputs through original and emitted models.
4. Compare max absolute difference; fail above 1e-4 in float32.
5. Record the result in the import report and model card.

### 13.4 Cache and offline

A cache manager tracks downloaded files, verifies safetensors indexes and hashes, supports an optional access token, and enables a strict offline mode that never touches the network.

---

## 14. AI copilot specification

### 14.1 Tools

| Tool | Purpose | Output |
|---|---|---|
| `get_graph_summary` | Compact digest of nodes, edges, shapes | Structured JSON |
| `get_node` | Full node details, derivation, errors | Structured JSON |
| `validate_graph` | Run L1 and return findings | Errors and warnings |
| `explain_shape` | Derivation with substituted values and citations | Markdown plus references |
| `propose_chain` | Valid next layers, depth ≤ 3 | Ranked chains with dims |
| `suggest_baselines` | Ranked templates for the Task Card | Template IDs and rationale |
| `emit_code` | Code for a target with validation status | Source plus status |
| `diff_code` | Compare two emits | Unified diff |
| `propose_patch` | Typed graph patch | JSON patch plus rationale |
| `draft_run_config` | Training config draft | Config JSON |

### 14.2 Patch format

A restricted JSON Patch (RFC 6902) over nodes and edges only: add, remove, replace, move. No raw source code, no file operations, no settings changes. Every patch is validated against the engine before it can be accepted, and acceptance is one undoable operation.

### 14.3 Guardrails

- No tool mutates state directly; tools are read-only except patch proposal.
- Unknown catalog IDs, unknown node IDs, and schema violations are rejected.
- Tool output is sanitized before it re-enters the model context.
- The LLM never sees credentials or other users' data.
- Prompt-injection defenses per FR-M09-11.

### 14.4 Degradation

| Feature | LLM available | LLM absent |
|---|---|---|
| Canvas, shapes, validation, training, export | Unaffected | Unaffected |
| Suggestions and baselines | Engine-driven with optional explanations | Engine-driven |
| Explain and conversion help | Available | Replaced by catalog docs and derivation panel |
| Patch proposals | Available | Hidden with setup guidance |

---

## 15. Dataset, Dataset Profile, and Task Card

### 15.1 Profile schema (abridged)

```json
{
  "dataset_id": "ds_01",
  "modality": "image",
  "task": "image_classification",
  "counts": { "total": 5000, "train": 3500, "val": 750, "test": 750 },
  "classes": { "num": 10, "multilabel": false, "names": ["..."] },
  "input": { "layout": "NCHW", "shape": ["B", 3, 224, 224], "channels": 3 },
  "stats": { "size_histogram": {}, "aspect_p50": 1.33, "seq_len_p99": null },
  "quality": { "corrupt": 2, "duplicates": 12, "leakage": 0, "imbalance_ratio": 4.2 },
  "splits": { "strategy": "stratified", "seed": 42, "ratios": [0.7, 0.15, 0.15] },
  "preprocess_ref": "pp_01",
  "manifest_hash": "sha256:...",
  "status": "ready"
}
```

### 15.2 Task Cards

| Task | Head | Losses | Metrics |
|---|---|---|---|
| Image classification | Linear or conv head to K | Cross-entropy, focal | Accuracy, top-5, macro/micro F1, ECE |
| Text classification | Linear to K | Cross-entropy, focal | Accuracy, per-class F1, ECE |
| Tabular regression | Linear 1 | MSE, Huber | RMSE, MAE, R² |
| Tabular classification | Linear K | Cross-entropy | Accuracy, macro F1, ECE |
| Object detection (P8) | Box head | CIoU plus classification | mAP@0.5, mAP@0.5:0.95 |
| Semantic segmentation (P8) | Per-pixel head | CE plus Dice | mIoU, Dice |
| Audio classification (P8) | Clip head | Cross-entropy | Accuracy, macro F1 |

### 15.3 Preprocessing contract

One versioned object used by training, Test Bench, and export: source size policy, resize or letterbox with pad value and pad mask, target size, normalization mean and standard deviation, color space, augmentation ops (train only), tokenizer ID with max length and truncation, audio sample rate and spectrogram parameters (P8), and test-time transforms. Export emits this as `preprocess.py`; drift between paths is a defect.

### 15.4 Feasibility rules

| Rule | Condition | Severity | Recommendation |
|---|---|---|---|
| Small class support | < 20 train samples per class | Warn | Augmentation or transfer learning |
| Capacity mismatch | Train samples < 100 × classes and params > 10M | Warn | Smaller backbone or freeze |
| Imbalance | Max/min class ratio > 10 | Warn | Class weights or focal loss |
| Split coverage | Class missing from val or test | Error | Re-split or merge classes |
| Duplicates across splits | Identical content hash | Error | Remove or auto-dedupe |
| Corrupt files | > 1% corrupt | Warn | Remove listed files |
| Aspect variance | p95/p5 ratio > 1.6 with crop policy | Warn | Use letterbox with pad mask |
| Sequence limit | p99 length > positional max | Error | Truncate or extend limits |
| VRAM | Estimate over device capacity | Warn | Auto batch or accumulation |
| Test size | Test split < 30 samples | Warn | Low-confidence metrics |

### 15.5 Swap cascade

1. Diff old and new profiles across modality, task, input spec, classes, labels.
2. Block in place if task or modality changes; require fork or a new project.
3. Re-lock head and input; re-propagate shapes from the Input node.
4. Classify node errors: auto-fixable parameter drift vs breaking structure.
5. Offer one-click fixes; validate before commit.
6. Commit as a new version; mark prior runs stale by snapshot hash.

### 15.6 Dataset Draft

Declares modality, task, classes, input spec, and split strategy with no files. The head and input lock from these declarations, the UI marks the profile as provisional, and training/Test Bench remain blocked until real files are bound and profiled.

### 15.7 Integrity and hashing

Per-file content hashes with a documented sampling policy for very large sets; a stable snapshot hash pinned to every run; file-change detection on open with a re-profile prompt.

---

## 16. Training and evaluation specification

### 16.1 Run config (abridged)

```json
{
  "device": "cuda:0",
  "epochs": 10,
  "batch_size": 32,
  "optimizer": "adamw",
  "lr": 0.0003,
  "scheduler": "cosine",
  "weight_decay": 0.01,
  "amp": true,
  "grad_accum": 1,
  "early_stop": { "metric": "val_loss", "patience": 3 },
  "seed": 42,
  "checkpoint_every": 1,
  "finetune": { "strategy": "freeze_by_depth", "freeze_blocks": 4, "lora": null }
}
```

### 16.2 Determinism checklist

Seeds for Python, NumPy, PyTorch, CUDA, and dataloader workers; deterministic algorithms flag with a documented performance cost; single-threaded dataloader option; recorded library, driver, and hardware versions; dataset, graph, and catalog hashes in the manifest.

### 16.3 Fine-tune presets

| Preset | Freeze | Typical LR | Notes |
|---|---|---|---|
| Head-only | Entire backbone | 1e-3 | Default for small datasets |
| Freeze-by-depth | First N blocks | 1e-4 to 1e-3 | Differential LR groups |
| Full | None | 1e-5 to 1e-4 | AMP recommended; overfitting warning |
| LoRA | All base weights | 1e-3 | Adapters on Linear and Attention |

### 16.4 LoRA fields

Rank, alpha, dropout, target modules, optional bias training, merge-on-export toggle. Validation runs with adapters applied; merged export must match unmerged output within tolerance on seeded inputs.

### 16.5 Metrics definitions

Accuracy; top-k (1 and 5); macro and micro F1; per-class precision and recall; expected calibration error with 15 bins; RMSE, MAE, R²; mAP at 0.5 and 0.5:0.95 (P8); mIoU and Dice (P8); bootstrap 95% confidence intervals with 1000 resamples for headline metrics.

### 16.6 Queue policy

Per-user concurrency 1 by default (admin-adjustable), fair ordering within and across users, VRAM reservation before start, immediate cancellation, no preemption in v1 (documented limitation).

### 16.7 OOM ladder

1. Retry at half batch size.
2. Preserve effective batch with gradient accumulation.
3. Suggest gradient checkpointing.
4. Fail with a concrete recommendation and the peak allocation.

### 16.8 Test-set policy

The test split locks after first evaluation. Repeated evaluation increments a counter and warns after the third use; the manifest records test-set reuse so reported metrics stay honest.

### 16.9 Registry and comparison

Runs are listed per project with config diffs, metric deltas, and artifact links. Comparisons show overlaid curves, a metrics table, and bootstrap intervals; exports produce JSON and a Markdown report.

---

## 17. Test Bench

Flow: select a run and checkpoint, upload up to 200 files per batch (v1 limit), validate extensions against the profile, apply the preprocessing contract, run inference, and show a sortable per-file table with prediction, confidence, latency, and thumbnail or snippet. Results export to CSV, labeled files link into the error gallery, and corrections are stored locally against the run. Batch size, device, and AMP follow the run defaults with overrides.

---

## 18. Export bundle

```text
export/
  model.py              # emitted target module
  preprocess.py         # versioned preprocessing contract
  train.py              # emitted harness (PyTorch target)
  config.json           # graph + run config + task card
  requirements.txt      # pinned; requirements.lock alongside
  README.md
  MODEL_CARD.md
  graph.layerlab.json
  manifest.json         # versions, seeds, hashes, hardware
  weights/              # optional safetensors
  onnx/model.onnx       # optional
  hf/                   # optional config.json, modeling.py, weights
  report/               # validation + evaluation artifacts
```

---

## 19. Security, privacy, multi-user

### 19.1 Threat model

| Threat | Vector | Mitigation | Phase |
|---|---|---|---|
| Archive bomb | Dataset upload | Size caps, decompression ratio limits, streaming | P3 |
| Path traversal | Filenames, dataset IDs | Canonical resolution, jail, deny on every file op | P6 |
| Deserialization RCE | Checkpoints, Keras zip | safetensors only, `weights_only=True`, sandboxed parse | P5 |
| Parser abuse | ONNX protobuf, zip nesting | Size caps, depth limits, timeouts | P5 |
| Cross-user read | Runs, artifacts, caches | ACL on every path, per-user workspaces | P6 |
| Prompt injection | Dataset text into copilot | No auto-injection, explicit paste, output sanitization | P7 |
| Credential theft | LLM API key | Encrypted at rest, redacted logs, no API echo | P6 |
| CSRF and session theft | Web API | CSRF tokens, short-lived JWT, rate limits, optional TLS | P6 |
| Resource exhaustion | Huge graphs, uploads, LLM calls | Node and size caps, quotas, rate limits | P6 |
| Cache poisoning | Model downloads | Index and hash verification, provenance record | P5 |

### 19.2 Isolation tiers

- **P6 (current target):** application-level ACLs, path jail, separate worker processes, resource caps, audit log. Documented residual risk: processes share the service OS account.
- **P7 (hardening):** per-user OS accounts or containers with mounted per-user volumes, GPU sharing policy, and a migration path for existing data.

### 19.3 Privacy

No telemetry or outbound calls except the configured LLM endpoint and explicit model downloads. Prompts, patches, logs, and artifacts stay on the host. Deletion removes data, artifacts, and caches subject to the retention policy.

---

## 20. Data model

```text
users ─┬─< projects ───< project_versions
       ├─< datasets ───< dataset_snapshots
       ├─< runs ───< run_metrics
       │        └─< artifacts
       ├─< queue_jobs
       └─< audit_log
projects ──< locks
catalog_versions (global)
```

| Table | Key fields |
|---|---|
| users | id, email, display_name, password_hash (Argon2id), role, quota_bytes, created_at |
| projects | id, name, owner_id, acl_json, current_version_id, created_at, updated_at |
| project_versions | id, project_id, graph_json, catalog_version, dataset_profile_id, note, created_by, created_at |
| datasets | id, owner_id, modality, task, status, profile_json, storage_path, created_at |
| dataset_snapshots | id, dataset_id, manifest_hash, manifest_path, created_at |
| catalog_versions | version, checksum, installed_at |
| runs | id, project_id, version_id, snapshot_id, config_json, status, device, started_at, finished_at, summary_json, artifact_dir |
| run_metrics | run_id, step, epoch, name, value, ts |
| artifacts | id, run_id, kind, path, bytes, sha256 |
| queue_jobs | id, run_id, user_id, state, priority, enqueued_at, started_at, vram_req, gpu_ids |
| locks | project_id, user_id, lease_expires_at, heartbeat_at |
| audit_log | id, user_id, action, target, ip, ts, detail_json |
| llm_settings | user_id, base_url, model, key_ciphertext, params_json |

Graph document: nodes (`id`, `catalog_id`, `catalog_version`, `arch_params`, `train_attrs`, `pinned_shape`, `position`, `notes`, `inputs`, `outputs`, `custom_code`), edges (`id`, `from`, `to`, `tensor_spec`), frames, viewport. `TensorSpec` = dtype, layout, dims (`Dim[]`), meta (mask, packing). `Dim` is a symbolic expression tree.

---

## 21. API surface (abridged)

| Resource | Methods | Notes |
|---|---|---|
| `/auth` | POST login, refresh, logout; GET me | JWT, rate limited |
| `/users` | GET, PATCH, DELETE; quotas | Admin only |
| `/projects` | GET, POST, PATCH, DELETE; share | ACL enforced |
| `/projects/{id}/lock` | POST acquire, POST heartbeat, DELETE release, POST fork | Lease semantics |
| `/projects/{id}/versions` | GET, POST snapshot | Versioned graph docs |
| `/datasets` | POST upload, GET list, DELETE | Multipart, progress |
| `/datasets/{id}` | GET, PATCH; `/detect`, `/profile`, `/draft`, `/preview`, `/manifest` | Profile lifecycle |
| `/graphs/{version}` | GET, PUT draft | Autosave |
| `/validate` | POST run tiers; GET reports | Gated results |
| `/codegen` | POST emit; GET diff | Read-only source |
| `/suggest` | POST anchor, depth, budget | Deterministic engine |
| `/baselines` | GET by task card | Ranked templates |
| `/import` | POST source; GET models, cache | Fidelity tier returned |
| `/runs` | POST, GET, DELETE; `/stop`, `/resume` | Queue aware |
| `/testbench` | POST predict; GET results, CSV | Preprocess contract applied |
| `/export` | POST bundle; GET artifacts | Manifest included |
| `/copilot` | POST chat (WS stream); GET tools | Tool-only mutations |
| `/admin` | GET diagnostics, audit; PATCH quotas, settings | Audit logged |

WebSocket channels: run metrics and logs, copilot stream, project lock events.

---

## 22. Visual design system

### 22.1 Tokens (dark default)

| Token | Value | Use |
|---|---|---|
| `--bg` | `#0A0C10` | App background |
| `--surface` | `#11141B` | Panels |
| `--elevated` | `#171B24` | Cards, popovers |
| `--hover` | `#1E2330` | Hover states |
| `--border` | `#2A3140` | Dividers, outlines |
| `--text-hi` | `#EDF0F5` | Primary text |
| `--text-mid` | `#A3ACBD` | Secondary text |
| `--text-lo` | `#6C7688` | Tertiary text |
| `--primary` | `#7C5CFF` | Selection, primary actions |
| `--primary-hover` | `#8F75FF` | Hover |
| `--primary-glow` | `rgba(124,92,255,0.25)` | Selection halo |
| `--cyan` | `#22D3EE` | Links, lookahead accents |
| `--success` | `#3DDC97` | Valid states |
| `--warn` | `#FFC53D` | Warnings |
| `--error` | `#FF5C5C` | Errors |

Radii 6/10/14 px; spacing on a 4 px scale; one elevation shadow plus a subtle inner border on elevated surfaces.

### 22.2 Category accents (node strip and ports only)

| Category | Hex |
|---|---|
| Input | `#94A3B8` |
| Conv | `#38BDF8` |
| Norm | `#A78BFA` |
| Activation | `#A3E635` |
| Attention | `#F472B6` |
| Recurrent | `#FB923C` |
| Linear | `#FDE68A` |
| Regularization | `#64748B` |
| Merge | `#5EEAD4` |
| Output | `#FB7185` |

Rules: wires use the separate tensor-family scale in §8.3; categories appear only as thin accents and port dots; validity is always encoded with icon, shape, and text, never color alone.

### 22.3 Typography

UI: Geist or Inter, 12/13/14/16/20 px. Code and shapes: JetBrains Mono, tabular numerals. UI text contrast targets at least 4.5:1; large text at least 3:1.

### 22.4 Layout

Top bar (project, dataset chip, validation status, run status, user menu), left icon rail (Graph, Datasets, Runs, Chat, Catalog), center canvas, right inspector, bottom drawer (logs, metrics, code). All panels collapsible; layout persists per user.

### 22.5 Keyboard map

| Shortcut | Action |
|---|---|
| Ctrl/Cmd+K | Command palette |
| Ctrl/Cmd+S | Snapshot version |
| Ctrl/Cmd+Z / Shift+Z | Undo / redo |
| Ctrl/Cmd+D | Duplicate selection |
| Delete | Delete selection |
| Enter | Open inspector |
| Space+drag | Pan |
| F | Focus selection |
| G | Group into frame |
| / | Search catalog |

### 22.6 Accessibility checklist

WCAG 2.1 AA; visible focus; full keyboard path; ARIA labels on nodes and ports; structural outline view; reduced-motion support; 200% zoom usable; no color-only encoding; announcements for validation results.

---

## 23. Non-functional requirements

| Category | Requirement |
|---|---|
| Performance | Canvas targets in §3.1; startup under 5 s warm; first paint under 2 s; autosave under 1 s after idle |
| Reliability | Atomic commits; crash recovery; orphan run cleanup; integrity-checked artifacts |
| Compatibility | Windows 10/11 x64 primary; current Chrome and Edge; Python 3.12; CUDA 12.x optional with CPU fallback; 16 GB RAM minimum, 8 GB VRAM recommended |
| Offline | All features except remote model search and downloads; cached imports work offline |
| Capacity | 10 users, 1 GPU, 50 concurrent projects, 20k-file default dataset limit, 10k runs per host |
| Privacy | No telemetry; local-only data; audited deletion |
| Maintainability | New layers ship as catalog data without engine code changes; schema migrations required for any breaking change |

---

## 24. Roadmap

| Phase | Scope | Exit criteria | Depends |
|---|---|---|---|
| P0 | Monorepo, tokens, bootstrap, diagnostics, projects, autosave, canvas viewer, local account stub | Fresh install to autosaved project in one command | — |
| P1 | Catalog v1, dual shape engines, parity suite, constraints, L1/L3, Dataset Draft, Task Card, soft gate | 500 parity cases green; ResNet block and transformer block build and instantiate | P0 |
| P2 | PyTorch emitter, L2/L4/L5, diff viewer, code panel, export bundle v1 | 20 template graphs pass L5; exported module trains one step | P1 |
| P3 | Dataset studio, training runner, evaluation, Test Bench, baselines, L6 | Image, text, and tabular tasks end-to-end; T1 passes | P2 |
| P4 | Suggestion engine, ghost tree, commit protocol, canvas interactions, performance | T2, T11 pass; p95 target met | P1, P3 |
| P5 | Import (HF, timm, ONNX, Keras), head adaptation, fine-tune presets, LoRA | T4, T5 pass; three families round-trip | P3 |
| P6 | Accounts, ACLs, coarse locks, queue, quotas, path jail, audit, TLS option | T6, T7 pass; security matrix clean | P3 |
| P7 | Copilot, Keras/Flax emitters, ONNX/HF export, accessibility, OS-account hardening | Tiered validation per target; T8, T9 pass; a11y audit | P2, P5 |
| P8 | Detection, segmentation, audio | One model each end-to-end; no breaking schema migration | P3 |

---

## 25. Risks

| Risk | Impact | Mitigation | Phase |
|---|---|---|---|
| Dual-engine drift | Wrong previews | One rule table; parity CI | P1 |
| Layout semantics | Silently wrong Keras/Flax code | Canonical IR; emit-time transposes; per-target tests | P1–P2 |
| Weight round-trip failure | Broken "weights preserved" claim | Reload test gate; unsupported families labeled | P5 |
| LoRA scope creep | Slips P5 | Restrict to Linear and Attention; document exclusions | P5 |
| Upload and path attacks | Data breach | Caps, jail, sandbox; security matrix | P6 |
| Windows process management | Orphaned GPU use | Job objects; startup cleanup | P3 |
| GPU environment variance | Install failures | Diagnostics, CPU fallback, pinned wheels | P0 |
| ONNX/Keras import fidelity | User trust | Explicit best-effort labels, Custom Module fallback | P5 |
| LLM hallucination | Bad suggestions | Tools-only, engine gating, degradation path | P7 |
| Symbolic-dim complexity | Engine bugs | Bounded algebra, runtime annotations, property tests | P1 |
| Scope expansion | Delay | Phase gates, explicit non-goals, §26 approvals | All |
| Dataset licensing | Legal | License capture, bundled license-safe samples | P3 |

---

## 26. Open questions and decision log

### 26.1 Open questions (non-blocking)

1. Final product name (working title LayerLab).
2. LAN TLS policy: self-signed default or admin-provided certificate.
3. OIDC/SSO timeline after P6.
4. Sweep and ablation orchestration phase (post-P8 candidate).
5. Acceptance bar for Keras import (documented best-effort vs feature-complete).
6. Palette validation with users in situ (retain tokens regardless).

### 26.2 Decision log

| ID | Decision | Rationale |
|---|---|---|
| D-01 | Local web app: React 19 + TS (Vite), FastAPI + SQLite, monorepo | Native file access not required; fastest iteration; LAN-ready |
| D-02 | Codegen for PyTorch, Keras, Flax, ONNX/HF | Broad research and deployment reach |
| D-03 | OpenAI-compatible local LLM | Swap models freely; minimal adapter work |
| D-04 | Full in-app training | User requirement; closes the validate-train-export loop |
| D-05 | Vision, NLP, tabular, audio domains | User requirement; catalog breadth |
| D-06 | Import HF, timm/torchvision, ONNX, Keras | User requirement; fidelity tiers keep promises honest |
| D-07 | Multi-user LAN | Shared lab GPU host |
| D-08 | All four task families; detection/segmentation/audio in P8 | Scope control without dropping requirements |
| D-09 | Dataset-first with soft gate and Dataset Draft | Keeps context without blocking exploration |
| D-10 | In-place dataset swap with impact cascade | One living project; runs marked stale |
| D-11 | Auto-offer ranked baselines | Faster first success; teaches structure |
| D-12 | Show all layers, disable invalid with reason | Learning value and discoverability |
| D-13 | Coarse lock plus fork | Predictable; avoids CRDT cost |
| D-14 | Read-only code panel; Custom Module node | Keeps the graph authoritative |
| D-15 | Fine-tuning: head-only, freeze-by-depth, full, LoRA | Covers practical transfer-learning needs |
| D-16 | Tiered isolation | Ship on Windows now; harden in P7 |
| D-17 | Defaults: NCHW IR, train emitted module, safetensors-only, Dataset Draft, Test Bench, ghost anti-patterns, determinism on, quotas/GC | Validity, safety, reproducibility |
| D-18 | LayerLab as working title | Placeholder pending naming |

---

## 27. Glossary

| Term | Definition |
|---|---|
| CIG | Canonical Intermediate Graph: normalized, layout-explicit representation of an imported model |
| IR | Typed intermediate representation between graph and target emitters |
| Task Card | Machine-readable problem definition derived from a Dataset Profile |
| Dataset Profile | Measured description of a dataset including quality, splits, and stats |
| Dataset Draft | Metadata-only profile that satisfies the gate before files exist |
| Ghost tree | Depth-3 lookahead visualization of valid next-layer chains |
| Ladder (L1–L6) | Validation tiers from static inference to smoke training |
| Parity suite | Golden and generated cases ensuring TS and Python engines agree |
| Tied weights | Shared parameters across modules |
| PEFT | Parameter-efficient fine-tuning, including LoRA adapters |
| ECE | Expected calibration error |
| Lease | Time-bounded edit lock with heartbeat |
| Fork | Copy of a project version into a new editable project |
| Opaque module | Imported operation without a catalog mapping; shape-only contract |
| Fidelity tier | Declared level of graph and weight fidelity for an import format |

---

## Appendix A — FR to phase traceability

| Module | Phases |
|---|---|
| M00 Foundation | P0 |
| M01 Canvas | P0 viewer, P4 full interactions |
| M02 Catalog | P1, custom modules P7 |
| M03 Shape engine | P1 |
| M04 Constraints | P1 |
| M05 Suggestions | P3 baselines, P4 engine |
| M06 Codegen | P2 PyTorch, P5 PEFT, P7 Keras/Flax/ONNX/HF |
| M07 Validation | P2 L1–L5, P3 L6, P7 target tiers |
| M08 Import | P5 |
| M09 Copilot | P7 |
| M10 Dataset studio | P1 draft and profile, P3 full, P8 annotations/audio |
| M11 Training | P3 core, P5 presets and LoRA, P6 queue |
| M12 Test Bench | P3 |
| M13 Export | P2 bundle, P5 HF/ONNX, P7 HTML snapshot |
| M14 Platform and auth | P0 local stub, P6 full, P7 hardening |
| M15 Design and a11y | P0 tokens, P7 audit |

---

## Appendix B — End-to-end acceptance tests

| ID | Scenario | Pass condition |
|---|---|---|
| T1 | Upload mixed-format image dataset, accept baseline, train one epoch, test 10 files, export | Bundle runs; metrics and CSV produced |
| T2 | Attempt an invalid ghost chain and an invalid drag | Both rejected with reasons; graph unchanged |
| T3 | Swap a 10-class dataset for a 5-class set | Head re-locks; affected nodes flagged; runs marked stale |
| T4 | Import ResNet-50, replace head, freeze backbone, train, export | Round-trip diff ≤ 1e-4; exported code runs |
| T5 | LoRA fine-tune and merge-export | Adapter-aware validation passes; merged output matches |
| T6 | User B attempts traversal into user A storage | All attempts denied and audited |
| T7 | Two users edit one project | Lease held; other user read-only; fork works |
| T8 | Run the full loop with the LLM disabled | Deterministic features unaffected; copilot guidance shown |
| T9 | Emit Keras and Flax for golden graphs | Models construct and forward with matching shapes |
| T10 | Repeat a CPU run with identical seed and config | Metrics identical within 1e-6 |
| T11 | Pan and zoom a 1000-node graph | At least 30 fps; no dropped interactions |
| T12 | Trigger OOM artificially | Auto recovery completes or fails with guidance |
| T13 | Repeated test-set evaluation | Warning appears after third use; manifest records it |
| T14 | Export bundle and run it in a clean venv | Training smoke test passes without edits |

---

*End of document.*
