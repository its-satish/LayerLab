import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type {
  DatasetDraft,
  FineTunePreset,
  GhostNode,
  GhostSuggestResponse,
  GraphDocument,
  GraphEvalResult,
  LayerDescriptor,
  LoRAConfig,
  SuggestionAnchor,
  SuggestionBudget,
} from "@layerlab/protocol";
import { CatalogIndex } from "@layerlab/shape-engine";
import {
  api,
  type BaselineCandidate,
  type CodeEmitResponse,
  type CodegenTarget,
  type CopilotPreset,
  type DatasetRecord,
  type DiagnosticsReport,
  type EvalReport,
  type L3ValidationReport,
  type ProjectRecord,
  type ProjectSummary,
  type PropagationProbeReport,
  type RunConfig,
  type RunRecord,
  type TemplateSummary,
  type UserProfile,
  type ValidationLadderReport,
} from "./lib/api";
import { ShapeWorkerClient } from "./lib/shapeWorkerClient";
import {
  computeAutoLayout,
  copySelectedSubgraph,
  createEdgeId,
  createFrameFromSelection,
  createNodeFromDescriptor,
  pasteSubgraph,
  PatchHistory,
  toggleFrameFold,
  type SubgraphClipboard,
} from "./lib/graphStore";
import { DagCanvas2D } from "./components/DagCanvas2D";
import { ThreeArchViewport } from "./components/ThreeArchViewport";
import { LeftSidebar, type RailTab } from "./components/LeftSidebar";
import { InspectorPanel, type RightPanelTab } from "./components/InspectorPanel";
import type { CopilotPresetTrigger } from "./components/CopilotPanel";
import { BottomDrawer, type BottomDrawerTab } from "./components/BottomDrawer";
import { CommandPalette, type PaletteCommand } from "./components/CommandPalette";
import { BaselinesModal } from "./components/BaselinesModal";
import { PretrainedImportModal } from "./components/PretrainedImportModal";
import { DatasetPreviewModal } from "./components/DatasetPreviewModal";
import { WorkspaceAdminModal } from "./components/WorkspaceAdminModal";
import {
  AlertCircle,
  Blocks,
  Bot,
  Box,
  CheckCircle2,
  Code2,
  Columns2,
  Command as CommandIcon,
  Database,
  Download,
  FolderKanban,
  GitBranch,
  GitFork,
  ListTree,
  Lock,
  Moon,
  PanelRight,
  Redo2,
  Save,
  Shield,
  Sun,
  Undo2,
  Wand2,
} from "lucide-react";

type ViewMode = "2d" | "split" | "3d";

function resolveInitialTheme(): "dark" | "light" {
  try {
    const saved = localStorage.getItem("layerlab-theme");
    if (saved === "light" || saved === "dark") return saved;
    if (window.matchMedia?.("(prefers-color-scheme: light)").matches) return "light";
  } catch {
    // ignore storage errors
  }
  return "dark";
}

export const App: React.FC = () => {
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [activeProject, setActiveProject] = useState<ProjectRecord | null>(null);
  const [templates, setTemplates] = useState<TemplateSummary[]>([]);
  const [catalog, setCatalog] = useState<LayerDescriptor[]>([]);
  const [diagnostics, setDiagnostics] = useState<DiagnosticsReport | null>(null);
  const [currentUser, setCurrentUser] = useState<UserProfile | null>(null);
  const [securityModalOpen, setSecurityModalOpen] = useState(false);

  const [graph, setGraph] = useState<GraphDocument>({ nodes: [], edges: [], frames: [] });
  const [evalResult, setEvalResult] = useState<GraphEvalResult | null>(null);
  const [l3Report, setL3Report] = useState<L3ValidationReport | null>(null);
  const [ladderReport, setLadderReport] = useState<ValidationLadderReport | null>(null);
  const [ladderLoading, setLadderLoading] = useState(false);
  const [exportLoading, setExportLoading] = useState(false);

  const [emittedCode, setEmittedCode] = useState<CodeEmitResponse | null>(null);
  const [codeLoading, setCodeLoading] = useState(false);
  const [codegenTarget, setCodegenTarget] = useState<CodegenTarget>("pytorch");
  const [baselineCode, setBaselineCode] = useState<string>("");
  const [diffText, setDiffText] = useState<string>("");
  const [pendingCopilotTrigger, setPendingCopilotTrigger] = useState<CopilotPresetTrigger | null>(null);
  const [ariaAnnouncement, setAriaAnnouncement] = useState<string>("");

  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [focusNodeReq, setFocusNodeReq] = useState<{ nodeId: string; seq: number } | null>(null);
  const handleJumpToNode = useCallback((id: string) => {
    setSelectedIds([id]);
    setFocusNodeReq((prev) => ({ nodeId: id, seq: (prev?.seq ?? 0) + 1 }));
    setAriaAnnouncement(`Selected and focused block ${id}`);
  }, []);
  const [railTab, setRailTab] = useState<RailTab>("catalog");
  const [leftOpen, setLeftOpen] = useState<boolean>(() => window.innerWidth >= 1020);
  const [rightOpen, setRightOpen] = useState<boolean>(() => window.innerWidth >= 1120);
  const [rightTab, setRightTab] = useState<RightPanelTab>("inspector");
  const [viewMode, setViewMode] = useState<ViewMode>(() => (window.innerWidth < 900 ? "2d" : "split"));
  const [theme, setTheme] = useState<"dark" | "light">(resolveInitialTheme);
  const [density, setDensity] = useState<"comfortable" | "compact">(() => {
    try {
      const saved = localStorage.getItem("layerlab-density");
      return saved === "compact" ? "compact" : "comfortable";
    } catch {
      return "comfortable";
    }
  });
  const [autosaveStatus, setAutosaveStatus] = useState<"saved" | "saving" | "idle">("idle");
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(false);
  const [bottomTab, setBottomTab] = useState<BottomDrawerTab>("validation");
  const [leftWidth, setLeftWidth] = useState<number>(() => {
    try {
      const saved = JSON.parse(localStorage.getItem("layerlab_layout_v1") || "{}");
      return typeof saved.leftWidth === "number" ? Math.min(560, Math.max(210, saved.leftWidth)) : 275;
    } catch {
      return 275;
    }
  });
  const [rightWidth, setRightWidth] = useState<number>(() => {
    try {
      const saved = JSON.parse(localStorage.getItem("layerlab_layout_v1") || "{}");
      return typeof saved.rightWidth === "number" ? Math.min(640, Math.max(240, saved.rightWidth)) : 325;
    } catch {
      return 325;
    }
  });
  const [bottomHeight, setBottomHeight] = useState<number>(() => {
    try {
      const saved = JSON.parse(localStorage.getItem("layerlab_layout_v1") || "{}");
      return typeof saved.bottomHeight === "number" ? Math.min(900, Math.max(140, saved.bottomHeight)) : 245;
    } catch {
      return 245;
    }
  });
  const [bottomExpanded, setBottomExpanded] = useState(false);
  const [draggingPane, setDraggingPane] = useState<"left" | "right" | "bottom" | null>(null);

  useEffect(() => {
    try {
      localStorage.setItem("layerlab_layout_v1", JSON.stringify({ leftWidth, rightWidth, bottomHeight }));
    } catch {
      // ignore storage errors
    }
  }, [leftWidth, rightWidth, bottomHeight]);

  const startPaneResize = useCallback(
    (pane: "left" | "right" | "bottom") => (e: React.PointerEvent<HTMLDivElement>) => {
      e.preventDefault();
      const startX = e.clientX;
      const startY = e.clientY;
      const initLeft = leftWidth;
      const initRight = rightWidth;
      const initBottom = bottomExpanded ? Math.round(window.innerHeight * 0.72) : bottomHeight;
      if (pane === "bottom" && bottomExpanded) setBottomExpanded(false);
      setDraggingPane(pane);
      document.body.style.userSelect = "none";
      const onMove = (ev: PointerEvent) => {
        if (pane === "left") {
          setLeftWidth(Math.min(560, Math.max(210, Math.round(initLeft + (ev.clientX - startX)))));
        } else if (pane === "right") {
          setRightWidth(Math.min(640, Math.max(240, Math.round(initRight - (ev.clientX - startX)))));
        } else {
          const maxB = Math.max(260, Math.round(window.innerHeight * 0.85));
          setBottomHeight(Math.min(maxB, Math.max(140, Math.round(initBottom - (ev.clientY - startY)))));
        }
      };
      const onUp = () => {
        setDraggingPane(null);
        document.body.style.userSelect = "";
        window.removeEventListener("pointermove", onMove);
        window.removeEventListener("pointerup", onUp);
      };
      window.addEventListener("pointermove", onMove);
      window.addEventListener("pointerup", onUp);
    },
    [leftWidth, rightWidth, bottomHeight, bottomExpanded]
  );

  const [datasets, setDatasets] = useState<DatasetRecord[]>([]);
  const [datasetLoading, setDatasetLoading] = useState(false);
  const [runs, setRuns] = useState<RunRecord[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [testEvalReport, setTestEvalReport] = useState<{
    split: string;
    test_eval_count: number;
    holdout_warning: string | null;
    report: EvalReport;
  } | null>(null);
  const [baselinesOpen, setBaselinesOpen] = useState(false);
  const [baselinesLoading, setBaselinesLoading] = useState(false);
  const [baselines, setBaselines] = useState<BaselineCandidate[]>([]);
  const [importOpen, setImportOpen] = useState(false);
  const [previewDataset, setPreviewDataset] = useState<DatasetRecord | null>(null);
  const [propReport, setPropReport] = useState<PropagationProbeReport | null>(null);
  const [propLoading, setPropLoading] = useState(false);
  const [propError, setPropError] = useState<string | null>(null);
  const [propSplit, setPropSplit] = useState<"train" | "val" | "test">("val");
  const [propSampleIdx, setPropSampleIdx] = useState(0);
  const [propPhase, setPropPhase] = useState<"idle" | "forward" | "backward">("idle");
  const [propActiveNodeId, setPropActiveNodeId] = useState<string | null>(null);
  const [liveFlowOnTrain, setLiveFlowOnTrain] = useState(true);
  const liveFlowOnTrainRef = useRef(liveFlowOnTrain);
  liveFlowOnTrainRef.current = liveFlowOnTrain;
  const propTimerRef = useRef<number | null>(null);

  const stopPropAnimation = useCallback(() => {
    if (propTimerRef.current !== null) {
      window.clearInterval(propTimerRef.current);
      propTimerRef.current = null;
    }
    setPropPhase("idle");
    setPropActiveNodeId(null);
  }, []);

  useEffect(() => () => stopPropAnimation(), [stopPropAnimation]);

  const playPropAnimation = useCallback(
    (mode: "forward" | "backward" | "cycle", overrideOrder?: string[]) => {
      stopPropAnimation();
      const order = overrideOrder ?? propReport?.topo_order ?? evalResult?.topo_order ?? graph.nodes.map((n) => n.id);
      if (order.length === 0) return;
      const steps: Array<{ phase: "forward" | "backward"; nid: string }> = [];
      if (mode === "forward" || mode === "cycle") {
        order.forEach((nid) => steps.push({ phase: "forward", nid }));
      }
      if (mode === "backward" || mode === "cycle") {
        [...order].reverse().forEach((nid) => steps.push({ phase: "backward", nid }));
      }
      let cursor = 0;
      setPropPhase(steps[0].phase);
      setPropActiveNodeId(steps[0].nid);
      const stepMs = Math.max(85, Math.min(240, Math.round(2400 / Math.max(steps.length, 1))));
      propTimerRef.current = window.setInterval(() => {
        cursor += 1;
        if (cursor >= steps.length) {
          stopPropAnimation();
          return;
        }
        setPropPhase(steps[cursor].phase);
        setPropActiveNodeId(steps[cursor].nid);
      }, stepMs);
    },
    [evalResult?.topo_order, graph.nodes, propReport?.topo_order, stopPropAnimation]
  );

  const handleRunPropProbe = useCallback(async () => {
    setPropLoading(true);
    setPropError(null);
    stopPropAnimation();
    try {
      const rep = await api.probePropagation({
        graph,
        task_card: activeProject?.task_card ?? null,
        project_id: activeProject?.id,
        dataset_id: activeProject?.dataset_id ?? undefined,
        split: propSplit,
        sample_index: propSampleIdx,
        batch_size: 2,
      });
      setPropReport(rep);
      setBottomTab("propflow");
      playPropAnimation("cycle", rep.topo_order);
    } catch (err) {
      setPropError(err instanceof Error ? err.message : String(err));
    } finally {
      setPropLoading(false);
    }
  }, [activeProject?.dataset_id, activeProject?.id, activeProject?.task_card, graph, playPropAnimation, propSampleIdx, propSplit, stopPropAnimation]);

  const propNodeHealth = useMemo(() => {
    const map: Record<string, string> = {};
    if (propReport) {
      for (const n of propReport.nodes) map[n.node_id] = n.health;
    }
    return map;
  }, [propReport]);

  const propNodeHealthInfo = useMemo(() => {
    const map: Record<string, { health: string; grad_norm?: number | null; act_l2?: number; weight_delta?: number | null }> = {};
    if (propReport) {
      for (const n of propReport.nodes) {
        map[n.node_id] = {
          health: n.health,
          grad_norm: n.backward.param_grad_norm ?? n.backward.grad_l2_norm,
          act_l2: n.forward.l2_norm,
          weight_delta: n.weight_delta,
        };
      }
    }
    return map;
  }, [propReport]);
  const [loraConfig, setLoraConfig] = useState<LoRAConfig>({
    enabled: false,
    rank: 8,
    alpha: 16,
    dropout: 0.05,
    target_modules: ["linear", "attention"],
    bias: "none",
    merge_on_export: true,
  });

  // Phase 4: Suggestion Engine, Ghost Tree, Budget, Clipboard, Banner
  const [budget, setBudget] = useState<SuggestionBudget | null>(null);
  const [ghostResponse, setGhostResponse] = useState<GhostSuggestResponse | null>(null);
  const [ghostLoading, setGhostLoading] = useState(false);
  const [clipboard, setClipboard] = useState<SubgraphClipboard | null>(null);
  const [interactionBanner, setInteractionBanner] = useState<{
    kind: "error" | "info";
    message: string;
    fixes?: string[];
  } | null>(null);

  const historyRef = useRef(new PatchHistory());
  const workerRef = useRef<ShapeWorkerClient | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const autosaveTimerRef = useRef<number | null>(null);

  const catalogIndex = useMemo(
    () => (catalog.length > 0 ? new CatalogIndex({ catalog_version: "1.0.0", layers: catalog }) : new CatalogIndex()),
    [catalog]
  );

  // Reduced motion media listener
  useEffect(() => {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    setReducedMotion(mq.matches);
    const handler = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    mq.addEventListener("change", handler);
    return () => mq.removeEventListener("change", handler);
  }, []);

  // Apply & persist theme and density tokens
  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    document.documentElement.setAttribute("data-density", density);
    try {
      localStorage.setItem("layerlab-theme", theme);
      localStorage.setItem("layerlab-density", density);
    } catch {
      // ignore storage errors
    }
  }, [theme, density]);

  // Initialize Web Worker for off-thread L1 shape inference
  useEffect(() => {
    const client = new ShapeWorkerClient((res) => setEvalResult(res));
    workerRef.current = client;
    return () => client.dispose();
  }, []);

  // Re-evaluate graph in worker whenever graph or taskCard changes
  useEffect(() => {
    workerRef.current?.evaluate(graph, activeProject?.task_card ?? null);
  }, [graph, activeProject?.task_card]);

  // Live PyTorch code emission + diff synced cleanly with edits
  useEffect(() => {
    if (graph.nodes.length === 0) {
      setEmittedCode(null);
      setDiffText("");
      return;
    }
    let cancelled = false;
    const timer = window.setTimeout(async () => {
      setCodeLoading(true);
      try {
        const res = await api.emitCode({
          project_name: activeProject?.name ?? "LayerLab Architecture",
          target: codegenTarget,
          graph,
          task_card: activeProject?.task_card ?? null,
          dataset_draft: activeProject?.dataset_draft ?? null,
          lora_config: loraConfig.enabled ? loraConfig : null,
        });
        if (cancelled) return;
        setEmittedCode(res);
        setBaselineCode((prev) => {
          const base = prev || res.code;
          if (base !== res.code) {
            void api
              .diffCode({
                previous_code: base,
                target: codegenTarget,
                project_name: activeProject?.name ?? "LayerLab Architecture",
                graph,
                task_card: activeProject?.task_card ?? null,
              })
              .then((d) => {
                if (!cancelled) setDiffText(d.diff);
              });
          } else {
            setDiffText("");
          }
          return base;
        });
      } catch {
        // ignore transient errors during rapid edits
      } finally {
        if (!cancelled) setCodeLoading(false);
      }
    }, 260);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [graph, codegenTarget, activeProject?.id, activeProject?.name, activeProject?.task_card, activeProject?.dataset_draft, loraConfig]);

  // Bootstrap initial data from FastAPI
  const reloadWorkspaceForUser = useCallback(async () => {
    const [me, projList, dsList] = await Promise.all([api.getMe(), api.listProjects(), api.listDatasets()]);
    setCurrentUser(me);
    setProjects(projList);
    setDatasets(dsList);
    if (projList[0]) {
      const [full, projRuns] = await Promise.all([api.getProject(projList[0].id), api.listRuns(projList[0].id)]);
      historyRef.current.clear();
      workerRef.current?.reset();
      setActiveProject(full);
      setGraph(full.graph);
      setRuns(projRuns);
      setSelectedRunId(projRuns[0]?.id ?? null);
    } else {
      setActiveProject(null);
      setGraph({ nodes: [], edges: [], frames: [] });
      setRuns([]);
      setSelectedRunId(null);
    }
  }, []);

  useEffect(() => {
    (async () => {
      const [catRes, tplRes, projList, diagRes, dsList, me] = await Promise.all([
        api.catalog(),
        api.templates(),
        api.listProjects(),
        api.diagnostics(),
        api.listDatasets(),
        api.getMe().catch(() => null),
      ]);
      setCatalog(catRes.layers);
      setTemplates(tplRes);
      setProjects(projList);
      setDiagnostics(diagRes);
      setDatasets(dsList);
      if (me) setCurrentUser(me);
      if (projList[0]) {
        const [full, projRuns] = await Promise.all([api.getProject(projList[0].id), api.listRuns(projList[0].id)]);
        setActiveProject(full);
        setGraph(full.graph);
        setRuns(projRuns);
        setSelectedRunId(projRuns[0]?.id ?? null);
        setSelectedIds(full.graph.nodes[0] ? [full.graph.nodes[0].id] : []);
      }
    })().catch((err) => console.error("Bootstrap error:", err));
  }, []);

  const refreshProjectRuns = useCallback(async (projectId: string) => {
    const list = await api.listRuns(projectId);
    setRuns(list);
    if (list[0]) setSelectedRunId((prev) => prev ?? list[0].id);
  }, []);

  const scheduleAutosave = useCallback(
    (nextGraph: GraphDocument) => {
      if (!activeProject) return;
      if (autosaveTimerRef.current) window.clearTimeout(autosaveTimerRef.current);
      setAutosaveStatus("saving");
      autosaveTimerRef.current = window.setTimeout(async () => {
        try {
          await api.autosaveDraft(activeProject.current_version_id, {
            graph: nextGraph,
            dataset_draft: activeProject.dataset_draft,
          });
          setAutosaveStatus("saved");
        } catch {
          setAutosaveStatus("idle");
        }
      }, 800);
    },
    [activeProject]
  );

  const commitGraphChange = useCallback(
    (label: string, nextGraph: GraphDocument, affectsShape: boolean, dirtySeeds: string[] = []) => {
      const prevGraph = graph;
      historyRef.current.push({
        label,
        affectsShape,
        dirtySeeds,
        apply: () => nextGraph,
        revert: () => prevGraph,
      });
      setGraph(nextGraph);
      setL3Report(null);
      setLadderReport(null);
      scheduleAutosave(nextGraph);
    },
    [graph, scheduleAutosave]
  );

  const handleUndo = useCallback(() => {
    const res = historyRef.current.undo(graph);
    if (!res) return;
    setGraph(res.doc);
    scheduleAutosave(res.doc);
  }, [graph, scheduleAutosave]);

  const handleRedo = useCallback(() => {
    const res = historyRef.current.redo(graph);
    if (!res) return;
    setGraph(res.doc);
    scheduleAutosave(res.doc);
  }, [graph, scheduleAutosave]);

  const handleAddLayer = useCallback(
    (desc: LayerDescriptor) => {
      const existing = new Set(graph.nodes.map((n) => n.id));
      const anchor = selectedIds[0] ? graph.nodes.find((n) => n.id === selectedIds[0]) : graph.nodes[graph.nodes.length - 1];
      const x = anchor ? anchor.position.x + 264 : 80;
      const y = anchor ? anchor.position.y : 180;
      const newNode = createNodeFromDescriptor(desc, x, y, existing);
      const nextEdges = [...graph.edges];

      if (anchor && desc.ports.inputs.length > 0) {
        const anchorDesc = catalogIndex.get(anchor.catalog_id);
        const outPort = anchorDesc?.ports.outputs[0]?.id;
        const inPort = desc.ports.inputs[0]?.id;
        if (outPort && inPort) {
          nextEdges.push({
            id: createEdgeId(nextEdges),
            from_node: anchor.id,
            from_port: outPort,
            to_node: newNode.id,
            to_port: inPort,
          });
        }
      }

      const nextGraph: GraphDocument = { ...graph, nodes: [...graph.nodes, newNode], edges: nextEdges };
      commitGraphChange(`Add ${desc.name}`, nextGraph, true, [newNode.id]);
      setSelectedIds([newNode.id]);
    },
    [graph, selectedIds, catalogIndex, commitGraphChange]
  );

  const handleAppendNextLayer = useCallback(
    (fromNodeId: string, desc: LayerDescriptor) => {
      const anchor = graph.nodes.find((n) => n.id === fromNodeId);
      if (!anchor) return;
      const existing = new Set(graph.nodes.map((n) => n.id));
      const newNode = createNodeFromDescriptor(desc, anchor.position.x + 264, anchor.position.y, existing);
      const fromDesc = catalogIndex.get(anchor.catalog_id);
      const outPort = fromDesc?.ports.outputs[0]?.id ?? "out";
      const inPort = desc.ports.inputs[0]?.id ?? "in";
      const nextGraph: GraphDocument = {
        ...graph,
        nodes: [...graph.nodes, newNode],
        edges: [
          ...graph.edges,
          { id: createEdgeId(graph.edges), from_node: anchor.id, from_port: outPort, to_node: newNode.id, to_port: inPort },
        ],
      };
      commitGraphChange(`Append ${desc.name}`, nextGraph, true, [newNode.id]);
      setSelectedIds([newNode.id]);
    },
    [graph, catalogIndex, commitGraphChange]
  );

  const handleMoveNodes = useCallback(
    (moves: Record<string, { x: number; y: number }>, commit: boolean) => {
      const nextGraph: GraphDocument = {
        ...graph,
        nodes: graph.nodes.map((n) => (moves[n.id] ? { ...n, position: { ...n.position, ...moves[n.id] } } : n)),
      };
      if (commit) {
        commitGraphChange("Move nodes", nextGraph, false);
      } else {
        setGraph(nextGraph);
      }
    },
    [graph, commitGraphChange]
  );

  const handleConnect = useCallback(
    (fromNode: string, fromPort: string, toNode: string, toPort: string) => {
      const exists = graph.edges.some(
        (e) => e.from_node === fromNode && e.from_port === fromPort && e.to_node === toNode && e.to_port === toPort
      );
      if (exists) return;
      const filtered = graph.edges.filter((e) => !(e.to_node === toNode && e.to_port === toPort));
      const nextGraph: GraphDocument = {
        ...graph,
        edges: [...filtered, { id: createEdgeId(filtered), from_node: fromNode, from_port: fromPort, to_node: toNode, to_port: toPort }],
      };
      commitGraphChange("Connect edge", nextGraph, true, [toNode]);
    },
    [graph, commitGraphChange]
  );

  const handleDeleteSelected = useCallback(() => {
    if (selectedIds.length === 0) return;
    const del = new Set(selectedIds);
    const nextGraph: GraphDocument = {
      ...graph,
      nodes: graph.nodes.filter((n) => !del.has(n.id)),
      edges: graph.edges.filter((e) => !del.has(e.from_node) && !del.has(e.to_node)),
    };
    commitGraphChange("Delete selection", nextGraph, true);
    setSelectedIds([]);
  }, [graph, selectedIds, commitGraphChange]);

  const handleDuplicateSelected = useCallback(() => {
    if (selectedIds.length === 0) return;
    const existing = new Set(graph.nodes.map((n) => n.id));
    const clones = selectedIds
      .map((id) => graph.nodes.find((n) => n.id === id))
      .filter(Boolean)
      .map((orig) => {
        const desc = catalogIndex.get(orig!.catalog_id);
        const clone = desc
          ? createNodeFromDescriptor(desc, orig!.position.x + 36, orig!.position.y + 48, existing)
          : { ...orig!, id: `${orig!.id}_copy`, position: { x: orig!.position.x + 36, y: orig!.position.y + 48 } };
        existing.add(clone.id);
        return { ...clone, arch_params: { ...orig!.arch_params }, notes: orig!.notes };
      });
    const nextGraph: GraphDocument = { ...graph, nodes: [...graph.nodes, ...clones] };
    commitGraphChange("Duplicate selection", nextGraph, true, clones.map((c) => c.id));
    setSelectedIds(clones.map((c) => c.id));
  }, [graph, selectedIds, catalogIndex, commitGraphChange]);

  const handleUpdateParam = useCallback(
    (nodeId: string, paramName: string, value: unknown, affectsShape: boolean) => {
      const nextGraph: GraphDocument = {
        ...graph,
        nodes: graph.nodes.map((n) =>
          n.id === nodeId ? { ...n, arch_params: { ...n.arch_params, [paramName]: value } } : n
        ),
      };
      commitGraphChange(`Edit ${paramName}`, nextGraph, affectsShape, affectsShape ? [nodeId] : []);
    },
    [graph, commitGraphChange]
  );

  const handleUpdateNotes = useCallback(
    (nodeId: string, notes: string) => {
      const nextGraph: GraphDocument = {
        ...graph,
        nodes: graph.nodes.map((n) => (n.id === nodeId ? { ...n, notes } : n)),
      };
      commitGraphChange("Edit notes", nextGraph, false);
    },
    [graph, commitGraphChange]
  );

  const handleSnapshot = useCallback(async () => {
    if (!activeProject) return;
    const note = window.prompt("Snapshot version note:", `Snapshot ${activeProject.versions.length + 1}`) ?? "Manual snapshot";
    const updated = await api.createSnapshot(activeProject.id, {
      note,
      graph,
      dataset_draft: activeProject.dataset_draft,
    });
    setActiveProject(updated);
    setAutosaveStatus("saved");
    if (emittedCode) {
      setBaselineCode(emittedCode.code);
      setDiffText("");
    }
  }, [activeProject, graph, emittedCode]);

  const handleRunL1Server = useCallback(async () => {
    const res = await api.validateL1({
      project_id: activeProject?.id,
      version_id: activeProject?.current_version_id,
      graph,
      task_card: activeProject?.task_card ?? null,
    });
    setEvalResult(res.eval as GraphEvalResult);
    setAriaAnnouncement(`L1 validation ${res.passed ? "passed" : "failed"}.`);
  }, [activeProject, graph]);

  const handleRunLadderServer = useCallback(
    async (maxTier: "L5" | "L6" = "L5", targetOverride?: CodegenTarget) => {
      const tgt = targetOverride ?? codegenTarget;
      setLadderLoading(true);
      try {
        const rep = await api.validateLadder({
          project_id: activeProject?.id,
          version_id: activeProject?.current_version_id,
          graph,
          task_card: activeProject?.task_card ?? null,
          dataset_draft: activeProject?.dataset_draft ?? null,
          max_tier: tgt === "pytorch" ? maxTier : "L4",
          smoke_steps: tgt === "pytorch" && maxTier === "L6" ? 2 : undefined,
          lora_config: tgt === "pytorch" && loraConfig.enabled ? loraConfig : null,
          target: tgt,
        });
        setLadderReport(rep);
        if (rep.l3) setL3Report(rep.l3);
        setAriaAnnouncement(`${tgt} validation ${rep.passed ? "passed" : "stopped"} at ${rep.highest_passed_tier}.`);
      } finally {
        setLadderLoading(false);
      }
    },
    [activeProject, codegenTarget, graph, loraConfig]
  );

  const handleApplyFinetunePreset = useCallback(
    async (preset: FineTunePreset, freezeDepth: number) => {
      const res = await api.applyFinetunePreset({ graph, preset, freeze_depth: freezeDepth });
      commitGraphChange(`Fine-tune preset: ${preset}`, res.graph, false);
    },
    [graph, commitGraphChange]
  );

  const handleExportBundle = useCallback(async () => {
    if (!activeProject) return;
    setExportLoading(true);
    try {
      await api.autosaveDraft(activeProject.current_version_id, {
        graph,
        dataset_draft: activeProject.dataset_draft,
      });
      const blob = await api.exportBundleBlob(activeProject.id, selectedRunId);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${activeProject.name.toLowerCase().replace(/\s+/g, "_")}_export_v1.zip`;
      a.click();
      URL.revokeObjectURL(url);
      setAriaAnnouncement("Export Bundle v1 downloaded.");
    } catch (err) {
      window.alert(`Export blocked: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setExportLoading(false);
    }
  }, [activeProject, graph, selectedRunId]);

  const handleExportOnnx = useCallback(async () => {
    if (!activeProject) return;
    setExportLoading(true);
    try {
      await api.autosaveDraft(activeProject.current_version_id, {
        graph,
        dataset_draft: activeProject.dataset_draft,
      });
      const blob = await api.exportOnnxBlob(activeProject.id, selectedRunId);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${activeProject.name.toLowerCase().replace(/\s+/g, "_")}.onnx`;
      a.click();
      URL.revokeObjectURL(url);
      setAriaAnnouncement("ONNX model exported.");
    } catch (err) {
      window.alert(`ONNX Export blocked: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setExportLoading(false);
    }
  }, [activeProject, graph, selectedRunId]);

  const handleExportHtml = useCallback(async () => {
    if (!activeProject) return;
    setExportLoading(true);
    try {
      await api.autosaveDraft(activeProject.current_version_id, {
        graph,
        dataset_draft: activeProject.dataset_draft,
      });
      const blob = await api.exportHtmlBlob(activeProject.id, selectedRunId);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${activeProject.name.toLowerCase().replace(/\s+/g, "_")}_snapshot.html`;
      a.click();
      URL.revokeObjectURL(url);
      setAriaAnnouncement("Static HTML snapshot exported.");
    } catch (err) {
      window.alert(`HTML Snapshot failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setExportLoading(false);
    }
  }, [activeProject, graph, selectedRunId]);

  const handleTriggerCopilotPreset = useCallback(
    (preset: CopilotPreset, prompt: string, nodeId?: string | null) => {
      setRightTab("copilot");
      setRightOpen(true);
      setPendingCopilotTrigger({
        id: Date.now(),
        preset,
        prompt,
        nodeId: nodeId ?? selectedIds[0] ?? null,
        target: codegenTarget === "pytorch" ? "keras" : codegenTarget,
      });
    },
    [codegenTarget, selectedIds]
  );

  const handleImportedProjectReady = useCallback(async (importedProj: ProjectRecord, summary: string) => {
    const list = await api.listProjects();
    setProjects(list);
    historyRef.current.clear();
    workerRef.current?.reset();
    setActiveProject(importedProj);
    setGraph(importedProj.graph);
    setRuns([]);
    setSelectedRunId(null);
    setTestEvalReport(null);
    setL3Report(null);
    setLadderReport(null);
    setBaselineCode("");
    setDiffText("");
    setSelectedIds(importedProj.graph.nodes[0] ? [importedProj.graph.nodes[0].id] : []);
    setInteractionBanner({ kind: "info", message: summary });
  }, []);

  const handleOpenBaselines = useCallback(async () => {
    if (!activeProject) return;
    setBaselinesOpen(true);
    setBaselinesLoading(true);
    try {
      const list = await api.getBaselines(activeProject.id);
      setBaselines(list);
    } finally {
      setBaselinesLoading(false);
    }
  }, [activeProject]);

  const handleStartRun = useCallback(
    async (config: RunConfig) => {
      if (!activeProject) return;
      try {
        await api.autosaveDraft(activeProject.current_version_id, {
          graph,
          dataset_draft: activeProject.dataset_draft,
        });
        const created = await api.startRun(activeProject.id, config);
        setSelectedRunId(created.id);
        setTestEvalReport(null);
        await refreshProjectRuns(activeProject.id);

        const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
        const ws = new WebSocket(`${proto}//${window.location.host}/ws/runs/${created.id}`);
        ws.onmessage = (msg) => {
          void refreshProjectRuns(activeProject.id);
          if (!liveFlowOnTrainRef.current) return;
          try {
            const ev = JSON.parse(String(msg.data)) as {
              type?: string;
              phase?: string;
              topo_order?: string[];
              report?: PropagationProbeReport;
            };
            if (ev.type === "train_phase") {
              playPropAnimation(ev.phase === "backward" ? "backward" : "forward", ev.topo_order);
            } else if (ev.type === "prop_snapshot" && ev.report) {
              setPropReport(ev.report);
            }
          } catch {
            // Ignore non-JSON heartbeat frames
          }
        };
        const poller = window.setInterval(async () => {
          const cur = await api.getRun(created.id);
          await refreshProjectRuns(activeProject.id);
          if (liveFlowOnTrainRef.current) {
            api.getRunPropagation(created.id).then((rep) => setPropReport(rep)).catch(() => undefined);
          }
          if (cur.status !== "running" && cur.status !== "queued") {
            window.clearInterval(poller);
            ws.close();
            if (liveFlowOnTrainRef.current) {
              api.getRunPropagation(created.id).then((rep) => setPropReport(rep)).catch(() => undefined);
              stopPropAnimation();
            }
          }
        }, 700);
      } catch (err) {
        window.alert(`Training blocked: ${err instanceof Error ? err.message : String(err)}`);
      }
    },
    [activeProject, graph, refreshProjectRuns]
  );

  const handleStopRun = useCallback(
    async (runId: string) => {
      await api.stopRun(runId);
      if (activeProject) await refreshProjectRuns(activeProject.id);
    },
    [activeProject, refreshProjectRuns]
  );

  const handleEvaluateTest = useCallback(
    async (runId: string) => {
      const rep = await api.evaluateTest(runId);
      setTestEvalReport(rep);
      if (activeProject) await refreshProjectRuns(activeProject.id);
    },
    [activeProject, refreshProjectRuns]
  );

  // Phase 4: Suggestion Engine & Ghost Tree handlers
  const handleRequestGhosts = useCallback(
    async (anchor: SuggestionAnchor) => {
      setGhostLoading(true);
      setInteractionBanner(null);
      try {
        const recentIds = graph.nodes.slice(-5).map((n) => n.catalog_id);
        const res = await api.suggestGhosts({
          graph,
          anchor,
          task_card: activeProject?.task_card ?? null,
          budget,
          max_depth: 3,
          beam_width: 3,
          recent_layer_ids: recentIds,
        });
        setGhostResponse(res);
        if (res.tree.length === 0) {
          setInteractionBanner({
            kind: "info",
            message: "No valid shape-compatible Ghost suggestions found for this anchor.",
          });
        }
      } catch (err) {
        setInteractionBanner({
          kind: "error",
          message: err instanceof Error ? err.message : "Failed to compute suggestions",
        });
      } finally {
        setGhostLoading(false);
      }
    },
    [graph, activeProject?.task_card, budget]
  );

  const handleCommitGhost = useCallback(
    async (ghost: GhostNode): Promise<{ ok: boolean; error?: string; fixes?: string[] }> => {
      if (!ghostResponse) return { ok: false, error: "No active ghost tree" };
      const res = await api.commitGhost({
        graph,
        anchor: ghostResponse.anchor,
        chain: ghost.chain.map((s) => ({ catalog_id: s.catalog_id, arch_params: s.arch_params })),
        task_card: activeProject?.task_card ?? null,
        budget,
        expected_out_shape: ghost.resulting_shape,
      });
      if (!res.committed) {
        setInteractionBanner({
          kind: "error",
          message: res.error ?? "Ghost chain commit failed validation",
          fixes: res.fix_options,
        });
        return { ok: false, error: res.error ?? "Commit failed", fixes: res.fix_options };
      }
      commitGraphChange(
        `Commit Ghost: ${ghost.chain.map((s) => s.name).join(" → ")}`,
        res.graph,
        true,
        res.added_node_ids
      );
      setGhostResponse(null);
      setInteractionBanner(null);
      if (res.added_node_ids.length > 0) {
        setSelectedIds([res.added_node_ids[res.added_node_ids.length - 1]]);
      }
      return { ok: true };
    },
    [ghostResponse, graph, activeProject?.task_card, budget, commitGraphChange]
  );

  const handleDropCatalogLayer = useCallback(
    async (catalogId: string, pos: { x: number; y: number }, targetEdgeId: string | null) => {
      const desc = catalogIndex.get(catalogId);
      if (!desc) return;
      setInteractionBanner(null);

      if (targetEdgeId) {
        const res = await api.commitGhost({
          graph,
          anchor: { kind: "edge", edge_id: targetEdgeId },
          chain: [{ catalog_id: catalogId, arch_params: {} }],
          task_card: activeProject?.task_card ?? null,
          budget,
        });
        if (!res.committed) {
          setInteractionBanner({
            kind: "error",
            message: res.error ?? `Cannot insert ${desc.name} into edge`,
            fixes: res.fix_options,
          });
          return;
        }
        commitGraphChange(`Insert ${desc.name} into edge`, res.graph, true, res.added_node_ids);
        if (res.added_node_ids[0]) setSelectedIds([res.added_node_ids[0]]);
        return;
      }

      const existing = new Set(graph.nodes.map((n) => n.id));
      const newNode = createNodeFromDescriptor(desc, pos.x, pos.y, existing);
      const nextGraph: GraphDocument = { ...graph, nodes: [...graph.nodes, newNode] };
      commitGraphChange(`Drop ${desc.name}`, nextGraph, true, [newNode.id]);
      setSelectedIds([newNode.id]);
    },
    [catalogIndex, graph, activeProject?.task_card, budget, commitGraphChange]
  );

  const handleInsertExistingNodeOnEdge = useCallback(
    async (nodeId: string, edgeId: string) => {
      const node = graph.nodes.find((n) => n.id === nodeId);
      const edge = graph.edges.find((e) => e.id === edgeId);
      if (!node || !edge) return;
      const desc = catalogIndex.get(node.catalog_id);
      if (!desc || desc.ports.inputs.length === 0 || desc.ports.outputs.length === 0) {
        setInteractionBanner({
          kind: "error",
          message: `${desc?.name ?? node.catalog_id} cannot be inserted mid-edge (requires input & output ports)`,
        });
        return;
      }
      const nextEdges = graph.edges.filter((e) => e.id !== edgeId);
      nextEdges.push(
        {
          id: createEdgeId(nextEdges),
          from_node: edge.from_node,
          from_port: edge.from_port,
          to_node: node.id,
          to_port: desc.ports.inputs[0].id,
        },
        {
          id: createEdgeId(nextEdges),
          from_node: node.id,
          from_port: desc.ports.outputs[0].id,
          to_node: edge.to_node,
          to_port: edge.to_port,
        }
      );
      const candidateGraph: GraphDocument = { ...graph, edges: nextEdges };
      const check = await api.validateL1({
        graph: candidateGraph,
        task_card: activeProject?.task_card ?? null,
      });
      const evalObj = check.eval as GraphEvalResult;
      const nRes = evalObj.nodes[node.id];
      const dRes = evalObj.nodes[edge.to_node];
      if (nRes?.status === "error" || dRes?.status === "error") {
        const errMsg = nRes?.issues[0]?.message ?? dRes?.issues[0]?.message ?? "Incompatible mid-edge insertion";
        setInteractionBanner({ kind: "error", message: `Insert rejected: ${errMsg}` });
        return;
      }
      commitGraphChange(`Insert ${desc.name} into edge`, candidateGraph, true, [node.id, edge.to_node]);
      setInteractionBanner(null);
    },
    [graph, catalogIndex, activeProject?.task_card, commitGraphChange]
  );

  const handleDeleteEdge = useCallback(
    (edgeId: string) => {
      const nextGraph: GraphDocument = { ...graph, edges: graph.edges.filter((e) => e.id !== edgeId) };
      commitGraphChange("Disconnect edge", nextGraph, true);
    },
    [graph, commitGraphChange]
  );

  const handleCreateFrame = useCallback(
    (nodeIds: string[]) => {
      const res = createFrameFromSelection(graph, nodeIds);
      if (!res) return;
      commitGraphChange("Group into frame", res.doc, false);
    },
    [graph, commitGraphChange]
  );

  const handleToggleFrameFold = useCallback(
    (frameId: string) => {
      commitGraphChange("Toggle frame fold", toggleFrameFold(graph, frameId), false);
    },
    [graph, commitGraphChange]
  );

  const handleAutoStructure = useCallback(async () => {
    if (graph.nodes.length >= 10) {
      try {
        const structured = await api.autoLayoutGraph(graph, graph.nodes.length > 36, 6);
        commitGraphChange("Structure stages & auto-layout", structured, false);
        return;
      } catch {
        // Fallback to local layout if server unreachable
      }
    }
    commitGraphChange("Auto-layout", computeAutoLayout(graph), false);
  }, [graph, commitGraphChange]);

  const handleToggleAllFrames = useCallback(async () => {
    const hasBrokenSingleStem =
      graph.nodes.length >= 12 &&
      (graph.frames.length === 0 ||
        graph.frames.some((f) => f.title === "Stem / Input" && f.node_ids.length > 10) ||
        graph.frames.filter((f) => f.node_ids.length >= 2).length <= 1);
    if (hasBrokenSingleStem) {
      try {
        const structured = await api.autoLayoutGraph(graph, true, 6);
        commitGraphChange("Group & fold backbone stages", structured, false);
        return;
      } catch {
        // Fall through to local frame toggling if API unavailable
      }
    }
    const anyCollapsed = graph.frames.some((f) => f.collapsed);
    const trunkFrames = graph.frames.filter(
      (f) => f.title !== "Stem / Input" && f.title !== "Classifier / Head" && f.node_ids.length >= 2
    );
    const foldableIds = new Set(
      (trunkFrames.length > 0 ? trunkFrames : graph.frames.filter((f) => f.node_ids.length >= 2)).map((f) => f.id)
    );
    const nextFrames = graph.frames.map((f) => ({
      ...f,
      collapsed: anyCollapsed ? false : foldableIds.has(f.id),
    }));
    commitGraphChange(anyCollapsed ? "Expand all stages" : "Fold stages", { ...graph, frames: nextFrames }, false);
  }, [graph, commitGraphChange]);

  const handleToggleFreeze = useCallback(
    (nodeId: string) => {
      const nextGraph: GraphDocument = {
        ...graph,
        nodes: graph.nodes.map((n) => (n.id === nodeId ? { ...n, frozen: !n.frozen } : n)),
      };
      commitGraphChange("Toggle freeze weights", nextGraph, false);
    },
    [graph, commitGraphChange]
  );

  const handleCopySelected = useCallback(() => {
    const copied = copySelectedSubgraph(graph, selectedIds);
    if (copied) setClipboard(copied);
  }, [graph, selectedIds]);

  const handlePaste = useCallback(() => {
    if (!clipboard) return;
    const { doc, pastedIds } = pasteSubgraph(graph, clipboard);
    commitGraphChange("Paste subgraph", doc, true, pastedIds);
    setSelectedIds(pastedIds);
  }, [graph, clipboard, commitGraphChange]);

  const handleRailClick = (tab: RailTab) => {
    if (railTab === tab && leftOpen) {
      setLeftOpen(false);
    } else {
      setRailTab(tab);
      setLeftOpen(true);
    }
  };

  const commands = useMemo<PaletteCommand[]>(
    () => [
      { id: "v2d", label: "View: 2D DAG Canvas", run: () => setViewMode("2d") },
      { id: "vsplit", label: "View: Split 2D + 3D Studio", run: () => setViewMode("split") },
      { id: "v3d", label: "View: 3D Volumetric Architecture", run: () => setViewMode("3d") },
      {
        id: "code",
        label: "Open Synced Code Panel (PyTorch / Keras / Flax)",
        run: () => {
          setRightTab("code");
          setRightOpen(true);
        },
      },
      {
        id: "copilot",
        label: "Open AI Copilot Panel",
        run: () => {
          setRightTab("copilot");
          setRightOpen(true);
        },
      },
      {
        id: "outline",
        label: "Open Accessible Structural Outline",
        run: () => {
          setRailTab("outline");
          setLeftOpen(true);
        },
      },
      {
        id: "diff",
        label: "Open Code Diff vs Snapshot",
        run: () => {
          setRightTab("diff");
          setRightOpen(true);
        },
      },
      { id: "layout", label: "Auto-layout Graph", run: () => commitGraphChange("Auto-layout", computeAutoLayout(graph), false) },
      {
        id: "ghosts",
        label: "Suggest Next Layers (Depth-3 Ghost Tree)",
        run: () => {
          const nid = selectedIds[0] ?? graph.nodes[0]?.id;
          if (nid) void handleRequestGhosts({ kind: "node", node_id: nid });
        },
      },
      { id: "l1", label: "Validate L1 (Server Authoritative)", run: handleRunL1Server },
      { id: "ladder", label: "Run Validation Ladder (L1–L5)", run: () => handleRunLadderServer("L5") },
      { id: "keras_val", label: "Validate Keras Target (L1–L4)", run: () => { setCodegenTarget("keras"); void handleRunLadderServer("L5", "keras"); } },
      { id: "flax_val", label: "Validate Flax Target (L1–L4)", run: () => { setCodegenTarget("flax"); void handleRunLadderServer("L5", "flax"); } },
      { id: "l6", label: "Run Smoke Train Validation (L1–L6)", run: () => handleRunLadderServer("L6") },
      { id: "baselines", label: "Suggest Ranked Baselines (M05)", run: handleOpenBaselines },
      { id: "export", label: "Export Runnable Bundle v1 (.zip + ONNX + HF + HTML)", run: handleExportBundle },
      { id: "export_onnx", label: "Export Verified ONNX Model (.onnx)", run: handleExportOnnx },
      { id: "export_html", label: "Export Offline Static HTML Snapshot (.html)", run: handleExportHtml },
      { id: "snap", label: "Save Version Snapshot", shortcut: "Ctrl+S", run: handleSnapshot },
      { id: "theme", label: `Switch to ${theme === "dark" ? "Light" : "Dark"} Theme`, run: () => setTheme((t) => (t === "dark" ? "light" : "dark")) },
      { id: "density", label: `Switch to ${density === "comfortable" ? "Compact" : "Comfortable"} Density`, run: () => setDensity((d) => (d === "comfortable" ? "compact" : "comfortable")) },
    ],
    [graph, selectedIds, theme, density, commitGraphChange, handleRunL1Server, handleRunLadderServer, handleOpenBaselines, handleExportBundle, handleExportOnnx, handleExportHtml, handleSnapshot, handleRequestGhosts]
  );

  // Global keyboard shortcuts (PRD §22.5)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      const inInput = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || (e.target as HTMLElement | null)?.isContentEditable;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((p) => !p);
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
        e.preventDefault();
        void handleSnapshot();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !inInput) {
        e.preventDefault();
        if (e.shiftKey) handleRedo();
        else handleUndo();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "d" && !inInput) {
        e.preventDefault();
        handleDuplicateSelected();
      } else if (e.key === "Delete" && !inInput) {
        e.preventDefault();
        handleDeleteSelected();
      } else if (e.key === "Enter" && !inInput && selectedIds.length > 0) {
        setRightTab("inspector");
        setRightOpen(true);
      } else if ((e.key === "g" || e.key === "G") && !inInput && !e.ctrlKey && !e.metaKey && selectedIds.length > 0) {
        e.preventDefault();
        handleCreateFrame(selectedIds);
      } else if ((e.key === "f" || e.key === "F") && !inInput && !e.ctrlKey && !e.metaKey) {
        e.preventDefault();
        void handleAutoStructure();
      } else if (e.key === "/" && !inInput) {
        e.preventDefault();
        setRailTab("catalog");
        setLeftOpen(true);
        setTimeout(() => searchInputRef.current?.focus(), 20);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleSnapshot, handleUndo, handleRedo, handleDuplicateSelected, handleDeleteSelected, handleCreateFrame, handleAutoStructure, selectedIds]);

  const selectedNode = useMemo(
    () => (selectedIds[0] ? graph.nodes.find((n) => n.id === selectedIds[0]) ?? null : null),
    [graph.nodes, selectedIds]
  );
  const selectedDesc = selectedNode ? catalogIndex.get(selectedNode.catalog_id) ?? null : null;
  const selectedEval = selectedNode ? evalResult?.nodes[selectedNode.id] ?? null : null;

  return (
    <div className="studio-shell">
      <div className="sr-only" role="status" aria-live="polite">
        {ariaAnnouncement}
      </div>
      {/* Top Bar (Responsive across window sizes) */}
      <header className="topbar">
        <div className="topbar-group">
          <div className="brand-pill">
            <span className="brand-mark">
              <img src="/icon-192.png" alt="" className="brand-icon" width={24} height={24} />
            </span>
            <span>LayerLab</span>
          </div>
          <span className="badge mono" title="Active Project" style={{ maxWidth: 165, overflow: "hidden", textOverflow: "ellipsis" }}>
            {activeProject?.name ?? "Loading..."}
          </span>
          <button
            className="btn hide-md"
            style={{ height: 26, fontSize: 11.5 }}
            onClick={() => {
              setRailTab("dataset");
              setLeftOpen(true);
            }}
            title="Open Dataset Studio & Task Card"
          >
            <Database size={12} color={activeProject?.dataset_id ? "var(--success)" : "var(--cyan)"} />
            {activeProject?.dataset_profile
              ? `${activeProject.dataset_profile.name.slice(0, 18)} (${activeProject.dataset_profile.counts.total})`
              : activeProject?.dataset_draft
              ? `${activeProject.dataset_draft.task} · ${activeProject.dataset_draft.num_classes} cls`
              : "No Dataset"}
          </button>
          <button className="btn hide-md" style={{ height: 26, fontSize: 11.5 }} onClick={handleOpenBaselines} title="Ranked Baselines (M05)">
            <Wand2 size={12} color="var(--cyan)" /> Baselines
          </button>
          <button className="btn hide-md" style={{ height: 26, fontSize: 11.5 }} onClick={() => setImportOpen(true)} title="Import Pretrained Model (M08)">
            <Download size={12} color="var(--primary)" /> Import
          </button>
          {activeProject?.import_provenance?.license && (
            <span className="badge mono hide-md" style={{ fontSize: 10 }} title={`Imported from ${activeProject.import_provenance.model_id}`}>
              {activeProject.import_provenance.license}
            </span>
          )}
          {loraConfig.enabled && (
            <span className="badge mono hide-md" style={{ fontSize: 10, color: "var(--primary)", borderColor: "var(--primary)" }}>
              LoRA r={loraConfig.rank}
            </span>
          )}
          <span className={`status-chip ${evalResult?.valid ? "valid" : "error"}`}>
            {evalResult?.valid ? <CheckCircle2 size={13} /> : <AlertCircle size={13} />}
            {evalResult?.valid ? "L1 Valid" : `${evalResult?.issues.length ?? 0} Issues`}
          </span>
          <span className="mono hide-md" style={{ fontSize: 11, color: "var(--text-lo)" }}>
            {autosaveStatus === "saving" ? "Autosaving..." : autosaveStatus === "saved" ? "Autosaved" : ""}
          </span>
        </div>

        <div className="topbar-group topbar-right">
          <button className="btn btn-ghost" onClick={handleUndo} disabled={!historyRef.current.canUndo()} title="Undo (Ctrl+Z)">
            <Undo2 size={14} />
          </button>
          <button className="btn btn-ghost" onClick={handleRedo} disabled={!historyRef.current.canRedo()} title="Redo (Ctrl+Shift+Z)">
            <Redo2 size={14} />
          </button>
          <button className="btn" onClick={handleSnapshot} title="Save Version Snapshot (Ctrl+S)">
            <Save size={13} /> <span className="hide-md">Snapshot</span>
          </button>
          <button
            className={`btn ${rightOpen && rightTab === "code" ? "btn-primary" : ""}`}
            onClick={() => {
              if (rightOpen && rightTab === "code") setRightOpen(false);
              else {
                setRightTab("code");
                setRightOpen(true);
              }
            }}
            title="Toggle Synced Code Panel (PyTorch / Keras / Flax)"
          >
            <Code2 size={13} /> <span className="hide-md">Code</span>
          </button>
          <button
            className={`btn ${rightOpen && rightTab === "copilot" ? "btn-primary" : ""}`}
            onClick={() => {
              if (rightOpen && rightTab === "copilot") setRightOpen(false);
              else {
                setRightTab("copilot");
                setRightOpen(true);
              }
            }}
            title="Toggle AI Copilot"
          >
            <Bot size={13} /> <span className="hide-md">Copilot</span>
          </button>
          <button className="btn" onClick={() => setPaletteOpen(true)} title="Command Palette (Ctrl+K)">
            <CommandIcon size={13} /> <span className="mono hide-md" style={{ fontSize: 10.5 }}>Ctrl+K</span>
          </button>
          {activeProject?.lock && currentUser && activeProject.lock.user_id !== currentUser.id && (
            <button
              className="btn"
              style={{ color: "var(--warn)", borderColor: "var(--warn)", height: 26, fontSize: 11 }}
              title={`Read-only: locked by ${activeProject.lock.display_name}. Click to fork into your workspace.`}
              onClick={async () => {
                const forked = await api.forkProject(activeProject.id);
                setProjects(await api.listProjects());
                setActiveProject(forked);
                setGraph(forked.graph);
              }}
            >
              <Lock size={11} /> Locked ({activeProject.lock.display_name}) · <GitFork size={11} /> Fork
            </button>
          )}
          <button
            className="btn"
            style={{ height: 26, fontSize: 11 }}
            onClick={() => setSecurityModalOpen(true)}
            title="Account, Sharing & Locks, Training Queue, Quotas & Audit (P6)"
          >
            <Shield size={12} color="var(--cyan)" />
            <span className="hide-md">{currentUser?.display_name ?? "Account"}</span>
          </button>
          <button
            className="btn btn-ghost"
            onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
            title={`Switch to ${theme === "dark" ? "Light" : "Dark"} Theme`}
            aria-label="Toggle Theme"
          >
            {theme === "dark" ? <Sun size={14} /> : <Moon size={14} />}
          </button>
          <button
            className={`btn btn-ghost ${rightOpen ? "active" : ""}`}
            onClick={() => setRightOpen((o) => !o)}
            title="Toggle Right Studio Panel"
            aria-label="Toggle Inspector"
          >
            <PanelRight size={14} />
          </button>
        </div>
      </header>

      {/* Main Studio Body */}
      <div
        className="workspace-body"
        style={
          {
            "--left-w": `${leftWidth}px`,
            "--right-w": `${rightWidth}px`,
            "--bottom-h": `${bottomHeight}px`,
          } as React.CSSProperties
        }
      >
        <nav className="icon-rail" aria-label="Primary Studio Navigation">
          <button className={`rail-btn ${leftOpen && railTab === "catalog" ? "active" : ""}`} onClick={() => handleRailClick("catalog")} title="Layer Catalog (/)">
            <Blocks size={18} />
          </button>
          <button className={`rail-btn ${leftOpen && railTab === "outline" ? "active" : ""}`} onClick={() => handleRailClick("outline")} title="Structural Outline">
            <ListTree size={18} />
          </button>
          <button className={`rail-btn ${leftOpen && railTab === "dataset" ? "active" : ""}`} onClick={() => handleRailClick("dataset")} title="Dataset Draft & Task Card">
            <Database size={18} />
          </button>
          <button className={`rail-btn ${leftOpen && railTab === "projects" ? "active" : ""}`} onClick={() => handleRailClick("projects")} title="Projects & Templates">
            <FolderKanban size={18} />
          </button>
        </nav>

        {leftOpen && (
        <>
          <LeftSidebar
            activeTab={railTab}
            catalog={catalog}
            catalogIndex={catalogIndex}
            graph={graph}
            evalResult={evalResult}
            selectedIds={selectedIds}
            onSelect={setSelectedIds}
            onAddLayer={handleAddLayer}
            datasetDraft={activeProject?.dataset_draft ?? null}
            taskCard={activeProject?.task_card ?? null}
            onSaveDraft={async (draft) => {
              if (!activeProject) return;
              const updated = await api.updateProject(activeProject.id, { dataset_draft: draft });
              setActiveProject(updated);
            }}
            datasets={datasets}
            datasetLoading={datasetLoading}
            onCreateSampleDataset={async (kind) => {
              setDatasetLoading(true);
              try {
                const ds = await api.createSampleDataset(kind);
                setDatasets(await api.listDatasets());
                if (activeProject) {
                  const res = await api.bindDataset(activeProject.id, ds.id, true);
                  setActiveProject(res.project);
                  setGraph(res.project.graph);
                  await refreshProjectRuns(res.project.id);
                }
              } catch (err) {
                window.alert(`Sample dataset failed: ${err instanceof Error ? err.message : String(err)}`);
              } finally {
                setDatasetLoading(false);
              }
            }}
            onUploadDataset={async (name, files, opts) => {
              setDatasetLoading(true);
              try {
                const fd = new FormData();
                fd.append("name", name);
                fd.append("target_image_size", String(opts.targetSize));
                fd.append("max_seq_len", String(opts.maxSeq));
                fd.append("split_strategy", opts.strategy);
                fd.append("split_ratios", JSON.stringify(opts.splitRatios));
                if (opts.overrideModality) fd.append("override_modality", opts.overrideModality);
                if (opts.overrideTask) fd.append("override_task", opts.overrideTask);
                if (opts.labelColumn) fd.append("label_column", opts.labelColumn);
                if (opts.groupColumn) fd.append("group_column", opts.groupColumn);
                if (opts.windowSize) fd.append("window_size", String(opts.windowSize));
                if (opts.windowStride) fd.append("window_stride", String(opts.windowStride));
                Array.from(files).forEach((f) => fd.append("files", f, (f as File & { webkitRelativePath?: string }).webkitRelativePath || f.name));
                const ds = await api.uploadDataset(fd);
                setDatasets(await api.listDatasets());
                if (activeProject && ds.profile.quality.leakage === 0) {
                  const res = await api.bindDataset(activeProject.id, ds.id, true);
                  setActiveProject(res.project);
                  setGraph(res.project.graph);
                  await refreshProjectRuns(res.project.id);
                }
              } catch (err) {
                window.alert(`Dataset upload failed: ${err instanceof Error ? err.message : String(err)}`);
              } finally {
                setDatasetLoading(false);
              }
            }}
            onIngestLocalDataset={async (name, localPath, opts) => {
              setDatasetLoading(true);
              try {
                const ds = await api.ingestLocalDataset({
                  path: localPath,
                  name: name.trim() || undefined,
                  target_image_size: opts.targetSize,
                  max_seq_len: opts.maxSeq,
                  split_strategy: opts.strategy,
                  split_ratios: opts.splitRatios,
                  override_modality: opts.overrideModality,
                  override_task: opts.overrideTask,
                  label_column: opts.labelColumn,
                  group_column: opts.groupColumn,
                  window_size: opts.windowSize,
                  window_stride: opts.windowStride,
                });
                setDatasets(await api.listDatasets());
                if (activeProject && ds.profile.quality.leakage === 0) {
                  const res = await api.bindDataset(activeProject.id, ds.id, true);
                  setActiveProject(res.project);
                  setGraph(res.project.graph);
                  await refreshProjectRuns(res.project.id);
                }
              } catch (err) {
                window.alert(`Local dataset load failed: ${err instanceof Error ? err.message : String(err)}`);
              } finally {
                setDatasetLoading(false);
              }
            }}
            onDedupeDataset={async (datasetId, mode = "both", phashThreshold = 4) => {
              setDatasetLoading(true);
              try {
                await api.reprofileDataset(datasetId, { dedupe: true, dedupe_mode: mode, phash_threshold: phashThreshold });
                setDatasets(await api.listDatasets());
              } catch (err) {
                window.alert(`Dedupe failed: ${err instanceof Error ? err.message : String(err)}`);
              } finally {
                setDatasetLoading(false);
              }
            }}
            onReprofileDataset={async (datasetId, opts) => {
              setDatasetLoading(true);
              try {
                await api.reprofileDataset(datasetId, {
                  target_image_size: opts.targetSize,
                  max_seq_len: opts.maxSeq,
                  split_strategy: opts.strategy,
                  split_ratios: opts.splitRatios,
                  override_modality: opts.overrideModality,
                  override_task: opts.overrideTask,
                  label_column: opts.labelColumn,
                  group_column: opts.groupColumn,
                  window_size: opts.windowSize,
                  window_stride: opts.windowStride,
                  dedupe: opts.dedupe,
                  dedupe_mode: opts.dedupeMode,
                  phash_threshold: opts.phashThreshold,
                });
                setDatasets(await api.listDatasets());
              } catch (err) {
                window.alert(`Re-split failed: ${err instanceof Error ? err.message : String(err)}`);
              } finally {
                setDatasetLoading(false);
              }
            }}
            onPreviewDataset={(ds) => setPreviewDataset(ds)}
            onBindDataset={async (datasetId) => {
              if (!activeProject) return;
              setDatasetLoading(true);
              try {
                let res = await api.bindDataset(activeProject.id, datasetId, false);
                if (res.blocked_requires_fork) {
                  const proceed = window.confirm(`${res.reason}\n\nAdapt graph task & unlock cross-task swap now?`);
                  if (!proceed) return;
                  res = await api.bindDataset(activeProject.id, datasetId, true);
                }
                setActiveProject(res.project);
                setGraph(res.project.graph);
                await refreshProjectRuns(res.project.id);
              } catch (err) {
                window.alert(`Bind dataset failed: ${err instanceof Error ? err.message : String(err)}`);
              } finally {
                setDatasetLoading(false);
              }
            }}
            onRenameDataset={async (datasetId, name) => {
              setDatasetLoading(true);
              try {
                await api.renameDataset(datasetId, name);
                setDatasets(await api.listDatasets());
                if (activeProject?.dataset_id === datasetId) {
                  setActiveProject(await api.getProject(activeProject.id));
                }
              } catch (err) {
                window.alert(`Rename dataset failed: ${err instanceof Error ? err.message : String(err)}`);
              } finally {
                setDatasetLoading(false);
              }
            }}
            onDeleteDataset={async (datasetId) => {
              setDatasetLoading(true);
              try {
                await api.deleteDataset(datasetId);
                setDatasets(await api.listDatasets());
                if (activeProject?.dataset_id === datasetId) {
                  setActiveProject(await api.getProject(activeProject.id));
                }
              } catch (err) {
                window.alert(`Delete dataset failed: ${err instanceof Error ? err.message : String(err)}`);
              } finally {
                setDatasetLoading(false);
              }
            }}
            onOpenBaselines={handleOpenBaselines}
            projects={projects}
            activeProject={activeProject}
            templates={templates}
            onSwitchProject={async (id) => {
              const [full, projRuns] = await Promise.all([api.getProject(id), api.listRuns(id)]);
              historyRef.current.clear();
              workerRef.current?.reset();
              setActiveProject(full);
              setGraph(full.graph);
              setRuns(projRuns);
              setSelectedRunId(projRuns[0]?.id ?? null);
              setTestEvalReport(null);
              setL3Report(null);
              setLadderReport(null);
              setBaselineCode("");
              setDiffText("");
              setSelectedIds(full.graph.nodes[0] ? [full.graph.nodes[0].id] : []);
            }}
            onCreateProject={async (name, templateId) => {
              const created = await api.createProject({ name, template_id: templateId });
              const list = await api.listProjects();
              historyRef.current.clear();
              workerRef.current?.reset();
              setProjects(list);
              setActiveProject(created);
              setGraph(created.graph);
              setRuns([]);
              setSelectedRunId(null);
              setTestEvalReport(null);
              setL3Report(null);
              setLadderReport(null);
              setBaselineCode("");
              setDiffText("");
              setSelectedIds(created.graph.nodes[0] ? [created.graph.nodes[0].id] : []);
            }}
            onRenameProject={async (id, newName) => {
              const updated = await api.updateProject(id, { name: newName });
              const list = await api.listProjects();
              setProjects(list);
              if (activeProject?.id === id) {
                setActiveProject(updated);
              }
            }}
            onDeleteProject={async (id) => {
              await api.deleteProject(id);
              const list = await api.listProjects();
              setProjects(list);
              if (activeProject?.id === id) {
                historyRef.current.clear();
                workerRef.current?.reset();
                setTestEvalReport(null);
                setL3Report(null);
                setLadderReport(null);
                setBaselineCode("");
                setDiffText("");
                if (list.length > 0) {
                  const [full, projRuns] = await Promise.all([api.getProject(list[0].id), api.listRuns(list[0].id)]);
                  setActiveProject(full);
                  setGraph(full.graph);
                  setRuns(projRuns);
                  setSelectedRunId(projRuns[0]?.id ?? null);
                  setSelectedIds(full.graph.nodes[0] ? [full.graph.nodes[0].id] : []);
                } else {
                  setActiveProject(null);
                  setGraph({ nodes: [], edges: [], frames: [] });
                  setRuns([]);
                  setSelectedRunId(null);
                  setSelectedIds([]);
                }
              }
            }}
            onExportLayerLab={async () => {
              if (!activeProject) return;
              const fileObj = await api.exportProject(activeProject.id);
              const blob = new Blob([JSON.stringify(fileObj, null, 2)], { type: "application/json" });
              const url = URL.createObjectURL(blob);
              const a = document.createElement("a");
              a.href = url;
              a.download = `${activeProject.name.toLowerCase().replace(/\s+/g, "_")}.layerlab.json`;
              a.click();
              URL.revokeObjectURL(url);
            }}
            onImportLayerLab={async (file) => {
              const text = await file.text();
              const parsed = JSON.parse(text);
              const imported = await api.importProject(parsed);
              const list = await api.listProjects();
              setProjects(list);
              setActiveProject(imported);
              setGraph(imported.graph);
              setBaselineCode("");
              setDiffText("");
            }}
            searchInputRef={searchInputRef}
            onClosePanel={() => setLeftOpen(false)}
          />
          <div
            className={`split-handle split-handle-x ${draggingPane === "left" ? "dragging" : ""}`}
            onPointerDown={startPaneResize("left")}
            onDoubleClick={() => setLeftWidth(275)}
            title="Drag to resize left panel (double-click to reset)"
            role="separator"
            aria-orientation="vertical"
            aria-label="Resize left sidebar"
          />
        </>
        )}

        <div className="center-stack">
          <div className="canvas-viewbar">
            <div className="segmented" role="group" aria-label="Canvas View Mode">
              <button className={viewMode === "2d" ? "active" : ""} onClick={() => setViewMode("2d")}>
                <GitBranch size={13} /> 2D DAG
              </button>
              <button className={viewMode === "split" ? "active" : ""} onClick={() => setViewMode("split")}>
                <Columns2 size={13} /> Split
              </button>
              <button className={viewMode === "3d" ? "active" : ""} onClick={() => setViewMode("3d")}>
                <Box size={13} /> 3D Studio
              </button>
            </div>
            <span className="mono" style={{ fontSize: 11, color: "var(--text-lo)" }}>
              {graph.nodes.length} layers · {graph.edges.length} edges
              {graph.frames.length > 0
                ? ` · ${graph.frames.length} stages (${graph.frames.filter((f) => f.collapsed).length} folded)`
                : ""}
            </span>
          </div>
          <div className={`viewport-area ${viewMode === "split" ? "split-mode" : ""}`}>
            {(viewMode === "2d" || viewMode === "split") && (
              <div
                style={{
                  flex: 1,
                  display: "flex",
                  minWidth: 0,
                  minHeight: 0,
                  borderRight: viewMode === "split" ? "1px solid var(--border)" : "none",
                  borderBottom: viewMode === "split" ? "1px solid var(--border-subtle)" : "none",
                }}
              >
                <DagCanvas2D
                  graph={graph}
                  evalResult={evalResult}
                  catalogMap={catalogIndex.byId}
                  selectedIds={selectedIds}
                  onSelect={setSelectedIds}
                  onMoveNodes={handleMoveNodes}
                  onConnect={handleConnect}
                  onDeleteSelected={handleDeleteSelected}
                  onDuplicateSelected={handleDuplicateSelected}
                  onAutoLayout={() => void handleAutoStructure()}
                  onOpenInspector={() => {
                    setRightTab("inspector");
                    setRightOpen(true);
                  }}
                  ghostResponse={ghostResponse}
                  ghostLoading={ghostLoading}
                  onRequestGhosts={(anchor) => void handleRequestGhosts(anchor)}
                  onClearGhosts={() => setGhostResponse(null)}
                  onCommitGhost={handleCommitGhost}
                  onDropCatalogLayer={(cid, pos, edgeId) => void handleDropCatalogLayer(cid, pos, edgeId)}
                  onInsertExistingNodeOnEdge={(nid, eid) => void handleInsertExistingNodeOnEdge(nid, eid)}
                  onDeleteEdge={handleDeleteEdge}
                  onCreateFrame={handleCreateFrame}
                  onToggleFrameFold={handleToggleFrameFold}
                  onToggleAllFrames={() => void handleToggleAllFrames()}
                  onCopySelected={handleCopySelected}
                  onPaste={handlePaste}
                  canPaste={Boolean(clipboard)}
                  onToggleFreeze={handleToggleFreeze}
                  onValidateL1={() => void handleRunL1Server()}
                  interactionBanner={interactionBanner}
                  onDismissBanner={() => setInteractionBanner(null)}
                  propPhase={propPhase}
                  propActiveNodeId={propActiveNodeId}
                  propNodeHealth={propNodeHealth}
                  onTriggerCopilotPreset={handleTriggerCopilotPreset}
                  focusRequest={focusNodeReq}
                />
              </div>
            )}
            {(viewMode === "3d" || viewMode === "split") && (
              <div style={{ flex: 1, display: "flex", minWidth: 0, minHeight: 0 }}>
                <ThreeArchViewport
                  graph={graph}
                  evalResult={evalResult}
                  catalogMap={catalogIndex.byId}
                  selectedIds={selectedIds}
                  onSelect={setSelectedIds}
                  reducedMotion={reducedMotion}
                  theme={theme}
                  propPhase={propPhase}
                  propActiveNodeId={propActiveNodeId}
                  propNodeHealth={propNodeHealthInfo}
                  onAutoStructure={() => void handleAutoStructure()}
                  onToggleAllFrames={() => void handleToggleAllFrames()}
                  onToggleFrameFold={handleToggleFrameFold}
                  focusRequest={focusNodeReq}
                />
              </div>
            )}
          </div>

          <BottomDrawer
            project={activeProject}
            graph={graph}
            evalResult={evalResult}
            l3Report={l3Report}
            ladderReport={ladderReport}
            ladderLoading={ladderLoading}
            exportLoading={exportLoading}
            diagnostics={diagnostics}
            runs={runs}
            selectedRunId={selectedRunId}
            loraConfig={loraConfig}
            onChangeLoraConfig={setLoraConfig}
            onApplyPresetToGraph={handleApplyFinetunePreset}
            testReport={testEvalReport}
            onSelectRun={setSelectedRunId}
            onStartRun={handleStartRun}
            onStopRun={handleStopRun}
            onEvaluateTestSplit={handleEvaluateTest}
            onRunL1Server={handleRunL1Server}
            onRunLadderServer={handleRunLadderServer}
            onExportBundle={handleExportBundle}
            onExportOnnx={handleExportOnnx}
            onExportHtml={handleExportHtml}
            onSelectNode={handleJumpToNode}
            expanded={bottomExpanded}
            onToggleExpand={() => setBottomExpanded((e) => !e)}
            onStartResize={startPaneResize("bottom")}
            resizing={draggingPane === "bottom"}
            activeTab={bottomTab}
            onChangeTab={setBottomTab}
            propReport={propReport}
            propLoading={propLoading}
            propError={propError}
            propPhase={propPhase}
            propActiveNodeId={propActiveNodeId}
            selectedNodeId={selectedIds[0] ?? null}
            propSplit={propSplit}
            propSampleIndex={propSampleIdx}
            onChangePropSplit={setPropSplit}
            onChangePropSampleIndex={setPropSampleIdx}
            onRunPropProbe={handleRunPropProbe}
            onPlayPropAnimation={(m) => playPropAnimation(m)}
            onStopPropAnimation={stopPropAnimation}
            liveFlowOnTrain={liveFlowOnTrain}
            onToggleLiveFlowOnTrain={setLiveFlowOnTrain}
          />
        </div>

        {rightOpen && (
          <>
          <div
            className={`split-handle split-handle-x ${draggingPane === "right" ? "dragging" : ""}`}
            onPointerDown={startPaneResize("right")}
            onDoubleClick={() => setRightWidth(325)}
            title="Drag to resize right inspector (double-click to reset)"
            role="separator"
            aria-orientation="vertical"
            aria-label="Resize right inspector"
          />
          <InspectorPanel
            rightTab={rightTab}
            onChangeRightTab={setRightTab}
            onClosePanel={() => setRightOpen(false)}
            node={selectedNode}
            desc={selectedDesc}
            nodeEval={selectedEval}
            catalogIndex={catalogIndex}
            taskCard={activeProject?.task_card ?? null}
            budget={budget}
            onChangeBudget={setBudget}
            codegenTarget={codegenTarget}
            onChangeCodegenTarget={setCodegenTarget}
            onValidateTarget={(tgt) => void handleRunLadderServer("L5", tgt)}
            emittedCode={emittedCode}
            codeLoading={codeLoading}
            diffText={diffText}
            ladderReport={ladderReport}
            onSelectNode={handleJumpToNode}
            onUpdateParam={handleUpdateParam}
            onUpdateNotes={handleUpdateNotes}
            onAppendNextLayer={handleAppendNextLayer}
            onSuggestGhosts={(anchorNodeId) => void handleRequestGhosts({ kind: "node", node_id: anchorNodeId })}
            projectId={activeProject?.id ?? null}
            graph={graph}
            auditOptOut={Boolean(activeProject?.copilot_audit_opt_out)}
            onToggleAuditOptOut={async (next) => {
              if (!activeProject) return;
              await api.setProjectCopilotOptOut(activeProject.id, next);
              setActiveProject({ ...activeProject, copilot_audit_opt_out: next });
            }}
            pendingCopilotTrigger={pendingCopilotTrigger}
            onConsumeCopilotTrigger={() => setPendingCopilotTrigger(null)}
            onTriggerCopilotPreset={handleTriggerCopilotPreset}
            onApplyPatchedGraph={(nextGraph, label) => {
              commitGraphChange(label, nextGraph, true);
              setAriaAnnouncement(`Applied Copilot patch: ${label}`);
            }}
            onOpenSecuritySettings={() => setSecurityModalOpen(true)}
          />
          </>
        )}
      </div>

      <CommandPalette open={paletteOpen} onClose={() => setPaletteOpen(false)} commands={commands} />
      <BaselinesModal
        open={baselinesOpen}
        candidates={baselines}
        loading={baselinesLoading}
        activeTask={activeProject?.task_card?.task ?? activeProject?.dataset_draft?.task ?? null}
        targetNumClasses={activeProject?.task_card?.num_classes ?? activeProject?.dataset_draft?.num_classes ?? 10}
        onClose={() => setBaselinesOpen(false)}
        onApplyBaseline={async (cand) => {
          if (!activeProject) return;
          const updated = await api.createSnapshot(activeProject.id, {
            note: `Apply baseline: ${cand.name}`,
            graph: cand.graph,
            dataset_draft: cand.dataset_draft,
          });
          historyRef.current.clear();
          workerRef.current?.reset();
          setActiveProject(updated);
          setGraph(updated.graph);
          setL3Report(null);
          setLadderReport(null);
          setSelectedIds(updated.graph.nodes[0] ? [updated.graph.nodes[0].id] : []);
        }}
        onImportedProject={handleImportedProjectReady}
      />
      <PretrainedImportModal
        open={importOpen}
        onClose={() => setImportOpen(false)}
        onImportedProject={handleImportedProjectReady}
      />
      <DatasetPreviewModal dataset={previewDataset} onClose={() => setPreviewDataset(null)} />
      <WorkspaceAdminModal
        open={securityModalOpen}
        onClose={() => setSecurityModalOpen(false)}
        currentUser={currentUser}
        activeProject={activeProject}
        onUserChanged={reloadWorkspaceForUser}
        onProjectUpdated={(updated) => setActiveProject(updated)}
        onSwitchToForked={async (forked) => {
          setProjects(await api.listProjects());
          setActiveProject(forked);
          setGraph(forked.graph);
        }}
      />
    </div>
  );
};
