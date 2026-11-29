import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { DatasetDraft, GraphDocument, GraphEvalResult, LayerDescriptor } from "@layerlab/protocol";
import { CatalogIndex } from "@layerlab/shape-engine";
import { api, type DiagnosticsReport, type L3ValidationReport, type ProjectRecord, type ProjectSummary, type TemplateSummary } from "./lib/api";
import { ShapeWorkerClient } from "./lib/shapeWorkerClient";
import { computeAutoLayout, createEdgeId, createNodeFromDescriptor, PatchHistory } from "./lib/graphStore";
import { DagCanvas2D } from "./components/DagCanvas2D";
import { ThreeArchViewport } from "./components/ThreeArchViewport";
import { LeftSidebar, type RailTab } from "./components/LeftSidebar";
import { InspectorPanel } from "./components/InspectorPanel";
import { BottomDrawer } from "./components/BottomDrawer";
import { CommandPalette, type PaletteCommand } from "./components/CommandPalette";
import {
  Blocks,
  Box,
  CheckCircle2,
  Columns2,
  Command as CommandIcon,
  Database,
  FolderKanban,
  GitBranch,
  ListTree,
  Moon,
  Redo2,
  Save,
  Sun,
  Undo2,
  AlertCircle,
} from "lucide-react";

type ViewMode = "2d" | "split" | "3d";

export const App: React.FC = () => {
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [activeProject, setActiveProject] = useState<ProjectRecord | null>(null);
  const [templates, setTemplates] = useState<TemplateSummary[]>([]);
  const [catalog, setCatalog] = useState<LayerDescriptor[]>([]);
  const [diagnostics, setDiagnostics] = useState<DiagnosticsReport | null>(null);

  const [graph, setGraph] = useState<GraphDocument>({ nodes: [], edges: [], frames: [] });
  const [evalResult, setEvalResult] = useState<GraphEvalResult | null>(null);
  const [l3Report, setL3Report] = useState<L3ValidationReport | null>(null);
  const [l3Loading, setL3Loading] = useState(false);

  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [railTab, setRailTab] = useState<RailTab>("catalog");
  const [viewMode, setViewMode] = useState<ViewMode>("split");
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [density, setDensity] = useState<"comfortable" | "compact">("comfortable");
  const [autosaveStatus, setAutosaveStatus] = useState<"saved" | "saving" | "idle">("idle");
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(false);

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

  // Apply theme & density tokens on root HTML element
  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    document.documentElement.setAttribute("data-density", density);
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

  // Bootstrap initial data from FastAPI
  useEffect(() => {
    (async () => {
      const [catRes, tplRes, projList, diagRes] = await Promise.all([
        api.catalog(),
        api.templates(),
        api.listProjects(),
        api.diagnostics(),
      ]);
      setCatalog(catRes.layers);
      setTemplates(tplRes);
      setProjects(projList);
      setDiagnostics(diagRes);
      if (projList[0]) {
        const full = await api.getProject(projList[0].id);
        setActiveProject(full);
        setGraph(full.graph);
        setSelectedIds(full.graph.nodes[0] ? [full.graph.nodes[0].id] : []);
      }
    })().catch((err) => console.error("Bootstrap error:", err));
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
  }, [activeProject, graph]);

  const handleRunL1Server = useCallback(async () => {
    const res = await api.validateL1({
      project_id: activeProject?.id,
      version_id: activeProject?.current_version_id,
      graph,
      task_card: activeProject?.task_card ?? null,
    });
    setEvalResult(res.eval as GraphEvalResult);
  }, [activeProject, graph]);

  const handleRunL3Server = useCallback(async () => {
    setL3Loading(true);
    try {
      const rep = await api.validateL3({
        project_id: activeProject?.id,
        version_id: activeProject?.current_version_id,
        graph,
        task_card: activeProject?.task_card ?? null,
      });
      setL3Report(rep);
    } finally {
      setL3Loading(false);
    }
  }, [activeProject, graph]);

  const commands = useMemo<PaletteCommand[]>(
    () => [
      { id: "v2d", label: "View: 2D DAG Canvas", run: () => setViewMode("2d") },
      { id: "vsplit", label: "View: Split 2D + 3D Studio", run: () => setViewMode("split") },
      { id: "v3d", label: "View: 3D Volumetric Architecture", run: () => setViewMode("3d") },
      { id: "layout", label: "Auto-layout Graph", run: () => commitGraphChange("Auto-layout", computeAutoLayout(graph), false) },
      { id: "l1", label: "Validate L1 (Server Authoritative)", run: handleRunL1Server },
      { id: "l3", label: "Validate L3 (Sandbox Instantiation)", run: handleRunL3Server },
      { id: "snap", label: "Save Version Snapshot", shortcut: "Ctrl+S", run: handleSnapshot },
      { id: "theme", label: `Switch to ${theme === "dark" ? "Light" : "Dark"} Theme`, run: () => setTheme((t) => (t === "dark" ? "light" : "dark")) },
      { id: "density", label: `Switch to ${density === "comfortable" ? "Compact" : "Comfortable"} Density`, run: () => setDensity((d) => (d === "comfortable" ? "compact" : "comfortable")) },
    ],
    [graph, theme, density, commitGraphChange, handleRunL1Server, handleRunL3Server, handleSnapshot]
  );

  // Global keyboard shortcuts (PRD §22.5)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      const inInput = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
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
      } else if (e.key === "/" && !inInput) {
        e.preventDefault();
        setRailTab("catalog");
        setTimeout(() => searchInputRef.current?.focus(), 20);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleSnapshot, handleUndo, handleRedo, handleDuplicateSelected, handleDeleteSelected]);

  const selectedNode = useMemo(
    () => (selectedIds[0] ? graph.nodes.find((n) => n.id === selectedIds[0]) ?? null : null),
    [graph.nodes, selectedIds]
  );
  const selectedDesc = selectedNode ? catalogIndex.get(selectedNode.catalog_id) ?? null : null;
  const selectedEval = selectedNode ? evalResult?.nodes[selectedNode.id] ?? null : null;

  return (
    <div className="studio-shell">
      {/* Top Bar (PRD §22.4) */}
      <header className="topbar">
        <div className="topbar-group">
          <div className="brand-pill">
            <span className="brand-mark">
              <Box size={14} />
            </span>
            <span>LayerLab</span>
          </div>
          <span className="badge mono" title="Active Project">
            {activeProject?.name ?? "Loading..."}
          </span>
          <button
            className="btn"
            style={{ height: 26, fontSize: 11.5 }}
            onClick={() => setRailTab("dataset")}
            title="Edit Dataset Draft & Task Card"
          >
            <Database size={12} color="var(--cyan)" />
            {activeProject?.dataset_draft ? `${activeProject.dataset_draft.task} · ${activeProject.dataset_draft.num_classes} cls` : "No Dataset Draft"}
          </button>
          <span className={`status-chip ${evalResult?.valid ? "valid" : "error"}`}>
            {evalResult?.valid ? <CheckCircle2 size={13} /> : <AlertCircle size={13} />}
            {evalResult?.valid ? "L1 Valid" : `${evalResult?.issues.length ?? 0} Issues`}
          </span>
          <span className="mono" style={{ fontSize: 11, color: "var(--text-lo)" }}>
            {autosaveStatus === "saving" ? "Autosaving..." : autosaveStatus === "saved" ? "Autosaved" : ""}
          </span>
        </div>

        <div className="topbar-group">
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
        </div>

        <div className="topbar-group">
          <button className="btn btn-ghost" onClick={handleUndo} disabled={!historyRef.current.canUndo()} title="Undo (Ctrl+Z)">
            <Undo2 size={14} />
          </button>
          <button className="btn btn-ghost" onClick={handleRedo} disabled={!historyRef.current.canRedo()} title="Redo (Ctrl+Shift+Z)">
            <Redo2 size={14} />
          </button>
          <button className="btn" onClick={handleSnapshot} title="Save Version Snapshot (Ctrl+S)">
            <Save size={13} /> Snapshot
          </button>
          <button className="btn" onClick={() => setPaletteOpen(true)} title="Command Palette (Ctrl+K)">
            <CommandIcon size={13} /> <span className="mono" style={{ fontSize: 10.5 }}>Ctrl+K</span>
          </button>
          <button
            className="btn btn-ghost"
            onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
            title="Toggle Dark/Light Theme"
            aria-label="Toggle Theme"
          >
            {theme === "dark" ? <Sun size={14} /> : <Moon size={14} />}
          </button>
        </div>
      </header>

      {/* Main Studio Body */}
      <div className="workspace-body">
        <nav className="icon-rail" aria-label="Primary Studio Navigation">
          <button className={`rail-btn ${railTab === "catalog" ? "active" : ""}`} onClick={() => setRailTab("catalog")} title="Layer Catalog (/)">
            <Blocks size={18} />
          </button>
          <button className={`rail-btn ${railTab === "outline" ? "active" : ""}`} onClick={() => setRailTab("outline")} title="Structural Outline">
            <ListTree size={18} />
          </button>
          <button className={`rail-btn ${railTab === "dataset" ? "active" : ""}`} onClick={() => setRailTab("dataset")} title="Dataset Draft & Task Card">
            <Database size={18} />
          </button>
          <button className={`rail-btn ${railTab === "projects" ? "active" : ""}`} onClick={() => setRailTab("projects")} title="Projects & .layerlab">
            <FolderKanban size={18} />
          </button>
        </nav>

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
          projects={projects}
          activeProject={activeProject}
          templates={templates}
          onSwitchProject={async (id) => {
            const full = await api.getProject(id);
            historyRef.current.clear();
            workerRef.current?.reset();
            setActiveProject(full);
            setGraph(full.graph);
            setL3Report(null);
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
            setL3Report(null);
            setSelectedIds(created.graph.nodes[0] ? [created.graph.nodes[0].id] : []);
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
          }}
          searchInputRef={searchInputRef}
        />

        <div className="center-stack">
          <div className="viewport-area">
            {(viewMode === "2d" || viewMode === "split") && (
              <div style={{ flex: 1, display: "flex", minWidth: 0, borderRight: viewMode === "split" ? "1px solid var(--border)" : "none" }}>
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
                  onAutoLayout={() => commitGraphChange("Auto-layout", computeAutoLayout(graph), false)}
                  onOpenInspector={() => {}}
                />
              </div>
            )}
            {(viewMode === "3d" || viewMode === "split") && (
              <div style={{ flex: 1, display: "flex", minWidth: 0 }}>
                <ThreeArchViewport
                  graph={graph}
                  evalResult={evalResult}
                  catalogMap={catalogIndex.byId}
                  selectedIds={selectedIds}
                  onSelect={setSelectedIds}
                  reducedMotion={reducedMotion}
                />
              </div>
            )}
          </div>

          <BottomDrawer
            graph={graph}
            evalResult={evalResult}
            l3Report={l3Report}
            l3Loading={l3Loading}
            diagnostics={diagnostics}
            onRunL1Server={handleRunL1Server}
            onRunL3Server={handleRunL3Server}
            onSelectNode={(id) => setSelectedIds([id])}
          />
        </div>

        <InspectorPanel
          node={selectedNode}
          desc={selectedDesc}
          nodeEval={selectedEval}
          catalogIndex={catalogIndex}
          taskCard={activeProject?.task_card ?? null}
          onUpdateParam={handleUpdateParam}
          onUpdateNotes={handleUpdateNotes}
          onAppendNextLayer={handleAppendNextLayer}
        />
      </div>

      <CommandPalette open={paletteOpen} onClose={() => setPaletteOpen(false)} commands={commands} />
    </div>
  );
};
