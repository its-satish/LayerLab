import React, { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { Dim, GraphDocument, GraphEvalResult, LayerDescriptor, TensorSpec } from "@layerlab/protocol";
import { dimAsInt, formatShape } from "@layerlab/shape-engine";
import { CATEGORY_COLORS, EDGE_FAMILY_COLORS } from "../lib/theme";
import { Crosshair, FoldVertical, LayoutGrid, Maximize2, Pause, Play, RotateCcw, UnfoldVertical } from "lucide-react";

type Viewport3DLayoutMode = "wrapped" | "tiers" | "map2d";

interface PropHealthEntry {
  health: string;
  grad_norm?: number | null;
  act_l2?: number;
  weight_delta?: number | null;
}

interface ThreeArchViewportProps {
  graph: GraphDocument;
  evalResult: GraphEvalResult | null;
  catalogMap: Map<string, LayerDescriptor>;
  selectedIds: string[];
  onSelect: (ids: string[]) => void;
  reducedMotion: boolean;
  theme: "dark" | "light";
  propPhase?: "idle" | "forward" | "backward";
  propActiveNodeId?: string | null;
  propNodeHealth?: Record<string, PropHealthEntry>;
  onAutoStructure?: () => void;
  onToggleAllFrames?: () => void;
  onToggleFrameFold?: (frameId: string) => void;
  focusRequest?: { nodeId: string; seq: number } | null;
}

interface ProjectedLabel {
  id: string;
  name: string;
  shape: string;
  x: number;
  y: number;
  visible: boolean;
  selected: boolean;
  status: "valid" | "warning" | "error";
  accent: string;
}

interface SlabLayout {
  nodeId: string;
  selectNodeId: string;
  frameId?: string;
  center: THREE.Vector3;
  scale: THREE.Vector3;
  accent: string;
  status: "valid" | "warning" | "error";
  shapeLabel: string;
  name: string;
  isComposite?: boolean;
}

/**
 * Tracks GPU resources for deterministic disposal on unmount or scene rebuild.
 */
class GpuResourceTracker {
  private geometries = new Set<THREE.BufferGeometry>();
  private materials = new Set<THREE.Material>();

  trackGeo<T extends THREE.BufferGeometry>(g: T): T {
    this.geometries.add(g);
    return g;
  }

  trackMat<T extends THREE.Material>(m: T): T {
    this.materials.add(m);
    return m;
  }

  disposeAll(): void {
    for (const g of this.geometries) g.dispose();
    for (const m of this.materials) m.dispose();
    this.geometries.clear();
    this.materials.clear();
  }
}

function dimNum(d: Dim | undefined, fallback: number): number {
  if (!d) return fallback;
  const n = dimAsInt(d);
  return n !== null && n > 0 ? n : fallback;
}

/**
 * Maps a tensor shape (NCHW, BTD, BD, BCL) into a visually proportional 3D volumetric slab.
 */
function tensorToSlabScale(spec: TensorSpec | undefined): THREE.Vector3 {
  if (!spec || spec.dims.length === 0) {
    return new THREE.Vector3(0.65, 1.0, 1.0);
  }
  const d = spec.dims;
  if (spec.layout === "NCHW" && d.length === 4) {
    const c = dimNum(d[1], 32);
    const h = dimNum(d[2], 32);
    const w = dimNum(d[3], 32);
    const depthX = THREE.MathUtils.clamp(Math.log2(Math.max(c, 2)) * 0.14, 0.25, 1.65);
    const heightY = THREE.MathUtils.clamp(Math.log2(Math.max(h, 2)) * 0.34, 0.45, 2.8);
    const widthZ = THREE.MathUtils.clamp(Math.log2(Math.max(w, 2)) * 0.34, 0.45, 2.8);
    return new THREE.Vector3(depthX, heightY, widthZ);
  }
  if (d.length === 3) {
    const t = dimNum(d[1], 64);
    const feat = dimNum(d[2], 128);
    const lenZ = THREE.MathUtils.clamp(Math.log2(Math.max(t, 2)) * 0.26, 0.6, 2.4);
    const widX = THREE.MathUtils.clamp(Math.log2(Math.max(feat, 2)) * 0.16, 0.35, 1.6);
    return new THREE.Vector3(widX, 0.9, lenZ);
  }
  // 2D vector / logits
  const feat = dimNum(d[d.length - 1], 64);
  const h = THREE.MathUtils.clamp(Math.log2(Math.max(feat, 2)) * 0.22, 0.45, 2.2);
  return new THREE.Vector3(0.42, h, 0.55);
}

export const ThreeArchViewport: React.FC<ThreeArchViewportProps> = ({
  graph,
  evalResult,
  catalogMap,
  selectedIds,
  onSelect,
  reducedMotion,
  theme,
  propPhase = "idle",
  propActiveNodeId = null,
  propNodeHealth,
  onAutoStructure,
  onToggleAllFrames,
  onToggleFrameFold,
  focusRequest = null,
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [pulseEnabled, setPulseEnabled] = useState(!reducedMotion);
  const [hudLabels, setHudLabels] = useState<ProjectedLabel[]>([]);
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [canvasSize, setCanvasSize] = useState({ w: 1200, h: 800 });
  const [layoutMode, setLayoutMode] = useState<Viewport3DLayoutMode>(() =>
    graph.nodes.length >= 12 || graph.frames.length > 0 ? "wrapped" : "map2d"
  );

  // Automatically pick "wrapped" when switching onto a large flat graph (>18 nodes & wide x-span)
  const autoModeKey = `${graph.nodes.length}:${graph.frames.length}`;
  const lastAutoModeKeyRef = useRef<string>(autoModeKey);
  useEffect(() => {
    if (lastAutoModeKeyRef.current === autoModeKey) return;
    lastAutoModeKeyRef.current = autoModeKey;
    if (graph.nodes.length >= 14) {
      setLayoutMode((prev) => (prev === "map2d" ? "wrapped" : prev));
    }
  }, [autoModeKey, graph.nodes.length]);

  const selectedSet = useMemo(() => new Set(selectedIds), [selectedIds]);
  const pulseRef = useRef(pulseEnabled && !reducedMotion);
  pulseRef.current = pulseEnabled && !reducedMotion;
  const propPhaseRef = useRef(propPhase);
  propPhaseRef.current = propPhase;
  const propActiveNodeIdRef = useRef(propActiveNodeId);
  propActiveNodeIdRef.current = propActiveNodeId;
  const propHealthRef = useRef(propNodeHealth);
  propHealthRef.current = propNodeHealth;
  const onToggleFrameFoldRef = useRef(onToggleFrameFold);
  onToggleFrameFoldRef.current = onToggleFrameFold;

  const { slabs, displayEdges, collapsedCount } = useMemo(() => {
    if (graph.nodes.length === 0) {
      return { slabs: [] as SlabLayout[], displayEdges: graph.edges, collapsedCount: 0 };
    }

    const collapsedFrames = graph.frames.filter((f) => f.collapsed && f.node_ids.length > 0);
    const hiddenNodeToFrame = new Map<string, string>();
    for (const f of collapsedFrames) {
      for (const nid of f.node_ids) hiddenNodeToFrame.set(nid, f.id);
    }

    // Build visual items in order (replacing collapsed frame spans with a composite Stage item)
    type VisItem =
      | { kind: "node"; id: string; stageKey: string; color?: string }
      | { kind: "frame"; id: string; frame: (typeof collapsedFrames)[number]; stageKey: string; color?: string };

    const frameByNode = new Map<string, { title: string; color?: string }>();
    for (const f of graph.frames) {
      for (const nid of f.node_ids) frameByNode.set(nid, { title: f.title, color: f.color });
    }

    const visItems: VisItem[] = [];
    const seenFrames = new Set<string>();
    const nodeMap = new Map(graph.nodes.map((n) => [n.id, n]));
    for (const n of graph.nodes) {
      const cfId = hiddenNodeToFrame.get(n.id);
      if (cfId) {
        if (!seenFrames.has(cfId)) {
          seenFrames.add(cfId);
          const cf = collapsedFrames.find((f) => f.id === cfId)!;
          visItems.push({ kind: "frame", id: cf.id, frame: cf, stageKey: cf.title, color: cf.color });
        }
        continue;
      }
      const fMeta = frameByNode.get(n.id);
      visItems.push({ kind: "node", id: n.id, stageKey: fMeta?.title ?? "auto", color: fMeta?.color });
    }

    // Assign stage groups for Wrapped / Tiers modes
    const stageOrder: string[] = [];
    const stageBuckets = new Map<string, VisItem[]>();
    if (graph.frames.length > 0) {
      for (const it of visItems) {
        if (!stageBuckets.has(it.stageKey)) {
          stageOrder.push(it.stageKey);
          stageBuckets.set(it.stageKey, []);
        }
        stageBuckets.get(it.stageKey)!.push(it);
      }
    } else {
      const perLane = Math.max(4, Math.min(8, Math.ceil(Math.sqrt(visItems.length))));
      visItems.forEach((it, idx) => {
        const key = `Stage ${Math.floor(idx / perLane) + 1}`;
        if (!stageBuckets.has(key)) {
          stageOrder.push(key);
          stageBuckets.set(key, []);
        }
        stageBuckets.get(key)!.push(it);
      });
    }

    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const n of graph.nodes) {
      minX = Math.min(minX, n.position.x);
      maxX = Math.max(maxX, n.position.x);
      minY = Math.min(minY, n.position.y);
      maxY = Math.max(maxY, n.position.y);
    }
    const midX = (minX + maxX) / 2;
    const midY = (minY + maxY) / 2;
    const SCALE = 0.015;

    const coordsByVisId = new Map<string, THREE.Vector3>();
    if (layoutMode === "wrapped") {
      const maxCols = 6;
      const stepX = 3.1;
      const stepZ = 3.6;
      const totalLanes = stageOrder.reduce((sum, k) => sum + Math.ceil(stageBuckets.get(k)!.length / maxCols), 0);
      let laneCursor = -(totalLanes - 1) * 0.5;
      for (const key of stageOrder) {
        const items = stageBuckets.get(key)!;
        const rows = Math.ceil(items.length / maxCols);
        for (let r = 0; r < rows; r++) {
          const rowSlice = items.slice(r * maxCols, (r + 1) * maxCols);
          rowSlice.forEach((it, c) => {
            const x = (c - (rowSlice.length - 1) * 0.5) * stepX;
            const z = (laneCursor + r) * stepZ;
            coordsByVisId.set(it.id, new THREE.Vector3(x, 0, z));
          });
        }
        laneCursor += rows;
      }
    } else if (layoutMode === "tiers") {
      const maxCols = 6;
      const stepX = 2.9;
      const stepY = 3.2;
      const totalStages = stageOrder.length;
      stageOrder.forEach((key, sIdx) => {
        const items = stageBuckets.get(key)!;
        const cols = Math.min(items.length, maxCols);
        items.forEach((it, idx) => {
          const r = Math.floor(idx / maxCols);
          const c = idx % maxCols;
          const x = (c - (cols - 1) * 0.5) * stepX;
          const z = (r - 0.5) * 2.8 + (sIdx % 2 === 0 ? -1.4 : 1.4);
          const yBase = sIdx * stepY + 0.15;
          coordsByVisId.set(it.id, new THREE.Vector3(x, yBase + (totalStages > 1 ? 0 : 0), z));
        });
      });
    }

    const outSlabs: SlabLayout[] = visItems.map((it) => {
      if (it.kind === "frame") {
        const firstId = it.frame.node_ids[0];
        const lastId = it.frame.node_ids[it.frame.node_ids.length - 1];
        const lastEval = evalResult?.nodes[lastId];
        const primaryOut = lastEval ? Object.values(lastEval.outputs)[0] ?? Object.values(lastEval.inputs)[0] : undefined;
        const hasErr = it.frame.node_ids.some((nid) => evalResult?.nodes[nid]?.status === "error");
        const baseScale = tensorToSlabScale(primaryOut);
        const scale = new THREE.Vector3(Math.max(baseScale.x * 1.4, 1.35), Math.max(baseScale.y * 1.15, 1.3), Math.max(baseScale.z * 1.3, 1.35));
        let center: THREE.Vector3;
        if (layoutMode === "map2d") {
          const members = it.frame.node_ids.map((id) => nodeMap.get(id)).filter(Boolean);
          const avgX = members.reduce((a, m) => a + m!.position.x, 0) / Math.max(members.length, 1);
          const avgY = members.reduce((a, m) => a + m!.position.y, 0) / Math.max(members.length, 1);
          center = new THREE.Vector3((avgX - midX) * SCALE, scale.y * 0.5 + 0.25, (avgY - midY) * SCALE);
        } else {
          const basePos = coordsByVisId.get(it.id) ?? new THREE.Vector3();
          center = new THREE.Vector3(basePos.x, basePos.y + scale.y * 0.5 + 0.2, basePos.z);
        }
        return {
          nodeId: it.id,
          selectNodeId: firstId,
          frameId: it.frame.id,
          center,
          scale,
          accent: it.frame.color ?? "#7C5CFF",
          status: hasErr ? "error" : "valid",
          shapeLabel: `${it.frame.node_ids.length} layers · ${primaryOut ? formatShape(primaryOut.dims) : "stage"}`,
          name: it.frame.title,
          isComposite: true,
        };
      }

      const node = nodeMap.get(it.id)!;
      const desc = catalogMap.get(node.catalog_id);
      const nr = evalResult?.nodes[node.id];
      const primaryOut = nr ? Object.values(nr.outputs)[0] ?? Object.values(nr.inputs)[0] : undefined;
      const scale = tensorToSlabScale(primaryOut);
      const accent = desc ? CATEGORY_COLORS[desc.category] : "#7C5CFF";
      let center: THREE.Vector3;
      if (layoutMode === "map2d") {
        const x = (node.position.x - midX) * SCALE;
        const z = (node.position.y - midY) * SCALE;
        const y = (node.position.z ?? 0) * SCALE + scale.y * 0.5 + 0.15;
        center = new THREE.Vector3(x, y, z);
      } else {
        const basePos = coordsByVisId.get(it.id) ?? new THREE.Vector3();
        center = new THREE.Vector3(basePos.x, basePos.y + scale.y * 0.5 + 0.15, basePos.z);
      }
      const shapeLabel = primaryOut ? formatShape(primaryOut.dims) : "unconnected";
      return {
        nodeId: node.id,
        selectNodeId: node.id,
        center,
        scale,
        accent,
        status: nr?.status ?? "valid",
        shapeLabel,
        name: node.label || desc?.name || node.catalog_id,
      };
    });

    // Remap edges cleanly across collapsed Stage frames
    const edgeOut: typeof graph.edges = [];
    const seenEdgePairs = new Set<string>();
    for (const e of graph.edges) {
      const fKey = hiddenNodeToFrame.get(e.from_node) ?? e.from_node;
      const tKey = hiddenNodeToFrame.get(e.to_node) ?? e.to_node;
      if (fKey === tKey) continue;
      const pairKey = `${fKey}->${tKey}`;
      if (seenEdgePairs.has(pairKey)) continue;
      seenEdgePairs.add(pairKey);
      edgeOut.push({ ...e, from_node: fKey, to_node: tKey });
    }

    return { slabs: outSlabs, displayEdges: edgeOut, collapsedCount: collapsedFrames.length };
  }, [graph.nodes, graph.edges, graph.frames, evalResult, catalogMap, layoutMode]);

  const slabsRef = useRef(slabs);
  slabsRef.current = slabs;
  const selectedSetRef = useRef(selectedSet);
  selectedSetRef.current = selectedSet;
  const hoveredRef = useRef(hoveredId);
  hoveredRef.current = hoveredId;

  const sceneApiRef = useRef<{
    focusNode: (nodeId: string) => void;
    fitAll: () => void;
    resetView: () => void;
    rebuild: () => void;
    applyTheme: (t: "dark" | "light") => void;
  } | null>(null);
  const themeRef = useRef(theme);
  themeRef.current = theme;
  const edgesRef = useRef(displayEdges);
  edgesRef.current = displayEdges;
  const evalRef = useRef(evalResult);
  evalRef.current = evalResult;
  const onSelectRef = useRef(onSelect);
  onSelectRef.current = onSelect;

  // Initialize Three.js WebGLRenderer, OrbitControls, pooled resources & demand render loop ONCE
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const tracker = new GpuResourceTracker();
    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x0a0c10, 0.018);

    const camera = new THREE.PerspectiveCamera(
      44,
      Math.max(container.clientWidth, 1) / Math.max(container.clientHeight, 1),
      0.1,
      300
    );
    camera.position.set(0, 12, 22);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.maxPolarAngle = Math.PI * 0.49;
    controls.minDistance = 3;
    controls.maxDistance = 120;

    // Studio lighting rig
    const ambient = new THREE.AmbientLight(0xdbe4ff, 0.75);
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.35);
    keyLight.position.set(14, 24, 16);
    const rimLight = new THREE.DirectionalLight(0x7c5cff, 0.85);
    rimLight.position.set(-16, 10, -14);
    const fillLight = new THREE.DirectionalLight(0x22d3ee, 0.45);
    fillLight.position.set(0, -6, 14);
    scene.add(ambient, keyLight, rimLight, fillLight);

    // Subtle volumetric studio grid (dark/light swapped dynamically via applyTheme)
    let grid = new THREE.GridHelper(90, 45, 0x2a3140, 0x171b24);
    grid.position.y = 0;
    scene.add(grid);

    let currentGridSpan = 90;
    const ensureGridBounds = (extent: number, activeTheme: "dark" | "light") => {
      const targetSpan = Math.max(90, Math.ceil((extent * 1.55) / 20) * 20);
      const isLight = activeTheme === "light";
      controls.maxDistance = Math.max(120, extent * 3.0);
      camera.far = Math.max(400, extent * 6.0);
      camera.updateProjectionMatrix();
      scene.fog = new THREE.FogExp2(
        isLight ? 0xf3f5f9 : 0x0a0c10,
        Math.min(isLight ? 0.012 : 0.018, 0.55 / Math.max(extent, 22))
      );
      if (targetSpan !== currentGridSpan) {
        currentGridSpan = targetSpan;
        scene.remove(grid);
        grid.geometry.dispose();
        (grid.material as THREE.Material).dispose();
        const divs = Math.min(90, Math.max(30, Math.round(targetSpan / 2)));
        grid = new THREE.GridHelper(targetSpan, divs, isLight ? 0xcbd5e1 : 0x2a3140, isLight ? 0xe2e8f0 : 0x171b24);
        grid.position.y = 0;
        scene.add(grid);
      }
    };

    const applyTheme = (t: "dark" | "light") => {
      const isLight = t === "light";
      ambient.intensity = isLight ? 1.05 : 0.75;
      keyLight.intensity = isLight ? 1.45 : 1.35;
      scene.remove(grid);
      grid.geometry.dispose();
      (grid.material as THREE.Material).dispose();
      const divs = Math.min(90, Math.max(30, Math.round(currentGridSpan / 2)));
      grid = new THREE.GridHelper(currentGridSpan, divs, isLight ? 0xcbd5e1 : 0x2a3140, isLight ? 0xe2e8f0 : 0x171b24);
      grid.position.y = 0;
      scene.add(grid);
      ensureGridBounds(currentGridSpan / 1.55, t);
    };
    applyTheme(themeRef.current);

    // Shared pooled geometries (reused across all nodes)
    const unitBoxGeo = tracker.trackGeo(new THREE.BoxGeometry(1, 1, 1));
    const unitEdgesGeo = tracker.trackGeo(new THREE.EdgesGeometry(unitBoxGeo));
    const particleGeo = tracker.trackGeo(new THREE.SphereGeometry(0.085, 10, 10));

    // Material pool keyed by color+state to avoid duplicate shaders
    const matPool = new Map<string, THREE.MeshPhysicalMaterial>();
    const edgeMatPool = new Map<string, THREE.LineBasicMaterial>();

    const getSlabMat = (hex: string, selected: boolean, isErr: boolean): THREE.MeshPhysicalMaterial => {
      const key = `${hex}_${selected ? "s" : "n"}_${isErr ? "e" : "ok"}`;
      let mat = matPool.get(key);
      if (!mat) {
        mat = tracker.trackMat(
          new THREE.MeshPhysicalMaterial({
            color: isErr ? 0xff5c5c : new THREE.Color(hex),
            transparent: true,
            opacity: selected ? 0.62 : 0.38,
            roughness: 0.18,
            metalness: 0.08,
            clearcoat: 0.9,
            clearcoatRoughness: 0.15,
            emissive: new THREE.Color(isErr ? "#FF5C5C" : selected ? "#7C5CFF" : hex),
            emissiveIntensity: selected ? 0.35 : isErr ? 0.28 : 0.08,
          })
        );
        matPool.set(key, mat);
      }
      return mat;
    };

    const getEdgeMat = (hex: string, selected: boolean, isErr: boolean): THREE.LineBasicMaterial => {
      const key = `edge_${hex}_${selected}_${isErr}`;
      let mat = edgeMatPool.get(key);
      if (!mat) {
        mat = tracker.trackMat(
          new THREE.LineBasicMaterial({
            color: isErr ? 0xff5c5c : selected ? 0xffffff : new THREE.Color(hex),
            transparent: true,
            opacity: selected ? 1.0 : 0.85,
          })
        );
        edgeMatPool.set(key, mat);
      }
      return mat;
    };

    const contentGroup = new THREE.Group();
    scene.add(contentGroup);

    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    const pickMeshes: THREE.Mesh[] = [];
    const curveRefs: Array<{ curve: THREE.CubicBezierCurve3; color: THREE.Color }> = [];
    let rebuildEdgeGeos: THREE.BufferGeometry[] = [];
    let rebuildEdgeMats: THREE.Material[] = [];
    let pulseInstanced: THREE.InstancedMesh | null = null;
    const pulseMat = tracker.trackMat(new THREE.MeshBasicMaterial({ color: 0xffffff }));

    // Camera transition state
    let camAnim: {
      startPos: THREE.Vector3;
      endPos: THREE.Vector3;
      startTarget: THREE.Vector3;
      endTarget: THREE.Vector3;
      t: number;
    } | null = null;

    const rebuildSceneObjects = () => {
      while (contentGroup.children.length > 0) {
        const child = contentGroup.children.pop()!;
        contentGroup.remove(child);
      }
      for (const g of rebuildEdgeGeos) g.dispose();
      for (const m of rebuildEdgeMats) m.dispose();
      rebuildEdgeGeos = [];
      rebuildEdgeMats = [];
      pickMeshes.length = 0;
      curveRefs.length = 0;
      if (pulseInstanced) {
        pulseInstanced.dispose();
        pulseInstanced = null;
      }

      const curSlabs = slabsRef.current;
      const slabById = new Map(curSlabs.map((s) => [s.nodeId, s]));
      const curSel = selectedSetRef.current;
      const curEdges = edgesRef.current;
      const curEval = evalRef.current;
      const curHealth = propHealthRef.current;

      // Dynamically expand 3D grid bounds & OrbitControls to always contain the full model
      if (curSlabs.length > 0) {
        const box = new THREE.Box3();
        for (const s of curSlabs) {
          box.expandByPoint(s.center.clone().add(s.scale.clone().multiplyScalar(0.5)));
          box.expandByPoint(s.center.clone().sub(s.scale.clone().multiplyScalar(0.5)));
        }
        const sz = box.getSize(new THREE.Vector3());
        const ctr = box.getCenter(new THREE.Vector3());
        const maxExtent = Math.max(sz.x, sz.z, Math.abs(ctr.x) * 2 + sz.x, Math.abs(ctr.z) * 2 + sz.z, 24);
        ensureGridBounds(maxExtent, themeRef.current);
      }

      for (const s of curSlabs) {
        const isPropHit =
          propPhaseRef.current !== "idle" &&
          (propActiveNodeIdRef.current === s.nodeId || propActiveNodeIdRef.current === s.selectNodeId);
        const hInfo = curHealth?.[s.nodeId] ?? curHealth?.[s.selectNodeId];
        const healthBad = hInfo?.health === "exploding" || hInfo?.health === "non_finite";
        const isSel = curSel.has(s.nodeId) || curSel.has(s.selectNodeId) || isPropHit;
        const isErr = s.status === "error" || healthBad;
        const slabAccent = isPropHit
          ? propPhaseRef.current === "backward"
            ? "#A78BFA"
            : "#22D3EE"
          : hInfo?.health === "vanishing"
            ? "#F59E0B"
            : s.accent;
        const mesh = new THREE.Mesh(unitBoxGeo, getSlabMat(slabAccent, isSel, isErr));
        mesh.position.copy(s.center);
        mesh.scale.copy(s.scale);
        mesh.userData = { nodeId: s.nodeId, selectNodeId: s.selectNodeId, frameId: s.frameId };

        const wire = new THREE.LineSegments(unitEdgesGeo, getEdgeMat(slabAccent, isSel, isErr));
        mesh.add(wire);

        // Floor shadow plate for depth perception
        const plateMat = getEdgeMat(slabAccent, isSel, isErr);
        const plate = new THREE.LineSegments(unitEdgesGeo, plateMat);
        plate.position.set(s.center.x, 0.02, s.center.z);
        plate.scale.set(s.scale.x, 0.02, s.scale.z);

        contentGroup.add(mesh, plate);
        pickMeshes.push(mesh);
      }

      // Build 3D cubic bezier wires colored by tensor family
      for (const edge of curEdges) {
        const fromSlab = slabById.get(edge.from_node);
        const toSlab = slabById.get(edge.to_node);
        if (!fromSlab || !toSlab) continue;

        const spec = curEval?.edge_specs[edge.id];
        const famColorHex = spec ? EDGE_FAMILY_COLORS[spec.family].color : "#64748B";
        const p0 = new THREE.Vector3(fromSlab.center.x + fromSlab.scale.x * 0.5, fromSlab.center.y, fromSlab.center.z);
        const p3 = new THREE.Vector3(toSlab.center.x - toSlab.scale.x * 0.5, toSlab.center.y, toSlab.center.z);
        const dx = Math.max(Math.abs(p3.x - p0.x) * 0.45, 0.8);
        const arcY = Math.abs(p3.x - p0.x) > 5.5 ? 1.4 : 0.25;
        const p1 = new THREE.Vector3(p0.x + dx, p0.y + arcY, p0.z);
        const p2 = new THREE.Vector3(p3.x - dx, p3.y + arcY, p3.z);

        const curve = new THREE.CubicBezierCurve3(p0, p1, p2, p3);
        const pts = curve.getPoints(28);
        const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
        const lineMat = new THREE.LineBasicMaterial({ color: new THREE.Color(famColorHex), transparent: true, opacity: 0.78 });
        rebuildEdgeGeos.push(lineGeo);
        rebuildEdgeMats.push(lineMat);
        const line = new THREE.Line(lineGeo, lineMat);
        contentGroup.add(line);
        curveRefs.push({ curve, color: new THREE.Color(famColorHex) });
      }

      if (curveRefs.length > 0) {
        pulseInstanced = new THREE.InstancedMesh(particleGeo, pulseMat, curveRefs.length);
        curveRefs.forEach((c, idx) => pulseInstanced!.setColorAt(idx, c.color));
        if (pulseInstanced.instanceColor) pulseInstanced.instanceColor.needsUpdate = true;
        contentGroup.add(pulseInstanced);
      }
    };

    rebuildSceneObjects();

    const fitAll = () => {
      const cur = slabsRef.current;
      if (cur.length === 0) {
        controls.target.set(0, 1, 0);
        camera.position.set(0, 10, 18);
        return;
      }
      const box = new THREE.Box3();
      for (const s of cur) {
        box.expandByPoint(s.center.clone().add(s.scale.clone().multiplyScalar(0.5)));
        box.expandByPoint(s.center.clone().sub(s.scale.clone().multiplyScalar(0.5)));
      }
      const center = box.getCenter(new THREE.Vector3());
      const size = box.getSize(new THREE.Vector3());
      const maxDim = Math.max(size.x, size.y, size.z, 6);
      camAnim = {
        startPos: camera.position.clone(),
        endPos: new THREE.Vector3(center.x + maxDim * 0.15, center.y + maxDim * 0.42, center.z + maxDim * 0.82),
        startTarget: controls.target.clone(),
        endTarget: center,
        t: 0,
      };
    };

    const focusNode = (nodeId: string) => {
      const s = slabsRef.current.find((x) => x.nodeId === nodeId);
      if (!s) return;
      camAnim = {
        startPos: camera.position.clone(),
        endPos: new THREE.Vector3(s.center.x + 2.5, s.center.y + 3.2, s.center.z + 6.5),
        startTarget: controls.target.clone(),
        endTarget: s.center.clone(),
        t: 0,
      };
    };

    sceneApiRef.current = {
      focusNode,
      fitAll,
      resetView: fitAll,
      rebuild: rebuildSceneObjects,
      applyTheme,
    };

    // Initial fit on mount
    if (slabsRef.current.length > 0) fitAll();

    // Pointer interaction (hover + click select)
    let downX = 0;
    let downY = 0;
    const onPointerDown = (e: PointerEvent) => {
      downX = e.clientX;
      downY = e.clientY;
    };
    const onPointerMove = (e: PointerEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(pickMeshes, false);
      const hitId = (hits[0]?.object.userData?.nodeId as string | undefined) ?? null;
      if (hitId !== hoveredRef.current) {
        setHoveredId(hitId);
        renderer.domElement.style.cursor = hitId ? "pointer" : "grab";
      }
    };
    const onPointerUp = (e: PointerEvent) => {
      if (Math.hypot(e.clientX - downX, e.clientY - downY) > 5) return;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(pickMeshes, false);
      const hitData = hits[0]?.object.userData as { nodeId?: string; selectNodeId?: string; frameId?: string } | undefined;
      if (hitData?.nodeId) {
        onSelectRef.current([hitData.selectNodeId ?? hitData.nodeId]);
      } else {
        onSelectRef.current([]);
      }
    };

    const onDblClick = (e: MouseEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(pickMeshes, false);
      const frameId = hits[0]?.object.userData?.frameId as string | undefined;
      if (frameId && onToggleFrameFoldRef.current) {
        onToggleFrameFoldRef.current(frameId);
      }
    };

    renderer.domElement.addEventListener("pointerdown", onPointerDown);
    renderer.domElement.addEventListener("pointermove", onPointerMove);
    renderer.domElement.addEventListener("pointerup", onPointerUp);
    renderer.domElement.addEventListener("dblclick", onDblClick);

    const resizeObserver = new ResizeObserver(() => {
      if (!container) return;
      const w = Math.max(container.clientWidth, 1);
      const h = Math.max(container.clientHeight, 1);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
      setCanvasSize({ w, h });
    });
    resizeObserver.observe(container);

    const dummy = new THREE.Object3D();
    const projVec = new THREE.Vector3();
    let rafId = 0;
    let frameCount = 0;
    const clock = new THREE.Clock();

    const animate = () => {
      rafId = requestAnimationFrame(animate);
      const dt = clock.getDelta();
      const elapsed = clock.elapsedTime;

      if (camAnim) {
        camAnim.t = Math.min(1, camAnim.t + dt * 3.6);
        const ease = 1 - Math.pow(1 - camAnim.t, 3);
        camera.position.lerpVectors(camAnim.startPos, camAnim.endPos, ease);
        controls.target.lerpVectors(camAnim.startTarget, camAnim.endTarget, ease);
        if (camAnim.t >= 1) camAnim = null;
      }

      controls.update();

      if (pulseInstanced) {
        pulseInstanced.visible = pulseRef.current || propPhaseRef.current !== "idle";
        if (pulseInstanced.visible) {
          const isBwd = propPhaseRef.current === "backward";
          pulseMat.color.setHex(isBwd ? 0xa78bfa : propPhaseRef.current === "forward" ? 0x22d3ee : 0xffffff);
          for (let i = 0; i < curveRefs.length; i++) {
            const rawT = (elapsed * (propPhaseRef.current !== "idle" ? 0.85 : 0.45) + i * 0.13) % 1;
            const t = isBwd ? 1 - rawT : rawT;
            const pos = curveRefs[i].curve.getPointAt(t);
            dummy.position.copy(pos);
            dummy.updateMatrix();
            pulseInstanced.setMatrixAt(i, dummy.matrix);
          }
          pulseInstanced.instanceMatrix.needsUpdate = true;
        }
      }

      renderer.render(scene, camera);

      // Update projected 2D HUD labels every 3rd frame to keep DOM light
      frameCount++;
      if (frameCount % 3 === 0 && container) {
        const w = container.clientWidth;
        const h = container.clientHeight;
        const nextLabels: ProjectedLabel[] = [];
        for (const s of slabsRef.current) {
          const isSel = selectedSetRef.current.has(s.nodeId);
          const isHov = hoveredRef.current === s.nodeId;
          // Show labels on composite folded stages, selected, hovered, errors, or up to 18 slabs
          if (!s.isComposite && !isSel && !isHov && s.status !== "error" && slabsRef.current.length > 18) continue;
          projVec.set(s.center.x, s.center.y + s.scale.y * 0.5 + 0.25, s.center.z);
          projVec.project(camera);
          const visible = projVec.z < 1 && projVec.z > -1;
          nextLabels.push({
            id: s.nodeId,
            name: s.name,
            shape: s.shapeLabel,
            x: (projVec.x * 0.5 + 0.5) * w,
            y: (-projVec.y * 0.5 + 0.5) * h,
            visible,
            selected: isSel,
            status: s.status,
            accent: s.accent,
          });
        }
        setHudLabels(nextLabels);
      }
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
      renderer.domElement.removeEventListener("pointerdown", onPointerDown);
      renderer.domElement.removeEventListener("pointermove", onPointerMove);
      renderer.domElement.removeEventListener("pointerup", onPointerUp);
      renderer.domElement.removeEventListener("dblclick", onDblClick);
      for (const g of rebuildEdgeGeos) g.dispose();
      for (const m of rebuildEdgeMats) m.dispose();
      if (pulseInstanced) pulseInstanced.dispose();
      grid.geometry.dispose();
      (grid.material as THREE.Material).dispose();
      controls.dispose();
      tracker.disposeAll();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  // Incrementally update 3D slabs & wires without tearing down WebGL context
  useEffect(() => {
    sceneApiRef.current?.rebuild();
  }, [slabs, displayEdges, evalResult, selectedIds, propPhase, propActiveNodeId, propNodeHealth]);

  // Auto-fit camera whenever layout mode, node count, or frame structure/fold changes
  const framesSig = graph.frames.map((f) => `${f.id}:${f.collapsed ? 1 : 0}:${f.node_ids.length}`).join(",");
  const fitSignature = `${slabs.length}:${collapsedCount}:${layoutMode}:${framesSig}`;
  const lastFitSigRef = useRef<string>(fitSignature);
  useEffect(() => {
    if (lastFitSigRef.current === fitSignature) return;
    lastFitSigRef.current = fitSignature;
    sceneApiRef.current?.fitAll();
  }, [fitSignature]);

  // Dynamically sync Three.js fog/grid/lighting to active Dark/Light theme
  useEffect(() => {
    sceneApiRef.current?.applyTheme(theme);
  }, [theme]);

  // Smoothly animate 3D camera to block when jumped from Copilot, Code, or Diagnostics
  useEffect(() => {
    if (!focusRequest) return;
    sceneApiRef.current?.focusNode(focusRequest.nodeId);
  }, [focusRequest]);

  return (
    <div style={{ position: "relative", flex: 1, minWidth: 0, minHeight: 0, overflow: "hidden", background: "var(--bg)" }}>
      <div ref={mountRef} style={{ width: "100%", height: "100%" }} aria-label="3D Volumetric Neural Architecture Viewport" />

      {/* Projected crisp DOM HUD labels */}
      <div style={{ position: "absolute", inset: 0, pointerEvents: "none", overflow: "hidden" }}>
        {hudLabels
          .filter((l) => l.visible && l.x > -80 && l.x < canvasSize.w + 80 && l.y > -40 && l.y < canvasSize.h + 40)
          .map((l) => (
            <div
              key={l.id}
              style={{
                position: "absolute",
                left: l.x,
                top: l.y,
                transform: "translate(-50%, -100%)",
                background: l.selected ? "var(--primary)" : "var(--surface-glass)",
                border: `1px solid ${l.status === "error" ? "var(--error)" : l.selected ? "var(--primary-hover)" : "var(--border)"}`,
                borderRadius: 6,
                padding: "2px 7px",
                fontSize: 10,
                lineHeight: 1.3,
                backdropFilter: "blur(6px)",
                whiteSpace: "nowrap",
                boxShadow: "var(--shadow-elevated)",
              }}
            >
              <div style={{ fontWeight: 600, color: l.selected ? "#ffffff" : "var(--text-hi)", display: "flex", alignItems: "center", gap: 4 }}>
                <span style={{ width: 6, height: 6, borderRadius: 99, background: l.accent, display: "inline-block" }} />
                {l.name}
              </div>
              <div className="mono" style={{ color: l.selected ? "#eef2ff" : "var(--text-mid)" }}>
                {l.shape}
              </div>
            </div>
          ))}
      </div>

      {/* Top-right 3D Studio HUD controls */}
      <div
        style={{
          position: "absolute",
          top: 10,
          right: 10,
          display: "flex",
          flexWrap: "wrap",
          alignItems: "center",
          gap: 4,
          background: "var(--surface-glass)",
          padding: 4,
          borderRadius: 8,
          border: "1px solid var(--border)",
          backdropFilter: "blur(8px)",
          maxWidth: "calc(100% - 20px)",
        }}
      >
        <div className="segmented" style={{ padding: 1 }}>
          <button
            className={layoutMode === "wrapped" ? "active" : ""}
            style={{ padding: "2px 7px", fontSize: 10.5 }}
            onClick={() => setLayoutMode("wrapped")}
            title="Wrap stages into compact multi-row lanes inside the grid"
          >
            Wrapped
          </button>
          <button
            className={layoutMode === "tiers" ? "active" : ""}
            style={{ padding: "2px 7px", fontSize: 10.5 }}
            onClick={() => setLayoutMode("tiers")}
            title="Stack stages vertically as 3D elevation tiers"
          >
            Tiers
          </button>
          <button
            className={layoutMode === "map2d" ? "active" : ""}
            style={{ padding: "2px 7px", fontSize: 10.5 }}
            onClick={() => setLayoutMode("map2d")}
            title="Follow 2D canvas positions 1:1"
          >
            2D Map
          </button>
        </div>
        {onAutoStructure && (
          <button
            className="btn btn-ghost"
            style={{ height: 26, padding: "0 8px", fontSize: 11 }}
            onClick={onAutoStructure}
            title="Structure model into neat stage rows & frames"
          >
            <LayoutGrid size={13} /> Structure
          </button>
        )}
        {onToggleAllFrames && (graph.frames.length > 0 || graph.nodes.length >= 12) && (
          <button
            className="btn btn-ghost"
            style={{ height: 26, padding: "0 8px", fontSize: 11 }}
            onClick={onToggleAllFrames}
            title={collapsedCount > 0 ? "Expand all folded stages" : "Fold backbone stages into compact macro blocks"}
          >
            {collapsedCount > 0 ? <UnfoldVertical size={13} /> : <FoldVertical size={13} />}
            {collapsedCount > 0 ? "Expand Stages" : "Fold Stages"}
          </button>
        )}
        <button
          className="btn btn-ghost"
          style={{ height: 26, padding: "0 8px" }}
          onClick={() => selectedIds[0] && sceneApiRef.current?.focusNode(selectedIds[0])}
          disabled={selectedIds.length === 0}
          title="Focus selected slab (F)"
        >
          <Crosshair size={13} /> Focus
        </button>
        <button
          className="btn btn-ghost"
          style={{ height: 26, padding: "0 8px" }}
          onClick={() => sceneApiRef.current?.fitAll()}
          title="Fit full architecture"
        >
          <Maximize2 size={13} /> Fit
        </button>
        <button
          className="btn btn-ghost"
          style={{ height: 26, padding: "0 8px" }}
          onClick={() => setPulseEnabled((p) => !p)}
          disabled={reducedMotion}
          title="Toggle tensor flow pulses"
        >
          {pulseEnabled && !reducedMotion ? <Pause size={13} /> : <Play size={13} />}
          {pulseEnabled && !reducedMotion ? "Flow" : "Paused"}
        </button>
        <button
          className="btn btn-ghost"
          style={{ height: 26, padding: "0 8px" }}
          onClick={() => sceneApiRef.current?.resetView()}
          title="Reset camera"
        >
          <RotateCcw size={13} />
        </button>
      </div>

      {/* Bottom-left volumetric hint */}
      <div
        className="hide-md"
        style={{
          position: "absolute",
          bottom: 10,
          left: 12,
          fontSize: 11,
          color: "var(--text-lo)",
          background: "var(--surface-glass)",
          padding: "3px 8px",
          borderRadius: 6,
          border: "1px solid var(--border-subtle)",
          pointerEvents: "none",
        }}
      >
        3D Volumetric Tensor Studio · Slab dimensions scale with C×H×W / T×D · Drag to orbit · Scroll to zoom · Click slab to inspect
      </div>
    </div>
  );
};
