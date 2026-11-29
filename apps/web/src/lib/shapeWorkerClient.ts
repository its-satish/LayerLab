import type { GraphDocument, GraphEvalResult, TaskCard } from "@layerlab/protocol";
import { IncrementalShapeEngine } from "@layerlab/shape-engine";
import type { ShapeWorkerRequest, ShapeWorkerResponse } from "@layerlab/shape-engine/worker";

/**
 * Offloads L1 shape propagation to a dedicated Web Worker with sequence-token cancellation
 * so stale async responses never overwrite newer graph states or pollute undo history (FR-M01-10, §9.7).
 */
export class ShapeWorkerClient {
  private worker: Worker | null = null;
  private fallback = new IncrementalShapeEngine();
  private seq = 0;

  constructor(private readonly onResult: (res: GraphEvalResult) => void) {
    try {
      this.worker = new Worker(
        new URL("../../../../packages/shape-engine/src/worker.ts", import.meta.url),
        { type: "module" }
      );
      this.worker.onmessage = (ev: MessageEvent<ShapeWorkerResponse>) => {
        if (ev.data.type === "evaluated" && ev.data.seq === this.seq) {
          this.onResult(ev.data.result);
        }
      };
      this.worker.onerror = () => {
        this.worker?.terminate();
        this.worker = null;
      };
    } catch {
      this.worker = null;
    }
  }

  evaluate(graph: GraphDocument, taskCard: TaskCard | null, dirtySeeds?: string[]): void {
    const curSeq = ++this.seq;
    if (this.worker) {
      const msg: ShapeWorkerRequest = {
        type: "evaluate",
        seq: curSeq,
        graph,
        taskCard,
        dirtySeeds,
      };
      this.worker.postMessage(msg);
    } else {
      const res = this.fallback.evaluate(graph, taskCard, dirtySeeds);
      if (curSeq === this.seq) this.onResult(res);
    }
  }

  reset(): void {
    this.fallback.clearCache();
    if (this.worker) {
      const msg: ShapeWorkerRequest = { type: "reset" };
      this.worker.postMessage(msg);
    }
  }

  dispose(): void {
    this.worker?.terminate();
    this.worker = null;
  }
}
