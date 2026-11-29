import type { GraphDocument, GraphEvalResult, TaskCard } from "@layerlab/protocol";
import { IncrementalShapeEngine } from "./propagator.js";

export type ShapeWorkerRequest =
  | {
      type: "evaluate";
      seq: number;
      graph: GraphDocument;
      taskCard: TaskCard | null;
      dirtySeeds?: string[];
    }
  | {
      type: "reset";
    };

export type ShapeWorkerResponse = {
  type: "evaluated";
  seq: number;
  result: GraphEvalResult;
};

const engine = new IncrementalShapeEngine();

// Web Worker message handler (guarded for Node/Vitest environments)
if (typeof self !== "undefined" && typeof (self as unknown as { postMessage?: unknown }).postMessage === "function") {
  self.onmessage = (event: MessageEvent<ShapeWorkerRequest>) => {
    const msg = event.data;
    if (msg.type === "reset") {
      engine.clearCache();
      return;
    }
    if (msg.type === "evaluate") {
      const result = engine.evaluate(msg.graph, msg.taskCard, msg.dirtySeeds);
      const reply: ShapeWorkerResponse = { type: "evaluated", seq: msg.seq, result };
      (self as unknown as { postMessage: (d: unknown) => void }).postMessage(reply);
    }
  };
}
