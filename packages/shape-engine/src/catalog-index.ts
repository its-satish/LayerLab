import { CATALOG_V1, type LayerCategory, type LayerDescriptor, type TaskCard, type TensorSpec } from "@layerlab/protocol";

export interface CatalogCompatibility {
  compatible: boolean;
  reason?: string;
  code?: string;
}

export class CatalogIndex {
  public readonly version: string;
  public readonly layers: LayerDescriptor[];
  public readonly byId = new Map<string, LayerDescriptor>();
  public readonly byCategory = new Map<LayerCategory, LayerDescriptor[]>();
  private readonly searchText = new Map<string, string>();

  constructor(catalogData: { catalog_version: string; layers: unknown[] } = CATALOG_V1) {
    this.version = catalogData.catalog_version;
    this.layers = catalogData.layers as LayerDescriptor[];
    for (const layer of this.layers) {
      this.byId.set(layer.id, layer);
      const list = this.byCategory.get(layer.category) ?? [];
      list.push(layer);
      this.byCategory.set(layer.category, list);
      this.searchText.set(
        layer.id,
        `${layer.id} ${layer.name} ${layer.category} ${layer.tasks.join(" ")} ${layer.docs.summary}`.toLowerCase()
      );
    }
  }

  get(id: string): LayerDescriptor | undefined {
    return this.byId.get(id);
  }

  search(query: string, taskFilter?: "vision" | "text" | "tabular" | "audio" | "all"): LayerDescriptor[] {
    const q = query.trim().toLowerCase();
    const tokens = q.length > 0 ? q.split(/\s+/) : [];
    const results: LayerDescriptor[] = [];
    for (const layer of this.layers) {
      if (taskFilter && taskFilter !== "all" && !layer.tasks.includes(taskFilter)) {
        continue;
      }
      if (tokens.length > 0) {
        const haystack = this.searchText.get(layer.id) ?? "";
        let match = true;
        for (const tok of tokens) {
          if (!haystack.includes(tok)) {
            match = false;
            break;
          }
        }
        if (!match) continue;
      }
      results.push(layer);
    }
    return results;
  }

  checkCompatibility(
    layer: LayerDescriptor,
    upstreamSpec: TensorSpec | null,
    taskCard: TaskCard | null
  ): CatalogCompatibility {
    // Task modality gating
    if (taskCard) {
      const taskModality =
        taskCard.modality === "image"
          ? "vision"
          : taskCard.modality === "text"
          ? "text"
          : taskCard.modality === "tabular"
          ? "tabular"
          : "audio";

      if (layer.category === "input") {
        const expectedInput =
          taskCard.modality === "image"
            ? "input_image"
            : taskCard.modality === "text"
            ? "input_sequence"
            : taskCard.modality === "tabular"
            ? "input_tabular"
            : "input_audio";
        if (layer.id !== expectedInput) {
          return {
            compatible: false,
            code: "DATA-002",
            reason: `Task Card locks modality=${taskCard.modality}; expected ${expectedInput}`,
          };
        }
      }

      const headOk =
        layer.id === taskCard.required_head ||
        (taskCard.task === "audio_classification" && layer.id === "head_audio_classification");
      if (layer.is_terminal && !headOk) {
        return {
          compatible: false,
          code: "DATA-001",
          reason: `Task Card (${taskCard.task}) requires head ${taskCard.required_head}`,
        };
      }

      if (!layer.tasks.includes(taskModality) && layer.category !== "activation" && layer.category !== "merge") {
        // Allow general layers when shape matches, block clearly domain-specific ops
        if (layer.category === "input" || layer.category === "output") {
          return {
            compatible: false,
            code: "DATA-002",
            reason: `Not compatible with ${taskCard.modality} task`,
          };
        }
      }
    }

    if (!upstreamSpec) {
      return { compatible: true };
    }

    if (layer.ports.inputs.length === 0) {
      return {
        compatible: false,
        code: "SHAPE-001",
        reason: "Input source layer has no incoming ports",
      };
    }

    const primaryIn = layer.ports.inputs[0];
    const rank = upstreamSpec.dims.length;

    if (!primaryIn.layouts.includes("ANY") && !primaryIn.layouts.includes(upstreamSpec.layout)) {
      return {
        compatible: false,
        code: "SHAPE-006",
        reason: `Expects layout ${primaryIn.layouts.join("|")}, got ${upstreamSpec.layout} (rank ${rank})`,
      };
    }

    // Specific math checks for quick catalog gating
    if ((layer.rule.kind === "conv2d" || layer.rule.kind === "pool2d" || layer.rule.kind === "depthwise_conv2d" || layer.rule.kind === "conv_transpose2d") && rank !== 4) {
      return {
        compatible: false,
        code: "SHAPE-001",
        reason: `Requires 4D NCHW spatial tensor, upstream is ${rank}D`,
      };
    }
    if ((layer.rule.kind === "attention" || layer.rule.kind === "recurrent" || layer.rule.kind === "positional_encoding") && rank !== 3) {
      return {
        compatible: false,
        code: "SHAPE-001",
        reason: `Requires 3D BTD sequence tensor, upstream is ${rank}D`,
      };
    }
    if (layer.rule.kind === "embedding" && upstreamSpec.dtype !== "int64" && rank !== 2) {
      return {
        compatible: false,
        code: "SHAPE-001",
        reason: `Embedding expects 2D token IDs (B, T), upstream is ${rank}D ${upstreamSpec.dtype}`,
      };
    }
    if (layer.rule.kind === "patch_embed" && rank !== 4) {
      return {
        compatible: false,
        code: "SHAPE-001",
        reason: `PatchEmbed expects 4D NCHW image, upstream is ${rank}D`,
      };
    }
    if (layer.id === "head_image_classification" && rank !== 2) {
      return {
        compatible: false,
        code: "SHAPE-001",
        reason: `Image Classifier Head expects 2D (B, D) features; insert GlobalAvgPool2d or Flatten first`,
      };
    }

    return { compatible: true };
  }
}

export const defaultCatalog = new CatalogIndex();
