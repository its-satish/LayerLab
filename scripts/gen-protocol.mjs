import { execSync } from "node:child_process";
import { writeFileSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = resolve(__dirname, "..");

const openapiJson = execSync(
  `uv run --project apps/api python -c "import json; from layerlab_api.main import app; print(json.dumps(app.openapi(), indent=2))"`,
  { cwd: root, encoding: "utf-8" }
);

const outPath = resolve(root, "packages/protocol/schemas/openapi.v1.json");
writeFileSync(outPath, openapiJson);
console.log(`Synced OpenAPI contract -> ${outPath}`);
