from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _find_catalog_path() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "packages" / "protocol" / "catalog" / "v1" / "layers.json"
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Could not locate packages/protocol/catalog/v1/layers.json")


class CatalogIndex:
    def __init__(self, catalog_path: Path | None = None) -> None:
        path = catalog_path or _find_catalog_path()
        data = json.loads(path.read_text(encoding="utf-8"))
        self.version: str = data["catalog_version"]
        self.layers: list[dict[str, Any]] = data["layers"]
        self.by_id: dict[str, dict[str, Any]] = {l["id"]: l for l in self.layers}

    def get(self, layer_id: str) -> dict[str, Any] | None:
        return self.by_id.get(layer_id)


default_catalog = CatalogIndex()
