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


def _find_scoring_profiles_path(catalog_path: Path | None = None) -> Path | None:
    if catalog_path is not None:
        candidate = catalog_path.parent / "scoring_profiles.json"
        return candidate if candidate.exists() else None
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "packages" / "protocol" / "catalog" / "v1" / "scoring_profiles.json"
        if candidate.exists():
            return candidate
    return None


class CatalogIndex:
    def __init__(self, catalog_path: Path | None = None, scoring_profiles_path: Path | None = None) -> None:
        path = catalog_path or _find_catalog_path()
        data = json.loads(path.read_text(encoding="utf-8"))
        self.version: str = data["catalog_version"]
        self.layers: list[dict[str, Any]] = data["layers"]
        self.by_id: dict[str, dict[str, Any]] = {l["id"]: l for l in self.layers}
        sp_path = scoring_profiles_path or _find_scoring_profiles_path(path)
        if sp_path is not None and sp_path.exists():
            sp_data = json.loads(sp_path.read_text(encoding="utf-8"))
            self.scoring_profiles: dict[str, dict[str, Any]] = sp_data.get("profiles", {})
        else:
            self.scoring_profiles = {}

    def get(self, layer_id: str) -> dict[str, Any] | None:
        return self.by_id.get(layer_id)

    def get_scoring_profile(self, task: str | None) -> dict[str, Any]:
        if task and task in self.scoring_profiles:
            return self.scoring_profiles[task]
        return self.scoring_profiles.get("default", {
            "id": "default",
            "weights": {"w_task": 2.2, "w_prior": 1.8, "w_budget": 2.5, "w_pretrained": 0.6, "w_history": 0.8, "w_anti": 3.0},
            "category_affinities": {},
            "preferred_transitions": {},
            "anti_pattern_penalties": {
                "consecutive_identical_activation": 4.5,
                "conv_without_norm_or_activation": 1.4,
                "excessive_dropout": 3.5,
                "multiple_softmax": 4.0,
                "attention_without_mask": 0.9,
                "over_budget": 12.0,
            },
        })


default_catalog = CatalogIndex()
