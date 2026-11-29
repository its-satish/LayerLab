from __future__ import annotations

import json
import time
from typing import Any

from .catalog_index import CatalogIndex, default_catalog
from .dim import tensor_spec_key
from .evaluator import evaluate_node


def topological_sort(graph: dict[str, Any]) -> tuple[list[str], bool, list[str]]:
    nodes = graph.get("nodes", [])
    edges = graph.get("edges", [])
    in_degree: dict[str, int] = {n["id"]: 0 for n in nodes}
    adj: dict[str, list[str]] = {n["id"]: [] for n in nodes}

    for e in edges:
        fn, tn = e["from_node"], e["to_node"]
        if fn in in_degree and tn in in_degree:
            adj[fn].append(tn)
            in_degree[tn] += 1

    queue = sorted([nid for nid, deg in in_degree.items() if deg == 0])
    order: list[str] = []
    while queue:
        cur = queue.pop(0)
        order.append(cur)
        pushed = False
        for nxt in adj[cur]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)
                pushed = True
        if pushed:
            queue.sort()

    has_cycle = len(order) != len(nodes)
    order_set = set(order)
    cycle_nodes = [n["id"] for n in nodes if n["id"] not in order_set] if has_cycle else []
    return order, has_cycle, cycle_nodes


class IncrementalShapeEngine:
    def __init__(self, catalog: CatalogIndex = default_catalog) -> None:
        self.catalog = catalog
        self._cache: dict[str, tuple[str, dict[str, Any]]] = {}

    def clear_cache(self) -> None:
        self._cache.clear()

    def evaluate(
        self,
        graph: dict[str, Any],
        task_card: dict[str, Any] | None = None,
        dirty_seeds: list[str] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        nodes = graph.get("nodes", [])
        edges = graph.get("edges", [])
        order, has_cycle, cycle_nodes = topological_sort(graph)

        node_map = {n["id"]: n for n in nodes}
        incoming: dict[str, list[dict[str, str]]] = {n["id"]: [] for n in nodes}
        outgoing: dict[str, list[str]] = {n["id"]: [] for n in nodes}
        for e in edges:
            if e["to_node"] in incoming:
                incoming[e["to_node"]].append(e)
            if e["from_node"] in outgoing:
                outgoing[e["from_node"]].append(e["to_node"])

        dirty_set: set[str] = set()
        if dirty_seeds:
            q = list(dirty_seeds)
            while q:
                cur = q.pop(0)
                if cur in dirty_set:
                    continue
                dirty_set.add(cur)
                q.extend(outgoing.get(cur, []))

        node_results: dict[str, dict[str, Any]] = {}
        edge_specs: dict[str, dict[str, Any]] = {}
        all_issues: list[dict[str, Any]] = []
        total_params = 0
        total_flops = 0
        cache_hits = 0

        if has_cycle:
            for cid in cycle_nodes:
                all_issues.append({
                    "code": "GRAPH-001",
                    "severity": "error",
                    "node_id": cid,
                    "edge_id": None,
                    "rule": "dag_cycle",
                    "message": f"Node '{cid}' participates in a cycle; graphs must be acyclic",
                    "fixes": ["Remove one edge in the cycle"],
                })

        task_key = (
            f"{task_card['task']}:{task_card['required_head']}:{task_card['num_classes']}:{'x'.join(map(str, task_card['locked_input_shape']))}"
            if task_card
            else "none"
        )

        for node_id in order:
            node = node_map[node_id]
            desc = self.catalog.get(node["catalog_id"])
            if desc is None:
                err_res = {
                    "node_id": node_id,
                    "status": "error",
                    "inputs": {},
                    "outputs": {},
                    "derived_params": {},
                    "locked_params": {},
                    "derivation": f"Unknown catalog_id '{node['catalog_id']}'",
                    "params_count": 0,
                    "flops_count": 0,
                    "issues": [{
                        "code": "CUSTOM-001",
                        "severity": "error",
                        "node_id": node_id,
                        "edge_id": None,
                        "rule": "catalog_lookup",
                        "message": f"Unknown catalog layer '{node['catalog_id']}'",
                        "fixes": ["Replace with a valid catalog layer"],
                    }],
                }
                node_results[node_id] = err_res
                all_issues.extend(err_res["issues"])
                continue

            inputs: dict[str, dict[str, Any]] = {}
            upstream_owners: dict[str, str] = {}
            input_keys: list[str] = []

            for inc in incoming[node_id]:
                up_res = node_results.get(inc["from_node"])
                out_spec = up_res["outputs"].get(inc["from_port"]) if up_res else None
                if out_spec is not None:
                    inputs[inc["to_port"]] = out_spec
                    upstream_owners[inc["to_port"]] = inc["from_node"]
                    edge_specs[inc["id"]] = out_spec
                    input_keys.append(f"{inc['to_port']}={tensor_spec_key(out_spec)}")
            input_keys.sort()

            arch_params = node.get("arch_params", {})
            shape_params = {
                pd["name"]: arch_params.get(pd["name"], pd["default"])
                for pd in desc["params"]
                if pd.get("affects_shape", False)
            }
            sig = f"{desc['id']}|{desc['version']}|{task_key}|{json.dumps(shape_params, sort_keys=True)}|{';'.join(input_keys)}"

            cached = self._cache.get(node_id)
            if cached is not None and cached[0] == sig and node_id not in dirty_set:
                res = cached[1]
                cache_hits += 1
            else:
                res = evaluate_node(node, desc, inputs, upstream_owners, task_card)
                self._cache[node_id] = (sig, res)

            node_results[node_id] = res
            total_params += res["params_count"]
            total_flops += res["flops_count"]
            all_issues.extend(res["issues"])

        for k in list(self._cache.keys()):
            if k not in node_map:
                del self._cache[k]

        eval_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        valid = not has_cycle and all(i["severity"] != "error" for i in all_issues)
        return {
            "valid": valid,
            "topo_order": order,
            "nodes": node_results,
            "edge_specs": edge_specs,
            "issues": all_issues,
            "total_params": total_params,
            "total_flops": total_flops,
            "eval_time_ms": eval_ms,
            "cache_hits": cache_hits,
        }
