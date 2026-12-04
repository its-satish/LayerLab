from __future__ import annotations

import math
from typing import Any

import numpy as np


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    """Compute 15-bin Expected Calibration Error (ECE) per PRD §16.5."""
    if len(targets) == 0:
        return 0.0
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accuracies = (preds == targets).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(targets))
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return round(float(ece), 6)


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_kind: str = "accuracy",
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute 1000-resample 95% bootstrap confidence interval (PRD §16.5)."""
    n = len(y_true)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "resamples": n_resamples}
    rng = np.random.default_rng(seed)
    stats = np.empty(n_resamples, dtype=np.float64)
    idx_matrix = rng.integers(0, n, size=(n_resamples, n))
    if metric_kind == "rmse":
        diffs = (y_pred - y_true) ** 2
        sampled_mse = diffs[idx_matrix].mean(axis=1)
        stats = np.sqrt(sampled_mse)
    else:
        hits = (y_pred == y_true).astype(np.float64)
        stats = hits[idx_matrix].mean(axis=1)
    return {
        "metric": metric_kind,
        "mean": round(float(np.mean(stats)), 6),
        "ci_low": round(float(np.percentile(stats, 2.5)), 6),
        "ci_high": round(float(np.percentile(stats, 97.5)), 6),
        "resamples": n_resamples,
    }


def evaluate_classification(
    logits: list[list[float]],
    targets: list[int],
    class_names: list[str],
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute classification metrics, confusion matrix, ECE, bootstrap CI, and error gallery."""
    logits_arr = np.asarray(logits, dtype=np.float64)
    targets_arr = np.asarray(targets, dtype=np.int64)
    n_samples = len(targets_arr)
    num_classes = max(len(class_names), int(logits_arr.shape[1]) if logits_arr.ndim == 2 else 1)

    if n_samples == 0:
        return {
            "task_type": "classification",
            "count": 0,
            "accuracy": 0.0,
            "top5_accuracy": 0.0,
            "macro_f1": 0.0,
            "micro_f1": 0.0,
            "ece": 0.0,
            "per_class": [],
            "confusion_matrix": [[0] * num_classes for _ in range(num_classes)],
            "bootstrap_ci": {"metric": "accuracy", "mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "resamples": 1000},
            "error_gallery": [],
        }

    # Stable softmax
    shifted = logits_arr - np.max(logits_arr, axis=1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=1, keepdims=True)
    preds = np.argmax(probs, axis=1)

    accuracy = float(np.mean(preds == targets_arr))

    # Top-k accuracy (k = min(5, num_classes))
    k = min(5, probs.shape[1])
    top_k_idx = np.argsort(-probs, axis=1)[:, :k]
    top5_hits = [int(targets_arr[i] in top_k_idx[i]) for i in range(n_samples)]
    top5_accuracy = float(np.mean(top5_hits))

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(targets_arr, preds):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1

    per_class: list[dict[str, Any]] = []
    f1s: list[float] = []
    for c in range(num_classes):
        tp = int(cm[c, c])
        fp = int(np.sum(cm[:, c]) - tp)
        fn = int(np.sum(cm[c, :]) - tp)
        support = int(np.sum(cm[c, :]))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        cname = class_names[c] if c < len(class_names) else f"class_{c}"
        per_class.append({
            "class_idx": c,
            "class_name": cname,
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
            "support": support,
        })

    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    micro_f1 = accuracy
    ece = compute_ece(probs, targets_arr, n_bins=15)
    ci = bootstrap_ci(targets_arr, preds, metric_kind="accuracy", n_resamples=1000, seed=42)

    # Error gallery: prioritize misclassified samples, then lowest confidence
    gallery: list[dict[str, Any]] = []
    for i in range(n_samples):
        t_idx = int(targets_arr[i])
        p_idx = int(preds[i])
        conf = float(probs[i, p_idx])
        it = items[i] if i < len(items) else {}
        t_lbl = class_names[t_idx] if t_idx < len(class_names) else str(t_idx)
        p_lbl = class_names[p_idx] if p_idx < len(class_names) else str(p_idx)
        snippet = it.get("text") or (", ".join(f"{v:.2f}" for v in it.get("features", [])[:5]) if "features" in it else it.get("rel_path", f"sample_{i}"))
        gallery.append({
            "index": i,
            "rel_path": it.get("rel_path", f"sample_{i}"),
            "true_label": t_lbl,
            "pred_label": p_lbl,
            "correct": t_idx == p_idx,
            "confidence": round(conf, 6),
            "snippet": str(snippet)[:120],
        })
    gallery.sort(key=lambda g: (1 if g["correct"] else 0, -g["confidence"] if not g["correct"] else g["confidence"]))

    return {
        "task_type": "classification",
        "count": n_samples,
        "accuracy": round(accuracy, 6),
        "top5_accuracy": round(top5_accuracy, 6),
        "macro_f1": round(macro_f1, 6),
        "micro_f1": round(micro_f1, 6),
        "ece": ece,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
        "bootstrap_ci": ci,
        "error_gallery": gallery[:36],
    }


def evaluate_regression(
    preds: list[float],
    targets: list[float],
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute RMSE, MAE, R2, 1000-resample bootstrap CI, and worst-residual error gallery."""
    p_arr = np.asarray(preds, dtype=np.float64).reshape(-1)
    t_arr = np.asarray(targets, dtype=np.float64).reshape(-1)
    n = len(t_arr)
    if n == 0:
        return {
            "task_type": "regression",
            "count": 0,
            "rmse": 0.0,
            "mae": 0.0,
            "r2": 0.0,
            "bootstrap_ci": {"metric": "rmse", "mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "resamples": 1000},
            "error_gallery": [],
        }

    err = p_arr - t_arr
    rmse = math.sqrt(float(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((t_arr - np.mean(t_arr)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    ci = bootstrap_ci(t_arr, p_arr, metric_kind="rmse", n_resamples=1000, seed=42)

    gallery = []
    for i in range(n):
        it = items[i] if i < len(items) else {}
        abs_e = abs(float(err[i]))
        gallery.append({
            "index": i,
            "rel_path": it.get("rel_path", f"row_{i}"),
            "true_label": f"{float(t_arr[i]):.4f}",
            "pred_label": f"{float(p_arr[i]):.4f}",
            "correct": abs_e < 0.25,
            "confidence": round(abs_e, 6),
            "snippet": f"|err|={abs_e:.4f}",
        })
    gallery.sort(key=lambda g: -g["confidence"])

    return {
        "task_type": "regression",
        "count": n,
        "rmse": round(rmse, 6),
        "mae": round(mae, 6),
        "r2": round(r2, 6),
        "bootstrap_ci": ci,
        "error_gallery": gallery[:36],
    }


def evaluate_segmentation(
    logits: list[Any],
    targets: list[Any],
    class_names: list[str],
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute pixel accuracy, mIoU, Dice, and per-image confusion summary for semantic segmentation."""
    log_arr = np.asarray(logits, dtype=np.float32)
    tgt_arr = np.asarray(targets, dtype=np.int64)
    if log_arr.size == 0 or log_arr.ndim != 4:
        return evaluate_classification([], [], class_names, items)
    preds = np.argmax(log_arr, axis=1)
    if preds.shape != tgt_arr.shape:
        # Nearest-neighbor sample target grid to match logit spatial resolution
        h_out, w_out = preds.shape[1], preds.shape[2]
        ys = (np.linspace(0, max(tgt_arr.shape[1] - 1, 0), h_out)).astype(np.int64)
        xs = (np.linspace(0, max(tgt_arr.shape[2] - 1, 0), w_out)).astype(np.int64)
        tgt_arr = tgt_arr[:, ys][:, :, xs]
    c_num = max(log_arr.shape[1], len(class_names), 2)
    tgt_arr = np.clip(tgt_arr, 0, c_num - 1)
    pixel_acc = float(np.mean(preds == tgt_arr))
    ious: list[float] = []
    dices: list[float] = []
    per_class: list[dict[str, Any]] = []
    cm = np.zeros((c_num, c_num), dtype=np.int64)
    np.add.at(cm, (tgt_arr.reshape(-1), preds.reshape(-1)), 1)
    for c in range(c_num):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        iou = tp / max(tp + fp + fn, 1.0)
        dice = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
        ious.append(iou)
        dices.append(dice)
        cname = class_names[c] if c < len(class_names) else f"class_{c}"
        per_class.append({
            "class_idx": c,
            "class_name": cname,
            "precision": round(tp / max(tp + fp, 1.0), 4),
            "recall": round(tp / max(tp + fn, 1.0), 4),
            "f1": round(dice, 4),
            "iou": round(iou, 4),
            "support": int(cm[c, :].sum()),
        })
    miou = float(np.mean(ious)) if ious else 0.0
    mdice = float(np.mean(dices)) if dices else 0.0
    img_accs = [float(np.mean(preds[i] == tgt_arr[i])) for i in range(len(preds))]
    gallery = [
        {
            "index": i,
            "rel_path": (items[i] if i < len(items) else {}).get("rel_path", f"mask_{i}"),
            "true_label": "mask",
            "pred_label": f"IoU~{img_accs[i]:.2f}",
            "correct": img_accs[i] >= 0.5,
            "confidence": round(img_accs[i], 4),
            "snippet": f"pixel_acc={img_accs[i]:.3f}",
        }
        for i in range(min(len(preds), 36))
    ]
    return {
        "task_type": "semantic_segmentation",
        "accuracy": round(pixel_acc, 6),
        "miou": round(miou, 6),
        "dice": round(mdice, 6),
        "macro_f1": round(mdice, 6),
        "micro_f1": round(pixel_acc, 6),
        "top5_accuracy": round(miou, 6),
        "ece": 0.0,
        "count": len(preds),
        "class_names": [class_names[c] if c < len(class_names) else f"class_{c}" for c in range(c_num)],
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "bootstrap_ci": bootstrap_ci((preds == tgt_arr).reshape(-1).astype(np.int64)[:4096], np.ones(min(preds.size, 4096), dtype=np.int64), "accuracy"),
        "error_gallery": gallery,
    }


def _box_iou_xywh(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2.0, a[1] - a[3] / 2.0, a[0] + a[2] / 2.0, a[1] + a[3] / 2.0
    bx0, by0, bx1, by1 = b[0] - b[2] / 2.0, b[1] - b[3] / 2.0, b[0] + b[2] / 2.0, b[1] + b[3] / 2.0
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = max(0.0, a[2] * a[3]) + max(0.0, b[2] * b[3]) - inter
    return inter / max(union, 1e-6)


def _compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for idx in range(mpre.size - 1, 0, -1):
        mpre[idx - 1] = max(mpre[idx - 1], mpre[idx])
    change = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[change + 1] - mrec[change]) * mpre[change + 1]))


def evaluate_detection(
    logits: list[Any],
    targets: list[Any],
    class_names: list[str],
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute detection box IoU, mAP@0.5, and mAP@0.5:0.95 (10 thresholds) per PRD §15.2 & §16.5."""
    log_arr = np.asarray(logits, dtype=np.float32)
    tgt_arr = np.asarray(targets, dtype=np.float32)
    n = len(tgt_arr)
    if n == 0 or log_arr.ndim != 4:
        res = evaluate_classification([], [], class_names, items)
        res.update({"task_type": "object_detection", "map_50": 0.0, "map_50_95": 0.0, "mean_iou": 0.0})
        return res
    n_cls = max(len(class_names), 1)
    stride_ch = min(log_arr.shape[1], 4 + n_cls)
    c_end = max(stride_ch, 5)
    ious: list[float] = []
    cls_hits = 0
    total_gt_boxes = 0
    # Collect per-image GT boxes and decoded top grid predictions
    preds_by_cls: dict[int, list[tuple[int, float, tuple[float, float, float, float]]]] = {c: [] for c in range(n_cls)}
    gts_by_img_cls: dict[tuple[int, int], list[tuple[float, float, float, float]]] = {}
    gallery = []

    for i in range(n):
        gt_boxes = tgt_arr[i]
        c_scores = log_arr[i, 4:c_end, :, :] if log_arr.shape[1] > 4 else np.zeros((1, log_arr.shape[2], log_arr.shape[3]), dtype=np.float32)
        gh, gw = log_arr.shape[2], log_arr.shape[3]
        # Softmax probability map per cell
        exps = np.exp(c_scores - np.max(c_scores, axis=0, keepdims=True))
        probs = exps / np.maximum(np.sum(exps, axis=0, keepdims=True), 1e-9)
        flat_idx = int(np.argmax(np.max(probs, axis=0)))
        gy, gx = divmod(flat_idx, max(gw, 1))
        pred_cls = int(np.argmax(probs[:, gy, gx])) % n_cls
        pred_conf = float(probs[pred_cls, gy, gx])
        pred_cx = (gx + 1.0 / (1.0 + math.exp(-float(log_arr[i, 0, gy, gx])))) / max(gw, 1)
        pred_cy = (gy + 1.0 / (1.0 + math.exp(-float(log_arr[i, 1, gy, gx])))) / max(gh, 1)
        pred_bw = min(1.0, max(0.02, 1.0 / (1.0 + math.exp(-float(log_arr[i, 2, gy, gx])))))
        pred_bh = min(1.0, max(0.02, 1.0 / (1.0 + math.exp(-float(log_arr[i, 3, gy, gx])))))
        pred_box = (pred_cx, pred_cy, pred_bw, pred_bh)
        preds_by_cls[pred_cls].append((i, pred_conf, pred_box))

        # Also extract top cell for GT matching accuracy + gallery
        best_iou = 0.0
        primary_gt_cls = 0
        for b in gt_boxes:
            if b[2] <= 0 or b[3] <= 0:
                continue
            gc = int(b[4]) % n_cls
            primary_gt_cls = gc
            gb = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
            gts_by_img_cls.setdefault((i, gc), []).append(gb)
            total_gt_boxes += 1
            best_iou = max(best_iou, _box_iou_xywh(pred_box, gb))

        ious.append(best_iou)
        if pred_cls == primary_gt_cls:
            cls_hits += 1
        cname_t = class_names[primary_gt_cls] if primary_gt_cls < len(class_names) else f"cls_{primary_gt_cls}"
        cname_p = class_names[pred_cls] if pred_cls < len(class_names) else f"cls_{pred_cls}"
        if i < 36:
            gallery.append({
                "index": i,
                "rel_path": (items[i] if i < len(items) else {}).get("rel_path", f"det_{i}"),
                "true_label": cname_t,
                "pred_label": cname_p,
                "correct": best_iou >= 0.5 and pred_cls == primary_gt_cls,
                "confidence": round(best_iou, 4),
                "snippet": f"IoU={best_iou:.2f} box=({pred_cx:.2f},{pred_cy:.2f},{pred_bw:.2f},{pred_bh:.2f})",
            })

    thresholds = [0.5 + 0.05 * k for k in range(10)]
    aps_by_thresh: dict[float, list[float]] = {th: [] for th in thresholds}
    per_class: list[dict[str, Any]] = []
    for c in range(n_cls):
        c_preds = sorted(preds_by_cls.get(c, []), key=lambda x: x[1], reverse=True)
        n_gt_c = sum(len(v) for (ii, cc), v in gts_by_img_cls.items() if cc == c)
        cname = class_names[c] if c < len(class_names) else f"class_{c}"
        if n_gt_c == 0:
            per_class.append({"class_idx": c, "class_name": cname, "precision": 0.0, "recall": 0.0, "f1": 0.0, "ap50": 0.0, "support": 0})
            continue
        ap_list_c: list[float] = []
        p50, r50 = 0.0, 0.0
        for th in thresholds:
            matched: dict[int, set[int]] = {}
            tp = np.zeros(len(c_preds), dtype=np.float64)
            fp = np.zeros(len(c_preds), dtype=np.float64)
            for idx_p, (img_i, _conf, pbox) in enumerate(c_preds):
                gt_list = gts_by_img_cls.get((img_i, c), [])
                best_j, best_v = -1, 0.0
                for j, gbox in enumerate(gt_list):
                    if j in matched.get(img_i, set()):
                        continue
                    v = _box_iou_xywh(pbox, gbox)
                    if v > best_v:
                        best_v, best_j = v, j
                if best_j >= 0 and best_v >= th:
                    tp[idx_p] = 1.0
                    matched.setdefault(img_i, set()).add(best_j)
                else:
                    fp[idx_p] = 1.0
            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            recs = tp_cum / max(n_gt_c, 1)
            precs = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
            ap = _compute_ap(recs, precs)
            aps_by_thresh[th].append(ap)
            ap_list_c.append(ap)
            if abs(th - 0.5) < 1e-6:
                p50 = float(precs[-1]) if precs.size else 0.0
                r50 = float(recs[-1]) if recs.size else 0.0
        ap50_c = ap_list_c[0] if ap_list_c else 0.0
        f1_c = (2 * p50 * r50) / max(p50 + r50, 1e-9) if (p50 + r50) > 0 else 0.0
        per_class.append({
            "class_idx": c,
            "class_name": cname,
            "precision": round(p50, 4),
            "recall": round(r50, 4),
            "f1": round(f1_c, 4),
            "ap50": round(ap50_c, 4),
            "support": n_gt_c,
        })

    map50 = float(np.mean(aps_by_thresh[0.5])) if aps_by_thresh[0.5] else 0.0
    all_th_means = [float(np.mean(aps_by_thresh[th])) for th in thresholds if aps_by_thresh[th]]
    map50_95 = float(np.mean(all_th_means)) if all_th_means else 0.0
    mean_iou = float(np.mean(ious)) if ious else 0.0
    cls_acc = cls_hits / max(n, 1)
    return {
        "task_type": "object_detection",
        "accuracy": round(cls_acc, 6),
        "map_50": round(map50, 6),
        "map_50_95": round(map50_95, 6),
        "mean_iou": round(mean_iou, 6),
        "macro_f1": round(map50, 6),
        "micro_f1": round(cls_acc, 6),
        "top5_accuracy": round(map50_95, 6),
        "ece": 0.0,
        "count": n,
        "class_names": [class_names[c] if c < len(class_names) else f"class_{c}" for c in range(n_cls)],
        "per_class": per_class,
        "confusion_matrix": [[cls_hits, max(0, n - cls_hits)], [0, 0]],
        "bootstrap_ci": bootstrap_ci(np.array([1 if x >= 0.5 else 0 for x in ious], dtype=np.int64), np.ones(n, dtype=np.int64), "accuracy"),
        "error_gallery": gallery,
    }
