"""Semantic segmentation metrics and instance-to-semantic rasterizer."""

from typing import Dict, Any
import numpy as np
import torch


def compute_confusion_matrix(pred: np.ndarray, target: np.ndarray, num_classes: int = 3) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    valid = target != 255
    p = pred[valid].astype(np.int64)
    g = target[valid].astype(np.int64)
    for gc in range(num_classes):
        g_mask = g == gc
        for pc in range(num_classes):
            cm[gc, pc] = int(np.sum(g_mask & (p == pc)))
    return cm


def compute_metrics_from_cm(cm: np.ndarray) -> Dict[str, Any]:
    tp0, tp1, tp2 = cm[0, 0], cm[1, 1], cm[2, 2]
    bg_iou = float(tp0 / max(1, cm[0].sum() + cm[:, 0].sum() - tp0))
    crop_iou = float(tp1 / max(1, cm[1].sum() + cm[:, 1].sum() - tp1))
    weed_iou = float(tp2 / max(1, cm[2].sum() + cm[:, 2].sum() - tp2))
    return {
        "pooled_target_miou": 0.5 * (crop_iou + weed_iou),
        "crop_iou": crop_iou,
        "weed_iou": weed_iou,
        "bg_iou": bg_iou,
        "crop_precision": float(tp1 / max(1, cm[:, 1].sum())),
        "crop_recall": float(tp1 / max(1, cm[1].sum())),
        "weed_precision": float(tp2 / max(1, cm[:, 2].sum())),
        "weed_recall": float(tp2 / max(1, cm[2].sum())),
    }


def rasterize_instances_to_semantic_gpu_vectorized(
    scores_t: torch.Tensor,
    masks_t: torch.Tensor,
    classes_t: torch.Tensor,
    H: int,
    W: int,
    conf_thresh: float = 0.10,
) -> torch.Tensor:
    valid = scores_t >= conf_thresh
    if not valid.any():
        return torch.zeros((H, W), dtype=torch.uint8, device=scores_t.device)
    v_scores = scores_t[valid]
    v_masks = masks_t[valid]
    v_classes = classes_t[valid]
    sort_idx = torch.argsort(v_scores)
    v_masks = v_masks[sort_idx] > 0.5
    sem_vals = torch.where(v_classes[sort_idx] == 0, 1, 2).to(torch.uint8)
    M = len(sort_idx)
    indices = torch.arange(1, M + 1, device=scores_t.device, dtype=torch.int32).view(M, 1, 1)
    max_idx = (v_masks.int() * indices).max(dim=0).values
    lut = torch.zeros(M + 1, dtype=torch.uint8, device=scores_t.device)
    lut[1:] = sem_vals
    return lut[max_idx.long()]
