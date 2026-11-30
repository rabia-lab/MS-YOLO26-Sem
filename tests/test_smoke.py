#!/usr/bin/env python3
"""Smoke tests for MS-YOLO26-Sem stem adaptation, model forward pass, and metrics."""

import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models import adapt_stem_weights, build_yolo26s_sem, construct_deeplabv3plus, build_segformer_ms5
from src.evaluation import compute_confusion_matrix, compute_metrics_from_cm


def test_stem_adaptation():
    base = nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=True)
    adapted = adapt_stem_weights(base, target_channels=5, init_mode="transfer_avg")
    assert adapted.in_channels == 5
    assert torch.allclose(adapted.weight[:, :3], base.weight)
    expected_mean = base.weight.mean(dim=1, keepdim=True)
    assert torch.allclose(adapted.weight[:, 3:4], expected_mean)
    assert torch.allclose(adapted.weight[:, 4:5], expected_mean)


def test_forward_passes():
    x5 = torch.randn(1, 5, 608, 608)
    x3 = torch.randn(1, 3, 608, 608)
    m_rgb = build_yolo26s_sem(channels=3, num_classes=3)
    m_ms5 = build_yolo26s_sem(channels=5, num_classes=3)
    m_dl = construct_deeplabv3plus(in_channels=5, num_classes=3, pretrained=False)
    m_sf = build_segformer_ms5(num_classes=3, pretrained=False)
    for m, x in [(m_rgb, x3), (m_ms5, x5), (m_dl, x5)]:
        m.eval()
        out = m(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        assert out.shape[1] == 3
    out_sf = m_sf(pixel_values=x5).logits
    assert out_sf.shape[1] == 3


def test_metrics():
    gt = np.array([[0, 1], [2, 2]], dtype=np.int64)
    pred = np.array([[0, 1], [2, 1]], dtype=np.int64)
    cm = compute_confusion_matrix(pred, gt)
    m = compute_metrics_from_cm(cm)
    assert abs(m["crop_iou"] - 0.5) < 1e-6
    assert abs(m["weed_iou"] - 0.5) < 1e-6
    assert abs(m["pooled_target_miou"] - 0.5) < 1e-6


if __name__ == "__main__":
    test_stem_adaptation()
    test_forward_passes()
    test_metrics()
    print("[PASS] All MS-YOLO26-Sem smoke tests passed.")
