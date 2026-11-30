#!/usr/bin/env python3
"""Evaluate a saved MS-YOLO26-Sem (or baseline) checkpoint on a WeedsGalore split."""

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import WeedsGaloreSemanticDataset
from src.models import build_yolo26s_sem, construct_deeplabv3plus, build_segformer_ms5
from src.evaluation import compute_confusion_matrix, compute_metrics_from_cm


def main():
    p = argparse.ArgumentParser(description="Evaluate a checkpoint on WeedsGalore.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--arch", choices=["yolo26s-sem", "deeplabv3plus", "segformer-b0"], default="yolo26s-sem")
    p.add_argument("--channels", type=int, choices=[3, 5], default=5)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=ROOT / "splits" / "official" / "test.txt")
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt)

    if args.arch == "yolo26s-sem":
        model = build_yolo26s_sem(args.channels, 3)
    elif args.arch == "deeplabv3plus":
        model = construct_deeplabv3plus(args.channels, 3, pretrained=False)
    else:
        model = build_segformer_ms5(3, pretrained=False)
    model.load_state_dict(sd)
    model = model.to(device).eval()

    ds = WeedsGaloreSemanticDataset(args.manifest, args.data_root, args.channels, 608, args.arch == "deeplabv3plus")
    loader = DataLoader(ds, batch_size=1, shuffle=False)
    cm = np.zeros((3, 3), dtype=np.int64)
    lats = []

    with torch.no_grad():
        for b in loader:
            img, mask = b["image"].to(device), b["mask"].numpy()
            h, w = int(b["h"][0]), int(b["w"][0])
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(pixel_values=img).logits if args.arch == "segformer-b0" else model(img)
            if isinstance(out, (tuple, list)):
                out = out[0]
            if out.shape[2:] != (608, 608):
                out = F.interpolate(out, size=(608, 608), mode="bilinear", align_corners=False)
            pred = out.argmax(dim=1)[0, :h, :w].cpu().numpy()
            if device.type == "cuda":
                torch.cuda.synchronize()
            lats.append((time.perf_counter() - t0) * 1000.0)
            cm += compute_confusion_matrix(pred, mask[0, :h, :w])

    res = compute_metrics_from_cm(cm)
    res["mean_latency_ms"] = float(np.mean(lats[1:])) if len(lats) > 1 else float(lats[0])
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
