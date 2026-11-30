#!/usr/bin/env python3
"""Run semantic segmentation inference on 5-band [R, G, B, RE, NIR] or 3-band RGB WeedsGalore tiles."""

import argparse
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import BAND_ORDER_3CH, BAND_ORDER_5CH
from src.models import build_yolo26s_sem


def main():
    p = argparse.ArgumentParser(description="Run inference with a trained MS-YOLO26-Sem checkpoint.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--images-dir", type=Path, required=True)
    p.add_argument("--scene-id", type=str, required=True, help="Scene prefix, e.g. 2023-05-25_0109")
    p.add_argument("--channels", type=int, choices=[3, 5], default=5)
    p.add_argument("--output-mask", type=Path, required=True)
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    bands = BAND_ORDER_3CH if args.channels == 3 else BAND_ORDER_5CH
    frames = []
    for b in bands:
        arr = np.array(Image.open(args.images_dir / f"{args.scene_id}_{b}.png"))
        frames.append((arr >> 8).astype(np.uint8) if arr.dtype == np.uint16 else arr.astype(np.uint8))
    img = np.stack(frames, axis=-1).astype(np.float32) / 255.0
    h, w = img.shape[:2]
    img_pad = np.pad(img, ((0, max(0, 608 - h)), (0, max(0, 608 - w)), (0, 0)), mode="constant")
    t = torch.from_numpy(img_pad).permute(2, 0, 1).unsqueeze(0).float().to(device)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_yolo26s_sem(args.channels, 3)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    model = model.to(device).eval()

    with torch.no_grad():
        out = model(t)
        if isinstance(out, (tuple, list)):
            out = out[0]
        if out.shape[2:] != (608, 608):
            out = F.interpolate(out, size=(608, 608), mode="bilinear", align_corners=False)
        pred = out.argmax(dim=1)[0, :h, :w].cpu().numpy().astype(np.uint8)

    args.output_mask.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pred).save(args.output_mask)
    print(f"Saved semantic mask (0=BG, 1=Crop, 2=Weed) to {args.output_mask}")


if __name__ == "__main__":
    main()
