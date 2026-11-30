#!/usr/bin/env python3
"""Train MS-YOLO26-Sem or comparison architectures on the official WeedsGalore split."""

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from ultralytics.utils.loss import SemanticSegmentationLoss as UltralyticsSemanticLoss

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import WeedsGaloreSemanticDataset
from src.models import build_yolo26s_sem, construct_deeplabv3plus, build_segformer_ms5
from src.evaluation import compute_confusion_matrix, compute_metrics_from_cm


class CEDiceLoss(nn.Module):
    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.num_classes = num_classes
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = self.ce(logits, target)
        probs = F.softmax(logits, dim=1)
        t_oh = F.one_hot(target, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        inter = (probs * t_oh).sum(dim=(0, 2, 3))
        card = (probs + t_oh).sum(dim=(0, 2, 3))
        return ce + (1.0 - (2.0 * inter + 1.0) / (card + 1.0)).mean()


def main():
    p = argparse.ArgumentParser(description="Train MS-YOLO26-Sem or baseline architectures.")
    p.add_argument("--arch", choices=["yolo26s-sem", "deeplabv3plus", "segformer-b0"], default="yolo26s-sem")
    p.add_argument("--channels", type=int, choices=[3, 5], default=5)
    p.add_argument("--init-mode", default="transfer_avg")
    p.add_argument("--pretrained-weights", type=Path, default=None)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--splits-dir", type=Path, default=ROOT / "splits" / "official")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--accum-steps", type=int, default=2)
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)

    norm_im = args.arch == "deeplabv3plus"
    ds_train = WeedsGaloreSemanticDataset(args.splits_dir / "train.txt", args.data_root, args.channels, 608, norm_im)
    ds_val = WeedsGaloreSemanticDataset(args.splits_dir / "val.txt", args.data_root, args.channels, 608, norm_im)

    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(ds_val, batch_size=args.batch_size, shuffle=False)

    if args.arch == "yolo26s-sem":
        model = build_yolo26s_sem(args.channels, 3, args.init_mode, args.pretrained_weights).to(device)
        criterion = UltralyticsSemanticLoss(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    elif args.arch == "deeplabv3plus":
        model = construct_deeplabv3plus(args.channels, 3, pretrained=True).to(device)
        criterion = CEDiceLoss(3).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    else:
        model = build_segformer_ms5(3, pretrained=True).to(device)
        criterion = CEDiceLoss(3).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=6e-5, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=args.epochs, power=0.9)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_miou, best_ep, no_imp = -1.0, -1, 0

    for ep in range(args.epochs):
        model.train()
        optimizer.zero_grad()
        tr_loss, n_b = 0.0, 0
        for batch in train_loader:
            imgs, masks = batch["image"].to(device), batch["mask"].to(device)
            if args.arch == "segformer-b0":
                logits = F.interpolate(model(pixel_values=imgs).logits, size=masks.shape[1:], mode="bilinear", align_corners=False)
                loss = criterion(logits, masks)
            elif args.arch == "deeplabv3plus":
                loss = criterion(model(imgs), masks)
            else:
                loss, _ = criterion(model(imgs), {"semantic_mask": masks})
            (loss / float(args.accum_steps)).backward()
            n_b += 1
            tr_loss += float(loss.item())
            if (n_b % args.accum_steps == 0) or (n_b == len(train_loader)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                optimizer.step()
                optimizer.zero_grad()
        scheduler.step()

        model.eval()
        cm = np.zeros((3, 3), dtype=np.int64)
        with torch.no_grad():
            for vb in val_loader:
                vi, vm = vb["image"].to(device), vb["mask"].numpy()
                out = model(pixel_values=vi).logits if args.arch == "segformer-b0" else model(vi)
                if isinstance(out, (tuple, list)):
                    out = out[0]
                if out.shape[2:] != (608, 608):
                    out = F.interpolate(out, size=(608, 608), mode="bilinear", align_corners=False)
                vp = out.argmax(dim=1).cpu().numpy()
                for b in range(vi.size(0)):
                    h, w = int(vb["h"][b]), int(vb["w"][b])
                    cm += compute_confusion_matrix(vp[b, :h, :w], vm[b, :h, :w])

        v_miou = compute_metrics_from_cm(cm)["pooled_target_miou"]
        if v_miou > best_miou:
            best_miou, best_ep, no_imp = v_miou, ep, 0
            torch.save({"epoch": ep, "model_state_dict": model.state_dict(), "best_miou": best_miou, "arch": args.arch, "channels": args.channels}, args.output_dir / "best.pt")
        else:
            no_imp += 1
        print(f"Epoch {ep:02d} | loss={tr_loss/n_b:.4f} | val_miou={v_miou:.4f} | best={best_miou:.4f} (ep {best_ep})")
        if no_imp >= args.patience:
            break

    (args.output_dir / "train_summary.json").write_text(json.dumps({"arch": args.arch, "channels": args.channels, "seed": args.seed, "best_epoch": best_ep, "best_val_miou": best_miou}, indent=2))


if __name__ == "__main__":
    main()
