#!/usr/bin/env python3
"""Verify WeedsGalore dataset integrity, band ordering, and official split uniqueness."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import BAND_ORDER_5CH, SEMANTIC_CLASSES, WeedsGaloreSemanticDataset


def main():
    p = argparse.ArgumentParser(description="Verify WeedsGalore dataset and official splits.")
    p.add_argument("--data-root", type=Path, required=True, help="Path to weedsgalore-dataset directory")
    p.add_argument("--splits-dir", type=Path, default=ROOT / "splits" / "official")
    args = p.parse_args()

    seen = {}
    for sp in ("train", "val", "test"):
        man = args.splits_dir / f"{sp}.txt"
        ds = WeedsGaloreSemanticDataset(man, args.data_root, channels=5, imgsz=608, normalize_imagenet=False)
        for item in ds:
            sid = item["scene_id"]
            if sid in seen:
                raise AssertionError(f"Duplicate scene_id {sid} across {seen[sid]} and {sp}")
            seen[sid] = sp
        print(f"[OK] {sp:5s}: {len(ds)} scenes | bands={BAND_ORDER_5CH} | classes={SEMANTIC_CLASSES}")
    print(f"[OK] Total unique scenes verified: {len(seen)}")


if __name__ == "__main__":
    main()
