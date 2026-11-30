"""
WeedsGalore Multispectral Semantic Segmentation Dataset.

Conventions (verified against the submitted implementation):
- Band order (5-channel): [R, G, B, RE, NIR]
- Band order (3-channel): [R, G, B]
- Semantic labels: 0 = Background, 1 = Crop, 2 = Weed (any label > 1 mapped to 2)
"""

from pathlib import Path
from typing import List, Dict, Any
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

BAND_ORDER_5CH: List[str] = ["R", "G", "B", "RE", "NIR"]
BAND_ORDER_3CH: List[str] = ["R", "G", "B"]
SEMANTIC_CLASSES: Dict[int, str] = {0: "Background", 1: "Crop", 2: "Weed"}


class WeedsGaloreSemanticDataset(Dataset):
    """Loads 3-band or 5-band WeedsGalore PNG tiles and 3-class semantic masks."""

    def __init__(
        self,
        manifest_path: Path,
        data_root: Path,
        channels: int = 5,
        imgsz: int = 608,
        normalize_imagenet: bool = False,
    ):
        if channels not in (3, 5):
            raise ValueError(f"Unsupported channel count {channels}; expected 3 or 5.")
        self.manifest_path = Path(manifest_path)
        self.data_root = Path(data_root)
        self.channels = channels
        self.bands = BAND_ORDER_3CH if channels == 3 else BAND_ORDER_5CH
        self.imgsz = imgsz
        self.normalize_imagenet = normalize_imagenet
        self.scenes = [l.strip() for l in self.manifest_path.read_text().splitlines() if l.strip()]

        mean_all = np.array([0.485, 0.456, 0.406, 0.449, 0.449], dtype=np.float32)[:channels]
        std_all = np.array([0.229, 0.224, 0.225, 0.226, 0.226], dtype=np.float32)[:channels]

        self.items = []
        for sid in self.scenes:
            date_dir = sid.split("_")[0]
            frames = []
            for b in self.bands:
                band_path = self.data_root / date_dir / "images" / f"{sid}_{b}.png"
                if not band_path.exists():
                    raise FileNotFoundError(f"Missing spectral band file: {band_path}")
                arr_u16 = np.array(Image.open(band_path))
                frames.append((arr_u16 >> 8).astype(np.uint8) if arr_u16.dtype == np.uint16 else arr_u16.astype(np.uint8))

            img = np.stack(frames, axis=-1).astype(np.float32) / 255.0
            h, w = img.shape[:2]
            if self.normalize_imagenet:
                img = (img - mean_all) / std_all

            mask_path = self.data_root / date_dir / "semantics" / f"{sid}.png"
            if not mask_path.exists():
                raise FileNotFoundError(f"Missing semantic mask: {mask_path}")
            mask = np.array(Image.open(mask_path), dtype=np.int64)
            mask[mask > 1] = 2

            pad_h, pad_w = max(0, imgsz - h), max(0, imgsz - w)
            if pad_h > 0 or pad_w > 0:
                img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant", constant_values=0.0)
                mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)

            self.items.append((
                sid,
                torch.from_numpy(img).permute(2, 0, 1).float(),
                torch.from_numpy(mask).long(),
                h,
                w,
            ))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sid, img, mask, h, w = self.items[idx]
        return {"scene_id": sid, "image": img, "mask": mask, "h": h, "w": w}
