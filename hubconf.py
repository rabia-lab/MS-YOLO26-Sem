"""PyTorch Hub entrypoints for MS-YOLO26-Sem."""

from pathlib import Path
from typing import Optional
import zipfile
import torch

from src.models import build_yolo26s_sem, construct_deeplabv3plus, build_segformer_ms5

dependencies = ["torch", "torchvision", "ultralytics", "transformers"]

HF_ARCHIVE_URL = (
    "https://huggingface.co/MohamedAbdallah/MS-Yolo26-Sem/resolve/main/"
    "MS_YOLO26_Sem_Drive_Checkpoints_Package.zip"
)


def _resolve_checkpoint(condition: str, seed: int, checkpoint_path: Optional[str]) -> Path:
    if checkpoint_path is not None:
        p = Path(checkpoint_path)
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {p}")
        return p

    cache_dir = Path(torch.hub.get_dir()) / "ms_yolo26_sem_checkpoints"
    ckpt_rel = f"official_benchmark_checkpoints/{condition}_seed{seed}_best.pt"
    ckpt_file = cache_dir / ckpt_rel
    if not ckpt_file.is_file():
        cache_dir.mkdir(parents=True, exist_ok=True)
        zip_path = cache_dir / "MS_YOLO26_Sem_Drive_Checkpoints_Package.zip"
        if not zip_path.is_file():
            torch.hub.download_url_to_file(HF_ARCHIVE_URL, str(zip_path), progress=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extract(ckpt_rel, path=cache_dir)
    return ckpt_file


def _load_state(model: torch.nn.Module, ckpt_path: Path) -> torch.nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt))
    return model


def yolo26s_sem_ms5(
    pretrained: bool = False,
    seed: int = 0,
    checkpoint_path: Optional[str] = None,
    init_mode: str = "transfer_avg",
):
    """5-channel [R, G, B, RE, NIR] YOLO26s-Sem semantic segmentation model (3 classes)."""
    model = build_yolo26s_sem(channels=5, num_classes=3, init_mode=init_mode)
    if pretrained or checkpoint_path is not None:
        _load_state(model, _resolve_checkpoint("Official-MS5-Sem", seed, checkpoint_path))
    return model


def yolo26s_sem_rgb(
    pretrained: bool = False,
    seed: int = 0,
    checkpoint_path: Optional[str] = None,
):
    """3-channel RGB YOLO26s-Sem semantic segmentation model (3 classes)."""
    model = build_yolo26s_sem(channels=3, num_classes=3)
    if pretrained or checkpoint_path is not None:
        _load_state(model, _resolve_checkpoint("Official-RGB-Sem", seed, checkpoint_path))
    return model


def deeplabv3plus_ms5(
    pretrained: bool = False,
    seed: int = 0,
    checkpoint_path: Optional[str] = None,
):
    """5-channel [R, G, B, RE, NIR] DeepLabV3+ (ResNet-50) semantic segmentation model (3 classes)."""
    load_imagenet = not (pretrained or checkpoint_path is not None)
    model = construct_deeplabv3plus(in_channels=5, num_classes=3, pretrained=load_imagenet)
    if pretrained or checkpoint_path is not None:
        _load_state(model, _resolve_checkpoint("Official-MS5-DeepLab", seed, checkpoint_path))
    return model


def segformer_b0_ms5(
    pretrained: bool = False,
    seed: int = 0,
    checkpoint_path: Optional[str] = None,
):
    """5-channel [R, G, B, RE, NIR] SegFormer-B0 semantic segmentation model (3 classes)."""
    load_hf = not (pretrained or checkpoint_path is not None)
    model = build_segformer_ms5(num_classes=3, pretrained=load_hf)
    if pretrained or checkpoint_path is not None:
        _load_state(model, _resolve_checkpoint("Official-MS5-SegFormer", seed, checkpoint_path))
    return model
