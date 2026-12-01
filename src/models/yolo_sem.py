"""Five-channel and RGB YOLO26s-Sem model constructor."""

from pathlib import Path
from typing import Optional
from ultralytics import YOLO
from ultralytics.nn.tasks import SemanticSegmentationModel
from ultralytics.cfg import get_cfg
from ultralytics.utils import DEFAULT_CFG_DICT
from .spectral_init import adapt_stem_weights


def build_yolo26s_sem(
    channels: int = 5,
    num_classes: int = 3,
    init_mode: str = "transfer_avg",
    pretrained_weights: Optional[Path] = None,
) -> SemanticSegmentationModel:
    """Constructs YOLO26s-Sem for 3-channel RGB or 5-channel [R, G, B, RE, NIR] input."""
    if pretrained_weights is not None:
        pretrained_weights = Path(pretrained_weights)
        if not pretrained_weights.is_file():
            raise FileNotFoundError(f"Pretrained checkpoint is not a file: {pretrained_weights}")

    model = SemanticSegmentationModel(cfg="yolo26s-sem.yaml", ch=channels, nc=num_classes, verbose=False)
    if pretrained_weights is not None:
        pretrained_model = YOLO(str(pretrained_weights)).model
        base_stem = pretrained_model.model[0].conv
        model.load(pretrained_model)
        if channels != 3:
            model.model[0].conv = adapt_stem_weights(base_stem, target_channels=channels, init_mode=init_mode)

    cfg = get_cfg(DEFAULT_CFG_DICT)
    cfg.data = "weedsgalore"
    model.args = cfg
    return model
