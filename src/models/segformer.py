"""Five-channel SegFormer-B0 (nvidia/mit-b0) constructor."""

import torch
import torch.nn as nn
from transformers import SegformerForSemanticSegmentation, SegformerConfig


def build_segformer_ms5(num_classes: int = 3, pretrained: bool = True) -> nn.Module:
    config = SegformerConfig.from_pretrained("nvidia/mit-b0", num_labels=num_classes) if pretrained else SegformerConfig(num_labels=num_classes)
    if pretrained:
        model = SegformerForSemanticSegmentation.from_pretrained("nvidia/mit-b0", config=config, ignore_mismatched_sizes=True)
    else:
        model = SegformerForSemanticSegmentation(config)

    orig_conv = model.segformer.stages[0].patch_embeddings.proj
    out_c, _, kH, kW = orig_conv.weight.shape
    new_conv = nn.Conv2d(
        5, out_c, kernel_size=(kH, kW), stride=orig_conv.stride,
        padding=orig_conv.padding, bias=orig_conv.bias is not None,
    )
    with torch.no_grad():
        rgb_w = orig_conv.weight.data
        mean_w = rgb_w.mean(dim=1, keepdim=True)
        new_conv.weight.copy_(torch.cat([rgb_w, mean_w, mean_w], dim=1))
        if orig_conv.bias is not None:
            new_conv.bias.copy_(orig_conv.bias)
    model.segformer.stages[0].patch_embeddings.proj = new_conv
    return model
