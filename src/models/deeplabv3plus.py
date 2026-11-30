"""Five-channel DeepLabV3+ (ResNet-50, output stride 16, ASPP) constructor."""

from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models import ResNet50_Weights


class ASPPConv(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, dilation: int):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class ASPPPooling(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        for mod in self:
            x = mod(x)
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class ASPP(nn.Module):
    def __init__(self, in_channels: int, atrous_rates: List[int], out_channels: int = 256):
        super().__init__()
        modules = [
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
        ]
        for rate in atrous_rates:
            modules.append(ASPPConv(in_channels, out_channels, rate))
        modules.append(ASPPPooling(in_channels, out_channels))
        self.convs = nn.ModuleList(modules)
        self.project = nn.Sequential(
            nn.Conv2d(len(self.convs) * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = [conv(x) for conv in self.convs]
        return self.project(torch.cat(res, dim=1))


class DeepLabv3Plus(nn.Module):
    """DeepLabv3+ with ResNet-50 backbone (output stride 16) and 5-channel stem adaptation."""

    def __init__(
        self,
        in_channels: int = 5,
        num_classes: int = 3,
        pretrained: bool = True,
        replace_stride_with_dilation: Tuple[bool, bool, bool] = (False, False, True),
    ):
        super().__init__()
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        resnet = models.resnet50(weights=weights, replace_stride_with_dilation=replace_stride_with_dilation)
        self.conv1, self.bn1, self.relu, self.maxpool = resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4

        if in_channels == 5:
            old_conv = self.conv1
            new_conv = nn.Conv2d(5, 64, kernel_size=7, stride=2, padding=3, bias=False)
            with torch.no_grad():
                new_conv.weight.data[:, :3] = old_conv.weight.data
                mean_w = old_conv.weight.data.mean(dim=1, keepdim=True)
                new_conv.weight.data[:, 3:4] = mean_w
                new_conv.weight.data[:, 4:5] = mean_w
            self.conv1 = new_conv

        self.aspp = ASPP(2048, [6, 12, 18], out_channels=256)
        self.low_level_proj = nn.Sequential(
            nn.Conv2d(256, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Conv2d(256 + 48, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(256, num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        low_level = self.layer1(x)
        high_level = self.layer4(self.layer3(self.layer2(low_level)))
        aspp_up = F.interpolate(self.aspp(high_level), size=low_level.shape[-2:], mode="bilinear", align_corners=False)
        concat = torch.cat([aspp_up, self.low_level_proj(low_level)], dim=1)
        return F.interpolate(self.classifier(concat), size=input_size, mode="bilinear", align_corners=False)


def construct_deeplabv3plus(in_channels: int = 5, num_classes: int = 3, pretrained: bool = True) -> DeepLabv3Plus:
    return DeepLabv3Plus(in_channels=in_channels, num_classes=num_classes, pretrained=pretrained)
