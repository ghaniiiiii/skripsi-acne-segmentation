import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class PyramidPoolingModule(nn.Module):
    def __init__(self, in_channels, out_channels=512):
        super().__init__()

        self.stages = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(s),
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    bias=False
                ),
                nn.GroupNorm(32, out_channels),
                nn.ReLU(inplace=True)
            )
            for s in [1, 2, 3, 6]
        ])

    def forward(self, x):
        h, w = x.shape[2:]
        pyramids = [x]

        for stage in self.stages:
            out = stage(x)
            out = F.interpolate(
                out,
                size=(h, w),
                mode='bilinear',
                align_corners=False
            )
            pyramids.append(out)

        return torch.cat(pyramids, dim=1)


class PSPNetHead(nn.Module):
    def __init__(self, in_channels, num_classes, ppm_out_ch=512):
        super().__init__()
        self.ppm = PyramidPoolingModule(in_channels, ppm_out_ch)
        total_ch = in_channels + 4 * ppm_out_ch

        self.final = nn.Sequential(
            nn.Conv2d(total_ch, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(512, num_classes, 1)
        )

    def forward(self, x, input_size=None):
        x = self.ppm(x)
        x = self.final(x)
        if input_size is not None:
            x = F.interpolate(x, size=input_size, mode="bilinear", align_corners=False)
        return x


class PSPNet(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.backbone = timm.create_model(
            "seresnet50",
            pretrained=False,
            features_only=True,
            out_indices=(4,)
        )

        in_ch = self.backbone.feature_info[-1]["num_chs"]
        self.head = PSPNetHead(in_ch, num_classes)

    def forward(self, x):
        input_size = (x.shape[2], x.shape[3])
        feats = self.backbone(x)
        x = feats[0]
        x = self.head(x, input_size)
        return x