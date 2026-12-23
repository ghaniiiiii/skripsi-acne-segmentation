import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """
    Dua convolution 3x3 dengan BatchNorm dan ReLU.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class UpSample(nn.Module):
    """
    Upsampling menggunakan interpolasi bilinear
    dan convolution 1x1 untuk menyesuaikan jumlah channel.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.projection = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1
        )

    def forward(self, x, target_size):
        x = F.interpolate(
            x,
            size=target_size,
            mode="bilinear",
            align_corners=False
        )
        return self.projection(x)


class UNetPlusPlus(nn.Module):
    """
    Implementasi UNet++ untuk segmentasi multiclass.

    Input  : [B, 3, H, W]
    Output : [B, num_classes, H, W]

    UNet++ menggunakan dense nested skip connections:
    X(i,j) menerima fitur dari:
    - X(i,0), ..., X(i,j-1)
    - hasil upsampling X(i+1,j-1)
    """

    def __init__(
        self,
        in_channels=3,
        num_classes=5,
        base_channels=32
    ):
        super().__init__()

        c0 = base_channels
        c1 = base_channels * 2
        c2 = base_channels * 4
        c3 = base_channels * 8
        c4 = base_channels * 16

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # =========================
        # ENCODER: X(i,0)
        # =========================
        self.conv0_0 = ConvBlock(in_channels, c0)
        self.conv1_0 = ConvBlock(c0, c1)
        self.conv2_0 = ConvBlock(c1, c2)
        self.conv3_0 = ConvBlock(c2, c3)
        self.conv4_0 = ConvBlock(c3, c4)

        # =========================
        # UPSAMPLING LAYERS
        # =========================
        self.up3_1 = UpSample(c4, c3)

        self.up2_1 = UpSample(c3, c2)
        self.up2_2 = UpSample(c3, c2)

        self.up1_1 = UpSample(c2, c1)
        self.up1_2 = UpSample(c2, c1)
        self.up1_3 = UpSample(c2, c1)

        self.up0_1 = UpSample(c1, c0)
        self.up0_2 = UpSample(c1, c0)
        self.up0_3 = UpSample(c1, c0)
        self.up0_4 = UpSample(c1, c0)

        # =========================
        # NESTED DECODER
        # =========================

        # X(3,1)
        self.conv3_1 = ConvBlock(
            c3 + c3,
            c3
        )

        # X(2,1), X(2,2)
        self.conv2_1 = ConvBlock(
            c2 + c2,
            c2
        )

        self.conv2_2 = ConvBlock(
            c2 + c2 + c2,
            c2
        )

        # X(1,1), X(1,2), X(1,3)
        self.conv1_1 = ConvBlock(
            c1 + c1,
            c1
        )

        self.conv1_2 = ConvBlock(
            c1 + c1 + c1,
            c1
        )

        self.conv1_3 = ConvBlock(
            c1 + c1 + c1 + c1,
            c1
        )

        # X(0,1), X(0,2), X(0,3), X(0,4)
        self.conv0_1 = ConvBlock(
            c0 + c0,
            c0
        )

        self.conv0_2 = ConvBlock(
            c0 + c0 + c0,
            c0
        )

        self.conv0_3 = ConvBlock(
            c0 + c0 + c0 + c0,
            c0
        )

        self.conv0_4 = ConvBlock(
            c0 + c0 + c0 + c0 + c0,
            c0
        )

        # Output logits untuk 5 kelas
        self.final = nn.Conv2d(
            c0,
            num_classes,
            kernel_size=1
        )

    def forward(self, x):

        # =========================
        # ENCODER
        # =========================
        x0_0 = self.conv0_0(x)

        x1_0 = self.conv1_0(
            self.pool(x0_0)
        )

        x2_0 = self.conv2_0(
            self.pool(x1_0)
        )

        x3_0 = self.conv3_0(
            self.pool(x2_0)
        )

        x4_0 = self.conv4_0(
            self.pool(x3_0)
        )

        # =========================
        # NESTED DECODER LEVEL 3
        # =========================
        x3_1 = self.conv3_1(
            torch.cat(
                [
                    x3_0,
                    self.up3_1(
                        x4_0,
                        target_size=x3_0.shape[-2:]
                    )
                ],
                dim=1
            )
        )

        # =========================
        # NESTED DECODER LEVEL 2
        # =========================
        x2_1 = self.conv2_1(
            torch.cat(
                [
                    x2_0,
                    self.up2_1(
                        x3_0,
                        target_size=x2_0.shape[-2:]
                    )
                ],
                dim=1
            )
        )

        x2_2 = self.conv2_2(
            torch.cat(
                [
                    x2_0,
                    x2_1,
                    self.up2_2(
                        x3_1,
                        target_size=x2_0.shape[-2:]
                    )
                ],
                dim=1
            )
        )

        # =========================
        # NESTED DECODER LEVEL 1
        # =========================
        x1_1 = self.conv1_1(
            torch.cat(
                [
                    x1_0,
                    self.up1_1(
                        x2_0,
                        target_size=x1_0.shape[-2:]
                    )
                ],
                dim=1
            )
        )

        x1_2 = self.conv1_2(
            torch.cat(
                [
                    x1_0,
                    x1_1,
                    self.up1_2(
                        x2_1,
                        target_size=x1_0.shape[-2:]
                    )
                ],
                dim=1
            )
        )

        x1_3 = self.conv1_3(
            torch.cat(
                [
                    x1_0,
                    x1_1,
                    x1_2,
                    self.up1_3(
                        x2_2,
                        target_size=x1_0.shape[-2:]
                    )
                ],
                dim=1
            )
        )

        # =========================
        # NESTED DECODER LEVEL 0
        # =========================
        x0_1 = self.conv0_1(
            torch.cat(
                [
                    x0_0,
                    self.up0_1(
                        x1_0,
                        target_size=x0_0.shape[-2:]
                    )
                ],
                dim=1
            )
        )

        x0_2 = self.conv0_2(
            torch.cat(
                [
                    x0_0,
                    x0_1,
                    self.up0_2(
                        x1_1,
                        target_size=x0_0.shape[-2:]
                    )
                ],
                dim=1
            )
        )

        x0_3 = self.conv0_3(
            torch.cat(
                [
                    x0_0,
                    x0_1,
                    x0_2,
                    self.up0_3(
                        x1_2,
                        target_size=x0_0.shape[-2:]
                    )
                ],
                dim=1
            )
        )

        x0_4 = self.conv0_4(
            torch.cat(
                [
                    x0_0,
                    x0_1,
                    x0_2,
                    x0_3,
                    self.up0_4(
                        x1_3,
                        target_size=x0_0.shape[-2:]
                    )
                ],
                dim=1
            )
        )

        # Output berupa logits, tanpa softmax
        output = self.final(x0_4)

        return output