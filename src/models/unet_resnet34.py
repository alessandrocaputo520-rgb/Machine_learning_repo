"""U-Net architecture with pretrained ResNet-34 encoder for Automatic Image Colorization.

Follows Section 3.1 and Section 4 of Project 2.17:
- Input: normalized lightness tensor L_norm of shape (B, 1, H, W) in [-1, 1]
- Input adaptation: learnable 1x1 Conv(1 -> 3) or 3-channel replication
- Encoder: pretrained ResNet-34 stem + stages 1..4 producing multi-scale skips
- Bottleneck: 2 consecutive 3x3 Conv + BatchNorm + LeakyReLU(0.2) at H/32
- Symmetric Decoder: 5 upsampling blocks with skip concatenation
- Output Head:
  * "regression": 1x1 Conv -> 2 channels + Tanh() for (a, b) in [-1, 1]
  * "classification": 1x1 Conv -> Q logits for quantized ab color bins
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Literal, Tuple

import torch
import torch.nn as nn
from torchvision.models import ResNet34_Weights, resnet34

HeadType = Literal["regression", "classification"]
InputAdaptationType = Literal["conv1x1", "repeat"]
UpsampleMode = Literal["bilinear", "transpose"]


def _make_activation(name: str, negative_slope: float = 0.2) -> nn.Module:
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "leaky_relu":
        return nn.LeakyReLU(negative_slope=negative_slope, inplace=True)
    raise ValueError(f"Unsupported activation {name!r}. Expected 'relu' or 'leaky_relu'.")


def _make_upsample(channels: int, mode: UpsampleMode) -> nn.Module:
    if mode == "bilinear":
        return nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
    if mode == "transpose":
        return nn.ConvTranspose2d(channels, channels, kernel_size=2, stride=2)
    raise ValueError(f"Unsupported upsample_mode {mode!r}. Expected 'bilinear' or 'transpose'.")


class ConvBlock(nn.Module):
    """Two consecutive 3x3 Conv -> BatchNorm -> Activation layers."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        activation: str = "relu",
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            _make_activation(activation, negative_slope=negative_slope),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            _make_activation(activation, negative_slope=negative_slope),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DecoderBlock(nn.Module):
    """Upsample x2, concatenate with encoder skip connection, and refine with ConvBlock."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        upsample_mode: UpsampleMode = "bilinear",
    ) -> None:
        super().__init__()
        self.upsample = _make_upsample(in_channels, upsample_mode)
        self.conv = ConvBlock(in_channels + skip_channels, out_channels, activation="relu")

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x_up = self.upsample(x)
        x_cat = torch.cat([x_up, skip], dim=1)
        return self.conv(x_cat)


class UNetResNet34(nn.Module):
    """Fully-convolutional U-Net with a pretrained ResNet-34 encoder."""

    def __init__(
        self,
        head_type: HeadType = "regression",
        num_classes: int = 313,
        pretrained: bool = True,
        input_adaptation: InputAdaptationType = "conv1x1",
        upsample_mode: UpsampleMode = "bilinear",
        final_decoder_channels: int = 32,
    ) -> None:
        super().__init__()

        if head_type not in {"regression", "classification"}:
            raise ValueError(
                f"Unsupported head_type {head_type!r}. Expected 'regression' or 'classification'."
            )
        if input_adaptation not in {"conv1x1", "repeat"}:
            raise ValueError(
                f"Unsupported input_adaptation {input_adaptation!r}. Expected 'conv1x1' or 'repeat'."
            )
        if upsample_mode not in {"bilinear", "transpose"}:
            raise ValueError(
                f"Unsupported upsample_mode {upsample_mode!r}. Expected 'bilinear' or 'transpose'."
            )
        if head_type == "classification" and num_classes <= 0:
            raise ValueError(f"num_classes must be > 0, got {num_classes}.")
        if final_decoder_channels <= 0:
            raise ValueError(
                f"final_decoder_channels must be > 0, got {final_decoder_channels}."
            )

        self.head_type = head_type
        self.num_classes = num_classes
        self.pretrained = pretrained
        self.input_adaptation = input_adaptation
        self.upsample_mode = upsample_mode
        self.final_decoder_channels = final_decoder_channels

        # 1) Input adaptation (1 -> 3 channels)
        self.input_adapter: nn.Module | None = (
            nn.Conv2d(1, 3, kernel_size=1) if input_adaptation == "conv1x1" else None
        )

        # 2) Pretrained ResNet-34 encoder (stem + stages 1..4, excluding avgpool/fc)
        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet34(weights=weights)

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.encoder_stage1 = nn.Sequential(backbone.maxpool, backbone.layer1)
        self.encoder_stage2 = backbone.layer2
        self.encoder_stage3 = backbone.layer3
        self.encoder_stage4 = backbone.layer4

        # 3) Bottleneck at H/32 (512 channels)
        self.bottleneck = ConvBlock(
            512,
            512,
            activation="leaky_relu",
            negative_slope=0.2,
        )

        # 4) Symmetric Decoder Blocks 1..4 with skip connections
        self.decoder1 = DecoderBlock(512, 256, 256, upsample_mode=upsample_mode)
        self.decoder2 = DecoderBlock(256, 128, 128, upsample_mode=upsample_mode)
        self.decoder3 = DecoderBlock(128, 64, 64, upsample_mode=upsample_mode)
        self.decoder4 = DecoderBlock(64, 64, 64, upsample_mode=upsample_mode)

        # 5) Decoder Block 5: upsample H/2 -> H and refine before head
        self.decoder5 = nn.Sequential(
            _make_upsample(64, upsample_mode),
            nn.Conv2d(64, final_decoder_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        # 6) Task-specific Output Head
        if head_type == "regression":
            self.head: nn.Module = nn.Sequential(
                nn.Conv2d(final_decoder_channels, 2, kernel_size=1),
                nn.Tanh(),
            )
        else:
            self.head = nn.Conv2d(final_decoder_channels, num_classes, kernel_size=1)

    def _adapt_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(
                f"Expected input tensor of shape (B, 1, H, W), got {tuple(x.shape)}."
            )
        h, w = x.shape[2], x.shape[3]
        if h % 32 != 0 or w % 32 != 0:
            raise ValueError(
                f"Input height and width must be divisible by 32 for 5 downsampling stages, got ({h}, {w})."
            )
        if self.input_adapter is not None:
            return self.input_adapter(x)
        return x.repeat(1, 3, 1, 1)

    def forward_with_intermediates(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Run forward pass and return both the final prediction and intermediate maps."""
        x_rgb = self._adapt_input(x)
        skip1 = self.stem(x_rgb)               # (B, 64, H/2, W/2)
        skip2 = self.encoder_stage1(skip1)     # (B, 64, H/4, W/4)
        skip3 = self.encoder_stage2(skip2)     # (B, 128, H/8, W/8)
        skip4 = self.encoder_stage3(skip3)     # (B, 256, H/16, W/16)
        enc4 = self.encoder_stage4(skip4)      # (B, 512, H/32, W/32)

        bottleneck = self.bottleneck(enc4)     # (B, 512, H/32, W/32)

        dec1 = self.decoder1(bottleneck, skip4)  # (B, 256, H/16, W/16)
        dec2 = self.decoder2(dec1, skip3)        # (B, 128, H/8, W/8)
        dec3 = self.decoder3(dec2, skip2)        # (B, 64, H/4, W/4)
        dec4 = self.decoder4(dec3, skip1)        # (B, 64, H/2, W/2)
        dec5 = self.decoder5(dec4)               # (B, final_ch, H, W)

        output = self.head(dec5)

        intermediates: Dict[str, torch.Tensor] = {
            "adapted_input": x_rgb,
            "skip1": skip1,
            "skip2": skip2,
            "skip3": skip3,
            "skip4": skip4,
            "encoder_stage4": enc4,
            "bottleneck": bottleneck,
            "decoder1": dec1,
            "decoder2": dec2,
            "decoder3": dec3,
            "decoder4": dec4,
            "decoder5": dec5,
        }
        return output, intermediates

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.forward_with_intermediates(x)
        return output

    def encoder_modules(self) -> Tuple[nn.Module, ...]:
        """Return pretrained ResNet-34 encoder modules (stem + stages 1..4)."""
        return (
            self.stem,
            self.encoder_stage1,
            self.encoder_stage2,
            self.encoder_stage3,
            self.encoder_stage4,
        )

    def decoder_modules(self) -> Tuple[nn.Module, ...]:
        """Return trainable non-backbone modules (adapter, bottleneck, decoder, head)."""
        modules: List[nn.Module] = []
        if self.input_adapter is not None:
            modules.append(self.input_adapter)
        modules.extend(
            [
                self.bottleneck,
                self.decoder1,
                self.decoder2,
                self.decoder3,
                self.decoder4,
                self.decoder5,
                self.head,
            ]
        )
        return tuple(modules)

    def encoder_parameters(self) -> Iterator[nn.Parameter]:
        """Yield parameters belonging to the pretrained ResNet-34 encoder."""
        for module in self.encoder_modules():
            yield from module.parameters()

    def decoder_parameters(self) -> Iterator[nn.Parameter]:
        """Yield parameters belonging to adapter, bottleneck, decoder, and output head."""
        for module in self.decoder_modules():
            yield from module.parameters()

    def get_param_groups(
        self,
        encoder_lr: float,
        decoder_lr: float,
    ) -> List[Dict[str, object]]:
        """Build differentiated AdamW parameter groups for encoder and decoder."""
        return [
            {"params": list(self.encoder_parameters()), "lr": encoder_lr, "name": "encoder"},
            {"params": list(self.decoder_parameters()), "lr": decoder_lr, "name": "decoder"},
        ]
