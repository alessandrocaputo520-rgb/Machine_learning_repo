"""Unit tests for the U-Net with ResNet-34 encoder architecture."""

import pytest
import torch
import torch.nn as nn

from src.models.unet_resnet34 import UNetResNet34


@pytest.mark.parametrize("image_size", [128, 256])
def test_unet_intermediate_and_regression_output_shapes(image_size: int):
    batch_size = 2
    model = UNetResNet34(
        head_type="regression",
        pretrained=False,
        input_adaptation="conv1x1",
        upsample_mode="bilinear",
        final_decoder_channels=32,
    )
    x = torch.randn(batch_size, 1, image_size, image_size)

    output, intermediates = model.forward_with_intermediates(x)

    assert intermediates["adapted_input"].shape == (batch_size, 3, image_size, image_size)
    assert intermediates["skip1"].shape == (batch_size, 64, image_size // 2, image_size // 2)
    assert intermediates["skip2"].shape == (batch_size, 64, image_size // 4, image_size // 4)
    assert intermediates["skip3"].shape == (batch_size, 128, image_size // 8, image_size // 8)
    assert intermediates["skip4"].shape == (batch_size, 256, image_size // 16, image_size // 16)
    assert intermediates["encoder_stage4"].shape == (batch_size, 512, image_size // 32, image_size // 32)
    assert intermediates["bottleneck"].shape == (batch_size, 512, image_size // 32, image_size // 32)
    assert intermediates["decoder1"].shape == (batch_size, 256, image_size // 16, image_size // 16)
    assert intermediates["decoder2"].shape == (batch_size, 128, image_size // 8, image_size // 8)
    assert intermediates["decoder3"].shape == (batch_size, 64, image_size // 4, image_size // 4)
    assert intermediates["decoder4"].shape == (batch_size, 64, image_size // 2, image_size // 2)
    assert intermediates["decoder5"].shape == (batch_size, 32, image_size, image_size)

    assert output.shape == (batch_size, 2, image_size, image_size)
    assert torch.all(output >= -1.0) and torch.all(output <= 1.0)


@pytest.mark.parametrize("image_size", [128, 256])
def test_unet_classification_head_shapes_and_unbounded_logits(image_size: int):
    num_classes = 313
    model = UNetResNet34(
        head_type="classification",
        num_classes=num_classes,
        pretrained=False,
        final_decoder_channels=64,
    )
    assert isinstance(model.head, nn.Conv2d)

    x = torch.randn(2, 1, image_size, image_size) * 5.0
    logits = model(x)
    assert logits.shape == (2, num_classes, image_size, image_size)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("input_adaptation", ["conv1x1", "repeat"])
@pytest.mark.parametrize("upsample_mode", ["bilinear", "transpose"])
def test_unet_configurable_adaptation_and_upsampling(
    input_adaptation: str, upsample_mode: str
):
    model = UNetResNet34(
        head_type="regression",
        pretrained=False,
        input_adaptation=input_adaptation,
        upsample_mode=upsample_mode,
    )
    if input_adaptation == "repeat":
        assert model.input_adapter is None
    else:
        assert isinstance(model.input_adapter, nn.Conv2d)

    x = torch.randn(2, 1, 128, 128)
    out = model(x)
    assert out.shape == (2, 2, 128, 128)


def test_differentiated_optimizer_param_groups_cover_all_params():
    model = UNetResNet34(head_type="regression", pretrained=False)
    groups = model.get_param_groups(encoder_lr=5e-5, decoder_lr=2e-4)

    assert len(groups) == 2
    assert groups[0]["name"] == "encoder" and groups[0]["lr"] == 5e-5
    assert groups[1]["name"] == "decoder" and groups[1]["lr"] == 2e-4

    enc_ids = {id(p) for p in groups[0]["params"]}
    dec_ids = {id(p) for p in groups[1]["params"]}
    all_ids = {id(p) for p in model.parameters()}

    assert enc_ids.isdisjoint(dec_ids)
    assert enc_ids | dec_ids == all_ids


def test_phase1_to_phase2_weight_transfer_and_gradient_flow():
    phase1_model = UNetResNet34(head_type="regression", pretrained=False)
    x_128 = torch.randn(2, 1, 128, 128)
    out_128 = phase1_model(x_128)
    assert out_128.shape == (2, 2, 128, 128)

    phase2_model = UNetResNet34(head_type="regression", pretrained=False)
    phase2_model.load_state_dict(phase1_model.state_dict())

    x_256 = torch.randn(2, 1, 256, 256)
    out_256 = phase2_model(x_256)
    assert out_256.shape == (2, 2, 256, 256)

    loss = out_256.pow(2).mean()
    loss.backward()

    assert phase2_model.input_adapter is not None
    assert phase2_model.input_adapter.weight.grad is not None
    assert phase2_model.stem[0].weight.grad is not None
    assert phase2_model.bottleneck.block[0].weight.grad is not None
    assert phase2_model.decoder1.conv.block[0].weight.grad is not None
    assert phase2_model.head[0].weight.grad is not None


def test_invalid_inputs_and_configs_raise_value_error():
    with pytest.raises(ValueError):
        UNetResNet34(head_type="invalid", pretrained=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        UNetResNet34(input_adaptation="invalid", pretrained=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        UNetResNet34(upsample_mode="invalid", pretrained=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        UNetResNet34(head_type="classification", num_classes=0, pretrained=False)

    model = UNetResNet34(pretrained=False)
    with pytest.raises(ValueError):
        model(torch.randn(2, 3, 128, 128))
    with pytest.raises(ValueError):
        model(torch.randn(2, 1, 130, 130))
