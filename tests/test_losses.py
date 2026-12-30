"""Unit tests for regression, classification and perceptual losses + factory."""

import pytest
import torch
import torch.nn.functional as F

from src.data.color_utils import recombine_lab_to_rgb_torch
from src.losses import (
    LOSS_NAMES,
    ClassRebalancedCrossEntropyLoss,
    L2Loss,
    PerceptualLoss,
    SmoothL1Loss,
    build_loss,
    head_type_for_loss,
)
from src.models.color_quantization import ColorQuantizer, compute_class_weights
from src.models.unet_resnet34 import UNetResNet34


@pytest.fixture(scope="module")
def quantizer() -> ColorQuantizer:
    return ColorQuantizer()


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------


def test_l2_loss_matches_definition_and_gradient():
    torch.manual_seed(0)
    pred = torch.randn(2, 2, 8, 8, requires_grad=True)
    target = torch.randn(2, 2, 8, 8)

    loss = L2Loss()(pred, target)
    # 1/(2HW) * sum ||.||^2 averaged on the batch
    manual = ((pred - target) ** 2).sum(dim=1).mean() / 2.0
    assert torch.isclose(loss, manual)

    loss.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    assert L2Loss()(target, target) == 0


def test_smooth_l1_loss_regimes():
    target = torch.zeros(1, 2, 2, 2)
    loss_fn = SmoothL1Loss(beta=0.1)

    small = torch.full((1, 2, 2, 2), 0.05)  # quadratic regime: 0.5 * x^2 / beta
    assert torch.isclose(loss_fn(small, target), torch.tensor(0.5 * 0.05**2 / 0.1))
    large = torch.full((1, 2, 2, 2), 0.5)  # linear regime: |x| - 0.5 * beta
    assert torch.isclose(loss_fn(large, target), torch.tensor(0.5 - 0.05))

    pred = torch.randn(2, 2, 4, 4)
    tgt = torch.randn(2, 2, 4, 4)
    assert torch.isclose(loss_fn(pred, tgt), F.smooth_l1_loss(pred, tgt, beta=0.1))
    with pytest.raises(ValueError):
        SmoothL1Loss(beta=0.0)


def test_regression_losses_reject_bad_shapes():
    for loss_fn in (L2Loss(), SmoothL1Loss()):
        with pytest.raises(ValueError):
            loss_fn(torch.zeros(1, 2, 4, 4), torch.zeros(1, 2, 4, 5))
        with pytest.raises(ValueError):
            loss_fn(torch.zeros(1, 3, 4, 4), torch.zeros(1, 3, 4, 4))


# ---------------------------------------------------------------------------
# Quantized classification
# ---------------------------------------------------------------------------


def _dense_reference_loss(quantizer, logits, target_ab, class_weights=None):
    z = quantizer.soft_encode(target_ab)                       # (B, Q, H, W)
    ce = -(z * F.log_softmax(logits, dim=1)).sum(dim=1)        # (B, H, W)
    if class_weights is not None:
        # nearest bin = argmax of Z (ties between equidistant bins resolved by quantize_hard)
        ce = ce * class_weights[quantizer.quantize_hard(target_ab)]
    return ce.mean()


@pytest.mark.parametrize("use_weights", [False, True])
def test_classification_loss_matches_dense_reference(quantizer, use_weights):
    torch.manual_seed(0)
    q = quantizer.num_bins
    logits = torch.randn(2, q, 8, 8, requires_grad=True)
    target = torch.rand(2, 2, 8, 8) * 1.4 - 0.7
    weights = compute_class_weights(torch.softmax(torch.randn(q), 0)) if use_weights else None

    loss_fn = ClassRebalancedCrossEntropyLoss(quantizer, class_weights=weights)
    loss = loss_fn(logits, target)
    reference = _dense_reference_loss(quantizer, logits.detach(), target, weights)
    assert torch.isclose(loss, reference, atol=1e-5)

    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_classification_loss_is_minimal_for_target_distribution(quantizer):
    q = quantizer.num_bins
    target = torch.rand(1, 2, 6, 6) * 1.2 - 0.6
    z = quantizer.soft_encode(target)
    perfect = torch.log(z + 1e-12)
    random = torch.randn(1, q, 6, 6)

    loss_fn = ClassRebalancedCrossEntropyLoss(quantizer)
    assert loss_fn(perfect, target) < loss_fn(random, target)
    # minimum of the soft cross-entropy = entropy of Z
    entropy = -(z * torch.log(z + 1e-12)).sum(dim=1).mean()
    assert torch.isclose(loss_fn(perfect, target), entropy, atol=1e-4)


def test_classification_loss_rebalancing_upweights_rare_colors(quantizer):
    q = quantizer.num_bins
    weights = torch.ones(q)
    target = torch.zeros(1, 2, 4, 4)
    rare_bin = int(quantizer.quantize_hard(target)[0, 0, 0])
    weights[rare_bin] = 5.0

    logits = torch.randn(1, q, 4, 4)
    plain = ClassRebalancedCrossEntropyLoss(quantizer)(logits, target)
    weighted = ClassRebalancedCrossEntropyLoss(quantizer, weights)(logits, target)
    assert torch.isclose(weighted, 5.0 * plain, rtol=1e-5)


def test_classification_loss_half_precision_and_invalid_inputs(quantizer):
    q = quantizer.num_bins
    logits = torch.randn(1, q, 4, 4).bfloat16()
    target = torch.rand(1, 2, 4, 4) - 0.5
    loss = ClassRebalancedCrossEntropyLoss(quantizer)(logits, target)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)

    with pytest.raises(ValueError):
        ClassRebalancedCrossEntropyLoss(quantizer)(torch.randn(1, q - 1, 4, 4), target)
    with pytest.raises(ValueError):
        ClassRebalancedCrossEntropyLoss(quantizer, class_weights=torch.ones(q - 1))


# ---------------------------------------------------------------------------
# Perceptual
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def perceptual_loss() -> PerceptualLoss:
    # pretrained=False keeps the tests offline and deterministic
    torch.manual_seed(0)
    return PerceptualLoss(lambda_l1=1.0, lambda_perc=0.1, pretrained=False)


def test_perceptual_loss_components_and_total(perceptual_loss):
    torch.manual_seed(1)
    l_norm = torch.rand(2, 1, 32, 32) * 2 - 1
    target = torch.rand(2, 2, 32, 32) * 0.6 - 0.3
    pred = (target + 0.2 * torch.randn_like(target)).clamp(-1, 1)

    parts = perceptual_loss.forward_components(pred, target, l_norm)
    assert set(parts) == {"l1", "perceptual", "total"}
    assert torch.isclose(parts["l1"], F.l1_loss(pred, target))
    assert parts["perceptual"] > 0
    assert torch.isclose(parts["total"], 1.0 * parts["l1"] + 0.1 * parts["perceptual"])
    assert torch.isclose(perceptual_loss(pred, target, l_norm), parts["total"])

    zero = perceptual_loss.forward_components(target, target, l_norm)
    assert zero["l1"] == 0 and zero["perceptual"] == 0


def test_perceptual_loss_gradient_flows_only_to_prediction(perceptual_loss):
    l_norm = torch.rand(1, 1, 32, 32) * 2 - 1
    target = torch.rand(1, 2, 32, 32) * 0.6 - 0.3
    pred = (target + 0.2).clone().requires_grad_(True)

    perceptual_loss.forward_components(pred, target, l_norm)["perceptual"].backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    assert pred.grad.abs().sum() > 0
    assert all(p.grad is None for p in perceptual_loss.vgg.parameters())


def test_vgg_is_frozen_and_stays_in_eval_mode(perceptual_loss):
    assert all(not p.requires_grad for p in perceptual_loss.parameters())
    perceptual_loss.train()
    assert not perceptual_loss.vgg.training
    assert all(not m.training for m in perceptual_loss.vgg.modules())


def test_perceptual_rgb_reconstruction_is_the_differentiable_lab_conversion():
    l_norm = torch.rand(1, 1, 8, 8) * 2 - 1
    ab = torch.rand(1, 2, 8, 8) * 0.4 - 0.2
    rgb = recombine_lab_to_rgb_torch(l_norm, ab)
    assert rgb.shape == (1, 3, 8, 8)
    assert rgb.min() >= 0 and rgb.max() <= 1


def test_perceptual_loss_config_validation():
    with pytest.raises(ValueError):
        PerceptualLoss(layers=("relu9_9",), pretrained=False)
    with pytest.raises(ValueError):
        PerceptualLoss(feature_norm="l3", pretrained=False)
    with pytest.raises(ValueError):
        PerceptualLoss(layers=("relu2_2",), layer_weights=[1.0, 2.0], pretrained=False)
    loss = PerceptualLoss(layers=("relu2_2",), feature_norm="l2", pretrained=False)
    with pytest.raises(ValueError):
        loss(torch.zeros(1, 2, 32, 32), torch.zeros(1, 2, 32, 32))  # missing l_norm
    with pytest.raises(ValueError):
        loss(torch.zeros(1, 2, 32, 32), torch.zeros(1, 2, 32, 32), torch.zeros(1, 3, 32, 32))


# ---------------------------------------------------------------------------
# Factory and integration with the network
# ---------------------------------------------------------------------------


def test_build_loss_factory_and_head_types(quantizer):
    assert LOSS_NAMES == ("l2", "smooth_l1", "classification", "perceptual")
    assert isinstance(build_loss("l2"), L2Loss)
    assert isinstance(build_loss("smooth_l1", beta=0.2), SmoothL1Loss)
    assert isinstance(build_loss("classification", quantizer=quantizer), ClassRebalancedCrossEntropyLoss)
    assert isinstance(build_loss("perceptual", pretrained=False), PerceptualLoss)

    assert head_type_for_loss("l2") == "regression"
    assert head_type_for_loss("smooth_l1") == "regression"
    assert head_type_for_loss("perceptual") == "regression"
    assert head_type_for_loss("classification") == "classification"
    for name in LOSS_NAMES:
        kwargs = {"pretrained": False} if name == "perceptual" else {}
        assert build_loss(name, quantizer=quantizer, **kwargs).head_type == head_type_for_loss(name)

    with pytest.raises(ValueError):
        build_loss("mse")
    with pytest.raises(ValueError):
        head_type_for_loss("mse")


@pytest.mark.parametrize("loss_name", ["l2", "smooth_l1", "perceptual"])
def test_regression_family_backward_through_unet(loss_name):
    torch.manual_seed(0)
    kwargs = {"pretrained": False} if loss_name == "perceptual" else {}
    loss_fn = build_loss(loss_name, **kwargs)
    model = UNetResNet34(head_type=head_type_for_loss(loss_name), pretrained=False)

    l_norm = torch.rand(2, 1, 64, 64) * 2 - 1
    target = torch.rand(2, 2, 64, 64) * 0.6 - 0.3
    loss = loss_fn(model(l_norm), target, l_norm)
    loss.backward()

    assert torch.isfinite(loss)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_classification_pipeline_unet_loss_and_decoding(quantizer):
    torch.manual_seed(0)
    model = UNetResNet34(head_type="classification", num_classes=quantizer.num_bins, pretrained=False)
    loss_fn = build_loss("classification", quantizer=quantizer)

    l_norm = torch.rand(2, 1, 64, 64) * 2 - 1
    target = torch.rand(2, 2, 64, 64) * 0.6 - 0.3
    logits = model(l_norm)
    assert logits.shape == (2, quantizer.num_bins, 64, 64)

    loss = loss_fn(logits, target, l_norm)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    ab = quantizer.decode_annealed_mean(logits.detach(), temperature=0.38)
    assert ab.shape == (2, 2, 64, 64)
    assert ab.min() >= -1 and ab.max() <= 1
