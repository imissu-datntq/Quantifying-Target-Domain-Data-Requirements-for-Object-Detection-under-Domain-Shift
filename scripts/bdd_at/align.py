"""Image-level adversarial alignment of Adaptive Teacher: gradient reversal and the discriminator.

The discriminator is a separate module (never part of the detector state dict), attached to FPN P2
(torchvision key "0", 256 channels, stride 4). Source images are domain 0, target images domain 1.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from bdd_adapt.augment import generator_for

DOMAIN_LEVEL = "0"
SOURCE_DOMAIN, TARGET_DOMAIN = 0.0, 1.0


class _Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value.view_as(value)

    @staticmethod
    def backward(ctx, gradient):
        return gradient.neg()


def grad_reverse(value: torch.Tensor) -> torch.Tensor:
    """Identity forward; the gradient flowing back to `value` is negated (coefficient -1, no ramp)."""
    return _Reverse.apply(value)


class ImageDiscriminator(nn.Module):
    """Four 3x3 convolutions C->256->128->128->1 with LeakyReLU(0.2); one logit per location."""

    def __init__(self, in_channels: int = 256):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, 256, 3, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(256, 128, 3, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(128, 128, 3, padding=1), nn.LeakyReLU(0.2),
            nn.Conv2d(128, 1, 3, padding=1))

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        return self.layers(feature)


def build_discriminator(seed: int) -> ImageDiscriminator:
    """Initialisation is a function of the run seed and leaves the global RNG untouched."""
    with torch.random.fork_rng():
        torch.manual_seed(generator_for(seed, "discriminator").initial_seed() % (2 ** 31))
        return ImageDiscriminator()


def domain_loss(discriminator: nn.Module, feature: torch.Tensor, domain: float) -> tuple[torch.Tensor, float]:
    """BCE-with-logits against a constant domain map, through the gradient reversal.

    Returns the loss and the fraction of locations the discriminator classifies correctly.
    """
    logits = discriminator(grad_reverse(feature)).float()
    loss = F.binary_cross_entropy_with_logits(logits, torch.full_like(logits, domain))
    correct = ((logits.detach() > 0).float() == domain).float().mean()
    return loss, float(correct)
