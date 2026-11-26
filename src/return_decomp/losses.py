from __future__ import annotations

import torch
import torch.nn.functional as F


class _MSEWithClippedOutputGradient(torch.autograd.Function):
    """Keep the MSE forward value while clipping dL/dQ elementwise."""

    @staticmethod
    def forward(ctx, prediction: torch.Tensor, target: torch.Tensor, clip: float):
        residual = prediction - target
        ctx.save_for_backward(residual)
        ctx.clip = clip
        return 0.5 * residual.square()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (residual,) = ctx.saved_tensors
        clipped_residual = residual.clamp(-ctx.clip, ctx.clip)
        prediction_gradient = grad_output * clipped_residual
        return prediction_gradient, -prediction_gradient, None


def mse_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Half squared error, whose output gradient is Q - y."""

    return 0.5 * F.mse_loss(prediction, target)


def output_gradient_clipped_mse_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    clip: float,
) -> torch.Tensor:
    """MSE value with output gradient clip(Q-y, -clip, clip)."""

    return _MSEWithClippedOutputGradient.apply(prediction, target, clip).mean()


def huber_loss(prediction: torch.Tensor, target: torch.Tensor, delta: float) -> torch.Tensor:
    """Huber loss with output-gradient saturation magnitude ``delta``."""

    return F.huber_loss(prediction, target, delta=delta)
