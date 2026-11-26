import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from return_decomp.losses import huber_loss, mse_loss, output_gradient_clipped_mse_loss


def test_clipped_mse_has_same_forward_value_as_mse():
    prediction = torch.tensor([-1.0, 0.1, 1.0])
    target = torch.zeros_like(prediction)
    assert torch.allclose(
        output_gradient_clipped_mse_loss(prediction, target, clip=0.3),
        mse_loss(prediction, target),
    )


def test_clipped_mse_clips_scalar_output_gradient():
    prediction = torch.tensor([-1.0, 0.1, 1.0], requires_grad=True)
    target = torch.zeros_like(prediction)
    output_gradient_clipped_mse_loss(prediction, target, clip=0.3).backward()
    assert torch.allclose(prediction.grad, torch.tensor([-0.3, 0.1, 0.3]) / 3.0)


def test_clipped_mse_matches_huber_output_gradient():
    clipped_prediction = torch.tensor([-1.0, 0.1, 1.0], requires_grad=True)
    huber_prediction = clipped_prediction.detach().clone().requires_grad_(True)
    target = torch.zeros_like(clipped_prediction)

    output_gradient_clipped_mse_loss(clipped_prediction, target, clip=0.3).backward()
    huber_loss(huber_prediction, target, delta=0.3).backward()

    assert torch.allclose(clipped_prediction.grad, huber_prediction.grad)
