import pytest
import torch

from baseline import scores
from train import RelativeL2Loss, training_loss


def data():
    torch.manual_seed(0)
    target = torch.rand(1, 3, 4, 4, 10) + 1
    building = torch.zeros(1, 1, 4, 4, 10)
    building[:, :, 0, 0, :3] = 1
    return torch.rand(1, 3, 4, 4, 10), target * (1 - building), building


def test_off_is_the_plain_loss():
    out, target, building = data()
    loss, plain = training_loss(RelativeL2Loss(), out, target, building, 7, 0.0)
    assert loss.item() == plain.item() == RelativeL2Loss()(out, target, building).item()


@pytest.mark.parametrize("weight", [0.3, 0.5, 1.0])
def test_mix_matches_the_reported_scores(weight):
    out, target, building = data()
    sample = {"x": torch.cat([torch.zeros(3, 4, 4, 10), building[0]]), "y": target[0], "spacing": [12.0, 12.0, 3.0]}
    r = scores(out[0] * (1 - building[0]), sample, 21.0)
    loss, _ = training_loss(RelativeL2Loss(), out, target, building, 7, weight)
    assert loss.item() == pytest.approx((1 - weight) * r["rel_l2_all"] + weight * r["rel_l2_low"], rel=1e-4)
