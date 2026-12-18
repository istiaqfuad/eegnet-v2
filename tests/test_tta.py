"""TTA regression test: adaptation touches exactly the BN affine params."""
import pytest

torch = pytest.importorskip("torch")

from model import UnifiedEEGNet
from train import tta_sanity_check


def test_tta_adapts_only_bn_affine_params():
    device = torch.device("cpu")
    n = tta_sanity_check(UnifiedEEGNet, device, n_classes=2, n_channels=3,
                         n_trials=16, n_time=1000)
    assert n == 2 * (8 + 16 + 32 + 32)  # 176 for the paper's backbone widths
