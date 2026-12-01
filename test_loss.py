"""Sanity tests for NT-Xent. Run: python test_loss.py"""
import math
import torch
from simclr import nt_xent


def reference_loss(z1, z2, tau):
    """Slow, literal implementation of paper Eq. 1, averaged over all 2N anchors."""
    z = torch.nn.functional.normalize(torch.cat([z1, z2]), dim=1)
    n2 = z.shape[0]
    n = n2 // 2
    total = 0.0
    for i in range(n2):
        j = (i + n) % n2
        num = math.exp((z[i] @ z[j]).item() / tau)
        den = sum(math.exp((z[i] @ z[k]).item() / tau) for k in range(n2) if k != i)
        total += -math.log(num / den)
    return total / n2


def test_matches_reference():
    torch.manual_seed(0)
    z1, z2 = torch.randn(5, 8), torch.randn(5, 8)
    for tau in (0.1, 0.5, 1.0):
        got, _ = nt_xent(z1, z2, tau)
        assert abs(got.item() - reference_loss(z1, z2, tau)) < 1e-4, tau


def test_perfect_pairs_low_loss_and_full_acc():
    torch.manual_seed(0)
    z = torch.randn(16, 32)
    loss, acc = nt_xent(z, z.clone(), 0.1)  # identical views, random distinct anchors
    assert acc == 1.0
    assert loss.item() < 1.0


def test_random_is_near_chance():
    torch.manual_seed(0)
    n = 256
    loss, acc = nt_xent(torch.randn(n, 64), torch.randn(n, 64), 0.5)
    assert acc < 0.1                      # chance is 1/(2N-1) ~ 0.002
    assert loss.item() > math.log(2 * n - 1) * 0.8


def test_swapping_views_is_symmetric():
    torch.manual_seed(0)
    a, b = torch.randn(6, 8), torch.randn(6, 8)
    l1, _ = nt_xent(a, b, 0.5)
    l2, _ = nt_xent(b, a, 0.5)
    assert abs(l1.item() - l2.item()) < 1e-6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
