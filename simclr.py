"""SimCLR components: encoder, projection head, augmentations, NT-Xent loss.

Follows Chen et al. (2020), with the CIFAR-10 adjustments from Appendix B.9:
3x3 stride-1 stem, no max-pool, color strength 0.5, no Gaussian blur.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import transforms


# ---------------------------------------------------------------- augmentation
NORM = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))


def get_augmentation(color_strength=0.5, use_color=True, size=32):
    """Stochastic augmentation t ~ T: crop+flip, color distortion (jitter + grayscale).

    use_color=False gives the 'crop only' ablation (paper Fig. 5 / Sec. 3.1).
    """
    ops = [
        transforms.RandomResizedCrop(size, scale=(0.08, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
    ]
    if use_color:
        s = color_strength
        ops += [
            transforms.RandomApply(
                [transforms.ColorJitter(0.8 * s, 0.8 * s, 0.8 * s, 0.2 * s)], p=0.8
            ),
            transforms.RandomGrayscale(p=0.2),
        ]
    ops.append(transforms.ToTensor())
    ops.append(NORM)
    return transforms.Compose(ops)


class TwoViews:
    """Apply the same augmentation distribution twice to get a positive pair."""

    def __init__(self, transform):
        self.transform = transform

    def __call__(self, x):
        return self.transform(x), self.transform(x)


# ---------------------------------------------------------------------- model
def make_encoder():
    """ResNet-18 with CIFAR stem. Output h is the 512-d avg-pooled feature."""
    net = torchvision.models.resnet18(weights=None)
    net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    net.maxpool = nn.Identity()
    net.fc = nn.Identity()
    return net, 512


def make_head(in_dim, head="nonlinear", hidden_dim=512, out_dim=128):
    """Projection head g(.). 'nonlinear' = default; 'linear' and 'none' are ablations.

    Note: the official SimCLR code also puts BatchNorm in the head; this follows the
    paper text (Linear-ReLU-Linear). Mention this as a deviation in the write-up.
    """
    if head == "nonlinear":
        return nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim, bias=False),
        )
    if head == "linear":
        return nn.Linear(in_dim, out_dim, bias=False)
    if head == "none":
        return nn.Identity()
    raise ValueError(head)


class SimCLR(nn.Module):
    def __init__(self, head="nonlinear", out_dim=128):
        super().__init__()
        self.encoder, feat_dim = make_encoder()
        self.head = make_head(feat_dim, head, out_dim=out_dim)
        self.feat_dim = feat_dim

    def forward(self, x):
        h = self.encoder(x)
        z = self.head(h)
        return h, z


# ----------------------------------------------------------------------- loss
def nt_xent(z1, z2, temperature=0.5):
    """NT-Xent loss (paper Eq. 1) for N positive pairs (z1[k], z2[k]).

    Returns (loss, contrastive_acc). The 2N views are laid out as
    [z1_0..z1_{N-1}, z2_0..z2_{N-1}], so the positive of row i is (i + N) mod 2N.
    The other 2(N-1) views are negatives; the self-similarity (diagonal) is masked.
    """
    n = z1.shape[0]
    z = F.normalize(torch.cat([z1, z2], dim=0), dim=1)  # (2N, d), L2-normalized
    sim = z @ z.t() / temperature                        # cosine sim / tau
    sim.fill_diagonal_(float("-inf"))                    # exclude k == i
    targets = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    loss = F.cross_entropy(sim, targets)                 # mean over all 2N anchors
    with torch.no_grad():
        acc = (sim.argmax(dim=1) == targets).float().mean().item()
    return loss, acc
