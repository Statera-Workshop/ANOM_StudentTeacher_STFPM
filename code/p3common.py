"""p3common.py - Phase 3 helpers on top of the Phase 1 kit (p1/common.py is used unchanged).

- make_run(): Run with the seed-repeat suffix (P1_SUFFIX) added only if common.py does not add it itself.
- seed(): seed from P1_SEED (default 777), recorded in result.json via notes.
- clustering metrics (NMI, Hungarian ACC, permutation chance), AUROC, the frozen ResNet-18 used by the
  Crop36 anomaly jobs (identical to p1/anom.py), and the Crop36 normal/anomaly split of Phase 1.
"""
import inspect
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p1"))
import common  # noqa: E402
from common import DATA, ROOT, RUNS, Run, loss_decreased  # noqa: E402,F401

SEED = int(os.environ.get("P1_SEED", 777))
_SUFFIX_IN_COMMON = "P1_SUFFIX" in inspect.getsource(common)


def make_run(name, group, stage, max_min):
    if not _SUFFIX_IN_COMMON:
        name = name + os.environ.get("P1_SUFFIX", "")
    return Run(name, group, stage, max_min)


def seed():
    import random
    random.seed(SEED)
    np.random.seed(SEED)
    try:
        import torch
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
    except ImportError:
        pass
    return SEED


def finish(run, verdict, reason, metric="", value=None, chance=None, notes=""):
    notes = (notes + f"; seed {SEED}").lstrip("; ")
    res = run.finish(verdict, reason, metric, value, chance, notes)
    p = run.dir / "result.json"                     # keep the seed as a field too (README shows it)
    import json
    r = json.loads(p.read_text())
    r.setdefault("seed", SEED)
    p.write_text(json.dumps(r, indent=1))
    return res


# ------------------------------------------------------------------ metrics
def auroc(scores, labels):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(labels, scores))


def cluster_acc(y, p):
    """Hungarian accuracy; works for any number of predicted clusters (extra clusters count as wrong)."""
    from scipy.optimize import linear_sum_assignment
    yi = np.unique(y, return_inverse=True)[1]
    pi = np.unique(p, return_inverse=True)[1]
    m = np.zeros((pi.max() + 1, yi.max() + 1), np.int64)
    np.add.at(m, (pi, yi), 1)
    r, c = linear_sum_assignment(-m)
    return float(m[r, c].sum() / len(y))


def nmi(y, p):
    from sklearn.metrics import normalized_mutual_info_score
    return float(normalized_mutual_info_score(y, p))


def nmi_chance(y, p, k=5):
    """NMI of the same cluster sizes assigned at random (mean of k label permutations)."""
    rng = np.random.default_rng(SEED)
    return float(np.mean([nmi(y, rng.permutation(p)) for _ in range(k)]))


# ------------------------------------------------------------------ Crop36 anomaly split (same as p1/anom.py)
def crop36_anomaly_split(dev):
    import torch
    data, meta = common.load_crops(dev)
    xtr, ytr = data["train"]
    xte, yte = data["test"]
    normal_ids = torch.tensor([meta["classes"].index(c) for c in meta["normal_classes"]], device=dev)
    xn = xtr[torch.isin(ytr, normal_ids)]
    lab = (~torch.isin(yte, normal_ids)).long().cpu().numpy()
    return xn, xte, lab


def backbone(dev):
    """Frozen torchvision ResNet-18 (ImageNet), Crop36 64 px -> 128 px RGB; returns (h1, h2, h3)
    = (64 x 32 x 32, 128 x 16 x 16, 256 x 8 x 8). Same preprocessing as p1/anom.py."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision

    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
            self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
            self.l1, self.l2, self.l3 = r.layer1, r.layer2, r.layer3
            self.register_buffer("m", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("s", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
            self.eval()
            for p in self.parameters():
                p.requires_grad_(False)

        def train(self, mode=True):              # always frozen (BN statistics included)
            return super().train(False)

        @torch.no_grad()
        def forward(self, x, size=128):
            x = F.interpolate((x + 1) / 2, size=size, mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
            h1 = self.l1(self.stem((x - self.m) / self.s))
            h2 = self.l2(h1)
            h3 = self.l3(h2)
            return h1, h2, h3

    return Backbone().to(dev)
