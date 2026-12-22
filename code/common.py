"""common.py - shared helpers for the Phase 1 first-pass (S) convergence checks.

Every job writes runs/<name>/curve.jsonl (one line per logged step) and runs/<name>/result.json:
  {name, group, stage, verdict: pass|fail|blocked, reason, metric, value, chance, first10_loss, last10_loss,
   gpu_h, notes}
judge.py collects the result files into results/s_table.csv.
"""
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get("P1_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "data"
RUNS = ROOT / "runs"
SEED = int(os.environ.get("P1_SEED", 777))          # seed-repeat jobs set P1_SEED / P1_SUFFIX
SUFFIX = os.environ.get("P1_SUFFIX", "")


def seed_all(s=SEED):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = True


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_npz(name):
    return np.load(DATA / name, allow_pickle=True)


def load_crops(dev, size=64):
    """Crop36 (from FashionLetters36 boxes): x in [-1, 1], shape [N, 1, S, S]; y int64; meta dict."""
    z = np.load(DATA / f"crop36_{size}.npz", allow_pickle=True)
    out = {}
    for s in ("train", "test"):
        x = torch.from_numpy(z[f"x_{s}"]).float().div(127.5).sub(1.0).unsqueeze(1)
        out[s] = (x.to(dev), torch.from_numpy(z[f"y_{s}"]).long().to(dev))
    meta = json.loads(str(z["meta"]))
    return out, meta


class Run:
    """Logger + wall-clock cap + result writer for one job."""

    def __init__(self, name, group, stage, max_min):
        name = name + SUFFIX
        self.name, self.group, self.stage = name, group, stage
        self.dir = RUNS / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.curve = open(self.dir / "curve.jsonl", "w")
        self.t0 = time.time()
        self.max_s = max_min * 60
        self.losses = []

    def log(self, step, **kw):
        if "loss" in kw:
            self.losses.append(float(kw["loss"]))
        kw.update(step=step, t=round(time.time() - self.t0, 1))
        self.curve.write(json.dumps(kw) + "\n")
        self.curve.flush()

    def out_of_time(self):
        return time.time() - self.t0 > self.max_s

    def loss_drop(self):
        """(first 10 % mean, last 10 % mean) of the logged losses."""
        if len(self.losses) < 10:
            return None, None
        k = max(1, len(self.losses) // 10)
        return float(np.mean(self.losses[:k])), float(np.mean(self.losses[-k:]))

    def finish(self, verdict, reason, metric="", value=None, chance=None, notes=""):
        f, l = self.loss_drop()
        res = dict(name=self.name, group=self.group, stage=self.stage, verdict=verdict, reason=reason,
                   metric=metric, value=None if value is None else round(float(value), 4),
                   chance=None if chance is None else round(float(chance), 4),
                   first10_loss=None if f is None else round(f, 5), last10_loss=None if l is None else round(l, 5),
                   gpu_h=round((time.time() - self.t0) / 3600, 3),
                   gpu=os.environ.get("CUDA_VISIBLE_DEVICES", ""), seed=SEED, date=time.strftime("%Y-%m-%d %H:%M"),
                   notes=notes)
        (self.dir / "result.json").write_text(json.dumps(res, indent=1))
        self.curve.close()
        print(f"RESULT {self.name}: {verdict} ({reason}) {metric}={res['value']}")
        return res


def loss_decreased(run, frac=0.1):
    """S rule 2: the last-10 % mean loss is clearly below the first-10 % mean: lower by at least 10 % of |first|
    (12-14: was 20 %, which failed log-likelihood losses that cross zero, e.g. FastFlow -1.45 -> -1.71)."""
    f, l = run.loss_drop()
    return f is not None and l < f - abs(f) * frac


# ------------------------------------------------------------------ feature network for generated samples
class FDNet(torch.nn.Module):
    """Small CNN classifier on Crop36 64 px; its 128-d penultimate features score generated images."""

    def __init__(self, n_cls=36):
        super().__init__()
        c = lambda i, o: torch.nn.Sequential(torch.nn.Conv2d(i, o, 3, padding=1), torch.nn.BatchNorm2d(o),
                                             torch.nn.ReLU(), torch.nn.MaxPool2d(2))
        self.f = torch.nn.Sequential(c(1, 32), c(32, 64), c(64, 128), c(128, 128), torch.nn.AdaptiveAvgPool2d(1),
                                     torch.nn.Flatten())
        self.head = torch.nn.Linear(128, n_cls)

    def forward(self, x):
        return self.head(self.f(x))


def load_fdnet(dev):
    p = RUNS / "fdnet" / "fdnet.pth"
    if not p.exists():
        raise SystemExit("run the fdnet job first (python p1/fdnet.py)")
    m = FDNet().to(dev)
    m.load_state_dict(torch.load(p, map_location=dev))
    return m.eval()


@torch.no_grad()
def feats(net, x, bs=1000):
    return torch.cat([net.f(x[i:i + bs]) for i in range(0, len(x), bs)]).double().cpu().numpy()


def frechet(a, b):
    from scipy import linalg
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)
    covmean = covmean[0] if isinstance(covmean, tuple) else covmean      # older scipy: (sqrtm, err) with disp=False
    covmean = np.real(covmean)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def auroc(scores, labels):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(labels, scores))


def save_grid(x, path, nrow=16):
    """x in [-1, 1], [N, 1, H, W] -> PNG grid."""
    import torchvision
    torchvision.utils.save_image(x[: nrow * nrow].add(1).div(2).clamp(0, 1), path, nrow=nrow)


def linear_probe(ftr, ytr, fte, yte, n_cls=36, epochs=300):
    """Logistic regression on frozen features (standardised), full batch on the GPU -> test top-1."""
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-6
    ftr, fte = (ftr - mu) / sd, (fte - mu) / sd
    lin = torch.nn.Linear(ftr.shape[1], n_cls).to(ftr.device)
    opt = torch.optim.Adam(lin.parameters(), 1e-2, weight_decay=1e-4)
    for _ in range(epochs):
        loss = torch.nn.functional.cross_entropy(lin(ftr), ytr)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return (lin(fte).argmax(1) == yte).float().mean().item()
