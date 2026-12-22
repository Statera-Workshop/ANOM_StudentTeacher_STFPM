"""ind_anom.py - industrial visual anomaly detection (Phase 3 unsupervised A), first-pass convergence check (S).

    python p3/ind_anom.py --model stfpm   # cflow cs_flow stfpm rd4ad simplenet uniad realnet inp_former
Setup = Phase 1 anom.py (PatchCore): normal = the Fashion-MNIST classes of FashionLetters36 (train crops of those
classes only), anomalies = the letter classes, test = all Crop36 test crops. Image-level AUROC (chance 0.5).
Pass: training loss decreased and AUROC >= 0.6.
All methods use the frozen torchvision ResNet-18 (ImageNet) of Phase 1 (64 px crops -> 128 px RGB; layer1/2/3
maps 64x32x32, 128x16x16, 256x8x8) instead of each paper's backbone (WideResNet-50, EfficientNet, DINOv2 ViT).
Compact Workshop implementations of each method's core; deviations are in NOTES and result.json.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import auroc, backbone, crop36_anomaly_split, finish, loss_decreased, make_run, seed  # noqa: E402

NOTES = {
    "cflow": "CFLOW-AD (Gudovskiy et al. 2022): per-layer (layer2, layer3) conditional normalizing flow on feature "
             "vectors, 8 affine coupling layers conditioned on a 64-d 2D positional encoding, NLL on 1024 random "
             "positions per batch; score = max over positions of the per-layer standardised NLL, summed",
    "cs_flow": "CS-Flow (Rudolph et al. 2022): layer3 features of the image at 3 scales (128/64/32 px input -> 8/4/2 "
               "maps), 4 cross-scale coupling blocks (each scale's subnet sees all scales, resized); "
               "score = mean z^2 over all scales and positions",
    "stfpm": "STFPM (Wang et al. 2021): frozen ImageNet teacher, randomly initialised ResNet-18 student, loss = "
             "per-position squared distance of L2-normalised layer1-3 features; score = max of the summed maps",
    "rd4ad": "RD4AD (Deng & Li 2022): frozen teacher encoder, trainable one-class bottleneck (multi-scale fusion "
             "to 512 x 4 x 4) and reverse decoder to layer3/2/1 shapes, loss = 1 - cosine per position; "
             "score = max of the summed (1 - cos) maps",
    "simplenet": "SimpleNet (Liu et al. 2023): layer2 + layer3 (3x3 local aggregation), linear feature adaptor, "
                 "Gaussian feature noise (std 0.5 x feature std) as synthetic anomalies, 2-layer discriminator with "
                 "truncated L1 (th 0.5); score = max over positions of -D",
    "uniad": "UniAD (You et al. 2022) reduced: 8x8 tokens (layer3 + pooled layer2 -> 256), feature jitter, "
             "2 encoder + 2 query-decoder transformer layers with neighbour-masked attention (3x3), reconstruct the "
             "tokens; score = max token reconstruction error",
    "realnet": "RealNet (Zhang et al. 2024) reduced: cut-paste synthetic anomalies with masks instead of SDAS "
               "diffusion synthesis, no AFS layer selection; reconstruction net maps anomalous features "
               "(layer2 + layer3) to the clean ones, segmentation head on [feature, reconstruction residual]; "
               "loss = MSE + BCE; score = max segmentation probability",
    "inp_former": "INP-Former (Luo et al. 2025) reduced: 8x8 tokens from the frozen ResNet-18 (paper: DINOv2 ViT), "
                  "6 learnable queries cross-attend to the image's own tokens to form intrinsic normal prototypes, "
                  "2-layer INP-guided decoder (attention keys/values = prototypes only); loss = soft-mined cosine "
                  "distance (gamma 3) + INP coherence; score = max (1 - cos)",
}


# ------------------------------------------------------------------ shared pieces
def pos_enc(h, w, d, dev):
    """2D sinusoidal positional encoding, [h*w, d]."""
    y, x = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
    q = d // 4
    f = torch.exp(torch.arange(q, device=dev) * (-math.log(1e4) / q))
    pe = torch.cat([torch.sin(x.flatten()[:, None] * f), torch.cos(x.flatten()[:, None] * f),
                    torch.sin(y.flatten()[:, None] * f), torch.cos(y.flatten()[:, None] * f)], 1)
    return pe


def tokens(bb, x):
    """8x8 tokens of layer3 + avg-pooled layer2 -> [N, 64, 384] and the 2D maps (for heads that need them)."""
    _, h2, h3 = bb(x)
    t = torch.cat([F.avg_pool2d(h2, 2), h3], 1)
    return t.flatten(2).transpose(1, 2), h2, h3


def synth_anomaly(x):
    """DRAEM / Phase 1 style cut-paste: a random rectangle from another (flipped) image; half the batch stays
    normal. Returns image, mask."""
    n, _, h, w = x.shape
    m = torch.zeros_like(x)
    for i in range(n):
        hh, ww = torch.randint(8, 32, (2,)).tolist()
        y0, x0 = torch.randint(0, h - hh, (1,)).item(), torch.randint(0, w - ww, (1,)).item()
        m[i, :, y0:y0 + hh, x0:x0 + ww] = 1
    src = x[torch.randperm(n, device=x.device)].flip(-1)
    keep = (torch.rand(n, 1, 1, 1, device=x.device) < 0.5).float()
    m = m * (1 - keep)
    return x * (1 - m) + src * m, m


class VecCoupling(nn.Module):
    """affine coupling on vectors, conditioned on c."""

    def __init__(self, d, dc, hidden=256):
        super().__init__()
        self.d1 = d // 2
        self.net = nn.Sequential(nn.Linear(self.d1 + dc, hidden), nn.ReLU(), nn.Linear(hidden, 2 * (d - self.d1)))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, c):
        a, b = x[:, :self.d1], x[:, self.d1:]
        s, t = self.net(torch.cat([a, c], 1)).chunk(2, 1)
        s = 1.9 * torch.tanh(s / 1.9)                     # soft clamp (as in FrEIA / CFLOW)
        return torch.cat([a, b * s.exp() + t], 1), s.sum(1)


class CondFlow(nn.Module):
    def __init__(self, d, dc=64, k=8):
        super().__init__()
        self.blocks = nn.ModuleList([VecCoupling(d, dc) for _ in range(k)])
        g = torch.Generator().manual_seed(0)
        self.register_buffer("perm", torch.stack([torch.randperm(d, generator=g) for _ in range(k)]))

    def forward(self, x, c):
        ld = torch.zeros(len(x), device=x.device)
        for b, p in zip(self.blocks, self.perm):
            x, l = b(x[:, p], c)
            ld = ld + l
        return x, ld


def nll(z, ld):
    return 0.5 * (z ** 2).sum(1) - ld                    # up to the constant


class CSCoupling(nn.Module):
    """cross-scale affine coupling over a list of maps [N, C, h_i, w_i]."""

    def __init__(self, c, n_scales=3, hidden=256):
        super().__init__()
        self.c1 = c // 2
        self.nets = nn.ModuleList([nn.Sequential(nn.Conv2d(self.c1 * n_scales, hidden, 3, padding=1), nn.LeakyReLU(),
                                                 nn.Conv2d(hidden, 2 * (c - self.c1), 3, padding=1))
                                   for _ in range(n_scales)])
        for n in self.nets:
            nn.init.zeros_(n[-1].weight)
            nn.init.zeros_(n[-1].bias)

    def forward(self, xs):
        a = [x[:, :self.c1] for x in xs]
        out, ld = [], 0
        for i, x in enumerate(xs):
            ctx = torch.cat([F.interpolate(aj, size=x.shape[-2:], mode="bilinear", align_corners=False)
                             if j != i else aj for j, aj in enumerate(a)], 1)
            s, t = self.nets[i](ctx).chunk(2, 1)
            s = 1.9 * torch.tanh(s / 1.9)
            out.append(torch.cat([a[i], x[:, self.c1:] * s.exp() + t], 1))
            ld = ld + s.flatten(1).sum(1)
        return out, ld


def neighbour_mask(h, w, k, dev):
    """True = blocked: each token may not attend to its k x k neighbourhood (UniAD neighbour masking)."""
    y, x = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
    y, x = y.flatten(), x.flatten()
    r = k // 2
    return ((y[:, None] - y[None]).abs() <= r) & ((x[:, None] - x[None]).abs() <= r)


class UniAD(nn.Module):
    def __init__(self, din=384, d=256, L=64, dev="cpu"):
        super().__init__()
        self.inp, self.out = nn.Linear(din, d), nn.Linear(d, din)
        self.register_buffer("pe", pos_enc(8, 8, d, dev))
        self.query = nn.Parameter(torch.randn(L, d) * 0.02)
        self.enc = nn.ModuleList([nn.TransformerEncoderLayer(d, 8, 1024, 0.0, batch_first=True) for _ in range(2)])
        self.dec = nn.ModuleList([nn.TransformerDecoderLayer(d, 8, 1024, 0.0, batch_first=True) for _ in range(2)])
        self.register_buffer("mask", neighbour_mask(8, 8, 3, dev))

    def forward(self, t):
        h = self.inp(t) + self.pe
        for l in self.enc:
            h = l(h, src_mask=self.mask)
        q = self.query[None].expand(len(t), -1, -1) + self.pe
        for l in self.dec:
            q = l(q, h, tgt_mask=self.mask, memory_mask=self.mask)
        return self.out(q)


class INPFormer(nn.Module):
    def __init__(self, din=384, d=256, n_inp=6, dev="cpu"):
        super().__init__()
        self.proj = nn.Linear(din, d)
        self.bottleneck = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Dropout(0.2), nn.Linear(d * 2, d))
        self.q = nn.Parameter(torch.randn(n_inp, d) * 0.02)
        self.extract = nn.MultiheadAttention(d, 8, batch_first=True)
        self.ln_e = nn.LayerNorm(d)
        self.dec = nn.ModuleList([nn.MultiheadAttention(d, 8, batch_first=True) for _ in range(2)])
        self.ffn = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
                                  for _ in range(2)])
        self.ln = nn.ModuleList([nn.LayerNorm(d) for _ in range(2)])
        self.out = nn.Linear(d, din)

    def forward(self, t):
        e = self.proj(t)
        inp = self.ln_e(self.extract(self.q[None].expand(len(t), -1, -1), e, e)[0])   # intrinsic normal prototypes
        h = self.bottleneck(e)
        for att, ffn, ln in zip(self.dec, self.ffn, self.ln):
            h = h + att(ln(h), inp, inp)[0]                     # keys / values = prototypes only
            h = h + ffn(h)
        dist = torch.cdist(e, inp).min(2).values               # coherence: tokens near some prototype
        return self.out(h), dist.mean()


class RD4AD(nn.Module):
    def __init__(self):
        super().__init__()
        cbr = lambda i, o, s: nn.Sequential(nn.Conv2d(i, o, 3, s, 1), nn.BatchNorm2d(o), nn.ReLU())  # noqa: E731
        self.f1 = nn.Sequential(cbr(64, 128, 2), cbr(128, 256, 2))      # 32 -> 8
        self.f2 = cbr(128, 256, 2)                                       # 16 -> 8
        self.f3 = cbr(256, 256, 1)
        self.oce = nn.Sequential(cbr(768, 512, 2), cbr(512, 512, 1))     # one-class embedding 512 x 4 x 4
        up = lambda i, o: nn.Sequential(nn.ConvTranspose2d(i, o, 2, 2), nn.BatchNorm2d(o), nn.ReLU(),  # noqa: E731
                                        nn.Conv2d(o, o, 3, 1, 1), nn.BatchNorm2d(o), nn.ReLU(),
                                        nn.Conv2d(o, o, 3, 1, 1))
        self.d3, self.d2, self.d1 = up(512, 256), up(256, 128), up(128, 64)

    def forward(self, h1, h2, h3):
        b = self.oce(torch.cat([self.f1(h1), self.f2(h2), self.f3(h3)], 1))
        o3 = self.d3(b)
        o2 = self.d2(F.relu(o3))
        o1 = self.d1(F.relu(o2))
        return o1, o2, o3


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet18(weights=None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.l1, self.l2, self.l3 = r.layer1, r.layer2, r.layer3

    def forward(self, x):
        x = F.interpolate((x + 1) / 2, size=128, mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
        x = (x - 0.45) / 0.226
        h1 = self.l1(self.stem(x))
        h2 = self.l2(h1)
        return h1, h2, self.l3(h2)


class RealNetHead(nn.Module):
    def __init__(self, c=384):
        super().__init__()
        self.rec = nn.Sequential(nn.Conv2d(c, 256, 3, 1, 1), nn.ReLU(), nn.Conv2d(256, 128, 3, 2, 1), nn.ReLU(),
                                 nn.ConvTranspose2d(128, 256, 2, 2), nn.ReLU(), nn.Conv2d(256, c, 3, 1, 1))
        self.seg = nn.Sequential(nn.Conv2d(2 * c, 256, 3, 1, 1), nn.ReLU(), nn.Conv2d(256, 64, 3, 1, 1), nn.ReLU(),
                                 nn.Conv2d(64, 1, 1))

    def forward(self, f):
        r = self.rec(f)
        return r, self.seg(torch.cat([f, (f - r) ** 2], 1))


def feat16(bb, x):
    """layer2 + upsampled layer3 at 16 x 16, 384 channels (RealNet, SimpleNet)."""
    _, h2, h3 = bb(x)
    return torch.cat([h2, F.interpolate(h3, size=16, mode="bilinear", align_corners=False)], 1)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--max-min", type=float, default=60)
    a = ap.parse_args()
    seed()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xn, xte, lab = crop36_anomaly_split(dev)
    run = make_run(f"ua_{a.model}", "UNSUP_A", "S-train", a.max_min)
    notes = NOTES[a.model] + f"; normal train {len(xn)}, test {len(xte)} ({int(lab.sum())} anomalies)"
    try:
        bb = backbone(dev)
    except Exception as e:                                                  # weights download failed
        return finish(run, "blocked", f"backbone weights: {type(e).__name__}", notes=notes)
    m = a.model

    # ---- trainable parts
    if m == "cflow":
        flows = nn.ModuleList([CondFlow(128), CondFlow(256)]).to(dev)
        pes = [pos_enc(16, 16, 64, dev), pos_enc(8, 8, 64, dev)]
        params = flows.parameters()
    elif m == "cs_flow":
        blocks = nn.ModuleList([CSCoupling(256) for _ in range(4)]).to(dev)
        g = torch.Generator().manual_seed(0)
        perms = [torch.randperm(256, generator=g).to(dev) for _ in range(4)]
        params = blocks.parameters()
    elif m == "stfpm":
        net = Student().to(dev)
        params = net.parameters()
    elif m == "rd4ad":
        net = RD4AD().to(dev)
        params = net.parameters()
    elif m == "simplenet":
        adaptor = nn.Linear(384, 384).to(dev)
        disc = nn.Sequential(nn.Linear(384, 1024), nn.BatchNorm1d(1024), nn.LeakyReLU(0.2), nn.Linear(1024, 1)).to(dev)
        params = list(adaptor.parameters()) + list(disc.parameters())
        with torch.no_grad():
            f0 = F.avg_pool2d(feat16(bb, xn[:256]), 3, 1, 1)
            noise_std = 0.5 * f0.std().item()
    elif m == "uniad":
        net = UniAD(dev=dev).to(dev)
        params = net.parameters()
    elif m == "realnet":
        net = RealNetHead().to(dev)
        params = net.parameters()
    else:
        net = INPFormer(dev=dev).to(dev)
        params = net.parameters()
    opt = torch.optim.AdamW(params, 1e-4 if m in ("uniad", "inp_former") else 2e-4, weight_decay=1e-5)

    def norm_d(a_, b_):
        return 0.5 * (F.normalize(a_, dim=1) - F.normalize(b_, dim=1)).pow(2).sum(1)

    def train_loss(x):
        if m == "cflow":
            _, h2, h3 = bb(x)
            tot = 0
            for fl, h, pe in zip(flows, (h2, h3), pes):
                v = h.flatten(2).transpose(1, 2)                           # N P C
                idx = torch.randint(0, v.shape[1], (len(v), 16), device=dev)
                vv = torch.gather(v, 1, idx[..., None].expand(-1, -1, v.shape[2])).reshape(-1, v.shape[2])
                c = pe[idx.flatten()]
                z, ld = fl(vv, c)
                tot = tot + nll(z, ld).mean() / v.shape[2]
            return tot
        if m == "cs_flow":
            zs = [bb(x, size=s_)[2] for s_ in (128, 64, 32)]
            ld = 0
            for blk, p in zip(blocks, perms):
                zs, l = blk([z[:, p] for z in zs])
                ld = ld + l
            n = sum(z[0].numel() for z in zs)
            return (0.5 * sum((z ** 2).flatten(1).sum(1) for z in zs) - ld).mean() / n
        if m == "stfpm":
            t = bb(x)
            s_ = net(x)
            return sum(norm_d(a_, b_).mean() for a_, b_ in zip(t, s_))
        if m == "rd4ad":
            t = bb(x)
            o = net(*t)
            return sum((1 - F.cosine_similarity(a_, b_, dim=1)).mean() for a_, b_ in zip(t, o))
        if m == "simplenet":
            f = adaptor(F.avg_pool2d(feat16(bb, x), 3, 1, 1).flatten(2).transpose(1, 2).reshape(-1, 384))
            fa = f + torch.randn_like(f) * noise_std
            return F.relu(0.5 - disc(f)).mean() + F.relu(0.5 + disc(fa)).mean()
        if m == "uniad":
            t, _, _ = tokens(bb, x)
            tj = t + torch.randn_like(t) * 0.2 * t.std()                   # feature jitter
            return F.mse_loss(net(tj), t)
        if m == "realnet":
            xa, mask = synth_anomaly(x)
            fa, fc = feat16(bb, xa), feat16(bb, x)
            r, seg = net(fa)
            mk = (F.adaptive_avg_pool2d(mask, 16) > 0.3).float()
            return F.mse_loss(r, fc) + F.binary_cross_entropy_with_logits(seg, mk)
        t, _, _ = tokens(bb, x)                                            # inp_former
        out, coh = net(t)
        d = 1 - F.cosine_similarity(out, t, dim=2)                         # N 64
        w = (d / d.mean().clamp_min(1e-6)).detach() ** 3                    # soft mining of hard tokens
        return (d * w).mean() + 0.2 * coh

    @torch.no_grad()
    def score(x):
        if m == "cflow":
            _, h2, h3 = bb(x)
            tot = 0
            for fl, h, pe, st in zip(flows, (h2, h3), pes, stats):
                v = h.flatten(2).transpose(1, 2)
                z, ld = fl(v.reshape(-1, v.shape[2]), pe.repeat(len(v), 1))
                s_ = nll(z, ld).view(len(v), -1) / v.shape[2]
                tot = tot + ((s_ - st[0]) / st[1]).max(1).values
            return tot
        if m == "cs_flow":
            zs = [bb(x, size=s_)[2] for s_ in (128, 64, 32)]
            for blk, p in zip(blocks, perms):
                zs, _ = blk([z[:, p] for z in zs])
            return torch.cat([(z ** 2).mean(1).flatten(1) for z in zs], 1).mean(1)
        if m in ("stfpm", "rd4ad"):
            t = bb(x)
            o = net(x) if m == "stfpm" else net(*t)
            maps = [norm_d(a_, b_) if m == "stfpm" else 1 - F.cosine_similarity(a_, b_, dim=1)
                    for a_, b_ in zip(t, o)]
            return sum(F.interpolate(mp[:, None], size=32, mode="bilinear", align_corners=False)
                       for mp in maps).flatten(1).max(1).values
        if m == "simplenet":
            f = adaptor(F.avg_pool2d(feat16(bb, x), 3, 1, 1).flatten(2).transpose(1, 2).reshape(-1, 384))
            return (-disc(f)).view(len(x), -1).max(1).values
        if m == "uniad":
            t, _, _ = tokens(bb, x)
            return ((net(t) - t) ** 2).mean(2).max(1).values
        if m == "realnet":
            _, seg = net(feat16(bb, x))
            return torch.sigmoid(seg).flatten(1).max(1).values
        t, _, _ = tokens(bb, x)
        out, _ = net(t)
        return (1 - F.cosine_similarity(out, t, dim=2)).max(1).values

    rng = np.random.default_rng(int(torch.initial_seed()) % (2 ** 31))
    modules = [mod for mod in (locals().get("flows"), locals().get("blocks"), locals().get("net"),
                               locals().get("adaptor"), locals().get("disc")) if mod is not None]
    step = 0
    for step in range(a.steps):
        for mod in modules:
            mod.train()
        x = xn[torch.from_numpy(rng.choice(len(xn), a.bs, replace=False)).to(dev)]
        loss = train_loss(x)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_([p for g_ in opt.param_groups for p in g_["params"]], 5.0)
        opt.step()
        if step % 25 == 0:
            run.log(step, loss=loss.item())
        if run.out_of_time():
            run.log(step, stopped="time cap")
            break
    for mod in modules:
        mod.eval()
    if m == "cflow":                                                       # per-layer NLL statistics on normal data
        with torch.no_grad():
            _, h2, h3 = bb(xn[:512])
            stats = []
            for fl, h, pe in zip(flows, (h2, h3), pes):
                v = h.flatten(2).transpose(1, 2)
                z, ld = fl(v.reshape(-1, v.shape[2]), pe.repeat(len(v), 1))
                s_ = nll(z, ld) / v.shape[2]
                stats.append((s_.mean(), s_.std().clamp_min(1e-6)))
    sc = torch.cat([score(xte[i:i + 128]) for i in range(0, len(xte), 128)]).float().cpu().numpy()
    sc = np.nan_to_num(sc, nan=0.0, posinf=1e9, neginf=-1e9)
    auc = auroc(sc, lab)
    conv = loss_decreased(run)
    ok = conv and auc >= 0.6
    reason = "converged, AUROC above 0.6" if ok else ("no loss decrease" if not conv else "AUROC below 0.6")
    finish(run, "pass" if ok else "fail", reason, "AUROC", auc, 0.5, notes + f"; steps {step + 1}")


if __name__ == "__main__":
    main()
