"""The final model: a frozen network that already learned from 882,775 other chest X-rays, plus a small classifier.

The network is RAD-DINO (microsoft/rad-dino, MIT licence), downloaded on first use. Only the classifier
is trained here: standardize, reduce to 256 numbers, then a support vector machine (SVM).

    python foundation.py features   # once: turn every training X-ray into features, three versions each (about 30 minutes)
    python foundation.py cv         # 5-fold test over the training patients
    python foundation.py check      # do swapped corners or a different framing change the answers? (about 6 minutes)
    python foundation.py fit        # train on all training patients, save runs/foundation/head.pt
    python foundation.py test       # score the official test set

Two of the three versions have random framing and covered edges. Without them the model called healthy
children sick when the picture was trimmed at the top and bottom, which ordinary validation did not show.
"""
import json, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from timm.models.vision_transformer import checkpoint_filter_fn

from common import DEVICE, LABELS, cover_edges, rows, scores
from explain import blur

REPO, REVISION = "microsoft/rad-dino", "110cbc18d5133582e320b43d53bf5c44e410c936"
OUT, INPUT, GRID = Path("runs/foundation"), 392, 28
VERSIONS = ("plain", "framed-1", "framed-2")
FRAMINGS = {"top and bottom trimmed": (1, 0.8), "sides trimmed": (0.8, 1), "zoomed in": (0.8, 0.8)}
C, GAMMA, DIMS = 2, 0.5, 256
HALF = torch.float16 if DEVICE == "mps" else torch.float32


def backbone():
    m = timm.create_model("vit_base_patch14_dinov2", pretrained=False, num_classes=0, img_size=518)
    m.load_state_dict(checkpoint_filter_fn(load_file(hf_hub_download(REPO, "backbone_compatible.safetensors", revision=REVISION)), m))
    m.set_input_size((INPUT, INPUT))
    return m.to(DEVICE, HALF).eval().requires_grad_(False)


def tokens(net, x):
    """x: Nx1xHxW in 0..1. Returns the summary token and the 28x28 grid of patch tokens."""
    x = F.interpolate(x, (INPUT, INPUT), mode="bilinear", align_corners=False)
    z = net.forward_features(((x - 0.5307) / 0.2583).to(HALF).expand(-1, 3, -1, -1)).float()
    return z[:, 0], z[:, 1:].reshape(-1, GRID, GRID, 768)


def pool(cls, grid):
    """Average and spread of the central 18x18 patches: the outer ring, where markers sit, is left out."""
    g = grid[:, 5:23, 5:23].flatten(1, 2)
    return torch.cat([cls, g.mean(1), g.std(1)], 1)


def original(r):
    label = "NORMAL" if r["label"] == "healthy" else "PNEUMONIA"
    return Path("data/raw/chest_xray") / r["split"] / label / (Path(r["file"]).stem + ".jpeg")


def read(job):
    """job: file, share of the width kept, share of the height kept, seed. With a seed, the framing is random."""
    path, fw, fh, seed = job; cx = cy = 0.5
    im = Image.open(path); im.draft("L", (700, 700)); im = im.convert("L"); w, h = im.size
    if seed is not None:
        g = np.random.default_rng(seed); fw, fh = g.uniform(0.68, 1, 2)
        cx, cy = 0.5 + (1 - fw) * g.uniform(-0.35, 0.35), 0.5 + (1 - fh) * g.uniform(-0.35, 0.35)
    x, y = np.clip(cx * w - w * fw / 2, 0, w - w * fw), np.clip(cy * h - h * fh / 2, 0, h - h * fh)
    return np.asarray(im.resize((INPUT, INPUT), Image.LANCZOS, box=(x, y, x + w * fw, y + h * fh)))


@torch.no_grad()
def features(net, jobs, change=lambda x, i: x):
    out = []
    with ProcessPoolExecutor(4) as pool_of_readers:
        images = pool_of_readers.map(read, jobs, chunksize=16)
        for i in range(0, len(jobs), 16):
            x = torch.from_numpy(np.stack([next(images) for _ in jobs[i : i + 16]])).to(DEVICE)[:, None].float() / 255
            out.append(pool(*tokens(net, change(x, i))).cpu())
    return torch.cat(out).numpy()


def versions(net, rs):
    """The plain X-rays, then two copies with random framing and, half the time, covered edges."""
    out = [features(net, [(original(r), 1, 1, None) for r in rs])]
    for v in (1, 2):
        torch.manual_seed(v)
        out.append(features(net, [(original(r), 1, 1, v * 100_000 + i) for i, r in enumerate(rs)], lambda x, i: cover_edges(x, 0.5)))
    return np.stack(out)


class Head(nn.Module):
    """The fitted scaler, PCA and SVM as plain tensors, so heat maps can be traced back through them.

    The SVM compares the three pairs of types; each type's score is the sum of its two comparisons.
    """

    def __init__(self, mean, scale, center, axes, support, dual, bias, gamma):
        super().__init__()
        for k, v in dict(mean=mean, scale=scale, center=center, axes=axes, support=support, dual=dual, bias=bias, gamma=gamma).items():
            self.register_buffer(k, torch.as_tensor(np.asarray(v), dtype=torch.float32))

    @classmethod
    def fit(cls, x, y):
        s = StandardScaler().fit(x); p = PCA(DIMS, svd_solver="randomized", random_state=0).fit(s.transform(x)); a = p.transform(s.transform(x))
        m = SVC(C=C, gamma=GAMMA / (a.var() * a.shape[1]), decision_function_shape="ovo").fit(a, y)
        start = np.r_[0, np.cumsum(m.n_support_)]; dual = np.zeros((3, len(m.support_)))
        for k, (i, j) in enumerate(((0, 1), (0, 2), (1, 2))):
            dual[k, start[i] : start[i + 1]] = m.dual_coef_[j - 1, start[i] : start[i + 1]]
            dual[k, start[j] : start[j + 1]] = m.dual_coef_[i, start[j] : start[j + 1]]
        return cls(s.mean_, s.scale_, p.mean_, p.components_, m.support_vectors_, dual, m.intercept_, m._gamma)

    @classmethod
    def fit_versions(cls, x, y):
        """x: versions x X-rays x features."""
        return cls.fit(x.reshape(-1, x.shape[-1]), np.tile(y, len(x)))

    def pairs(self, x):
        z = ((x - self.mean) / self.scale - self.center) @ self.axes.T
        d = (z**2).sum(1, keepdim=True) + (self.support**2).sum(1) - 2 * z @ self.support.T
        return (-self.gamma * d).exp() @ self.dual.T + self.bias

    def forward(self, x):
        a, b, c = self.pairs(x).unbind(1)
        return torch.stack([a + b, c - a, -b - c], 1)


def heat_map(net, head, x, layers=(3, 5, 7, 9)):
    """x: NxINPUTxINPUT in 0..1. Signed maps (positive = evidence for the answer), blended from four depths of the network."""
    keep = {}
    hooks = [net.blocks[i].register_forward_hook(lambda m, a, o, i=i: keep.update({i: o})) for i in layers]
    z = head(pool(*tokens(net, x[:, None].to(DEVICE).requires_grad_()))); [h.remove() for h in hooks]
    top = z.topk(2, 1); total = 0
    grads = torch.autograd.grad((top.values[:, 0] - top.values[:, 1]).sum() * 256, [keep[i] for i in layers])  # 256 keeps half precision from rounding to zero
    for g, i in zip(grads, layers):
        t = keep[i].float()[:, 1:]; m = (g.float()[:, 1:] * (t - t.mean(1, keepdim=True))).sum(2).reshape(-1, 1, GRID, GRID)
        m = F.interpolate(blur(m, 1.0), (INPUT, INPUT), mode="bilinear", align_corners=False)[:, 0]
        total = total + (m - m.mean((1, 2), keepdim=True)) / m.std((1, 2), keepdim=True)
    return total.detach().cpu(), top.indices[:, 0].cpu()


def folds(rs):
    """Five groups of patients. Numbers are grouped across types and file name prefixes, in case they are one child."""
    key = np.array([("h" if r["label"] == "healthy" else "p") + str(int(re.search(r"(\d+)$", r["patient"])[1])) for r in rs])
    u = np.unique(key); np.random.default_rng(11).shuffle(u); f = {k: i % 5 for i, k in enumerate(u)}
    return np.array([f[k] for k in key])


def interval(right, rs, n=2000):
    """95% range, resampling whole patients because one child can have many X-rays."""
    _, g = np.unique([r["label"] + r["patient"] for r in rs], return_inverse=True); k = np.random.default_rng(0).integers(0, g.max() + 1, (n, g.max() + 1))
    return np.percentile(np.bincount(g, right)[k].sum(1) / np.bincount(g)[k].sum(1), [2.5, 97.5]).tolist()


def show(name, z, y, rs):
    s = scores(z, y); right = (z.argmax(1) == y).numpy().astype(float); s["range95"] = interval(right, rs); sick = y != 1
    s["bacterial_vs_viral"] = ((z[sick][:, 0] < z[sick][:, 2]).long() * 2 == y[sick]).float().mean().item()
    s["sick_found"] = (z[sick].argmax(1) != 1).float().mean().item()
    print(f"{name}: {s['accuracy']:.1%} of {len(y)} (95% range {s['range95'][0]:.1%} to {s['range95'][1]:.1%}), balanced {s['balanced']:.1%}, "
          f"bacterial vs viral {s['bacterial_vs_viral']:.1%}, sick found {s['sick_found']:.1%}")
    print("rows = truth, columns = called", LABELS, *s["matrix"], sep="\n  ")
    return s


def check(x, y, rs, f):
    """Held-out training patients only: 600 X-rays, half of them healthy, each judged by a classifier that never saw that child."""
    g = np.random.default_rng(4); net = backbone()
    k = np.sort(np.concatenate([g.choice(np.where(y == c)[0], n, replace=False) for c, n in ((1, 300), (0, 170), (2, 130))]))
    donor = [g.choice(np.where(y != y[i])[0]) for i in k]; heads = [Head.fit_versions(x[:, f != j], y[f != j]) for j in range(5)]
    other = np.stack([read((original(rs[i]), 1, 1, None)) for i in donor]); s = 84

    def swap(b, i):
        d = torch.from_numpy(other[i : i + len(b)]).to(DEVICE)[:, None].float() / 255
        for p in (0, INPUT - s):
            for q in (0, INPUT - s): b[:, :, p : p + s, q : q + s] = d[:, :, p : p + s, q : q + s]
        return b

    tests = {"as is": ((1, 1), None), "corners swapped": ((1, 1), swap)} | {n: (v, None) for n, v in FRAMINGS.items()}; out = {}; t = y[k]
    for name, (keep, change) in tests.items():
        v = torch.from_numpy(features(net, [(original(rs[i]), *keep, None) for i in k], change or (lambda b, i: b)))
        a = np.array([heads[f[i]](v[n : n + 1]).argmax(1).item() for n, i in enumerate(k)]); first = out.setdefault("first", a)
        out[name] = dict(healthy_cleared=float((a[t == 1] == 1).mean()), sick_found=float((a[t != 1] != 1).mean()), answers_changed=float((a != first).mean()))
        print(f"{name:24} healthy cleared {out[name]['healthy_cleared']:.1%}, sick found {out[name]['sick_found']:.1%}, answers changed {out[name]['answers_changed']:.1%}", flush=True)
    del out["first"]
    return out


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else sys.exit(__doc__)
    OUT.mkdir(parents=True, exist_ok=True); target = lambda rs: torch.tensor([LABELS.index(r["label"]) for r in rs])
    if step == "test":
        rs = rows("test"); head = Head(**torch.load(OUT / "head.pt", weights_only=True))
        z = head(torch.from_numpy(features(backbone(), [(original(r), 1, 1, None) for r in rs])))
        s = show("official test set", z, target(rs), rs); torch.save(z, OUT / "test_scores.pt")
        (OUT / "result.json").write_text(json.dumps(s, indent=1)); sys.exit()
    rs = rows("train") + rows("valid"); y = target(rs).numpy(); f = folds(rs)
    if step == "features": np.save(OUT / "features.npy", versions(backbone(), rs))
    x = np.load(OUT / "features.npy")
    if step == "cv":
        z = torch.zeros(len(y), 3)
        for k in range(5): z[f == k] = Head.fit_versions(x[:, f != k], y[f != k])(torch.from_numpy(x[0, f == k]))
        s = show("5-fold", z, torch.from_numpy(y), rs); same = slice(len(y) - 789, None)
        s["validation"] = show("the 789 validation X-rays", z[same], torch.from_numpy(y[same]), rs[same])
        (OUT / "cv.json").write_text(json.dumps(s, indent=1)); torch.save(z, OUT / "cv_scores.pt")
    if step == "check": (OUT / "check.json").write_text(json.dumps(check(x, y, rs, f), indent=1))
    if step == "fit": torch.save(dict(Head.fit_versions(x, y).state_dict()), OUT / "head.pt")
