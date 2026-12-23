"""Data, models and augmentation shared by training, evaluation and heatmaps."""
import csv, random

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

LABELS = ["bacterial", "healthy", "viral"]
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
STORE, SIZE = 256, 224


def free():
    if DEVICE == "mps":
        torch.mps.empty_cache()


def rows(split):
    """split: train, valid or test. Validation is 15% of the training *patients*, never the test set."""
    everything = list(csv.DictReader(open("data/index.csv")))
    if split == "test":
        return [r for r in everything if r["split"] == "test"]
    out, seen = [], set()
    for r in everything:  # drop byte-identical copies
        if r["split"] == "train" and r["sha"] not in seen:
            seen.add(r["sha"]); out.append(r)
    # The same person number appears under both pneumonia types. It may or may not be
    # the same child, so all images with one number stay on the same side.
    patients = sorted({r["patient"] for r in out})
    random.Random(7).shuffle(patients)
    held = set(patients[: round(len(patients) * 0.15)])
    return [r for r in out if (r["patient"] in held) == (split == "valid")]


def load(split):
    rs = rows(split)
    x = np.stack([np.asarray(Image.open(r["file"]).resize((STORE, STORE), Image.BILINEAR)) for r in rs])
    return torch.from_numpy(x)[:, None], torch.tensor([LABELS.index(r["label"]) for r in rs]), rs


def augment(x):
    """Random framing, tilt and exposure on the GPU. No mirroring: the heart belongs on one side."""
    n, d = len(x), x.device
    u = lambda lo, hi: torch.rand(n, device=d) * (hi - lo) + lo
    a, sx, sy = u(-10, 10) * torch.pi / 180, u(0.65, 1.1), u(0.65, 1.1)
    tx, ty = u(-1, 1) * (1.05 - sx).clamp(min=0), u(-1, 1) * (1.05 - sy).clamp(min=0)
    theta = torch.stack([torch.stack([sx * a.cos(), -sy * a.sin(), tx], 1),
                         torch.stack([sx * a.sin(), sy * a.cos(), ty], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, (n, 1, SIZE, SIZE), align_corners=False), align_corners=False)
    x = x.clamp(min=1e-4) ** u(0.7, 1.4)[:, None, None, None]
    m = x.mean((2, 3), keepdim=True)
    return ((x - m) * u(0.7, 1.3)[:, None, None, None] + m + u(-0.15, 0.15)[:, None, None, None]).clamp(0, 1)


def cover_edges(x, p=0.8):
    """Make corners and edges useless as clues: overwrite them with another X-ray's, or with flat gray.

    Each side loses a random strip (up to 12%) and each corner a random box (up to 28%).
    """
    n, _, h, w = x.shape; d = x.device
    yy = (torch.arange(h, device=d) + 0.5)[None, :, None] / h
    xx = (torch.arange(w, device=d) + 0.5)[None, None, :] / w
    r = lambda hi: torch.rand(n, 1, 1, device=d) * hi
    m = (yy < r(0.12)) | (yy > 1 - r(0.12)) | (xx < r(0.12)) | (xx > 1 - r(0.12))
    for a in (yy, 1 - yy):
        for b in (xx, 1 - xx):
            m = m | ((a < r(0.28)) & (b < r(0.28)))
    m = (m & (torch.rand(n, 1, 1, device=d) < p))[:, None]
    gray = torch.rand(n, 1, 1, 1, device=d).expand_as(x)
    fill = torch.where(torch.rand(n, 1, 1, 1, device=d) < 0.7, x[torch.randperm(n, device=d)], gray)
    return torch.where(m, fill, x)


def plain(x):
    return F.interpolate(x, (SIZE, SIZE), mode="bilinear", align_corners=False, antialias=False)


class Net(nn.Module):
    """Takes a 0..1 grayscale batch and returns three scores."""

    def __init__(self, name, pretrained=True):
        super().__init__()
        self.name = name
        if name == "convnext":
            self.net = timm.create_model("convnext_nano.in12k_ft_in1k", pretrained=pretrained, num_classes=3, drop_path_rate=0.1)
        elif name == "xray-densenet":
            import torchxrayvision as xrv
            self.net = xrv.models.DenseNet(weights="densenet121-res224-all")
            self.net.op_threshs = None
            self.net.apply_sigmoid = False
            self.net.classifier = nn.Linear(self.net.classifier.in_features, 3)
        else:
            raise ValueError(name)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def forward(self, x):
        if self.name == "convnext":
            return self.net((x.expand(-1, 3, -1, -1) - self.mean) / self.std)
        return self.net((x * 2 - 1) * 1024)


def scores(probs, y):
    pred = probs.argmax(1)
    cm = torch.zeros(3, 3, dtype=torch.long)
    for t, p in zip(y.tolist(), pred.tolist()):
        cm[t, p] += 1
    recall = cm.diag() / cm.sum(1)
    return dict(accuracy=(pred == y).float().mean().item(), balanced=recall.mean().item(), recall=recall.tolist(), matrix=cm.tolist())
