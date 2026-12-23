"""Contact sheet: random test X-rays next to the parts the model's answer rests on."""
import sys

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from common import LABELS, load, plain
from explain import heat_map, load_model

SURFACE, INK, MUTED, HEAT = "#141413", "#f2f0ea", "#a3a19a", "#ff9d42"
GLOW = LinearSegmentedColormap.from_list("glow", [(0, HEAT + "00"), (0.35, HEAT + "59"), (1, HEAT + "d9")])
PER_ROW = 4

RUN = sys.argv[1] if len(sys.argv) > 1 else "foundation"
x, y, rs = load("test")
g = torch.Generator().manual_seed(3)  # random picks, not the prettiest ones
k = torch.cat([(y == c).nonzero()[:, 0][torch.randperm(int((y == c).sum()), generator=g)[:PER_ROW]] for c in (1, 0, 2)])
if RUN == "foundation":
    import foundation as fm
    small = torch.from_numpy(np.stack([fm.read((fm.original(rs[j]), 1, 1, None)) for j in k.tolist()])).float() / 255
    head = fm.Head(**torch.load(fm.OUT / "head.pt", weights_only=True)).to(fm.DEVICE)
    maps, ans = map(torch.cat, zip(*[fm.heat_map(fm.backbone(), head, b) for b in small.split(6)])); p = None  # this model gives answers, not percentages
else:
    maps, ans, p = heat_map(load_model(RUN), plain(x[k].float() / 255))

plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "sans-serif"], "text.color": INK})
fig = plt.figure(figsize=(17, 7.6), facecolor=SURFACE)
fig.text(0.02, 0.95, "What the model's answer rests on", fontsize=20, weight="bold")
fig.text(0.02, 0.91, "Each pair: the X-ray, then the same X-ray with the strongest evidence for the model's answer in orange. Brighter means stronger, "
         "compared only within that X-ray.", fontsize=11.5, color=MUTED)
for i, j in enumerate(k.tolist()):
    row, col = divmod(i, PER_ROW)
    im = np.asarray(Image.open(rs[j]["file"])); h, w = im.shape
    m = maps[i].clamp(min=0); lo = m.quantile(0.8)
    m = ((m - lo) / (m.max() - lo)).clamp(0, 1).numpy()
    m = np.asarray(Image.fromarray(m).resize((w, h), Image.BICUBIC)).clip(0, 1)
    left, top = 0.02 + col * 0.245, 0.845 - row * 0.29
    for q in (0, 1):
        a = fig.add_axes([left + q * 0.114, top - 0.24, 0.112, 0.24]); a.axis("off"); a.set_anchor("NW")
        a.imshow(im, cmap="gray", vmin=0, vmax=255)
        if q: a.imshow(m, cmap=GLOW, vmin=0, vmax=1)
    ok = ans[i] == y[j]
    fig.text(left, top + 0.012, f"Actually {LABELS[y[j]]}", fontsize=11.5)
    fig.text(left + 0.114, top + 0.012, f"{'✓' if ok else '✗'} Says {LABELS[ans[i]]}" + ("" if p is None else f", {p[i, ans[i]]:.0%}"), fontsize=11.5, weight="normal" if ok else "bold", family=["Helvetica Neue", "Arial Unicode MS", "DejaVu Sans"])
fig.savefig(f"runs/heatmaps_{RUN}.png", dpi=110, facecolor=SURFACE)
