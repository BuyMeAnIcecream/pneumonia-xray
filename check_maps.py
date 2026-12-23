"""Do the maps point at what the model really uses? Hide the top 15% of each map and watch the answer.

Tests the first model, runs/convnext, on validation X-rays. The ones used to choose the method are
listed in runs/check_maps.pt; if that file exists, they are left out.
"""
import sys
from pathlib import Path

import torch

from common import DEVICE, SIZE, free, load, plain
from explain import blur, gradcam, heat_map, load_model

torch.manual_seed(1)
model = load_model()
x, y, _ = load("valid")
used = torch.zeros(len(y), dtype=torch.bool)
if Path("runs/check_maps.pt").exists(): used[torch.load("runs/check_maps.pt")["picks"]] = True
pick = (~used).nonzero()[:, 0]; pick = pick[torch.randperm(len(pick))][: int(sys.argv[1]) if len(sys.argv) > 1 else 300]
img = plain(x[pick].float() / 255); n = len(img); del x


def chunks(f):
    out = []
    for b in img.split(16):
        out.append(f(b)); free()
    return out


new, ans, _ = map(torch.cat, zip(*chunks(lambda b: heat_map(model, b))))
yy, xx = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")
maps = {"new blended map": new, "old Grad-CAM": torch.cat(chunks(lambda b: gradcam(model, b.to(DEVICE))[0])),
        "always the chest centre": -((yy - 112.0) ** 2 + (xx - 112.0) ** 2).expand(n, -1, -1),
        "random blobs": torch.cat(chunks(lambda b: blur(torch.randn(len(b), 1, SIZE, SIZE), 16)[:, 0]))}
print("maps done", flush=True)


@torch.no_grad()
def run(x):
    out = torch.cat([model(b.to(DEVICE)).cpu() for b in x.split(32)]); free()
    own = out.gather(1, ans[:, None])[:, 0]
    return own - out.scatter(1, ans[:, None], -torch.inf).logsumexp(1), out.argmax(1)


start, _ = run(img); sick = ans != 1; ci = lambda d: f"{d.mean():+.2f} +/- {1.96 * d.std() / len(d) ** 0.5:.2f}"
print(n, "fresh X-rays;", sick.sum().item(), "called sick")
gray, average = img.flatten(1).median(1)[0][:, None, None, None].expand_as(img), img.mean(0, keepdim=True).expand_as(img)
keep = {}
for name, m in maps.items():
    top = (m.flatten(1) >= m.flatten(1).kthvalue(int(0.85 * SIZE * SIZE), 1, keepdim=True)[0]).view(-1, 1, SIZE, SIZE).float()
    r = [run(img * (1 - top) + f * top) for f in (gray, average)]
    keep[name] = d = start - (r[0][0] + r[1][0]) / 2; flip = sum((q[1] != ans).float() for q in r) / 2
    hot = (m[:, :48, :48].amax((1, 2)) >= 0.5 * m.amax((1, 2)))[sick].float().mean()
    print(f"{name:24} weakening sick {d[sick].mean():.2f}, healthy {d[~sick].mean():.2f} | flipped sick {flip[sick].mean():.0%}, healthy {flip[~sick].mean():.0%} | hot top-left corner {hot:.0%}", flush=True)
gap = keep["new blended map"] - keep["old Grad-CAM"]
print("new minus old: sick", ci(gap[sick]), "| healthy", ci(gap[~sick]))

h = (new[:, :48, :48].amax((1, 2)) >= 0.5 * new.amax((1, 2))) & sick
print(f"\ncover one 48x48 square, sick answers with a hot corner ({h.sum()}) vs without ({(sick & ~h).sum()})")
for name, (a, b) in {"top-left corner": (0, 0), "top-right corner": (0, 176), "lung, image left": (88, 50), "lung, image right": (88, 126)}.items():
    z = img.clone(); z[:, :, a : a + 48, b : b + 48] = gray[:, :, :48, :48]
    m, p = run(z); d = start - m
    print(f"  {name:18} hot: {ci(d[h])}, flipped {(p != ans)[h].float().mean():.0%} | not: {ci(d[sick & ~h])}, flipped {(p != ans)[sick & ~h].float().mean():.0%}")
