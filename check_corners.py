"""How much does a model lean on image corners? Validation X-rays only. Usage: check_corners.py run [run ...]"""
import sys

import torch

from common import DEVICE, LABELS, free, load, plain, scores
from explain import heat_map, load_model

S = 48
x, y, _ = load("valid"); img = plain(x.float() / 255); del x
g = torch.Generator().manual_seed(5)
donor = torch.empty_like(y)  # for every X-ray, a random one with a different label
for c in range(3):
    pool = (y != c).nonzero()[:, 0]; w = (y == c).nonzero()[:, 0]
    donor[w] = pool[torch.randint(len(pool), (len(w),), generator=g)]
corners = [(0, 0), (0, 224 - S), (224 - S, 0), (224 - S, 224 - S)]
lungs = [(56, 50), (56, 126), (110, 50), (110, 126)]


def swap(boxes):
    z = img.clone()
    for a, b in boxes: z[:, :, a : a + S, b : b + S] = img[donor][:, :, a : a + S, b : b + S]
    return z


@torch.no_grad()
def run(model, x):
    out = torch.cat([model(b.to(DEVICE)).cpu() for b in x.split(32)]); free()
    return out.softmax(1)


for name in sys.argv[1:]:
    model = load_model(name); p = run(model, img); ans = p.argmax(1); s = scores(p, y); sick = ans != 1
    print(f"\n{name}: accuracy {s['accuracy']:.1%}, balanced {s['balanced']:.1%}, " + ", ".join(f"{l} {r:.0%}" for l, r in zip(LABELS, s["recall"])))
    print("  sick called healthy", ((y != 1) & (ans == 1)).sum().item(), "of", (y != 1).sum().item(), "| matrix", s["matrix"])
    for tag, boxes in {"corners": corners, "top-left corner only": corners[:1], "lungs (control)": lungs}.items():
        q = run(model, swap(boxes)); pull = (q - p).gather(1, y[donor][:, None])[:, 0]
        print(f"  swap in {tag} from a different-label X-ray: answers changed {(q.argmax(1) != ans).float().mean():.1%}, "
              f"pull towards the donor's label {pull.mean():+.3f}, accuracy {scores(q, y)['accuracy']:.1%}")
    maps = []
    for b in img.split(16): maps.append(heat_map(model, b)[0]); free()
    m = torch.cat(maps); top = 0.5 * m.amax((1, 2))
    hot = torch.stack([m[:, a : a + S, b : b + S].amax((1, 2)) >= top for a, b in corners], 1)
    tl, some = hot[:, 0].float(), hot.any(1).float()
    print(f"  glowing top-left corner: sick {tl[sick].mean():.0%} (viral answers {tl[ans == 2].mean():.0%}) | any corner: sick {some[sick].mean():.0%}, healthy {some[~sick].mean():.0%}", flush=True)
