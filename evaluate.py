"""Pick the winner on validation X-rays, then score it on the test set."""
import json, sys
from pathlib import Path

import numpy as np
import torch

from common import DEVICE, LABELS, Net, load, plain, scores


@torch.no_grad()
def predict(name, x):
    model = Net("convnext" if name.startswith("convnext") else name, pretrained=False)
    model.load_state_dict(torch.load(f"runs/{name}/best.pt", map_location="cpu", weights_only=True))
    model.to(DEVICE).eval()
    return torch.cat([model(plain(b.to(DEVICE).float() / 255)).softmax(1).cpu() for b in x.split(32)])


def interval(correct, groups, n=2000):
    """95% range, resampling whole patients because one child can have many X-rays."""
    rng, ids = np.random.default_rng(0), np.unique(groups)
    hits = np.array([correct[groups == g].sum() for g in ids]); size = np.array([(groups == g).sum() for g in ids])
    k = rng.integers(0, len(ids), (n, len(ids)))
    return np.percentile(hits[k].sum(1) / size[k].sum(1), [2.5, 97.5]).tolist()


if __name__ == "__main__":
    names = sys.argv[1:] or ["convnext", "xray-densenet"]
    vx, vy, _ = load("valid")
    valid = {n: scores(predict(n, vx), vy) for n in names}
    for n, s in valid.items():
        print(f"valid  {n}: accuracy {s['accuracy']:.1%}, balanced {s['balanced']:.1%}")
    winner = max(names, key=lambda n: valid[n]["balanced"])
    x, y, rs = load("test")
    p = predict(winner, x); s = scores(p, y); pred = p.argmax(1)
    s["range95"] = interval((pred == y).numpy(), np.array([r["patient"] + r["label"] for r in rs]))
    sick, called = y != 1, pred != 1
    s["sick_found"] = (called & sick).sum().item() / sick.sum().item()
    s["healthy_cleared"] = (~called & ~sick).sum().item() / (~sick).sum().item()
    both = sick & called
    s["type_accuracy_when_sick_found"] = (pred[both] == y[both]).float().mean().item()
    print(f"\nTEST  {winner}: {s['accuracy']:.1%} of {len(y)} (95% range {s['range95'][0]:.1%} to {s['range95'][1]:.1%}), balanced {s['balanced']:.1%}")
    print("rows = truth, columns = called", LABELS); [print(f"  {l:10}", r) for l, r in zip(LABELS, s["matrix"])]
    print(f"sick found {s['sick_found']:.1%} | healthy cleared {s['healthy_cleared']:.1%} | right type when sick {s['type_accuracy_when_sick_found']:.1%}")
    Path(f"runs/{winner}/result.json").write_text(json.dumps(dict(winner=winner, valid=valid, test=s), indent=1))
    torch.save(dict(probs=p, y=y, files=[r["file"] for r in rs]), f"runs/{winner}/test_predictions.pt")
