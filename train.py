import argparse, json, math, time
from pathlib import Path

import torch
import torch.nn.functional as F

from common import DEVICE, Net, augment, cover_edges, load, plain, scores

p = argparse.ArgumentParser()
p.add_argument("model"); p.add_argument("--epochs", type=int, default=10)
p.add_argument("--batch", type=int, default=32); p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--limit", type=int, default=0); p.add_argument("--out", default=""); p.add_argument("--cover", action="store_true")
a = p.parse_args()
torch.manual_seed(7)
out = Path("runs") / (a.out or a.model); out.mkdir(parents=True, exist_ok=True)

x, y, _ = load("train"); vx, vy, _ = load("valid")
if a.limit: x, y, vx, vy = x[:: len(x) // a.limit], y[:: len(y) // a.limit], vx[::8], vy[::8]
weight = (len(y) / 3 / torch.bincount(y, minlength=3)).to(DEVICE)
print(f"{a.model}: {len(y)} train, {len(vy)} valid, class weights {[round(w, 2) for w in weight.tolist()]}", flush=True)

model = Net(a.model).to(DEVICE)
head = [q for n, q in model.named_parameters() if n.startswith(("net.head", "net.classifier"))]
body = [q for n, q in model.named_parameters() if not n.startswith(("net.head", "net.classifier"))]
opt = torch.optim.AdamW([{"params": body, "lr": a.lr}, {"params": head, "lr": a.lr * 5}], weight_decay=0.05)
steps, warm = a.epochs * (len(y) // a.batch), len(y) // a.batch // 2
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / max(1, warm)) * (0.5 + 0.5 * math.cos(math.pi * s / steps)))


@torch.no_grad()
def predict(x):
    model.eval()
    return torch.cat([model(plain(b.to(DEVICE).float() / 255)).softmax(1).cpu() for b in x.split(64)])


best, history = 0, []
for epoch in range(1, a.epochs + 1):
    model.train(); t, total = time.time(), 0.0
    order = torch.randperm(len(y))
    for i in range(len(y) // a.batch):
        k = order[i * a.batch : (i + 1) * a.batch]
        b = x[k].to(DEVICE).float() / 255
        loss = F.cross_entropy(model(augment(cover_edges(b) if a.cover else b)), y[k].to(DEVICE), weight=weight, label_smoothing=0.05)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        total += loss.detach()
    s = scores(predict(vx), vy)
    s.update(epoch=epoch, loss=float(total) / (len(y) // a.batch), seconds=round(time.time() - t)); history.append(s)
    mark = ""
    if s["balanced"] > best:
        best, mark = s["balanced"], "  <- best"
        torch.save(model.state_dict(), out / "best.pt")
    print(f"epoch {epoch}: loss {s['loss']:.3f}  valid accuracy {s['accuracy']:.1%}  balanced {s['balanced']:.1%}  "
          f"bact/healthy/viral {' '.join(f'{r:.0%}' for r in s['recall'])}  {s['seconds']}s{mark}", flush=True)
    json.dump(history, open(out / "history.json", "w"), indent=1)
