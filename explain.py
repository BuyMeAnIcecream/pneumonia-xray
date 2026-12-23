"""Heat maps: which parts of the X-ray the answer rests on.

heat_map blends two depths of the network (HiResCAM at 7x7 and 14x14). cover_map hides one small
patch at a time; it sounds more direct but scored worse in check_maps.py, because the model can
lean on the rest of the lungs when a single patch is missing.
"""
import torch
import torch.nn.functional as F

from common import DEVICE, SIZE, Net


def load_model(run="convnext", name="convnext"):
    m = Net(name, pretrained=False)
    m.load_state_dict(torch.load(f"runs/{run}/best.pt", map_location="cpu", weights_only=True))
    return m.to(DEVICE).eval()


def blur(x, sigma):
    r = int(3 * sigma); k = torch.arange(-r, r + 1, device=x.device).float()
    k = (-(k**2) / (2 * sigma**2)).exp(); k /= k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k[None, None, None])
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k[None, None, :, None])


def margin(logits, c):
    """Log-odds of class c against the other two. Does not saturate the way percentages do."""
    rest = [i for i in range(logits.shape[1]) if i != c]
    return logits[:, c] - logits[:, rest].logsumexp(1)


def heat_map(model, x):
    """x: Nx1xSIZExSIZE in 0..1. Returns signed NxSIZExSIZE maps (positive = evidence for the answer),
    each in units of its own spread, plus the answers and probabilities."""
    keep = {}
    hooks = [model.net.stages[s].register_forward_hook(lambda m, i, o, s=s: keep.update({s: o})) for s in (2, 3)]
    logits = model(x.to(DEVICE).requires_grad_())
    [h.remove() for h in hooks]
    c = logits.argmax(1)
    rest = logits.masked_fill(F.one_hot(c, logits.shape[1]).bool(), -torch.inf).logsumexp(1)
    grads = torch.autograd.grad((logits.gather(1, c[:, None])[:, 0] - rest).sum(), [keep[2], keep[3]])
    total = 0
    for g, s in zip(grads, (2, 3)):
        m = F.interpolate((g * keep[s]).sum(1, keepdim=True), (SIZE, SIZE), mode="bicubic", align_corners=False)[:, 0]
        total = total + (m - m.mean((1, 2), keepdim=True)) / m.std((1, 2), keepdim=True)
    return total.detach().cpu(), c.cpu(), logits.softmax(1).detach().cpu()


def gradcam(model, x):
    """Standard Grad-CAM, kept as the baseline that check_maps.py compares against."""
    layer = model.net.stages[-1] if model.name == "convnext" else model.net.features
    keep = {}
    hook = layer.register_forward_hook(lambda m, i, o: keep.update(a=o))
    out = model(x.requires_grad_()); hook.remove()
    pick = out.argmax(1)
    g = torch.autograd.grad(out.gather(1, pick[:, None]).sum(), keep["a"])[0]
    cam = F.relu((g.mean((2, 3), keepdim=True) * keep["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, x.shape[-2:], mode="bicubic", align_corners=False).clamp(min=0)
    return (cam / cam.amax((2, 3), keepdim=True).clamp(min=1e-8)).detach().cpu()[:, 0], out.softmax(1).detach().cpu()


@torch.no_grad()
def patch_masks(sigma, step):
    c = torch.arange(step / 2, SIZE, step, device=DEVICE); g = torch.arange(SIZE, device=DEVICE).float()
    line = (-((g[None] - c[:, None]) ** 2) / (2 * sigma**2)).exp()
    return (line[:, None, :, None] * line[None, :, None, :]).flatten(0, 1)[:, None]


@torch.no_grad()
def cover_map(model, x, sigmas=(12, 20), step=16, batch=64):
    """x: one image, 1x1xSIZExSIZE in 0..1. Returns a signed SIZExSIZE map and the answer."""
    x = x.to(DEVICE); logits = model(x); c = logits.argmax(1).item(); start = margin(logits, c)
    fill, total = blur(x, 24), 0  # blurring removes lung detail but keeps overall brightness
    for s in sigmas:
        m = patch_masks(s, step)
        drop = torch.cat([start - margin(model(x * (1 - q) + fill * q), c) for q in m.split(batch)])
        total = total + (drop[:, None, None, None] * m).sum(0) / m.sum(0) / len(sigmas)
    return total[0].cpu(), c, logits.softmax(1)[0].cpu()
