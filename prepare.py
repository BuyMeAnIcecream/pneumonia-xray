"""Index the X-rays: label, patient, size, hashes. Also cache small copies for fast training."""
import csv, hashlib, re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

RAW, CACHE = Path("data/raw/chest_xray"), Path("data/cache")
SHORT_SIDE = 320


def parse(path):
    name = path.stem
    if m := re.match(r"person(\d+)_(bacteria|virus)_", name):
        return {"bacteria": "bacterial", "virus": "viral"}[m[2]], f"person{m[1]}"
    m = re.match(r"((?:NORMAL\d+-)?IM-\d+)-", name)
    return "healthy", m[1]


def one(path):
    label, patient = parse(path)
    raw = path.read_bytes()
    im = Image.open(path)
    mode, (w, h) = im.mode, im.size
    scale = SHORT_SIDE / min(w, h)
    im.draft("L", (round(w * scale), round(h * scale)))
    im = im.convert("L")
    small = im.resize((max(SHORT_SIDE, round(w * scale)), max(SHORT_SIDE, round(h * scale))), Image.LANCZOS)
    split = path.parts[-3]
    out = CACHE / split / label / (path.stem + ".jpg")
    out.parent.mkdir(parents=True, exist_ok=True)
    small.save(out, quality=95)
    g = np.asarray(small.resize((17, 16), Image.LANCZOS), dtype=np.int16)
    dhash = np.packbits(g[:, 1:] > g[:, :-1]).tobytes().hex()  # 256-bit: survives re-saving and resizing
    return dict(file=str(out), split=split, label=label, patient=patient, width=w, height=h, mode=mode,
                brightness=round(float(np.asarray(small).mean()), 1), sha=hashlib.sha256(raw).hexdigest(), dhash=dhash)


if __name__ == "__main__":
    files = sorted(RAW.rglob("*.jpeg"))
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(one, files, chunksize=32))
    with open("data/index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
    print(len(rows), "indexed")
