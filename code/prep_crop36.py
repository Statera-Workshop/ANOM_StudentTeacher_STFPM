"""prep_crop36.py - object crops of FashionLetters36 (VOC layout) -> data/crop36_64.npz. CPU, about 1-2 min.

    python p1/prep_crop36.py --fl36 <data_root>/Physical_AI/datasets/FashionLetters36

Every box of trainval / test is cropped, padded to a square on the black background, resized to 64 x 64 grayscale.
meta: class names (sorted), and which classes are Fashion-MNIST (normal set of the anomaly jobs) vs letters.
"""
import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA  # noqa: E402


def boxes(xml):
    r = ET.parse(xml).getroot()
    for o in r.findall("object"):
        b = o.find("bndbox")
        yield o.find("name").text.strip(), [int(float(b.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fl36", default="<data_root>/Physical_AI/datasets/FashionLetters36")
    ap.add_argument("--size", type=int, default=64)
    a = ap.parse_args()
    root = Path(a.fl36)
    split_file = {s: root / "ImageSets" / "Main" / f"{s}.txt" for s in ("trainval", "test")}
    for s, f in split_file.items():
        if not f.exists():
            raise SystemExit(f"STOP: {f} not found - is {root} the FashionLetters36 VOC folder?")
    items = {s: [] for s in split_file}
    for s, f in split_file.items():
        for i in f.read_text().split():
            im = Image.open(root / "JPEGImages" / f"{i}.jpg").convert("L")
            for name, (x1, y1, x2, y2) in boxes(root / "Annotations" / f"{i}.xml"):
                c = im.crop((x1, y1, x2, y2))
                w, h = c.size
                sq = Image.new("L", (max(w, h),) * 2, 0)
                sq.paste(c, ((max(w, h) - w) // 2, (max(w, h) - h) // 2))
                items[s].append((np.asarray(sq.resize((a.size, a.size), Image.BILINEAR), np.uint8), name))
    names = sorted({n for s in items for _, n in items[s]})
    letters = [n for n in names if len(n) == 1]
    normal = [n for n in names if len(n) > 1] if letters else names[:10]
    meta = dict(classes=names, normal_classes=normal, rule="fashion = names longer than one character"
                if letters else "fallback: first 10 sorted names", size=a.size, source=str(root))
    out = {"meta": json.dumps(meta)}
    for s, key in (("trainval", "train"), ("test", "test")):
        out[f"x_{key}"] = np.stack([x for x, _ in items[s]])
        out[f"y_{key}"] = np.array([names.index(n) for _, n in items[s]], np.int64)
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA / f"crop36_{a.size}.npz", **out)
    print(f"classes {len(names)} (normal {len(normal)}: {normal[:4]}...) | train {len(out['x_train'])} | "
          f"test {len(out['x_test'])} -> {DATA / f'crop36_{a.size}.npz'}")
    print("PREP: OK" if len(names) == 36 else f"PREP: CHECK - {len(names)} classes, expected 36")


if __name__ == "__main__":
    main()
