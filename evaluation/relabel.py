"""
relabel.py - prepare the labels of both training stages.

    python evaluation/relabel.py dataset_clean dataset_crack     # stage 1: CICS split -> crack / no_crack
    python evaluation/relabel.py --suggest captures raw_rig      # stage 2: rig *_crop.png -> raw_rig/{A,B,C}/ to check
    python evaluation/relabel.py --selftest

CICS (stage 1, pre-training): the publisher's "no crack" folder (A) -> no_crack, "simple" (B) and "multibranched" (C)
-> crack. No Types: a CICS tile is a close-up with no block side, and the DeepCrack U-Net measures its cracks far too
short (of 30 test tiles it called Type B, about 22 have a crack longer than 1/3; docs/adr/0003).
The split is kept as make_split made it, so no photo moves between train, val and test.
Rig (stage 2, Type A/B/C): suggestions only, and the U-Net tends to measure too short, so a real C can land in B.
Measure every crack by hand, move wrong images to the right folder, then split with make_split.py. The block is the
whole crop (YOLO box); the crack is measured inside the same interior block_detect uses (10% in from each side), so
bevels and edges do not count as cracks.
Writes labels.csv (stage 2) in the output folder. Source folders are only read.
"""
import argparse
import csv
import os
import shutil
import sys
from collections import Counter

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from crack_length import crack_length_mm, crack_type   # noqa: E402

CKPT = os.path.join(os.path.dirname(HERE), "models", "unet_efficientnet-b0_best.pth")


def measurer(ckpt=CKPT, thresh=0.5):
    """path -> (type, ratio, longest_px), U-Net mask + crack_type. edge_frac > 0: crack only counted in the interior."""
    from infer import load_predict_fn, predict_tiled
    fn, _ = load_predict_fn(ckpt, "efficientnet-b0")

    def measure(path, edge_frac=0.0):
        rgb = np.asarray(Image.open(path).convert("RGB"))
        h, w = rgb.shape[:2]
        region = None
        if edge_frac:                                     # same interior as block_detect.detect_blocks
            ey, ex = max(6, int(edge_frac * h)), max(6, int(edge_frac * w))
            region = np.zeros((h, w), bool)
            region[ey:-ey, ex:-ex] = True
        res = crack_length_mm(predict_tiled(rgb, fn) > thresh, 1.0, valid_region=region)
        t, ratio = crack_type(res, w, h)
        return t, ratio, res["longest_px"]
    return measure


def crack_classes(src, dst):
    """src/{train,val,test}/{A,B,C}/ (CICS folders) -> dst/{train,val,test}/{no_crack,crack}/. Returns the counts."""
    if os.path.exists(dst):
        raise SystemExit(f"{dst} already exists: delete it first")
    n = Counter()
    for split in ("train", "val", "test"):
        for g, new in dict(A="no_crack", B="crack", C="crack").items():
            os.makedirs(os.path.join(dst, split, new), exist_ok=True)
            for f in os.listdir(os.path.join(src, split, g)):
                shutil.copy2(os.path.join(src, split, g, f),       # CICS reuses names across folders:
                             os.path.join(dst, split, new, f"{g}_{f}"))   # the prefix keeps both
                n[split, new] += 1
    for k in sorted(n):
        print(f"  {k}: {n[k]}")
    return n


def suggest(src, dst, measure, edge_frac=0.10):
    files = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(src) for f in fs if f.endswith("_crop.png"))
    if not files:
        raise SystemExit(f"no *_crop.png under {src}")
    log = []
    for p in files:
        t, ratio, px = measure(p, edge_frac)
        os.makedirs(os.path.join(dst, t), exist_ok=True)
        name = os.path.relpath(p, src).replace(os.sep, "_")      # keep names unique across capture folders
        shutil.copy2(p, os.path.join(dst, t, name))
        log.append((name, t, round(ratio, 3), round(px, 1)))
    write_log(dst, log, ["file", "suggested_type", "ratio", "longest_px"])
    print(f"{len(files)} crops -> {dst}: {dict(Counter(r[1] for r in log))}. Measure every crack by hand before training.")


def write_log(dst, rows, header):
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(dst, "labels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def selftest():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        src, dst = os.path.join(d, "clean"), os.path.join(d, "crack")
        for split in ("train", "val", "test"):
            for g in "ABC":
                os.makedirs(os.path.join(src, split, g))
                open(os.path.join(src, split, g, "1.png"), "w").close()     # same name in every folder
        crack_classes(src, dst)
        for split in ("train", "val", "test"):
            assert os.listdir(os.path.join(dst, split, "no_crack")) == ["A_1.png"]
            assert sorted(os.listdir(os.path.join(dst, split, "crack"))) == ["B_1.png", "C_1.png"]
    print("selftest: ALL PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--suggest", action="store_true", help="src is a folder of rig captures (*_crop.png)")
    ap.add_argument("src", nargs="?")
    ap.add_argument("dst", nargs="?")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif not (a.src and a.dst):
        ap.error("src and dst are required")
    elif a.suggest:
        suggest(a.src, a.dst, measurer())
    else:
        crack_classes(a.src, a.dst)
