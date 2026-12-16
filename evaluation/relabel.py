"""
relabel.py - give images Type A/B/C by the revised crack criteria (crack_length.crack_type):
A no crack; B longest crack <= 1/3 of the block dimension it runs along; C longer.

    python evaluation/relabel.py dataset_clean dataset_rule     # CICS split -> same split, Types by the rule
    python evaluation/relabel.py --suggest captures raw_rig      # rig *_crop.png -> raw_rig/{A,B,C}/ to check by eye
    python evaluation/relabel.py --selftest

CICS (stage 1, pre-training): the tile stands in for the block (330 px both ways), so the labels are a proxy.
  - CICS "no crack" stays A (the publisher checked it by eye; U-Net hits there are mostly pores).
  - CICS "simple" and "multibranched" become B or C by the measured longest crack. If the U-Net finds no crack
    (faint hairlines), the photo is left out: the rule cannot be applied without a measurement.
  - One measurement per photo (pHash group from manifest.csv), so every copy of a photo gets the same Type.
  - The split is kept as make_split made it, so no photo moves between train, val and test.
Rig (stage 2, fine-tune and test): suggestions only. Check every image by eye, move wrong ones to the right
folder, then split with make_split.py. The block is the whole crop (YOLO box); the crack is measured inside the
same interior block_detect uses (10% in from each side), so bevels and edges do not count as cracks.
Writes labels.csv (one row per measured photo) in the output folder. Source folders are only read.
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


def relabel(src, dst, measure):
    if os.path.exists(dst):
        raise SystemExit(f"{dst} already exists: delete it first")
    rows = list(csv.DictReader(open(os.path.join(src, "manifest.csv"))))
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    log, moved = [], Counter()
    for gid, members in groups.items():
        first = members[0]
        t, ratio, px = measure(os.path.join(src, first["split"], first["grade"], first["file"]))
        new, note = t, ""
        if first["grade"] == "A":
            new, note = "A", ("" if t == "A" else f"CICS no-crack, U-Net measured {t}: check")
        elif t == "A":
            new, note = None, "CICS cracked, U-Net found no crack: left out"
        log.append((first["split"], first["grade"], first["file"], gid, new or "-", round(ratio, 3), round(px, 1), note))
        for r in members:
            moved[(r["split"], r["grade"], new or "-")] += 1
            if new:
                os.makedirs(os.path.join(dst, r["split"], new), exist_ok=True)
                shutil.copy2(os.path.join(src, r["split"], r["grade"], r["file"]),   # CICS reuses names across folders:
                             os.path.join(dst, r["split"], new, f'{r["grade"]}_{r["file"]}'))   # prefix keeps both
    write_log(dst, log, ["split", "cics_class", "file", "group", "type", "ratio", "longest_px", "note"])
    print("images: (split, CICS folder, new Type) -> count   '-' = left out")
    for k in sorted(moved):
        print(f"  {k}: {moved[k]}")
    return moved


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
    print(f"{len(files)} crops -> {dst}: {dict(Counter(r[1] for r in log))}. Check every one by eye before training.")


def write_log(dst, rows, header):
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(dst, "labels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def selftest():
    import tempfile
    fake = {"a.png": ("C", 0.9, 300.0), "b1.png": ("C", 0.5, 165.0), "b2.png": ("B", 0.2, 66.0), "c.png": ("A", 0, 0)}
    measure = lambda path, edge_frac=0.0: fake[os.path.basename(path)]
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "clean")
        layout = [("train", "A", "a.png", "1"), ("train", "B", "b1.png", "2"), ("train", "B", "b1rot.png", "2"),
                  ("test", "B", "b2.png", "3"), ("val", "C", "c.png", "4"), ("train", "C", "b1.png", "5")]
        for split, g, f, _ in layout:
            os.makedirs(os.path.join(src, split, g), exist_ok=True)
            open(os.path.join(src, split, g, f), "w").close()
        with open(os.path.join(src, "manifest.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["split", "grade", "file", "group"])
            w.writerows(layout)
        relabel(src, os.path.join(d, "rule"), measure)
        got = sorted(os.path.relpath(os.path.join(dp, f), os.path.join(d, "rule")).replace(os.sep, "/")
                     for dp, _, fs in os.walk(os.path.join(d, "rule")) for f in fs if f != "labels.csv")
        assert got == ["test/B/B_b2.png", "train/A/A_a.png", "train/C/B_b1.png", "train/C/B_b1rot.png", "train/C/C_b1.png"], got
        # A stays A; B photo with a long crack -> C, its rotated copy follows; C with no crack left out;
        # B/b1.png and C/b1.png both land in C/ without overwriting each other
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
        relabel(a.src, a.dst, measurer())
