"""
make_split.py - split hand-sorted crops into train/val/test (70/15/15 per grade, fixed seed), split by source photo.

    python evaluation/make_split.py raw dataset_clean    # raw/{A,B,C}/* -> dataset_clean/{train,val,test}/{A,B,C}/
    python evaluation/make_split.py --check dataset      # report counts, odd files and leaks of an existing split
    python evaluation/make_split.py --selftest

Public crack sets (CICS/Mendeley) ship each photo several times: byte copies, re-saves, 90-degree rotations and
flips. Copies in both train and test make the test score a memory test. So images are grouped by perceptual hash
(64-bit pHash of all 8 rotations/flips, Hamming distance <= MAX_HAM). A whole group goes to one split:
  train keeps every distinct copy (rotations/flips; byte copies once), val and test keep one image per group.
A group filed under more than one grade is dropped (conflicting label).
Writes manifest.csv (split, grade, file, group). The source folder is only read, never changed.
Run once. The test split is frozen after this: never tune on it.
"""
import argparse
import csv
import hashlib
import os
import random
import shutil
import tempfile
from collections import Counter, defaultdict

import numpy as np
from PIL import Image
from scipy.fft import dctn

EXT = (".png", ".jpg", ".jpeg", ".bmp")
MAX_HAM = 8      # pHash bits that may differ between copies. CICS tiles: copies 0-8, distinct photos 14+


def phashes(path):
    """64-bit pHash of the image in all 8 rotations/flips (uint64 array of 8)."""
    g = np.asarray(Image.open(path).convert("L").resize((32, 32), Image.LANCZOS), np.float32)
    out = []
    for k in range(4):
        for m in (g, g[:, ::-1]):
            d = dctn(np.rot90(m, k), norm="ortho")[:8, :8].flatten()
            bits = d > np.median(d[1:])
            out.append(int("".join("1" if b else "0" for b in bits), 2))
    return np.array(out, np.uint64)


def group(paths):
    """Group ids (list, same order as paths): images within MAX_HAM of each other in any orientation share one."""
    H = np.stack([phashes(p) for p in paths])                       # n x 8
    par = list(range(len(paths)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for i in range(len(paths) - 1):                                 # ponytail: O(n^2), fine to ~50k images
        near = np.bitwise_count(H[i + 1:] ^ H[i, 0]).min(1) <= MAX_HAM   # any orientation of j vs i upright
        for j in np.nonzero(near)[0] + i + 1:
            par[find(i)] = find(j)
    return [int(find(i)) for i in range(len(paths))]


def scan(root):
    """Every image path under root, sorted (layout root/.../<grade>/<file>)."""
    return sorted(os.path.join(dp, f) for dp, _, fs in os.walk(root) for f in fs if f.lower().endswith(EXT))


def split(src, dst, val=0.15, test=0.15, seed=0):
    if os.path.exists(dst):
        raise SystemExit(f"{dst} already exists: delete it first (re-splitting changes the test set)")
    paths = scan(src)
    grade = [os.path.basename(os.path.dirname(p)) for p in paths]
    gid = group(paths)
    members = defaultdict(list)
    for p, c, g in zip(paths, grade, gid):
        members[g].append((c, p))
    gid_of = dict(zip(paths, gid))
    rng = random.Random(seed)
    rows = []
    for cls in sorted(set(grade)):
        groups = [m for m in members.values() if {c for c, _ in m} == {cls}]
        rng.shuffle(groups)
        n_test, n_val = round(len(groups) * test), round(len(groups) * val)
        parts = dict(test=groups[:n_test], val=groups[n_test:n_test + n_val], train=groups[n_test + n_val:])
        for part, gs in parts.items():
            os.makedirs(os.path.join(dst, part, cls), exist_ok=True)
            for g in gs:
                seen = set()
                for _, p in (g if part == "train" else g[:1]):
                    with open(p, "rb") as fh:
                        h = hashlib.md5(fh.read()).hexdigest()
                    if h in seen:                                   # byte copy: would silently oversample
                        continue
                    seen.add(h)
                    name = os.path.basename(p)
                    shutil.copy2(p, os.path.join(dst, part, cls, name))
                    rows.append((part, cls, name, gid_of[p]))
        print(f"{cls}: {grade.count(cls)} files, {len(groups)} source photos  "
              + "  ".join(f"{p} {len(g)} photos" for p, g in parts.items()))
    dropped = sum(len({c for c, _ in m}) > 1 for m in members.values())
    print(f"{dropped} groups dropped (filed under more than one grade)")
    with open(os.path.join(dst, "manifest.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "grade", "file", "group"])
        w.writerows(rows)
    return check(dst)


def check(root):
    """Print counts per split/grade, unreadable or odd files, and near-duplicate groups that cross splits or grades.
    Returns the number of leaking groups (0 = clean)."""
    paths = scan(root)
    info, bad = [], []
    for p in paths:
        rel = os.path.relpath(p, root).split(os.sep)
        try:
            with Image.open(p) as im:
                im.load()
                info.append((rel[0], rel[-2], p, im.size, im.mode))
        except Exception as e:
            bad.append(f"{p}: {e}")
    print(f"unreadable: {len(bad)}", *bad[:5], sep="\n  ")
    print("size/mode:", Counter((i[3], i[4]) for i in info).most_common(6))
    counts = Counter((i[0], i[1]) for i in info)
    for s in sorted({i[0] for i in info}):
        n = {c: counts[(s, c)] for c in sorted({i[1] for i in info})}
        print(f"  {s:6s}", "  ".join(f"{c} {v} ({v / sum(n.values()):.0%})" for c, v in n.items()))
    gid = group([i[2] for i in info])
    by = defaultdict(set)
    for (s, c, *_), g in zip(info, gid):
        by[g].add((s, c))
    cross_split = sum(len({s for s, _ in v}) > 1 for v in by.values())
    cross_grade = sum(len({c for _, c in v}) > 1 for v in by.values())
    sizes = Counter(gid)
    print(f"{len(info)} images, {len(by)} source photos (pHash groups)")
    for s in sorted({i[0] for i in info}):
        rep = sum(1 for (si, *_), g in zip(info, gid) if si == s and sizes[g] > 1)
        print(f"  {s}: {rep} images have a near-copy somewhere in the dataset")
    print(f"leaks: {cross_split} groups span more than one split, {cross_grade} span more than one grade")
    return cross_split + cross_grade + len(bad)


def selftest():
    rng = np.random.default_rng(0)
    pics = [Image.fromarray(rng.integers(0, 255, (48, 48), np.uint8)).resize((96, 96)) for _ in range(9)]
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "raw")
        for cls in "AB":
            os.makedirs(os.path.join(src, cls))
        for i in range(8):                                              # A: 8 photos, 0 has a rotated+flipped copy
            pics[i].save(os.path.join(src, "A", f"{i}.png"))
        pics[0].rotate(90).transpose(Image.FLIP_LEFT_RIGHT).save(os.path.join(src, "A", "0rot.jpg"), quality=90)
        pics[0].resize((80, 80)).save(os.path.join(src, "B", "0small.png"))  # resized copy under another grade
        pics[8].save(os.path.join(src, "B", "8.png"))
        shutil.copy(os.path.join(src, "A", "1.png"), os.path.join(src, "A", "1copy.png"))  # byte copy: kept once
        g = group(scan(src))
        assert len(set(g)) == 9, g                                      # 9 photos: 0 and its 2 copies -> 1 group
        assert split(src, os.path.join(d, "out")) == 0                  # conflict dropped, no leaks
        names = [r[2] for r in csv.reader(open(os.path.join(d, "out", "manifest.csv")))][1:]
        assert "0.png" not in names and "0rot.jpg" not in names and len(names) == 8, names
        assert os.path.exists(os.path.join(src, "A", "0rot.jpg"))       # source untouched
    print("selftest: ALL PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check", metavar="DIR", help="audit an existing split folder and exit")
    ap.add_argument("src", nargs="?", help="folder with one subfolder per grade, e.g. raw/A raw/B raw/C")
    ap.add_argument("dst", nargs="?", help="output, e.g. dataset_clean")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.check:
        raise SystemExit(1 if check(a.check) else 0)
    elif not (a.src and a.dst):
        ap.error("src and dst are required")
    else:
        split(a.src, a.dst)
