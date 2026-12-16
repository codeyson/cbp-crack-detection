"""
train.py - train one design and record its training time (Manufacturability). Run in Colab, same GPU for all 3.

    python evaluation/train.py --design d1 --data dataset --epochs 30
    python evaluation/train.py --design d2 --data dataset --epochs 30
    python evaluation/train.py --design d3 --data dataset --epochs 30

Stage 2, fine-tune the CICS weights on rig crops (time goes to results/finetune/training_time.csv):

    python evaluation/train.py --design d1 --data rig_split --init models/d1_msa_mobilenet.pth --out models_rig --lr 1e-4

Training Time (s) = End Time - Start Time, from time.perf_counter() around train().
Pretrained weights are downloaded BEFORE the timer starts, so download speed is not counted.
"""
import argparse
import csv
import datetime
import os
import platform
import time

import torch

import designs
from designs import ALL

HERE = os.path.dirname(os.path.abspath(__file__))


def append_row(path, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    if not new:
        with open(path) as f:
            header = f.readline().strip().split(",")
        if header != list(row):   # columns changed: appending would shift values under the wrong headers
            raise SystemExit(f"{path} has old columns: rename it (e.g. to .old) and run again")
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def run(design, data, epochs, imgsz=None, batch=32, out="models", results=f"{HERE}/results", pretrained=True, init=None, lr=1e-3,
        seed=0):
    imgsz = imgsz or designs.IMGSZ[design]
    if pretrained and not init:
        designs.build(design, pretrained=True)   # download/cache ImageNet weights outside the timer
    start = time.perf_counter()
    weights = designs.train(design, data, epochs=epochs, imgsz=imgsz, out=out, batch=batch, pretrained=pretrained,
                            init=init, lr=lr, seed=seed)
    end = time.perf_counter()
    row = dict(design=design, model=ALL[design], training_time_s=round(end - start, 2), epochs=epochs,
               imgsz=imgsz, batch=batch, n_train=sum(len(fs) for _, _, fs in os.walk(os.path.join(data, "train"))),
               hardware=torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor(),
               device=platform.node(), weights=weights, when=datetime.datetime.now().isoformat(timespec="seconds"))
    append_row(os.path.join(results, "training_time.csv"), row)
    print(f"{design}: training time {row['training_time_s']} s on {row['hardware']} -> {weights}")
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True, choices=ALL)
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, help="default: the design's own input size (designs.IMGSZ)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default="models")
    ap.add_argument("--init", help="weights to fine-tune from (stage 2: the CICS-trained .pth)")
    ap.add_argument("--lr", type=float, default=1e-3, help="1e-4 suits fine-tuning")
    ap.add_argument("--seed", type=int, default=0, help="ablation: 0, 1, 2")
    a = ap.parse_args()
    run(a.design, a.data, a.epochs, a.imgsz, a.batch, a.out, init=a.init, lr=a.lr, seed=a.seed,
        results=os.path.join(HERE, "results", "finetune") if a.init else os.path.join(HERE, "results"))
