"""
ablation.py - the Ablation of the Proposed Design (docs/adr/0001): what each part of MSA-MobileNet adds.

    A0 MobileNetV3-Large (Base Model)   A1 + Crack Spatial Attention   A2 + Multi-Scale Fusion Head   D1 both
    3 seeds each (0, 1, 2), both training stages (CICS, then fine-tune on rig crops), same settings as train.py.

Colab (GPU), about 12 runs x (CICS + rig) training:
    python evaluation/ablation.py train --cics dataset --rig rig_split
Rig laptop (inference time must be measured on the rig CPU), copy models_ablation*/ over first:
    python evaluation/ablation.py evaluate --cics dataset --rig rig_split
    python evaluation/ablation.py summary          # -> results/ablation/summary.csv + Acceptance Gate verdict
    python evaluation/ablation.py --selftest

Acceptance Gate (on the CICS test set, means over seeds): D1 misclassification <= A0, D1 inference time <= 1.2 x A0.
Rig-test results are reported, never gated (too few crops). Results stay in results/ablation/, out of the trade-off.
"""
import argparse
import csv
import os
import statistics
import subprocess
import sys

import designs
from train import HERE

ROWS, SEEDS, MAX_SLOWDOWN = ["a0", "a1", "a2", "d1"], [0, 1, 2], 1.2
OUT = os.path.join(HERE, "results", "ablation")


def models_dir(stage, seed):
    return f"models_ablation/{stage}/seed{seed}"


def results_dir(stage, seed, root=OUT):
    return os.path.join(root, stage, f"seed{seed}")


def train_all(cics, rig, epochs=30):
    import train
    for seed in SEEDS:
        for d in ROWS:
            first = train.run(d, cics, epochs, out=models_dir("cics", seed), results=results_dir("cics", seed), seed=seed)
            train.run(d, rig, epochs, out=models_dir("rig", seed), results=results_dir("rig", seed), seed=seed,
                      init=first["weights"], lr=1e-4)


def evaluate_all(cics, rig):
    """One fresh process per model and test set (as evaluate.py --runs 1), so memory is per model."""
    for stage, data in (("cics", cics), ("rig", rig)):
        for seed in SEEDS:
            for d in ROWS:
                subprocess.run([sys.executable, os.path.join(HERE, "evaluate.py"), "--design", d, "--data", data,
                                "--runs", "1", "--weights", designs.weights_path(d, models_dir(stage, seed)),
                                "--results", results_dir(stage, seed)], check=True)


def c_recall(path):
    """Type C recall (%) from a confusion_<design>.csv, '' if there is no C row."""
    rows = {r[0]: r[1:] for r in csv.reader(open(path))}
    header = rows.pop("true \\ pred")
    if "C" not in rows:
        return ""
    c = [int(v) for v in rows["C"]]
    return 100 * c[header.index("C")] / sum(c)


def measure(root=OUT):
    """{stage: {design: {metric: [value per seed]}}} from the newest evaluate.py row per seed."""
    out = {}
    for stage in ("cics", "rig"):
        for seed in SEEDS:
            res = results_dir(stage, seed, root)
            if not os.path.exists(os.path.join(res, "evaluation.csv")):
                continue
            last = {r["design"]: r for r in csv.DictReader(open(os.path.join(res, "evaluation.csv")))}
            for d, r in last.items():
                m = out.setdefault(stage, {}).setdefault(d, dict(misclassification_pct=[], c_recall_pct=[],
                                                                 inference_mean_s=[]))
                m["misclassification_pct"].append(float(r["misclassification_pct"]))
                m["inference_mean_s"].append(float(r["inference_mean_s"]))
                cr = c_recall(os.path.join(res, f"confusion_{d}.csv"))
                if cr != "":
                    m["c_recall_pct"].append(cr)
    return out


def gate(cics):
    """Acceptance Gate on the CICS means: (passed, reason)."""
    mean = {d: {k: statistics.mean(v) for k, v in cics[d].items() if v} for d in ("a0", "d1")}
    mis_ok = mean["d1"]["misclassification_pct"] <= mean["a0"]["misclassification_pct"]
    slow = mean["d1"]["inference_mean_s"] / mean["a0"]["inference_mean_s"]
    reason = (f"misclassification {mean['d1']['misclassification_pct']:.2f}% vs base "
              f"{mean['a0']['misclassification_pct']:.2f}% ({'ok' if mis_ok else 'WORSE'}), "
              f"inference x{slow:.2f} ({'ok' if slow <= MAX_SLOWDOWN else 'TOO SLOW'}, limit x{MAX_SLOWDOWN})")
    return mis_ok and slow <= MAX_SLOWDOWN, reason


def summary(root=OUT):
    m, lines = measure(root), []
    for stage, rows in m.items():
        for d in ROWS:
            if d not in rows:
                continue
            row = dict(test=stage, design=d, model=designs.ALL[d], seeds=len(rows[d]["misclassification_pct"]))
            for k, v in rows[d].items():
                row[k + "_mean"] = round(statistics.mean(v), 4) if v else ""
                row[k + "_sd"] = round(statistics.stdev(v), 4) if len(v) > 1 else ""
            lines.append(row)
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lines[0]))
        w.writeheader()
        w.writerows(lines)
    for r in lines:
        print("  ".join(f"{k}={v}" for k, v in r.items()))
    passed, reason = gate(m["cics"])
    print(f"Acceptance Gate: {'PASS' if passed else 'FAIL'}: {reason}")
    return passed, lines


def selftest():
    import tempfile
    root = tempfile.mkdtemp()
    for seed in SEEDS:
        res = results_dir("cics", seed, root)
        os.makedirs(res)
        with open(os.path.join(res, "evaluation.csv"), "w", newline="") as f:
            f.write("design,misclassification_pct,inference_mean_s\n"
                    "a0,9,9\n"                                   # older row: ignored
                    f"a0,2.0,0.025\nd1,{1.5 + seed * 0.1},0.029\n")
        for d, c in (("a0", "0,14,67"), ("d1", "0,5,76")):
            with open(os.path.join(res, f"confusion_{d}.csv"), "w") as f:
                f.write(f"true \\ pred,A,B,C\nA,399,2,0\nB,2,387,0\nC,{c}\n")
    m = measure(root)
    assert m["cics"]["a0"]["misclassification_pct"] == [2.0] * 3
    assert abs(m["cics"]["d1"]["c_recall_pct"][0] - 100 * 76 / 81) < 1e-9
    passed, lines = summary(root)
    assert passed and len(lines) == 2                              # 1.6% <= 2.0%, x1.16 <= x1.2
    assert not gate({"a0": m["cics"]["a0"], "d1": dict(m["cics"]["d1"], inference_mean_s=[0.031])})[0]   # x1.24
    assert not gate({"a0": m["cics"]["a0"], "d1": dict(m["cics"]["d1"], misclassification_pct=[2.1])})[0]
    import copy                                                    # zero-init: MSA starts as the plain model
    import torch
    tv = designs.models.mobilenet_v3_large().eval()
    msa = designs.MSAMobileNet(copy.deepcopy(tv), 3).eval()
    tv.classifier[-1] = msa.classifier[-1]
    with torch.no_grad():
        x = torch.randn(2, 3, 224, 224)
        assert torch.allclose(tv(x), msa(x), atol=1e-4), "MSA-MobileNet at init must equal plain MobileNetV3"
    print("selftest: ALL PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", nargs="?", choices=("train", "evaluate", "summary"))
    ap.add_argument("--cics", default="dataset", help="CICS split: train/val/test/{A,B,C}/")
    ap.add_argument("--rig", default="rig_split", help="rig-crop split: train/val/test/{A,B,C}/")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.step == "train":
        train_all(a.cics, a.rig, a.epochs)
    elif a.step == "evaluate":
        evaluate_all(a.cics, a.rig)
    elif a.step == "summary":
        summary()
    else:
        ap.error("give train, evaluate, summary or --selftest")
