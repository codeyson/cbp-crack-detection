"""
ablation.py - the Ablation of each Design Alternative against its own Base Model (docs/adr/0002).

    D1  d1_base MobileNetV3-Large   d1_att + Crack Spatial Attention   d1_fuse + Multi-Scale Fusion Head   d1 both
    D2  d2_base slim EfficientNet-B0                                    d2 + Coordinate Attention
    D3  d3_base slim ResNet18                                           d3 + Feature Pyramid Head
    3 seeds each (0, 1, 2), both training stages, same settings as train.py:
      cics  pre-train on CICS, crack / no_crack      rig  fine-tune on rig crops, Type A/B/C (docs/adr/0003)

Colab (GPU), 8 rows x 3 seeds x (CICS + rig), about 5 h on a T4. Split it over sessions with --designs:
    python evaluation/ablation.py train --cics dataset_crack --rig rig_split --designs d1
    python evaluation/ablation.py train --cics dataset_crack --rig rig_split --designs d2 d3
No rig split yet? Train stage 1 now, stage 2 later from the saved CICS weights (no CICS retraining):
    python evaluation/ablation.py train --stage cics --designs d1
    python evaluation/ablation.py train --stage rig --rig rig_split            # later, once rig_split exists
Rig laptop (inference time must be measured on the rig CPU), copy models_ablation*/ over first:
    python evaluation/ablation.py evaluate --cics dataset_crack --rig rig_split
    python evaluation/ablation.py summary          # -> results/ablation/summary.csv + Acceptance Gate verdict
    python evaluation/ablation.py --selftest

Acceptance Gate per design (rig test set, Type A/B/C, means over seeds): dX misclassification <= dX_base, inference
time <= 1.2 x dX_base. CICS results (crack / no_crack) are reported, never gated: they say nothing about the Type.
Results stay in results/ablation/, out of the trade-off.
"""
import argparse
import csv
import os
import statistics
import subprocess
import sys

import designs
from train import HERE

ROWS = ["d1_base", "d1_att", "d1_fuse", "d1", "d2_base", "d2", "d3_base", "d3"]
SEEDS, MAX_SLOWDOWN = [0, 1, 2], 1.2
OUT = os.path.join(HERE, "results", "ablation")


def models_dir(stage, seed):
    return f"models_ablation/{stage}/seed{seed}"


def results_dir(stage, seed, root=OUT):
    return os.path.join(root, stage, f"seed{seed}")


def rows(families):
    return [d for d in ROWS if d[:2] in families]


def train_all(cics, rig, epochs=30, families=designs.DESIGNS, stage="both"):
    """stage: cics, rig (fine-tune from the saved CICS weights) or both."""
    import train
    if stage != "cics" and not os.path.isdir(os.path.join(rig, "train")):
        raise SystemExit(f"{rig}/train not found: build the rig split first (evaluation/README.md step 7) "
                         "or use --stage cics")
    for seed in SEEDS:
        for d in rows(families):
            first = designs.weights_path(d, models_dir("cics", seed))
            if stage != "rig":
                train.run(d, cics, epochs, out=models_dir("cics", seed), results=results_dir("cics", seed), seed=seed)
            if stage != "cics":
                train.run(d, rig, epochs, out=models_dir("rig", seed), results=results_dir("rig", seed), seed=seed,
                          init=first, lr=1e-4)


def evaluate_all(cics, rig, families=designs.DESIGNS):
    """One fresh process per model and test set (as evaluate.py --runs 1), so memory is per model."""
    for stage, data in (("cics", cics), ("rig", rig)):
        if not os.path.isdir(os.path.join(data, "test")):
            print(f"skip {stage}: {data}/test not found")
            continue
        for seed in SEEDS:
            for d in rows(families):
                subprocess.run([sys.executable, os.path.join(HERE, "evaluate.py"), "--design", d, "--data", data,
                                "--runs", "1", "--weights", designs.weights_path(d, models_dir(stage, seed)),
                                "--results", results_dir(stage, seed)], check=True)


def c_recall(path):
    """Type C recall (%) from a confusion_<design>.csv, '' if there is no C row (CICS: crack / no_crack)."""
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


def gate(rig, design):
    """Acceptance Gate of a design against its own Base Model, on the rig means: (passed, reason)."""
    mod, base = ({k: statistics.mean(v) for k, v in rig[d].items() if v} for d in (design, design + "_base"))
    mis_ok = mod["misclassification_pct"] <= base["misclassification_pct"]
    slow = mod["inference_mean_s"] / base["inference_mean_s"]
    reason = (f"misclassification {mod['misclassification_pct']:.2f}% vs base "
              f"{base['misclassification_pct']:.2f}% ({'ok' if mis_ok else 'WORSE'}), "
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
    verdicts = {}
    for d in designs.DESIGNS:
        if d in m.get("rig", {}) and d + "_base" in m["rig"]:
            verdicts[d], reason = gate(m["rig"], d)
            print(f"{d} Acceptance Gate: {'PASS' if verdicts[d] else 'FAIL'}: {reason}")
    if not verdicts:
        print("Acceptance Gate: not decided yet, it needs the rig stage (Type A/B/C)")
    return verdicts, lines


def selftest():
    import tempfile
    root = tempfile.mkdtemp()
    for seed in SEEDS:
        res = results_dir("rig", seed, root)
        os.makedirs(res)
        with open(os.path.join(res, "evaluation.csv"), "w", newline="") as f:
            f.write("design,misclassification_pct,inference_mean_s\n"
                    "d1_base,9,9\n"                              # older row: ignored
                    f"d1_base,2.0,0.025\nd1,{1.5 + seed * 0.1},0.029\n")
        for d, c in (("d1_base", "0,14,67"), ("d1", "0,5,76")):
            with open(os.path.join(res, f"confusion_{d}.csv"), "w") as f:
                f.write(f"true \\ pred,A,B,C\nA,399,2,0\nB,2,387,0\nC,{c}\n")
    m = measure(root)
    base = m["rig"]["d1_base"]
    assert base["misclassification_pct"] == [2.0] * 3
    assert abs(m["rig"]["d1"]["c_recall_pct"][0] - 100 * 76 / 81) < 1e-9
    verdicts, lines = summary(root)
    assert verdicts == {"d1": True} and len(lines) == 2           # 1.6% <= 2.0%, x1.16 <= x1.2
    assert not gate({"d1_base": base, "d1": dict(m["rig"]["d1"], inference_mean_s=[0.031])}, "d1")[0]   # x1.24
    assert not gate({"d1_base": base, "d1": dict(m["rig"]["d1"], misclassification_pct=[2.1])}, "d1")[0]
    import copy                                                    # zero-init: every design starts as its base
    import torch
    for d in designs.MODIFY:
        torch.manual_seed(0)
        base = designs.build_base(d[:2], pretrained=False).eval()
        mod = designs.MODIFY[d](copy.deepcopy(base)).eval()
        with torch.no_grad():
            x = torch.randn(2, 3, designs.IMGSZ[d], designs.IMGSZ[d])
            assert torch.allclose(base(x), mod(x), atol=1e-4), f"{d} at init must equal {d[:2]}_base"
        print(f"{d}: equals its Base Model at init, {sum(p.numel() for p in mod.parameters()) / 1e6:.3f}M params")
    for d in ROWS:                                                 # stage 2 swaps only the output layer (designs.train)
        two, three = (designs.build(d, n, pretrained=False).state_dict() for n in (2, 3))
        assert [k for k in two if two[k].shape != three[k].shape] == list(three)[-2:], f"{d}: output layer not last"
    print("selftest: ALL PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", nargs="?", choices=("train", "evaluate", "summary"))
    ap.add_argument("--cics", default="dataset_crack", help="CICS split: train/val/test/{crack,no_crack}/")
    ap.add_argument("--rig", default="rig_split", help="rig-crop split: train/val/test/{A,B,C}/")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--stage", choices=("both", "cics", "rig"), default="both", help="train: which training stage")
    ap.add_argument("--designs", nargs="+", choices=designs.DESIGNS, default=list(designs.DESIGNS),
                    help="train/evaluate only these design families (split the Colab time)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.step == "train":
        train_all(a.cics, a.rig, a.epochs, a.designs, a.stage)
    elif a.step == "evaluate":
        evaluate_all(a.cics, a.rig, a.designs)
    elif a.step == "summary":
        summary()
    else:
        ap.error("give train, evaluate, summary or --selftest")
