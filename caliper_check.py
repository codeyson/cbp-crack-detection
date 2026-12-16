"""
caliper_check.py - accuracy of the pipeline's L/W/H against caliper readings (objective 2).

1. Run the pipeline on the test blocks (pipeline_ui.py, SPACE per capture). Every capture lands in
   pipeline_out/results.csv, one row per block (capture, label, L_mm, W_mm, H_mm, H_fit_mm, H_marker_mm, ...).
2. Write the caliper sheet to fill in, one row per block of every capture:
       python caliper_check.py --template caliper.csv
3. Measure each block 3 times per dimension with calipers (overall body size, like the standard) and fill
   L1..L3, W1..W3, H1..H3. More or fewer readings are fine: every column named L<n>, W<n>, H<n> is averaged.
4. Compare:
       python caliper_check.py caliper.csv
   Prints and writes evaluation/results/dimension_accuracy.csv: per dimension and position (all, Left, Middle,
   Right) n, bias (mean pipeline - caliper), MAE, max |error|, caliper spread (mean max-min of the readings, the
   floor the camera cannot beat), and ok = max |error| <= target (L/W 0.5 mm, H 1.0 mm).
   H_fit / H_marker compare both side-camera scales in one run (before/after the side ArUco).

Self-test: python caliper_check.py --selftest
"""
import argparse
import csv
import os
import re

import numpy as np

TARGET_MM = {"L": 0.5, "W": 0.5, "H": 1.0}
DIMS = (("L", "L_mm"), ("W", "W_mm"), ("H", "H_mm"), ("H_fit", "H_fit_mm"), ("H_marker", "H_marker_mm"))
COLS = ("dim", "position", "n", "bias_mm", "mae_mm", "max_abs_mm", "caliper_spread_mm", "target_mm", "ok")


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def template(results_csv, out):
    """Caliper sheet with capture,label of every pipeline row and empty L1..H3."""
    rows = read_csv(results_csv)
    cols = ["capture", "label", "block_id"] + [f"{d}{i}" for d in "LWH" for i in (1, 2, 3)]
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r["capture"], r["label"]] + [""] * (len(cols) - 2))
    print(f"{len(rows)} blocks -> {out}: fill block_id (optional) and the caliper readings")


def compare(caliper_rows, result_rows):
    """Returns table rows (dicts with COLS). Pairs rows by (capture, label); blocks without both values are skipped."""
    res = {(r["capture"], r["label"]): r for r in result_rows}
    pairs = []                                   # (dim, position, error, spread)
    for c in caliper_rows:
        r = res.get((c["capture"], c["label"]))
        if r is None:
            print(f"  no pipeline row for {c['capture']} {c['label']}: skipped")
            continue
        for d in "LWH":
            reads = [v for k, v in ((k, num(v)) for k, v in c.items()) if re.fullmatch(f"{d}\\d+", k) and v is not None]
            if not reads:
                continue
            truth, spread = float(np.mean(reads)), max(reads) - min(reads)
            for name, col in DIMS:
                if name[0] == d and num(r.get(col)) is not None:
                    pairs.append((name, c["label"], num(r[col]) - truth, spread))
    table = []
    for name, _ in DIMS:
        for pos in ("all", "Left", "Middle", "Right"):
            sel = [(e, s) for n, p, e, s in pairs if n == name and pos in ("all", p)]
            if not sel:
                continue
            e = np.array([x[0] for x in sel])
            mx, tgt = float(abs(e).max()), TARGET_MM[name[0]]
            table.append(dict(dim=name, position=pos, n=len(e), bias_mm=float(e.mean()), mae_mm=float(abs(e).mean()),
                              max_abs_mm=mx, caliper_spread_mm=float(np.mean([x[1] for x in sel])), target_mm=tgt,
                              ok="yes" if mx <= tgt else "NO"))
    return table


def report(table, out):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        for t in table:
            w.writerow({k: round(v, 3) if isinstance(v, float) else v for k, v in t.items()})
    print(f"{'dim':9}{'position':9}{'n':>4}{'bias':>8}{'MAE':>8}{'max':>8}{'spread':>8}{'target':>8}  ok")
    for t in table:
        print(f"{t['dim']:9}{t['position']:9}{t['n']:>4}{t['bias_mm']:>8.2f}{t['mae_mm']:>8.2f}{t['max_abs_mm']:>8.2f}"
              f"{t['caliper_spread_mm']:>8.2f}{t['target_mm']:>8.1f}  {t['ok']}")
    print(f"-> {out}")


def selftest():
    import tempfile
    results = [dict(capture="c1", label=p, L_mm=str(200 + e), W_mm=str(100 - e), H_mm=str(60 + 2 * e),
                    H_fit_mm=str(60 + 2 * e), H_marker_mm="") for p, e in (("Left", 0.2), ("Middle", -0.4), ("Right", 0.6))]
    results.append(dict(capture="c2", label="Left", L_mm="", W_mm="", H_mm="", H_fit_mm="", H_marker_mm=""))
    cal = [dict(capture="c1", label=p, block_id="", L1="199.9", L2="200.0", L3="200.1", W1="100", W2="100",
                W3="", H1="60", H2="60", H3="60") for p in ("Left", "Middle", "Right")]
    cal.append(dict(capture="c9", label="Left", L1="200"))                  # no pipeline row: skipped
    t = {(r["dim"], r["position"]): r for r in compare(cal, results)}
    a = t[("L", "all")]
    assert a["n"] == 3 and abs(a["bias_mm"] - 0.4 / 3) < 1e-6 and abs(a["mae_mm"] - 0.4) < 1e-6, a
    assert abs(a["max_abs_mm"] - 0.6) < 1e-6 and a["ok"] == "NO" and abs(a["caliper_spread_mm"] - 0.2) < 1e-6, a
    assert t[("L", "Left")]["ok"] == "yes"
    assert abs(t[("W", "Middle")]["bias_mm"] - 0.4) < 1e-6                 # W = 100 - (-0.4)
    assert t[("H", "all")]["ok"] == "NO" and t[("H", "Left")]["ok"] == "yes"   # 1.2 mm > 1.0, 0.4 <= 1.0
    assert ("H_fit", "all") in t and ("H_marker", "all") not in t          # empty column: no row
    d = tempfile.mkdtemp()
    with open(os.path.join(d, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, results[0].keys())
        w.writeheader()
        w.writerows(results)
    template(os.path.join(d, "results.csv"), os.path.join(d, "cal.csv"))
    rows = read_csv(os.path.join(d, "cal.csv"))
    assert len(rows) == 4 and rows[0]["label"] == "Left" and "H3" in rows[0]
    report(compare(cal, results), os.path.join(d, "acc.csv"))
    assert len(read_csv(os.path.join(d, "acc.csv"))) == len(t)
    print("selftest: ALL PASS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("caliper", nargs="?", help="filled caliper CSV")
    ap.add_argument("--results", default="pipeline_out/results.csv")
    ap.add_argument("--out", default="evaluation/results/dimension_accuracy.csv")
    ap.add_argument("--template", metavar="CSV", help="write an empty caliper sheet from --results")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.template:
        return template(a.results, a.template)
    if not a.caliper:
        ap.error("give the caliper CSV (or --template / --selftest)")
    report(compare(read_csv(a.caliper), read_csv(a.results)), a.out)


if __name__ == "__main__":
    main()
