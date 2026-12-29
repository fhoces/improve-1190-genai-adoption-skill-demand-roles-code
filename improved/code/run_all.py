"""One command for the whole chain of Table 3 of the paper.

    python3 code/run_all.py <inputs folder> [--out <folder>] [--settings <file>]

Writes <out>/table3.tsv (the five models), <out>/counts.tsv (sample sizes at each step) and <out>/main.txt
(the main number: 100 x beta / mean of the outcome, model 2, social skill intensity).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build  # noqa: E402
import hdfe  # noqa: E402

MODELS = [("1", "cog_int", "Cognitive skills intensity"), ("2", "soc_int", "Social skills intensity"),
          ("3", "cog_cnt", "Cognitive skills count (asinh)"), ("4", "soc_cnt", "Social skills count (asinh)"),
          ("5", "oth_cnt", "Other skills count (asinh)")]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "out"))
    ap.add_argument("--settings", default=os.path.join(HERE, "settings.json"))
    a = ap.parse_args(argv)
    cfg = json.load(open(a.settings))
    os.makedirs(a.out, exist_ok=True)
    cells, counts = build.build(a.inputs, cfg)
    if cells["did"].nunique() < 2:
        raise SystemExit("STOP: no variation in GenAI role x post.")
    fr = cells["firm"].astype(str) + "|" + cells["role"].astype(str)
    rows = []
    for num, col, label in MODELS:
        r = hdfe.fit(cells[col], cells[["did"]], cells["postings"], [fr, cells["month"]],
                     [cells["firm"], cells["role"]], ["did"], small_sample=cfg["small_sample_factor"])
        if cfg["mean_dv"] == "unweighted":
            mean = float(cells[col].mean())
        elif cfg["mean_dv"] == "weighted":
            mean = float(np.average(cells[col], weights=cells["postings"]))
        else:
            raise SystemExit("STOP: mean_dv must be unweighted or weighted.")
        rows.append((num, label, r["beta"][0], r["se"][0], r["p"][0], r["N"], r["clusters"]["A"],
                     r["clusters"]["B"], r["r2_adj"], mean, 100 * r["beta"][0] / mean))
    with open(os.path.join(a.out, "table3.tsv"), "w") as fh:
        fh.write("model\toutcome\tbeta\tse\tp\tN\tfirms\troles\tadj_r2\tmean_dv\tpct_of_mean\n")
        for r in rows:
            fh.write("\t".join([r[0], r[1]] + [f"{x:.15g}" if isinstance(x, float) else str(x) for x in r[2:]]) + "\n")
    with open(os.path.join(a.out, "counts.tsv"), "w") as fh:
        fh.write("step\tcount\n")
        for k, v in counts.items():
            fh.write(f"{k}\t{v}\n")
    m = rows[1]
    line = (f"MAIN (model 2, social skill intensity): beta {m[2]:.6f} (se {m[3]:.6f}, p {m[4]:.4f}); "
            f"mean {m[9]:.6f}; change {m[10]:.4f} percent of the mean; N {m[5]}")
    open(os.path.join(a.out, "main.txt"), "w").write(line + "\n")
    print(line)
    return rows, counts, cells


if __name__ == "__main__":
    main()
