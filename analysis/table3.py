"""
Table 3: final population mean under each framing at n = 10^4 (E3 framing
sweep), with graph, density, seed, initial state and neighbour draws held
identical across framings. The per-cell spread is the range across the four
framings within one sweep cell. Also prints the largest change of a framing's
final mean across the three graph seeds.

usage: python -m analysis.table3 [--results results]
needs  <results>/e3_framing_<tag>.csv
writes <results>/table3.tex
"""
import argparse, os
import pandas as pd
from consensus.data import FRAMING_ORDER
from consensus.models import NAME

ORDER = ["Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct",
         "Qwen2.5-7B-Instruct", "gemma-3-4b-it", "Llama-3.1-8B-Instruct",
         "Mistral-7B-Instruct-v0.3", "gemma-2-9b-it"]
CELL = ["family", "param", "seed", "prop", "mu", "stub"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    rows, max_half = [], 0.0
    print(f"{'model':14s} " + " ".join(f"{f[:5]:>6s}" for f in FRAMING_ORDER) +
          f" | {'spread mean':>11s} {'max':>6s} | seed half-range")
    for t in ORDER:
        f = os.path.join(a.results, f"e3_framing_{t}.csv")
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f)
        by = d.groupby("framing")["mean"].mean()
        piv = d.pivot_table(index=CELL, columns="framing", values="mean")
        spread = piv.max(1) - piv.min(1)
        seeds = d.groupby(["framing", "seed"])["mean"].mean().unstack()
        half = ((seeds.max(1) - seeds.min(1)) / 2).max()
        max_half = max(max_half, half)
        print(f"{NAME[t]:14s} " + " ".join(f"{by[f_]:6.3f}" for f_ in FRAMING_ORDER) +
              f" | {spread.mean():11.3f} {spread.max():6.3f} | {half:.4f}")
        rows.append((NAME[t], [by[f_] for f_ in FRAMING_ORDER], spread.mean(), spread.max()))
    print(f"\nlargest change of a final mean across graph seeds: +/-{max_half:.4f}")

    out = os.path.join(a.results, "table3.tex")
    with open(out, "w") as fh:
        fh.write("\\begin{tabular}{lrrrrrr}\n\\toprule\n"
                 "Operator & neut. & asrt. & hedg. & verb. & mean & max \\\\\n\\midrule\n")
        for name, vals, m, mx in rows:
            fh.write(f"{name} & " + " & ".join(f"{v:.3f}" for v in vals) + f" & {m:.3f} & {mx:.3f} \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    print(f"[tex] {out}")


if __name__ == "__main__":
    main()
