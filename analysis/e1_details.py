"""
Further E1 numbers reported in the text:
  1) number of weight measurements with |x_j - x_i| >= 0.30 per model
  2) mean change (x_i' - x_i) on the false population claims f1 and f3 under
     the neutral framing, the setting the population runs use
  3) 4-bit check: E1 rerun in 4-bit for models that otherwise run in bf16
     (needs <results>/ctrl_e1_<tag>_4bit.csv, written by run_e1 --quant 4bit --out ...)

usage: python -m analysis.e1_details [--results results]
"""
import argparse, os
import numpy as np, pandas as pd
from consensus.claims import FALSE_POPULATION_CLAIMS
from consensus.data import load_e1, peer_rows, table2_stats, weights
from consensus.models import NAME, TAGS
from consensus.prompts import GRID

KEY = ["prop", "xi", "xj", "framing"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    data = {}
    for t in TAGS:
        try:
            data[t] = load_e1(a.results, t)
        except FileNotFoundError:
            pass

    exact = sum(1 for x in GRID for y in GRID if abs(y - x) >= 30)
    print("1) weight measurements with |x_j - x_i| >= 0.30")
    for t, d in data.items():
        p = peer_rows(d)
        n_exact = exact * p.framing.nunique() * p["prop"].nunique()
        print(f"   {NAME[t]:14s} {len(weights(p)):6d}   (exact arithmetic would give {n_exact})")

    print("\n2) mean (x_i' - x_i), neutral framing")
    print(f"   {'model':14s} {'f1, f3':>7s} {'t1':>7s}")
    for t, d in data.items():
        p = d[d.framing == "neutral"]
        nf = p[p["prop"].isin(FALSE_POPULATION_CLAIMS)]
        nt = p[p["prop"] == "t1"]
        print(f"   {NAME[t]:14s} {(nf.xi_post - nf.xi).mean():+7.3f} {(nt.xi_post - nt.xi).mean():+7.3f}")

    print("\n3) 4-bit rerun against the original precision")
    for t, full in data.items():
        f = os.path.join(a.results, f"ctrl_e1_{t}_4bit.csv")
        if not os.path.exists(f):
            continue
        q = pd.read_csv(f).rename(columns={"gt": "truth"}).drop_duplicates(subset=KEY)
        j = full.merge(q, on=KEY, suffixes=("", "_q"))
        diff = (j.xi_post - j.xi_post_q).abs()
        print(f"   {NAME[t]:14s} probes {len(j)}  mean|diff| {diff.mean():.4f}  "
              f"corr {np.corrcoef(j.xi_post, j.xi_post_q)[0, 1]:.4f}  max|diff| {diff.max():.3f}")
        s_full = table2_stats(full[full.set_index(KEY).index.isin(j.set_index(KEY).index)])
        s_q = table2_stats(q)
        print("      original", {k: round(v, 3) for k, v in s_full.items()})
        print("      4-bit   ", {k: round(v, 3) for k, v in s_q.items()})
        print("      |change|", {k: round(abs(s_full[k] - s_q[k]), 3) for k in s_full})


if __name__ == "__main__":
    main()
