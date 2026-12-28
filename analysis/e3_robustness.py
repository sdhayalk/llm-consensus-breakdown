"""
Robustness of the large-population results (E3 extended):
A) the variance of the population mean explained by connectivity beyond
   confidence structure, at rounds 1, 2, 5, 10, 30, 60 and 100
B) two-community graphs with opinions split 0.3 / 0.7: the gap between the
   communities and the round-30 mean for each density of cross-community links,
   compared with the differences between models

usage: python -m analysis.e3_robustness [--results results]
needs  <results>/e3_extended_<tag>.csv and <results>/e3_sbm_<tag>.csv
"""
import argparse, os
import numpy as np, pandas as pd
from consensus.claims import FALSE_POPULATION_CLAIMS
from consensus.data import r2
from consensus.models import NAME, TAGS
from experiments.run_e3_extended import HORIZONS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()

    print("A) unique share of the population mean explained by connectivity, by round")
    print(f"   {'model':14s} " + " ".join(f"{'r=' + str(r):>7s}" for r in HORIZONS))
    mx = {r: 0.0 for r in HORIZONS}
    for t in TAGS:
        f = os.path.join(a.results, f"e3_extended_{t}.csv")
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f)
        d = d[np.isfinite(d.lambda2)]
        log_l2 = np.log10(np.maximum(d.lambda2, 1e-4))
        conn, conf = [log_l2.values, d.mean_deg.values], [d.stub.values, d.mu.values]
        vals = []
        for r in HORIZONS:
            y = d[f"m{r}"].values
            u = r2(y, conn + conf) - r2(y, conf)
            mx[r] = max(mx[r], u)
            vals.append(u)
        print(f"   {NAME[t]:14s} " + " ".join(f"{v:7.3f}" for v in vals))
    print("   max over models: " + "  ".join(f"r={r}: {v:.3f}" for r, v in mx.items()))

    sbm = [pd.read_csv(os.path.join(a.results, f"e3_sbm_{t}.csv")).assign(model=t)
           for t in TAGS if os.path.exists(os.path.join(a.results, f"e3_sbm_{t}.csv"))]
    if not sbm:
        return
    allm = pd.concat(sbm)
    print("\nB) two-community graphs, opinions split 0.3 / 0.7")
    print("   lambda2 by cross-community links per agent:",
          allm[allm.model == allm.model.iloc[0]].groupby("bridge").lambda2.mean().round(5).to_dict())
    print(f"   {'model':14s} {'range of round-30 mean over link densities':>44s} | gap at round 30 by density")
    ranges = []
    for t, d in allm.groupby("model", sort=False):
        per = d.groupby(["prop", "bridge"]).m30.mean().unstack()
        rng_c = (per.max(1) - per.min(1))
        ranges.append(rng_c.mean())
        g30 = d.groupby("bridge").gap30.mean()
        print(f"   {NAME[t]:14s} {rng_c.mean():32.3f} (max {rng_c.max():.3f}) | " +
              " ".join(f"{k}: {v:.2f}" for k, v in g30.items()))
    acr = allm.groupby(["prop", "bridge", "model"]).m30.mean().unstack()
    print(f"   range over link densities, averaged over claims: {min(ranges):.3f} to {max(ranges):.3f}")
    print(f"   range across models at fixed claim and density: mean {(acr.max(1) - acr.min(1)).mean():.3f}"
          f"  max {(acr.max(1) - acr.min(1)).max():.3f}")
    fal = allm[allm["prop"].isin(FALSE_POPULATION_CLAIMS)].groupby(["model", "bridge"]).m30.mean().unstack()
    print("   false claims, round-30 mean by density:\n" + fal.rename(index=NAME).round(3).to_string())


if __name__ == "__main__":
    main()
