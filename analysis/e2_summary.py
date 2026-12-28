"""
E2 across all models (real 12-agent populations):
  * one-step RMSE of the fitted operator and of DeGroot
  * free-running RMSE over all agents and rounds
  * share of rounds in which the population diameter grew (A1 forbids this)
  * final real-agent credence on the false claims, overall and by topology
  * agreement of the final states with the real ones (difference in final mean
    and spread, and Wasserstein distance of the final distributions)

usage: python -m analysis.e2_summary [--results results]
"""
import argparse, os
import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance
from analysis.figure3 import onestep, wide
from consensus.claims import FALSE_POPULATION_CLAIMS
from consensus.data import load_e2, rmse
from consensus.models import NAME, TAGS

TOPOS = ["complete", "ring", "star", "smallworld"]


def rise(w, col):
    """Share of rounds in which the population diameter max - min increased."""
    D = w.groupby(["topology", "prop", "seed", "round"])[col].agg(lambda x: x.max() - x.min()).reset_index()
    D = D.sort_values(["topology", "prop", "seed", "round"])
    dD = D.groupby(["topology", "prop", "seed"])[col].diff().dropna()
    return float((dD > 1e-9).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    rows = []
    for t in TAGS:
        if not os.path.exists(os.path.join(a.results, f"e2_{t}.csv")):
            continue
        df = load_e2(a.results, t)
        w = wide(df).dropna(subset=["llm", "surrogate", "degroot"])
        ev = w[w["round"] > 0]
        o = onestep(a.results, t)
        fin = w[w["round"] == w["round"].max()]
        fal = fin[fin["prop"].isin(FALSE_POPULATION_CLAIMS)]
        by_topo = fal.groupby("topology").llm.mean()
        f8 = df[df["round"] == df["round"].max()]
        g = f8.groupby(["topology", "prop", "seed", "dynamics"]).x.agg(["mean", "std"]).unstack("dynamics")
        W = lambda dyn: wasserstein_distance(f8[f8.dynamics == dyn].x, f8[f8.dynamics == "llm"].x)
        rows.append(dict(
            model=NAME[t], one_op=rmse(o.op, o.llm), one_dg=rmse(o.dg, o.llm),
            free_op=rmse(ev.surrogate, ev.llm), free_dg=rmse(ev.degroot, ev.llm),
            rise_llm=rise(w, "llm"), rise_dg=rise(w, "degroot"),
            false_init=w[(w["round"] == 0) & w["prop"].isin(FALSE_POPULATION_CLAIMS)].llm.mean(),
            false_final=fal.llm.mean(), **{f"false_{k}": by_topo.get(k, np.nan) for k in TOPOS},
            dmean_op=(g["mean"]["surrogate"] - g["mean"]["llm"]).abs().mean(),
            dmean_dg=(g["mean"]["degroot"] - g["mean"]["llm"]).abs().mean(),
            dsd_op=(g["std"]["surrogate"] - g["std"]["llm"]).abs().mean(),
            dsd_dg=(g["std"]["degroot"] - g["std"]["llm"]).abs().mean(),
            w_op=W("surrogate"), w_dg=W("degroot")))
    d = pd.DataFrame(rows)

    print("\nPREDICTION ERROR AND DIAMETER GROWTH")
    print(f"{'model':14s} {'one-step op':>11s} {'DeGroot':>8s} | {'free op':>8s} {'DeGroot':>8s} | "
          f"{'D rises LLM':>11s} {'D rises DeG':>11s}")
    for _, r in d.iterrows():
        print(f"{r.model:14s} {r.one_op:11.4f} {r.one_dg:8.4f} | {r.free_op:8.3f} {r.free_dg:8.3f} | "
              f"{r.rise_llm:11.1%} {r.rise_dg:11.1%}")
    print(f"ranges: free-running op {d.free_op.min():.3f}-{d.free_op.max():.3f}, "
          f"DeGroot {d.free_dg.min():.3f}-{d.free_dg.max():.3f}; op lower for "
          f"{int((d.free_op < d.free_dg).sum())} of {len(d)} models")

    print("\nREAL-AGENT FINAL CREDENCE ON FALSE CLAIMS BY TOPOLOGY")
    print(f"{'model':14s} {'init':>6s} {'final':>6s} | " + " ".join(f"{k:>10s}" for k in TOPOS))
    for _, r in d.iterrows():
        print(f"{r.model:14s} {r.false_init:6.3f} {r.false_final:6.3f} | " +
              " ".join(f"{r[f'false_{k}']:10.3f}" for k in TOPOS))

    print("\nFINAL STATES (round 8) AGAINST THE REAL POPULATIONS")
    print(f"{'model':14s} {'|mean diff| op':>14s} {'DeGroot':>8s} | {'|s.d. diff| op':>14s} {'DeGroot':>8s} | "
          f"{'Wasserstein op':>14s} {'DeGroot':>8s}")
    for _, r in d.iterrows():
        print(f"{r.model:14s} {r.dmean_op:14.3f} {r.dmean_dg:8.3f} | {r.dsd_op:14.3f} {r.dsd_dg:8.3f} | "
              f"{r.w_op:14.3f} {r.w_dg:8.3f}")
    print(f"ranges: mean op {d.dmean_op.min():.3f}-{d.dmean_op.max():.3f} DeGroot {d.dmean_dg.min():.3f}-{d.dmean_dg.max():.3f} | "
          f"s.d. op {d.dsd_op.min():.3f}-{d.dsd_op.max():.3f} DeGroot {d.dsd_dg.min():.3f}-{d.dsd_dg.max():.3f} | "
          f"W op {d.w_op.min():.3f}-{d.w_op.max():.3f} DeGroot {d.w_dg.min():.3f}-{d.w_dg.max():.3f}")


if __name__ == "__main__":
    main()
