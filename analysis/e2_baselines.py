"""
Stronger classical baselines for the real E2 populations, fitted by least
squares to the real trajectories themselves:
  dg5    DeGroot with weight 0.5 (the baseline in Figure 3)
  dgfit  DeGroot with a fitted weight a (one per model)
  dgc    DeGroot plus a drift term c (one fit per claim)
  fjc    Friedkin-Johnsen with drift: y = w_s x_i + w_p x_j + w_0 x_i(0) + c (one fit per claim)
Each is compared with the fitted E1 operator, which was not fitted to these
trajectories, in one-step and free-running prediction.

usage: python -m analysis.e2_baselines [--results results]
"""
import argparse, os
import numpy as np, pandas as pd
from consensus import population as P
from consensus.data import load_e1, load_e2, rmse
from consensus.models import NAME, TAGS

N, ROUNDS = 12, 8
KEYS = ["op", "dg5", "dgfit", "dgc", "fjc"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    print(f"{'model':14s} | one-step: " + " ".join(f"{k:>6s}" for k in KEYS) +
          " | free: " + " ".join(f"{k:>6s}" for k in KEYS) + " | fjc weights (self, peer, initial, c), a_fit")
    summary = []
    for tag in TAGS:
        if not os.path.exists(os.path.join(a.results, f"e2_{tag}.csv")):
            continue
        e2 = load_e2(a.results, tag)
        idx = ["topology", "prop", "seed", "agent"]
        llm = e2[e2.dynamics == "llm"].pivot_table(index=idx, columns="round", values="x")
        surr = e2[e2.dynamics == "surrogate"].pivot_table(index=idx, columns="round", values="x")
        e1 = load_e1(a.results, tag)

        rows = []
        for (topo, prop, seed), g in llm.groupby(level=[0, 1, 2]):
            sch = P.make_schedule(P.make_graph(topo, N, int(seed)), N, ROUNDS, int(seed))
            X = g.droplevel([0, 1, 2]).sort_index().values          # agents x rounds 0..8
            f = P.fit_operator(e1, prop)
            for r in range(1, ROUNDS + 1):
                for i, j in sch[r - 1]:
                    if i == j:
                        continue
                    xi, xj = X[i, r - 1], X[j, r - 1]
                    rows.append(dict(prop=prop, xi=xi, xj=xj, x0=X[i, 0], y=X[i, r],
                                     op=float(np.clip(f([[np.clip(xi, .05, .95),
                                                          np.clip(xj, .05, .95)]])[0], 0, 1))))
        D = pd.DataFrame(rows)
        a_fit = float(np.sum((D.y - D.xi) * (D.xj - D.xi)) / np.sum((D.xj - D.xi) ** 2))
        D["dg5"] = .5 * D.xi + .5 * D.xj
        D["dgfit"] = (1 - a_fit) * D.xi + a_fit * D.xj
        par_dgc, par_fjc = {}, {}
        D["dgc"] = np.nan; D["fjc"] = np.nan
        for prop, g in D.groupby("prop"):
            A = np.column_stack([g.xj - g.xi, np.ones(len(g))])
            ad, c = np.linalg.lstsq(A, g.y - g.xi, rcond=None)[0]
            par_dgc[prop] = (ad, c)
            D.loc[g.index, "dgc"] = np.clip(g.xi + ad * (g.xj - g.xi) + c, 0, 1)
            A = np.column_stack([g.xi, g.xj, g.x0, np.ones(len(g))])
            w = np.linalg.lstsq(A, g.y, rcond=None)[0]
            par_fjc[prop] = w
            D.loc[g.index, "fjc"] = np.clip(A @ w, 0, 1)
        one = {k: rmse(D[k], D.y) for k in KEYS}

        sq = {k: [] for k in KEYS}
        for (topo, prop, seed), g in llm.groupby(level=[0, 1, 2]):
            sch = P.make_schedule(P.make_graph(topo, N, int(seed)), N, ROUNDS, int(seed))
            X = g.droplevel([0, 1, 2]).sort_index().values
            S = surr.loc[(topo, prop, seed)].sort_index().values
            x0 = X[:, 0].copy()
            ad, c = par_dgc[prop]; w = par_fjc[prop]
            rules = {"dg5": lambda xi, xj, x0i: .5 * xi + .5 * xj,
                     "dgfit": lambda xi, xj, x0i: (1 - a_fit) * xi + a_fit * xj,
                     "dgc": lambda xi, xj, x0i: xi + ad * (xj - xi) + c,
                     "fjc": lambda xi, xj, x0i: w[0] * xi + w[1] * xj + w[2] * x0i + w[3]}
            for k, rule in rules.items():
                x = x0.copy()
                for r in range(1, ROUNDS + 1):
                    nx_ = x.copy()
                    for i, j in sch[r - 1]:
                        if i != j:
                            nx_[i] = np.clip(rule(x[i], x[j], x0[i]), 0, 1)
                    x = nx_
                    sq[k].extend(((x - X[:, r]) ** 2).tolist())
            for r in range(1, ROUNDS + 1):
                sq["op"].extend(((S[:, r] - X[:, r]) ** 2).tolist())
        free = {k: float(np.sqrt(np.mean(v))) for k, v in sq.items()}
        W = np.mean([par_fjc[p] for p in par_fjc], axis=0)
        print(f"{NAME[tag]:14s} | one-step: " + " ".join(f"{one[k]:6.3f}" for k in KEYS) +
              " | free: " + " ".join(f"{free[k]:6.3f}" for k in KEYS) +
              f" | {W[0]:+.2f} {W[1]:+.2f} {W[2]:+.2f} c={W[3]:+.3f}  a_fit={a_fit:.2f}")
        summary.append(dict(model=NAME[tag], **{f"one_{k}": v for k, v in one.items()},
                            **{f"free_{k}": v for k, v in free.items()}))
    S = pd.DataFrame(summary)
    print("\nranges: one-step  op %.3f-%.3f  FJ+c %.3f-%.3f  DG+c %.3f-%.3f  DGfit %.3f-%.3f" % (
        S.one_op.min(), S.one_op.max(), S.one_fjc.min(), S.one_fjc.max(),
        S.one_dgc.min(), S.one_dgc.max(), S.one_dgfit.min(), S.one_dgfit.max()))
    print("        free      op %.3f-%.3f  FJ+c %.3f-%.3f  DG+c %.3f-%.3f  DGfit %.3f-%.3f" % (
        S.free_op.min(), S.free_op.max(), S.free_fjc.min(), S.free_fjc.max(),
        S.free_dgc.min(), S.free_dgc.max(), S.free_dgfit.min(), S.free_dgfit.max()))


if __name__ == "__main__":
    main()
