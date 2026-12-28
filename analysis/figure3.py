"""
Figure 3: does the fitted E1 operator predict real 12-agent populations (E2),
and does classical DeGroot?

One-step (teacher-forced) prediction gives each predictor the real agents'
actual (x_i, x_j) and asks for the next real state. Free-running rollouts let
each predictor run on its own from the same start.

usage: python -m analysis.figure3 [--model Qwen2.5-3B-Instruct] [--results results]
writes <results>/figure3.png
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from consensus import population as P
from consensus.data import load_e1, load_e2, rmse

N, ROUNDS = 12, 8


def wide(df):
    """One row per (topology, prop, seed, round, agent) with a column per dynamics."""
    return df.pivot_table(index=["topology", "prop", "truth", "seed", "round", "agent"],
                          columns="dynamics", values="x", dropna=False).reset_index()


def onestep(results, tag):
    e1 = load_e1(results, tag)
    w = wide(load_e2(results, tag)).dropna(subset=["llm"])
    prev = w.set_index(["topology", "prop", "seed", "round", "agent"]).llm
    rows = []
    for (t, pr, s_), g in w.groupby(["topology", "prop", "seed"]):
        s_ = int(s_); f = P.fit_operator(e1, pr)
        sch = P.make_schedule(P.make_graph(t, N, s_), N, ROUNDS, s_)
        gi = g.set_index(["round", "agent"])
        for r in range(1, ROUNDS + 1):
            for i, j in sch[r - 1]:
                if i == j:
                    continue
                try:
                    xi, xj, cur = prev[(t, pr, s_, r - 1, i)], prev[(t, pr, s_, r - 1, j)], gi.loc[(r, i)]
                except KeyError:
                    continue
                rows.append(dict(topology=t, prop=pr, llm=cur.llm, dg=.5 * xi + .5 * xj,
                                 op=float(np.clip(f([[np.clip(xi, .05, .95),
                                                      np.clip(xj, .05, .95)]])[0], 0, 1))))
    return pd.DataFrame(rows).dropna()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen2.5-3B-Instruct", help="model tag")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    tag = a.model.split("/")[-1]
    df = load_e2(a.results, tag)
    w = wide(df).dropna(subset=["llm", "surrogate", "degroot"])
    ev = w[w["round"] > 0]                      # round 0 is the shared start

    o = onestep(a.results, tag)
    r_s, r_d = rmse(o.op, o.llm), rmse(o.dg, o.llm)
    roll_s, roll_d = rmse(ev.surrogate, ev.llm), rmse(ev.degroot, ev.llm)
    print(f"\n{'='*64}\n  E2 validation  ({tag}, n={len(ev)} agent-rounds)\n{'='*64}")
    print(f"  ONE-STEP (teacher-forced), n={len(o)}")
    print(f"    fitted operator  RMSE {r_s:.4f}  corr {np.corrcoef(o.op, o.llm)[0, 1]:+.3f}")
    print(f"    DeGroot          RMSE {r_d:.4f}  corr {np.corrcoef(o.dg, o.llm)[0, 1]:+.3f}"
          f"   ({r_d/r_s:.2f}x worse)")
    print(f"  FREE-RUNNING over {ROUNDS} rounds")
    print(f"    fitted operator  RMSE {roll_s:.4f}")
    print(f"    DeGroot          RMSE {roll_d:.4f}   ({roll_d/roll_s:.2f}x worse)")
    print(f"\n  one-step by topology")
    print(f"  {'topology':12s} {'operator':>9s} {'degroot':>9s} {'ratio':>7s}")
    per = []
    for t, g in o.groupby("topology"):
        x, y = rmse(g.op, g.llm), rmse(g.dg, g.llm)
        per.append((t, x, y)); print(f"  {t:12s} {x:9.4f} {y:9.4f} {y/x:7.2f}")

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.8))
    ex = df[(df.topology == "smallworld") & (df["prop"] == "f1") & (df.seed == 0)]
    sty = {"llm": ("-", "#2563eb", "LLM agents"), "surrogate": ("--", "#059669", "fitted operator"),
           "degroot": (":", "#dc2626", "DeGroot (classical)")}
    for dyn, (ls, c, lab) in sty.items():
        s = ex[ex.dynamics == dyn]
        if not len(s):
            continue
        for _, g in s.groupby("agent"):
            ax[0].plot(g["round"], g.x, ls, color=c, alpha=.18, lw=.9)
        m = s.groupby("round").x.mean()
        ax[0].plot(m.index, m.values, ls, color=c, lw=2.6, label=lab)
    ax[0].set_xlabel("round"); ax[0].set_ylabel("credence $x_i$")
    ax[0].set_title("(a) trajectories\nsmall-world, false claim, $n{=}12$")
    ax[0].legend(fontsize=7, frameon=False); ax[0].set_ylim(0, 1)

    ax[1].scatter(o.llm, o.op, s=5, alpha=.25, color="#059669", label=f"fitted operator (RMSE {r_s:.3f})")
    ax[1].scatter(o.llm, o.dg, s=5, alpha=.25, color="#dc2626", label=f"DeGroot (RMSE {r_d:.3f})")
    ax[1].plot([0, 1], [0, 1], "k--", lw=1)
    ax[1].set_xlabel("actual LLM credence"); ax[1].set_ylabel("predicted")
    ax[1].set_title("(b) one-step prediction (teacher-forced)"); ax[1].legend(fontsize=7, frameon=False)

    xs = np.arange(len(per)); wdt = .36
    ax[2].bar(xs - wdt / 2, [p[1] for p in per], wdt, color="#059669", label="fitted operator")
    ax[2].bar(xs + wdt / 2, [p[2] for p in per], wdt, color="#dc2626", label="DeGroot")
    ax[2].set_xticks(xs); ax[2].set_xticklabels([p[0] for p in per], fontsize=8, rotation=15)
    ax[2].set_ylabel("one-step RMSE vs LLM"); ax[2].set_title("(c) prediction error by topology")
    ax[2].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    out = os.path.join(a.results, "figure3.png")
    fig.savefig(out, dpi=170, bbox_inches="tight"); print(f"\n[fig] {out}")


if __name__ == "__main__":
    main()
