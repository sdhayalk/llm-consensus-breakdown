"""
E3 outcomes at n = 10^4 and Table 6 (variance decomposition).

1) Commonality analysis per model: the variance of each outcome explained by
   connectivity (log10 lambda_2 and mean degree) beyond confidence structure
   (committed fraction and initial mean), and the reverse. Outcomes: final
   mean, final spread, share above 0.67, rounds to consensus (31 when not
   reached within 30 rounds) and final spread of the flexible agents.
2) Rounds to consensus: share of runs that reach it and median by graph family.
3) False claims by committed fraction: final mean, consensus and split
   populations (E3 sweep), and consensus among all agents against consensus
   among the flexible agents only (E3 extended).

usage: python -m analysis.table6 [--results results]
needs  <results>/e3_sweep_<tag>.csv and <results>/e3_extended_<tag>.csv
writes <results>/table6.tex
"""
import argparse, os
import numpy as np, pandas as pd
from consensus.claims import FALSE_POPULATION_CLAIMS
from consensus.data import r2
from consensus.models import NAME, TAGS

OUTCOMES = [("Final mean", "mean"), ("Final spread", "std"), ("Fraction $>0.67$", "frac_hi"),
            ("Rounds to consensus", "conv"), ("Flexible spread", "std_flex")]


def prepare(d):
    d = d[np.isfinite(d.lambda2)].copy()
    d["log_l2"] = np.log10(np.maximum(d.lambda2, 1e-4))
    return d


def decompose(d, col):
    y = d[col].values.astype(float)
    conn = [d.log_l2.values, d.mean_deg.values]
    conf = [d.stub.values, d.mu.values]
    a, b, c = r2(y, conn), r2(y, conf), r2(y, conn + conf)
    return c - b, c - a                                  # unique to connectivity, to confidence


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    ext = {}
    for t in TAGS:
        f = os.path.join(a.results, f"e3_extended_{t}.csv")
        if os.path.exists(f):
            d = prepare(pd.read_csv(f))
            d["conv"] = d.conv_round.fillna(31)
            ext[t] = d

    print("1) unique variance explained (connectivity / confidence)")
    print(f"   {'model':14s} " + " ".join(f"{n[:20]:>21s}" for n, _ in OUTCOMES))
    table = []
    for t, d in ext.items():
        vals = [decompose(d, col) for _, col in OUTCOMES]
        table.append((NAME[t], vals))
        print(f"   {NAME[t]:14s} " + " ".join(f"{u:9.3f} / {v:9.3f}" for u, v in vals))
    for k, (n, _) in enumerate(OUTCOMES):
        u = [v[k][0] for _, v in table if np.isfinite(v[k][0])]
        if u:
            print(f"   {n:22s} connectivity explains at most {max(u):.3f}")

    print("\n2) rounds to consensus: share of runs reaching it, median rounds by family (31 = not reached)")
    for t, d in ext.items():
        by = d.groupby("family").conv.median()
        print(f"   {NAME[t]:14s} reached {d.conv_round.notna().mean():5.1%}  " +
              "  ".join(f"{k}: {v:.0f}" for k, v in by.items()))

    print("\n3) false claims by committed fraction")
    for t in TAGS:
        f = os.path.join(a.results, f"e3_sweep_{t}.csv")
        if not os.path.exists(f):
            continue
        fal = pd.read_csv(f)
        fal = fal[fal["prop"].isin(FALSE_POPULATION_CLAIMS)]
        print(f"   {NAME[t]}")
        for st, g in fal.groupby("stub"):
            line = (f"      committed {st:4.2f}  final mean {g['mean'].mean():.3f}  "
                    f"consensus {g.consensus.mean():5.1%}  split {g.polarised.mean():5.1%}")
            if t in ext:
                e = ext[t]
                e = e[e["prop"].isin(FALSE_POPULATION_CLAIMS) & (e.stub == st)]
                line += f"  | consensus all {e.consensus.mean():5.1%}  flexible only {e.consensus_flex.mean():5.1%}"
            print(line)

    out = os.path.join(a.results, "table6.tex")
    with open(out, "w") as fh:
        fh.write("\\begin{tabular}{l" + "rr" * len(OUTCOMES) + "}\n\\toprule\n& " +
                 " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for n, _ in OUTCOMES) + " \\\\\n" +
                 "".join(f"\\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}" for k in range(len(OUTCOMES))) + "\n"
                 "Operator & " + " & ".join(["conn. & conf."] * len(OUTCOMES)) + " \\\\\n\\midrule\n")
        for name, vals in table:
            cells = []
            for u, v in vals:
                cells += ["n/a", "n/a"] if not np.isfinite(u) else [f"{max(u, 0):.3f}", f"{max(v, 0):.3f}"]
            fh.write(f"{name} & " + " & ".join(cells) + " \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
    print(f"\n[tex] {out}")


if __name__ == "__main__":
    main()
