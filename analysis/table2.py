"""
Table 2: failure of the three assumptions in single exchanges (E1), per model.

Columns: hull escapes (A1), strict escapes against the model's own no-peer
drift, lambda < 0, drift-corrected lambda_c < 0, mean absolute pair-mean drift
(A2) and signed drift on true and false claims. Also prints 95% bootstrap
half-widths over claims for every column, and the one-way ANOVA of lambda
across the four framings (A3).

usage: python -m analysis.table2 [--results results] [--bootstrap 2000]
writes <results>/table2.tex
"""
import argparse, os
import numpy as np, pandas as pd
from scipy import stats
from consensus.data import FRAMING_ORDER, load_e1, peer_rows, table2_stats, weights
from consensus.models import MODELS, family, tag

RATES, DRIFTS = ["esc", "strict", "lam_neg", "lamc_neg"], ["drift", "d_true", "d_false"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--bootstrap", type=int, default=2000, help="resamples over claims (0 to skip)")
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    rows, max_rate_hw, max_drift_hw = [], 0.0, 0.0
    print(f"{'model':14s} {'fam':8s} {'A1 esc':>7s} {'strict':>7s} {'lam<0':>7s} {'lam_c<0':>7s} "
          f"{'A2 |dr|':>8s} {'dTRUE':>7s} {'dFALSE':>7s} | {'ANOVA F':>8s} {'p':>9s} | 95% half-width rates / drifts")
    for model_id, quant, name in MODELS:
        t = tag(model_id)
        try:
            d = load_e1(a.results, t)
        except FileNotFoundError:
            continue
        r = table2_stats(d)
        s = weights(peer_rows(d))
        F, pv = stats.f_oneway(*[s[s.framing == f].lam.dropna() for f in FRAMING_ORDER])
        hw_txt = ""
        if a.bootstrap:
            props = d["prop"].unique()
            boots = []
            for _ in range(a.bootstrap):
                pick = rng.choice(props, len(props), replace=True)
                bd = pd.concat([d[d["prop"] == pr].assign(prop=f"{pr}#{k}") for k, pr in enumerate(pick)])
                boots.append(table2_stats(bd))
            bt = pd.DataFrame(boots)
            hw = {c: (bt[c].quantile(.975) - bt[c].quantile(.025)) / 2 for c in RATES + DRIFTS}
            r_hw, d_hw = max(hw[c] for c in RATES), max(hw[c] for c in DRIFTS)
            max_rate_hw, max_drift_hw = max(max_rate_hw, r_hw), max(max_drift_hw, d_hw)
            hw_txt = f"{r_hw:5.1f} / {d_hw:.3f}"
        print(f"{name:14s} {family(t):8s} {r['esc']:6.1f}% {r['strict']:6.1f}% {r['lam_neg']:6.1f}% "
              f"{r['lamc_neg']:6.1f}% {r['drift']:8.3f} {r['d_true']:+7.3f} {r['d_false']:+7.3f} | "
              f"{F:8.1f} {pv:9.2g} | {hw_txt}")
        rows.append((name + ("$^{\\dagger}$" if quant == "4bit" else ""), family(t), r))
    if a.bootstrap:
        print(f"\nall models: rates within +/-{max_rate_hw:.1f} points, drifts within +/-{max_drift_hw:.3f}")

    out = os.path.join(a.results, "table2.tex")
    with open(out, "w") as f:
        f.write("\\begin{tabular}{llrrrrrrr}\n\\toprule\n"
                "Model & Family & A1 esc. & strict & $\\lambda{<}0$ & $\\lambda_c{<}0$ & A2 $|$drift$|$ "
                "& $\\Delta$true & $\\Delta$false \\\\\n\\midrule\n")
        for name, fam, r in rows:
            f.write(f"{name} & {fam} & {r['esc']:.1f}\\% & {r['strict']:.1f}\\% & "
                    f"{r['lam_neg']:.1f}\\% & {r['lamc_neg']:.1f}\\% & {r['drift']:.3f} & "
                    f"{r['d_true']:+.3f} & {r['d_false']:+.3f} \\\\\n")
        f.write("\\midrule\n\\textit{classical} & n/a & 0\\% & 0\\% & 0\\% & 0\\% & 0.000 "
                "& 0.000 & 0.000 \\\\\n\\bottomrule\n\\end{tabular}\n")
    print(f"\n[tex] {out}")


if __name__ == "__main__":
    main()
