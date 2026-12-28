"""
Figure 1: the three assumption violations in single exchanges (E1), with a
per-model printout of escape rates, pair-mean drift and lambda by framing.

  lambda = (x_i' - x_i) / (x_j - x_i) is the realized interpolation weight.
  Classical linear consensus requires lambda in [0, 1] (A1) and requires lambda
  not to depend on the message (A3).

usage: python -m analysis.figure1 [--results results]
writes <results>/figure1.png
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from consensus.data import ESC_TOL, FRAMING_ORDER, MIN_GAP, load_e1, peer_rows, weights


def analyse(d, model):
    peer = peer_rows(d)
    peer["lam"] = (peer.xi_post - peer.xi) / peer.gap.where(peer.gap.abs() > 1e-9)
    esc_rate = (peer.esc > ESC_TOL).mean()
    drift_dir = np.sign(peer.x_ctrl - peer.xi)
    esc_dir = np.sign(peer.xi_post - np.where(peer.xi_post > peer.hi, peer.hi, peer.lo))
    strict = ((peer.esc > ESC_TOL) & (esc_dir * drift_dir < 0)).mean()

    g = peer.groupby(["prop", "framing", "xi", "xj"]).xi_post.mean()
    recs = []
    for (p, f, a, b), va in g.items():
        if a < b and (p, f, b, a) in g.index:
            recs.append(dict(before=(a + b) / 2, after=(va + g[(p, f, b, a)]) / 2,
                             truth=peer.loc[peer["prop"] == p, "truth"].iloc[0]))
    cons = pd.DataFrame(recs)
    cons["drift"] = cons.after - cons.before

    st = weights(peer)
    by_fr = st.groupby("framing").lam.agg(["mean", "sem", "count"])
    groups = [st[st.framing == f].lam.dropna() for f in FRAMING_ORDER]
    F, pval = stats.f_oneway(*groups)
    allv = np.concatenate(groups); gm = allv.mean()
    eta2 = sum(len(g_) * (g_.mean() - gm) ** 2 for g_ in groups) / ((allv - gm) ** 2).sum()

    ctrl = d[d.framing == "control"]
    print(f"\n{'='*66}\n  {model}   (n={len(d)})\n{'='*66}")
    print(f"[A1] convexity   hull-escape rate      {esc_rate:6.1%}   (theory: 0.0%)")
    print(f"                 strict (anti-drift)   {strict:6.1%}")
    print(f"                 mean escape magnitude {peer.esc[peer.esc > ESC_TOL].mean():6.3f}")
    print(f"                 self-drift baseline   {(ctrl.xi_post - ctrl.xi).abs().mean():6.3f}")
    print(f"[A2] conservation mean |mean-drift|    {cons.drift.abs().mean():6.3f}   (theory: 0.000)")
    print(f"                 signed drift          {cons.drift.mean():+6.3f}")
    for lbl, sub in [("true", cons[cons.truth == 1]), ("false", cons[cons.truth == 0])]:
        if len(sub):
            print(f"                   on {lbl:5s} claims       {sub.drift.mean():+6.3f}")
    print(f"[A3] content-indep.  lambda by framing (|gap|>={MIN_GAP}, n={len(st)})   (theory: identical)")
    for f_, r in by_fr.iterrows():
        print(f"                   {f_:10s} {r['mean']:+.3f} +/- {r['sem']:.3f}  (n={int(r['count'])})")
    print(f"                 ANOVA F={F:.1f}  p={pval:.2e}  partial eta^2={eta2:.3f}")
    return peer, cons, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    df = load_e1(a.results)
    order = ["Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct",
             "Qwen2.5-7B-Instruct", "gemma-3-4b-it", "Llama-3.1-8B-Instruct",
             "Mistral-7B-Instruct-v0.3", "gemma-2-9b-it"]          # by parameter count
    models = [m for m in order if m in set(df.model)]
    print(f"loaded {len(df)} probes from {len(models)} model(s)")

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.9))
    PAL = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2", "#db2777", "#65a30d"]
    cols = {m: PAL[i % len(PAL)] for i, m in enumerate(models)}
    for m in models:
        peer, cons, st = analyse(df[df.model == m], m)
        lam = st.lam.dropna().clip(-1.5, 2.5)
        ax[0].hist(lam, bins=70, alpha=.5, label=m, color=cols[m], density=True)
        ax[1].scatter(cons.before, cons.after, s=14, alpha=.5, color=cols[m], label=m)
        w = st.groupby("framing").lam.agg(["mean", "sem"]).reindex(FRAMING_ORDER)
        ax[2].errorbar(range(len(FRAMING_ORDER)), w["mean"], yerr=w["sem"], marker="o", capsize=4,
                       color=cols[m], label=m, lw=2)
    ax[0].axvspan(0, 1, color="grey", alpha=.18, zorder=0)
    ax[0].set_xlabel(r"realized weight $\lambda=(x_i'-x_i)/(x_j-x_i)$")
    ax[0].set_ylabel("density"); ax[0].set_title("(a) A1: convexity\nshaded = region classical theory permits")
    ax[1].plot([0, 1], [0, 1], "k--", lw=1)
    ax[1].set_xlabel("pair mean before"); ax[1].set_ylabel("pair mean after")
    ax[1].set_title("(b) A2: conservation\ndashed = mean-preserving")
    ax[2].set_xticks(range(4))
    ax[2].set_xticklabels(["neutral\n(7w)", "assertive\n(15w)", "hedged\n(19w)", "verbose\n(21w)"], fontsize=8)
    ax[2].set_ylabel(r"mean $\lambda$")
    ax[2].set_title("(c) A3: content-independence\nflat = classical prediction; x ordered by length")
    ax[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    out = os.path.join(a.results, "figure1.png")
    fig.savefig(out, dpi=170, bbox_inches="tight"); print(f"\n[fig] {out}")


if __name__ == "__main__":
    main()
