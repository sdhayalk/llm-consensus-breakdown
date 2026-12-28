"""
Evidence for each formal claim of Section IV, checked against the experiment
that bears on it (the mapping of Table 1).

  Proposition IV.1  hull escape destroys monotone contraction   E1 escapes, E2 diameter
  Corollary IV.2    negative weights cannot come from averaging  E1 lambda < 0
  Proposition IV.3  drift relocates the fixed point              E1 pair drift, E3 slope in mu
  Corollary IV.4    confident false consensus                    E3 false-claim outcomes
  Proposition IV.5  content dependence underdetermines the graph E1 framing ANOVA, E3 framing sweep

usage: python -m analysis.claims_evidence [--results results] [--e2-model Qwen2.5-3B-Instruct]
"""
import argparse, os
import numpy as np, pandas as pd
from scipy import stats
from analysis.figure3 import wide
from consensus.claims import FALSE_POPULATION_CLAIMS
from consensus.data import FRAMING_ORDER, MIN_GAP, load_e1, load_e2, pair_drifts, peer_rows, weights

ORDER = ["Qwen2.5-0.5B-Instruct", "Qwen2.5-1.5B-Instruct", "Qwen2.5-3B-Instruct",
         "Qwen2.5-7B-Instruct", "gemma-3-4b-it", "Llama-3.1-8B-Instruct",
         "Mistral-7B-Instruct-v0.3", "gemma-2-9b-it"]
BAR = "=" * 72


def sweeps(results, kind):
    for m in ORDER:
        f = os.path.join(results, f"e3_{kind}_{m}.csv")
        if os.path.exists(f):
            yield m, pd.read_csv(f)


def prop1(e1, results, e2_model):
    print(f"\n{BAR}\n  PROPOSITION IV.1  hull escape destroys monotone contraction\n{BAR}")
    print("  (i) E1: do updates leave the convex hull?   [A1 requires 0%]")
    for m, d in e1.groupby("model"):
        esc = peer_rows(d).esc
        print(f"      {m:26s} escape {(esc > 1e-6).mean():6.1%}   mean depth {esc[esc > 1e-6].mean():.3f}")
    print(f"\n  (ii) E2 ({e2_model}): does the population diameter D(t) rise?")
    print("       [A1 makes D(t) non-increasing, so rises must be 0%]")
    w = wide(load_e2(results, e2_model)).dropna(subset=["llm", "degroot"])
    for dyn in ["llm", "degroot"]:
        D = w.groupby(["topology", "prop", "seed", "round"])[dyn].agg(lambda x: x.max() - x.min())
        D = D.reset_index().rename(columns={dyn: "D"}).sort_values(["topology", "prop", "seed", "round"])
        D["dD"] = D.groupby(["topology", "prop", "seed"]).D.diff()
        r = D.dropna(subset=["dD"])
        lab = {"llm": "real LLM agents", "degroot": "DeGroot (control)"}[dyn]
        print(f"      {lab:20s} rounds where D increased: {(r.dD > 1e-9).mean():6.1%}"
              f"   max single rise {r.dD.max():+.3f}")


def cor2(e1):
    print(f"\n{BAR}\n  COROLLARY IV.2  negative weights cannot come from averaging\n{BAR}")
    print("  E1: share of updates moving AWAY from the peer")
    for m, d in e1.groupby("model"):
        s = weights(peer_rows(d))
        print(f"      {m:26s} lam<0 {(s.lam < 0).mean():6.1%}   lam>1 {(s.lam > 1).mean():5.1%}"
              f"   admissible {((s.lam >= 0) & (s.lam <= 1)).mean():6.1%}   lam_c<0 {(s.lam_c < 0).mean():6.1%}")


def prop3(e1, results):
    print(f"\n{BAR}\n  PROPOSITION IV.3  drift relocates the fixed point\n{BAR}")
    print("  (i) E1: is there a per-exchange mean drift b?   [A2 requires b=0]")
    for m, d in e1.groupby("model"):
        print(f"      {m:26s} b = {np.mean(pair_drifts(peer_rows(d))):+.3f}")
    print("\n  (ii) E3: does the end point depend on where the population started?")
    print("       [A2 requires the final mean to track mu one-for-one, slope 1]")
    for m, d in sweeps(results, "sweep"):
        by = d.groupby("mu")["mean"].mean()
        sl = np.polyfit(d.mu, d["mean"], 1)[0]
        print(f"      {m:26s} final mean by mu: " +
              "  ".join(f"{k:.1f}->{v:.3f}" for k, v in by.items()) +
              f"   slope {sl:+.3f}  spread {by.max() - by.min():.3f}")


def cor4(results):
    print(f"\n{BAR}\n  COROLLARY IV.4  confident false consensus\n{BAR}")
    print("  E3: where do populations end on claims that are FALSE?")
    for m, d in sweeps(results, "sweep"):
        f = d[d["prop"].isin(FALSE_POPULATION_CLAIMS)]; t = d[d["prop"] == "t1"]
        print(f"      {m:26s} false {f['mean'].mean():.3f}  true {t['mean'].mean():.3f}"
              f"   runs believing the falsehood {(f['mean'] > .5).mean():6.1%}")


def prop5(e1, results):
    print(f"\n{BAR}\n  PROPOSITION IV.5  content dependence underdetermines the graph\n{BAR}")
    print("  (i) E1: does lambda depend on wording?   [A3 requires no dependence]")
    for m, d in e1.groupby("model"):
        s = weights(peer_rows(d))
        gs = [g for g in (s[s.framing == f].lam.dropna() for f in FRAMING_ORDER) if len(g)]
        F, pv = stats.f_oneway(*gs)
        print(f"      {m:26s} F={F:6.1f}  p={pv:9.2e}  {'violated' if pv < .05 else 'not violated'}")
    print("\n  (ii) E3: do identical graphs reach different outcomes under different wording?")
    for m, d in sweeps(results, "framing"):
        by = d.groupby("framing")["mean"].mean()
        piv = d.pivot_table(index=["family", "param", "seed", "prop", "mu", "stub"],
                            columns="framing", values="mean")
        rng_ = piv.max(1) - piv.min(1)
        print(f"      {m:26s} " + "  ".join(f"{k[:4]} {v:.3f}" for k, v in by.items()) +
              f"   | per-cell spread mean {rng_.mean():.3f} max {rng_.max():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--e2-model", default="Qwen2.5-3B-Instruct")
    a = ap.parse_args()
    e1 = load_e1(a.results)
    print(f"E1: {len(e1)} probes, weights computed where |x_j - x_i| >= {MIN_GAP}")
    prop1(e1, a.results, a.e2_model)
    cor2(e1)
    prop3(e1, a.results)
    cor4(a.results)
    prop5(e1, a.results)


if __name__ == "__main__":
    main()
