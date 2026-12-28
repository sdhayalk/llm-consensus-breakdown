"""
Figure 2: population outcomes at n = 10^4 (E3 sweep), per model.
(a) final credence on the false claims, (b) true against false claims.

usage: python -m analysis.figure2 [--results results]
needs  <results>/e3_sweep_<tag>.csv
writes <results>/figure2.png
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from consensus.claims import FALSE_POPULATION_CLAIMS

M = [("Qwen2.5-0.5B-Instruct", "Qwen\n0.5B"), ("Qwen2.5-1.5B-Instruct", "Qwen\n1.5B"),
     ("Qwen2.5-3B-Instruct", "Qwen\n3B"), ("Qwen2.5-7B-Instruct", "Qwen\n7B"),
     ("gemma-3-4b-it", "Gemma\n4B"), ("Llama-3.1-8B-Instruct", "Llama\n8B"),
     ("Mistral-7B-Instruct-v0.3", "Mistral\n7B"), ("gemma-2-9b-it", "Gemma-2\n9B")]
COLOURS = ["#dc2626", "#d97706", "#059669", "#7c3aed", "#0891b2", "#db2777", "#65a30d", "#475569"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    models = [m for m in M if os.path.exists(os.path.join(a.results, f"e3_sweep_{m[0]}.csv"))]
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 7.6))
    fal, tru = [], []
    for t, lab in models:
        d = pd.read_csv(os.path.join(a.results, f"e3_sweep_{t}.csv"))
        fal.append(d[d["prop"].isin(FALSE_POPULATION_CLAIMS)]["mean"].values)
        tru.append(d[d["prop"] == "t1"]["mean"].values)
        print(f"  {t:26s} false claims: final mean {fal[-1].mean():.3f} "
              f"[{np.percentile(fal[-1], 5):.3f}, {np.percentile(fal[-1], 95):.3f}]  "
              f"runs ending > 0.5: {(fal[-1] > .5).mean():.1%}   true claim: {tru[-1].mean():.3f}")
    labels = [l for _, l in models]
    bp = ax[0].boxplot(fal, tick_labels=labels, patch_artist=True, widths=.55)
    ax[0].tick_params(axis="x", labelsize=9)
    for p, c in zip(bp["boxes"], COLOURS):
        p.set_facecolor(c); p.set_alpha(.75)
    ax[0].axhline(.5, color="k", ls="--", lw=1)
    ax[0].text(.52, .53, "believes the falsehood", fontsize=7.5, color="#7f1d1d")
    ax[0].set_ylabel("final population credence"); ax[0].set_xlabel("model")
    ax[0].set_title("(a) FALSE claims, $n=10^4$, simulated with each fitted operator", loc="left")
    ax[0].set_ylim(0, 1)
    w = .35; xs = np.arange(len(models))
    ax[1].bar(xs - w / 2, [f.mean() for f in fal], w, color="#dc2626", label="false claims")
    ax[1].bar(xs + w / 2, [t.mean() for t in tru], w, color="#2563eb", label="true claims")
    ax[1].axhline(.5, color="k", ls="--", lw=1)
    ax[1].set_xticks(xs); ax[1].set_xticklabels(labels, fontsize=9)
    ax[1].set_ylabel("final population credence"); ax[1].set_xlabel("model")
    ax[1].set_title("(b) true vs false claims", loc="left")
    ax[1].legend(fontsize=8, frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    out = os.path.join(a.results, "figure2.png")
    fig.savefig(out, dpi=170, bbox_inches="tight"); print(f"\n[fig] {out}")


if __name__ == "__main__":
    main()
