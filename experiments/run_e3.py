"""
E3: populations of n = 10^4 agents driven by a model's fitted E1 operator (CPU).

The sweep crosses graph connectivity (27 graphs: Watts-Strogatz, Erdos-Renyi and
Barabasi-Albert at three densities and three seeds) with the confidence
structure of the population (initial mean mu and committed fraction), for each
population claim, and records where each population ends after 30 rounds.

With several framings, all framings run inside one process and share each
cell's initial state and neighbour draws, so framings are compared on matched
cells (Table 3).

usage: python -m experiments.run_e3 --model Qwen2.5-3B-Instruct
       python -m experiments.run_e3 --model Qwen2.5-3B-Instruct \
           --framings neutral,assertive,hedged,verbose --out results/e3_framing_Qwen2.5-3B-Instruct.csv
needs  <results>/e1_<tag>*.csv
writes <results>/e3_sweep_<tag>.csv (or --out)
"""
import argparse, itertools, os, time
import numpy as np, pandas as pd
from consensus import largescale as L
from consensus import population as P
from consensus.claims import POPULATION_CLAIMS
from consensus.data import load_e1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="model tag, e.g. Qwen2.5-3B-Instruct")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--props", default=",".join(POPULATION_CLAIMS))
    ap.add_argument("--framings", default="neutral")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    tag = a.model.split("/")[-1]

    e1 = load_e1(a.results, tag)
    props, framings = a.props.split(","), a.framings.split(",")
    ops = {(p, fr): P.fit_operator(e1, p, fr) for p in props for fr in framings}

    rows, t0 = [], time.time()
    cfgs = [(fam, pv, s) for fam, (_, _, pvs) in L.FAMILIES.items() for pv in pvs
            for s in range(a.seeds)]
    for ci, (fam, pv, s) in enumerate(cfgs):
        build, pname, _ = L.FAMILIES[fam]
        A = L.to_csr(build(a.n, pv, s), a.n)
        l2 = L.lambda2(A, seed=s)
        deg = float(np.asarray(A.sum(1)).mean())
        for prop, mu, st in itertools.product(props, L.MU, L.COMMITTED):
            seed = L.key_seed(L.cell_key(fam, pv, s, prop, mu, st))
            x0, stub = L.initial_state(a.n, mu, st, np.random.default_rng(seed))
            for fr in framings:
                # a fresh generator from the same seed, so neighbour draws are
                # matched across framings as well as the initial state
                xf = L.simulate(A, ops[(prop, fr)], x0, stub, a.rounds, np.random.default_rng(seed))
                rows.append(dict(family=fam, param=pv, seed=s, lambda2=l2, mean_deg=deg,
                                 prop=prop, mu=mu, stub=st, framing=fr,
                                 init_mean=float(x0.mean()), **L.classify(xf)))
        print(f"[E3] {ci+1}/{len(cfgs)} {fam}/{pname}={pv}/s{s} l2={l2:.4f} "
              f"{time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(rows); df["model"] = tag
    out = a.out or os.path.join(a.results, f"e3_sweep_{tag}.csv")
    df.to_csv(out, index=False)
    print(f"[E3] wrote {out} ({len(df)} runs, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
