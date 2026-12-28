"""
E3 extended (CPU): the robustness checks on the large-population results.

A) The E3 sweep (same graphs, cells, initial states and neighbour draws as
   run_e3.py, neutral framing) run for 100 rounds. Recorded per cell:
     * population mean at rounds 1, 2, 5, 10, 30, 60 and 100
     * at round 30: mean, spread, share above 0.67, and the mean, spread and
       consensus of the flexible (non-committed) agents only
     * the first round (up to 30) at which all agents, and the flexible agents,
       reach consensus (s.d. below 0.12)
B) Two-community graphs (stochastic block model, 2 x 5,000 agents, expected
   within-community degree 8) with opinions split 0.3 / 0.7 between the
   communities and the expected number of cross-community links per agent set
   to 0.01, 0.1, 1 or 4. Recorded: mean and gap between the communities at
   rounds 1, 2, 5, 10 and 30.

usage: python -m experiments.run_e3_extended [--models Qwen2.5-3B-Instruct,...]
needs  <results>/e1_<tag>*.csv
writes <results>/e3_extended_<tag>.csv and <results>/e3_sbm_<tag>.csv
"""
import argparse, itertools, os, time
import numpy as np, pandas as pd, networkx as nx
from consensus import largescale as L
from consensus import population as P
from consensus.claims import POPULATION_CLAIMS
from consensus.data import load_e1
from consensus.models import TAGS

HORIZONS = [1, 2, 5, 10, 30, 60, 100]
FINAL = 30                                   # the round at which E3 outcomes are reported
SBM_HORIZONS = [1, 2, 5, 10, 30]
K_IN = 8.0                                   # expected within-community degree
BRIDGE = [0.01, 0.1, 1.0, 4.0]               # expected cross-community degree


def sweep_cell(A, f, x0, stub, rng, rounds):
    x, rec = x0.copy(), {}
    conv_all = conv_flex = np.nan
    for r in range(1, rounds + 1):
        x = L.step(A, f, x, x0, stub, rng)
        if r <= FINAL:
            if np.isnan(conv_all) and x.std() < L.CONSENSUS_SD:
                conv_all = r
            if np.isnan(conv_flex) and x[~stub].std() < L.CONSENSUS_SD:
                conv_flex = r
        if r in HORIZONS:
            rec[f"m{r}"] = float(x.mean())
        if r == FINAL:
            flex = x[~stub]
            rec.update(mean=float(x.mean()), std=float(x.std()),
                       frac_hi=float((x > .67).mean()),
                       mean_flex=float(flex.mean()), std_flex=float(flex.std()),
                       consensus=bool(x.std() < L.CONSENSUS_SD),
                       consensus_flex=bool(flex.std() < L.CONSENSUS_SD))
    rec.update(conv_round=conv_all, conv_round_flex=conv_flex)
    return rec


def sbm_run(A, f, x0, rng, comm):
    x, rec = x0.copy(), {}
    stub = np.zeros(len(x0), bool)
    for r in range(1, max(SBM_HORIZONS) + 1):
        x = L.step(A, f, x, x0, stub, rng)
        if r in SBM_HORIZONS:
            rec[f"m{r}"] = float(x.mean())
            rec[f"gap{r}"] = float(abs(x[comm == 0].mean() - x[comm == 1].mean()))
    rec["std30"] = float(x.std())
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(TAGS), help="comma separated model tags")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--rounds", type=int, default=max(HORIZONS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    props = POPULATION_CLAIMS

    std_graphs = L.build_graphs(a.n, a.seeds)
    half = a.n // 2
    comm = np.repeat([0, 1], half)
    sbm_graphs = []
    for c in BRIDGE:
        for s in range(a.seeds):
            p_in, p_out = K_IN / (half - 1), c / half
            g = nx.stochastic_block_model([half, half], [[p_in, p_out], [p_out, p_in]], seed=1000 + s)
            A = L.to_csr(g, a.n)
            sbm_graphs.append((c, s, A, L.lambda2(A, seed=s), float(np.asarray(A.sum(1)).mean())))
    print(f"[E3x] graphs: {len(std_graphs)} standard, {len(sbm_graphs)} two-community", flush=True)

    for tag in a.models.split(","):
        t0 = time.time()
        e1 = load_e1(a.results, tag)
        ops = {p: P.fit_operator(e1, p, "neutral") for p in props}

        rows = []                                                   # A
        for fam, pv, s, A, l2, deg in std_graphs:
            for prop, mu, st in itertools.product(props, L.MU, L.COMMITTED):
                seed = L.key_seed(L.cell_key(fam, pv, s, prop, mu, st))
                x0, stub = L.initial_state(a.n, mu, st, np.random.default_rng(seed))
                rec = sweep_cell(A, ops[prop], x0, stub, np.random.default_rng(seed), a.rounds)
                rows.append(dict(family=fam, param=pv, seed=s, lambda2=l2, mean_deg=deg,
                                 prop=prop, mu=mu, stub=st, **rec))
        out = os.path.join(a.results, f"e3_extended_{tag}.csv")
        pd.DataFrame(rows).assign(model=tag).to_csv(out, index=False)

        rows = []                                                   # B
        for c, s, A, l2, deg in sbm_graphs:
            for prop in props:
                seed = L.key_seed(f"sbm|{c}|{s}|{prop}")
                rng = np.random.default_rng(seed)
                x0 = np.clip(rng.normal(np.where(comm == 0, 0.3, 0.7), L.INIT_SD),
                             .02, .98).astype(np.float32)
                rec = sbm_run(A, ops[prop], x0, np.random.default_rng(seed + 1), comm)
                rows.append(dict(bridge=c, seed=s, lambda2=l2, mean_deg=deg, prop=prop,
                                 init_gap=float(abs(x0[comm == 0].mean() - x0[comm == 1].mean())), **rec))
        out2 = os.path.join(a.results, f"e3_sbm_{tag}.csv")
        pd.DataFrame(rows).assign(model=tag).to_csv(out2, index=False)
        print(f"[E3x] {tag}: wrote {out} and {out2} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
