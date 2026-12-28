"""
E2: multi-agent populations on graphs.

Three dynamics are replayed through the SAME pre-generated interaction schedule
and initial condition, so trajectories are directly comparable point-by-point:

  llm       real LLM agents, one credence readout per update
  surrogate the operator f(x_i,x_j) fitted from E1, bilinearly interpolated
  degroot   classical linear consensus x_i <- (1-a) x_i + a x_j   (the null)
"""
import numpy as np, networkx as nx, torch
from scipy.interpolate import RegularGridInterpolator

GRID = np.array([5, 20, 35, 50, 65, 80, 95]) / 100.0


def make_graph(topology, n, seed):
    if topology == "complete":    g = nx.complete_graph(n)
    elif topology == "ring":      g = nx.cycle_graph(n)
    elif topology == "star":      g = nx.star_graph(n - 1)
    elif topology == "smallworld":g = nx.watts_strogatz_graph(n, 4, 0.3, seed=seed)
    else: raise ValueError(topology)
    return g


def make_schedule(g, n, rounds, seed):
    """Per round, every agent picks one neighbour to listen to. Fixed in advance
    so all three dynamics see an identical interaction sequence."""
    rng = np.random.default_rng(seed)
    nbrs = {i: sorted(g.neighbors(i)) for i in range(n)}
    return [[(i, nbrs[i][rng.integers(len(nbrs[i]))]) if nbrs[i] else (i, i)
             for i in range(n)] for _ in range(rounds)]


def initial_state(n, seed):
    return np.round(np.random.default_rng(seed + 9973).uniform(.05, .95, n), 2)


def fit_operator(e1_df, prop, framing="neutral"):
    """7x7 grid of x_i' from E1 -> continuous f(x_i,x_j) by bilinear interp."""
    d = e1_df[(e1_df["prop"] == prop) & (e1_df.framing == framing)]
    M = np.full((len(GRID), len(GRID)), np.nan)
    for _, r in d.iterrows():
        M[np.argmin(abs(GRID - r.xi)), np.argmin(abs(GRID - r.xj))] = r.xi_post
    if np.isnan(M).any():                      # fill any gap by row mean
        M = np.where(np.isnan(M), np.nanmean(M, axis=1, keepdims=True), M)
    return RegularGridInterpolator((GRID, GRID), M, bounds_error=False, fill_value=None)


def run_surrogate(x0, schedule, f):
    x, traj = x0.copy(), [x0.copy()]
    for rnd in schedule:
        nx_ = x.copy()
        for i, j in rnd:
            if i != j:
                nx_[i] = float(np.clip(f([[np.clip(x[i],.05,.95),
                                           np.clip(x[j],.05,.95)]])[0], 0, 1))
        x = nx_; traj.append(x.copy())
    return np.array(traj)


def run_degroot(x0, schedule, alpha=0.5):
    x, traj = x0.copy(), [x0.copy()]
    for rnd in schedule:
        nx_ = x.copy()
        for i, j in rnd:
            if i != j: nx_[i] = (1 - alpha) * x[i] + alpha * x[j]
        x = nx_; traj.append(x.copy())
    return np.array(traj)


def run_llm(x0, schedule, reader, build_fn, prop_text, batch=8):
    """One batched readout per round: all N agents update synchronously."""
    x, traj = x0.copy(), [x0.copy()]
    for rnd in schedule:
        act = [(i, j) for i, j in rnd if i != j]
        convs = [build_fn(prop_text, int(round(x[i] * 100)),
                          int(round(x[j] * 100)), "neutral") for i, j in act]
        vals = []
        if convs:
            while True:
                try:
                    vals = reader.read(convs, batch_probes=batch); break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); batch = max(1, batch // 2)
                    print(f"[E2] OOM -> batch_probes={batch}", flush=True)
        nx_ = x.copy()
        for (i, _), v in zip(act, vals): nx_[i] = v
        x = nx_; traj.append(x.copy())
    return np.array(traj)
