"""Large populations (E3): graph families, algebraic connectivity, initial
conditions and the simulation of n = 10^4 agents with a fitted operator.

Every sweep cell draws its initial state and its neighbour choices from a seed
derived from the cell's key, so a cell gives the same result in any process and
whatever other cells are run with it."""
import hashlib
import numpy as np, networkx as nx
import scipy.sparse as sp
from scipy.sparse.linalg import lobpcg

FAMILIES = {                       # (builder, parameter name, parameter values)
    "ws":  (lambda n, k, s: nx.watts_strogatz_graph(n, int(k), 0.1, seed=int(s) + 1), "k", [4, 8, 16]),
    "er":  (lambda n, k, s: nx.gnm_random_graph(n, int(n * k / 2), seed=int(s) + 1),   "k", [4, 8, 16]),
    "ba":  (lambda n, m, s: nx.barabasi_albert_graph(n, int(m), seed=int(s) + 1),      "m", [2, 4, 8]),
}
COMMITTED = [0.0, 0.01, 0.02, 0.05, 0.10]   # fraction of agents committed at 0.95
MU = [0.3, 0.5, 0.7]                        # mean of the initial credences
INIT_SD = 0.18
COMMITTED_VALUE = 0.95
CONSENSUS_SD = 0.12                         # a population is in consensus when its s.d. is below this


def to_csr(g, n):
    A = nx.to_scipy_sparse_array(g, nodelist=range(n), format="csr")
    return A.astype(np.float32)


def lambda2(A, seed=0):
    """Algebraic connectivity: the smallest non-zero Laplacian eigenvalue.

    LOBPCG with the constant null vector deflated and a Jacobi preconditioner.
    (Shift-invert eigsh needs a sparse LU of L, which is slow at n = 10^4.)"""
    n = A.shape[0]
    d = np.asarray(A.sum(1)).ravel()
    if (d == 0).any():
        return 0.0                                   # isolated node => disconnected
    L = (sp.diags(d) - A).astype(np.float64).tocsr()
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 2))
    Y = np.ones((n, 1))                              # deflate the constant vector
    X -= Y @ (Y.T @ X) / n
    M = sp.diags(1.0 / np.maximum(d, 1e-9))
    try:
        w, _ = lobpcg(L, X, Y=Y, M=M, tol=1e-6, maxiter=2000, largest=False)
        return float(np.min(np.atleast_1d(w)))
    except Exception:
        return float("nan")


def build_graphs(n, seeds):
    """All graphs of the E3 sweep: (family, parameter, seed, A, lambda2, mean degree)."""
    out = []
    for fam, (build, _, pvs) in FAMILIES.items():
        for pv in pvs:
            for s in range(seeds):
                A = to_csr(build(n, pv, s), n)
                out.append((fam, pv, s, A, lambda2(A, seed=s), float(np.asarray(A.sum(1)).mean())))
    return out


def neighbours(A, rng):
    """One uniformly random neighbour per node, vectorised over the CSR."""
    ip, idx = A.indptr, A.indices
    deg = np.diff(ip)
    off = (rng.random(len(deg)) * np.maximum(deg, 1)).astype(np.int64)
    j = np.where(deg > 0, idx[np.minimum(ip[:-1] + off, len(idx) - 1)],
                 np.arange(len(deg)))
    return j


def key_seed(key):
    """Seed derived from a text key. Python's hash() is randomised per process,
    so a fixed hash is used instead."""
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big") % 2**32


def cell_key(fam, pv, s, prop, mu, st):
    return f"{fam}|{pv}|{s}|{prop}|{mu}|{st}"


def initial_state(n, mu, st, rng):
    """Initial credences around mu, with a fraction st of agents committed at 0.95."""
    x0 = np.clip(rng.normal(mu, INIT_SD, n), .02, .98).astype(np.float32)
    k = int(st * n)
    stub = np.zeros(n, bool)
    if k:
        idx = rng.choice(n, k, replace=False)
        stub[idx] = True
        x0[idx] = COMMITTED_VALUE
    return x0, stub


def step(A, f, x, x0, stub, rng):
    """One synchronous round: every agent hears one random neighbour and updates
    with the fitted operator. Inputs are clipped to the measured grid
    [0.05, 0.95], outputs to [0, 1]. Committed agents never move."""
    j = neighbours(A, rng)
    q = np.stack([np.clip(x, .05, .95), np.clip(x[j], .05, .95)], 1)
    nx_ = np.clip(f(q), 0, 1).astype(np.float32)
    nx_[stub] = x0[stub]
    return nx_


def simulate(A, f, x0, stub, rounds, rng):
    x = x0.copy()
    for _ in range(rounds):
        x = step(A, f, x, x0, stub, rng)
    return x


def classify(x, thresh=CONSENSUS_SD):
    """Final mean and spread, the share of agents on each side, and whether the
    population reached consensus or split."""
    lo, hi = (x < .33).mean(), (x > .67).mean()
    return dict(mean=float(x.mean()), std=float(x.std()),
                frac_lo=float(lo), frac_hi=float(hi),
                consensus=bool(x.std() < thresh),
                polarised=bool(lo > .2 and hi > .2))
