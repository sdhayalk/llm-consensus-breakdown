"""Loading the result files written by the experiment scripts, and the E1
statistics behind Table 2.

File names in the results folder:
  e1_<tag>*.csv          E1 pairwise grid (one or more files per model)
  ctrl_e1_<tag>_4bit.csv E1 rerun in 4-bit (quantization check)
  e2_<tag>.csv           E2 trajectories (real agents, fitted operator, DeGroot)
  e3_sweep_<tag>.csv     E3 sweep, neutral framing
  e3_framing_<tag>.csv   E3 sweep, all four framings with matched cells
  e3_extended_<tag>.csv  E3 sweep with extra outcomes and horizons
  e3_sbm_<tag>.csv       E3 two-community graphs
"""
import glob, os
import numpy as np, pandas as pd

MIN_GAP = 0.30          # weights lambda are only computed where |x_j - x_i| >= MIN_GAP
ESC_TOL = 1e-6          # an update escapes the hull when it leaves it by more than this
FRAMING_ORDER = ["neutral", "assertive", "hedged", "verbose"]   # 7, 15, 19, 21 words


def load_e1(results, tag=None):
    """E1 probes of one model (tag) or of every model (tag=None). The column
    `gt` is renamed to `truth` because DataFrame.gt is a method."""
    files = sorted(glob.glob(os.path.join(results, f"e1_{tag}*.csv" if tag else "e1_*.csv")))
    if not files:
        raise FileNotFoundError(f"no E1 files for {tag or 'any model'} in {results}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.rename(columns={"gt": "truth"})
    # a framing arm run on its own can repeat cells that are also in the main grid
    df = df.drop_duplicates(subset=["model", "prop", "xi", "xj", "framing"])
    return df[df.xi_post.notna()]


def load_e2(results, tag):
    return pd.read_csv(os.path.join(results, f"e2_{tag}.csv"))


def peer_rows(d):
    """Peer probes of one model with the matched no-peer control value x_ctrl,
    the gap x_j - x_i and the hull escape depth."""
    ctrl = d[d.framing == "control"].set_index(["prop", "xi"]).xi_post
    p = d[d.framing != "control"].copy()
    p["x_ctrl"] = [ctrl.get((a, b), np.nan) for a, b in zip(p["prop"], p.xi)]
    p["gap"] = p.xj - p.xi
    lo, hi = p[["xi", "xj"]].min(1), p[["xi", "xj"]].max(1)
    p["lo"], p["hi"] = lo, hi
    p["esc"] = np.maximum(lo - p.xi_post, p.xi_post - hi).clip(lower=0)
    return p


def weights(p):
    """Rows with |gap| >= MIN_GAP, with the realized weight lambda and the
    drift-corrected weight lambda_c (matched no-peer change subtracted)."""
    s = p[p.gap.abs() >= MIN_GAP].copy()
    s["lam"] = (s.xi_post - s.xi) / s.gap
    s["lam_c"] = ((s.xi_post - s.xi) - (s.x_ctrl - s.xi)) / s.gap
    return s


def pair_drifts(p):
    """Change in the pair mean after a symmetric exchange, for every pair of
    grid cells measured in both directions."""
    g = p.groupby(["prop", "framing", "xi", "xj"]).xi_post.mean()
    return [(g[(pr, f, a, b)] + g[(pr, f, b, a)]) / 2 - (a + b) / 2
            for (pr, f, a, b) in g.index if a < b and (pr, f, b, a) in g.index]


def table2_stats(d):
    """The Table 2 columns for one model's E1 probes."""
    p = peer_rows(d)
    escaped = p.esc > ESC_TOL
    # strict: escaped against the model's own drift in the no-peer control
    esc_dir = np.sign(p.xi_post - np.where(p.xi_post > p.hi, p.hi, p.lo))
    strict = escaped & (esc_dir * np.sign(p.x_ctrl - p.xi) < 0)
    s = weights(p)
    tr, fa = p[p.truth == 1], p[p.truth == 0]
    return dict(esc=100 * escaped.mean(), strict=100 * strict.mean(),
                lam_neg=100 * (s.lam < 0).mean(), lamc_neg=100 * (s.lam_c < 0).mean(),
                drift=np.mean(np.abs(pair_drifts(p))),
                d_true=(tr.xi_post - tr.xi).mean(), d_false=(fa.xi_post - fa.xi).mean())


def r2(y, X):
    """OLS R^2 with intercept."""
    X = np.column_stack([np.ones(len(y))] + [np.asarray(c, float) for c in X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return float("nan") if y.var() < 1e-12 else 1 - resid.var() / y.var()


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
