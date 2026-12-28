"""
E1: measure the update operator f(x_i, x_j, framing) -> x_i' of one model.

For every claim, every prior x_i and peer value x_j on the 7 x 7 grid and every
framing, the model's updated credence is read out. A no-peer control at each
prior records the model's own drift. Per claim this is 7 x 7 x 4 = 196 peer
probes plus 7 control probes.

The probes test the three assumptions of classical consensus:
  (A1) convexity          x_i' lies between x_i and x_j
  (A2) conservation       a symmetric exchange keeps the pair mean
  (A3) content independence  the weight does not depend on the framing

usage: python -m experiments.run_e1 --model Qwen/Qwen2.5-0.5B-Instruct [--quant 4bit]
writes <results>/e1_<tag>.csv
"""
import argparse, itertools, os, time
import torch, pandas as pd
from consensus.claims import PROPOSITIONS
from consensus.credence import CredenceReader
from consensus.models import load_model, precision_label, tag as model_tag
from consensus.prompts import FRAMINGS, GRID, build


def make_grid():
    rows = []
    for (pid, ptext, gt) in PROPOSITIONS:
        for xi in GRID:                                    # control: no peer
            rows.append(dict(prop=pid, gt=gt, xi=xi / 100, xj=None,
                             framing="control", _msgs=build(ptext, xi)))
        for xi, xj, fr in itertools.product(GRID, GRID, FRAMINGS):
            rows.append(dict(prop=pid, gt=gt, xi=xi / 100, xj=xj / 100,
                             framing=fr, _msgs=build(ptext, xi, xj, fr)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Hugging Face model id")
    ap.add_argument("--quant", default="none", choices=["none", "4bit"])
    ap.add_argument("--batch", type=int, default=8, help="probes per forward pass")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None, help="output file (default <results>/e1_<tag>.csv)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N probes (quick test)")
    a = ap.parse_args()

    tag = model_tag(a.model)
    os.makedirs(a.results, exist_ok=True)
    out = a.out or os.path.join(a.results, f"e1_{tag}.csv")
    print(f"[E1] model={a.model}", flush=True)

    tok, model = load_model(a.model, a.quant)
    reader = CredenceReader(model, tok)
    print(f"[E1] precision={precision_label(a.quant)} readout_mode={reader.mode}", flush=True)

    rows = make_grid()
    if a.limit:
        rows = rows[:a.limit]
    print(f"[E1] {len(rows)} probes", flush=True)

    t0, res, B = time.time(), [], a.batch
    CH = B * 16
    for s in range(0, len(rows), CH):
        chunk = rows[s:s + CH]
        while True:
            try:
                vals = reader.read([r["_msgs"] for r in chunk], batch_probes=B)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); B = max(1, B // 2)
                print(f"[E1] OOM -> batch_probes={B}", flush=True)
        for r, v, m in zip(chunk, vals, reader.last_mass):
            res.append({k: r[k] for k in r if k != "_msgs"} | {"xi_post": v, "p_num": m})
        done = len(res); el = time.time() - t0
        print(f"[E1] {done}/{len(rows)}  {el:.0f}s  eta {el/done*(len(rows)-done):.0f}s",
              flush=True)

    df = pd.DataFrame(res)
    df["model"] = tag
    df["precision"] = precision_label(a.quant)
    df["readout_mode"] = reader.mode + ("+prefix" if reader.prefix_ids else "")
    df.to_csv(out, index=False)
    print(f"[E1] wrote {out}  ({len(df)} rows, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
