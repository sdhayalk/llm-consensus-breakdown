"""
E2: populations of 12 real LLM agents on four graphs, replayed through the
fitted E1 operator and classical DeGroot with the same schedule and start.

Each round every agent hears one random neighbour. Agents keep no history:
every update is a fresh four-turn prompt with the agent's current credence and
its peer's (neutral framing). Progress is saved after every population, so an
interrupted run resumes where it stopped.

usage: python -m experiments.run_e2 --model Qwen/Qwen2.5-3B-Instruct [--quant 4bit]
needs  <results>/e1_<tag>*.csv
writes <results>/e2_<tag>.csv
"""
import argparse, os, time
import pandas as pd, torch
from consensus import population as P
from consensus.claims import POPULATION_CLAIMS, TEXT, TRUTH
from consensus.credence import CredenceReader
from consensus.data import load_e1
from consensus.models import load_model, precision_label, tag as model_tag
from consensus.prompts import build

TOPOS = ["complete", "ring", "star", "smallworld"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Hugging Face model id")
    ap.add_argument("--quant", default="none", choices=["none", "4bit"])
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--results", default="results")
    ap.add_argument("--no-llm", action="store_true", help="fitted operator and DeGroot only")
    a = ap.parse_args()
    tag = model_tag(a.model)

    e1 = load_e1(a.results, tag)
    print(f"[E2] E1 operator source: {len(e1)} rows for {tag}", flush=True)

    reader = None
    if not a.no_llm:
        tok, mdl = load_model(a.model, a.quant)
        reader = CredenceReader(mdl, tok)
        print(f"[E2] precision={precision_label(a.quant)} readout_mode={reader.mode}", flush=True)

    total = len(TOPOS) * len(POPULATION_CLAIMS) * a.seeds
    part = os.path.join(a.results, f"e2_{tag}.partial.csv")
    finished = set()
    if os.path.exists(part):
        pp = pd.read_csv(part)
        finished = set(zip(pp.topology, pp["prop"], pp.seed))
        print(f"[E2] resuming: {len(finished)} populations already in {part}", flush=True)
    t0, done = time.time(), len(finished)
    for topo in TOPOS:
        for prop in POPULATION_CLAIMS:
            f = P.fit_operator(e1, prop)
            for seed in range(a.seeds):
                if (topo, prop, seed) in finished:
                    continue
                pop = []
                g = P.make_graph(topo, a.n, seed)
                sched = P.make_schedule(g, a.n, a.rounds, seed)
                x0 = P.initial_state(a.n, seed)
                trajs = {"surrogate": P.run_surrogate(x0, sched, f),
                         "degroot":   P.run_degroot(x0, sched)}
                if reader is not None:
                    trajs["llm"] = P.run_llm(x0, sched, reader, build, TEXT[prop], a.batch)
                for dyn, tr in trajs.items():
                    for r in range(tr.shape[0]):
                        for i in range(a.n):
                            pop.append(dict(topology=topo, prop=prop, truth=TRUTH[prop],
                                            seed=seed, dynamics=dyn, round=r,
                                            agent=i, x=tr[r, i]))
                pd.DataFrame(pop).to_csv(part, mode="a", header=not os.path.exists(part), index=False)
                done += 1
                el = time.time() - t0
                print(f"[E2] {done}/{total} {topo}/{prop}/s{seed} "
                      f"{el:.0f}s eta {el/max(done - len(finished), 1)*(total-done):.0f}s", flush=True)

    df = pd.read_csv(part); df["model"] = tag
    df["precision"] = precision_label(a.quant)
    df["readout_mode"] = (reader.mode + ("+prefix" if reader.prefix_ids else "")) if reader else "n/a"
    out = os.path.join(a.results, f"e2_{tag}.csv"); df.to_csv(out, index=False)
    os.remove(part)
    print(f"[E2] wrote {out} ({len(df)} rows, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
