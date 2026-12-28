"""
Check the probability readout against what the model actually writes.

For every claim, one control prompt (prior 0.50) and one peer prompt (prior
0.35, neutral peer at 0.80) are read out and also answered greedily in text.
The first number of each written reply is compared with the readout. A working
readout tracks the written answer, while wrong token ids or a wrong prefix
decision give a correlation near zero.

usage: python -m experiments.check_readout --model Qwen/Qwen2.5-0.5B-Instruct [--quant 4bit]
writes <results>/sanity_<tag>.json, exits with 1 if the check fails
"""
import argparse, json, os, re, sys
import numpy as np, torch
from consensus.claims import PROPOSITIONS
from consensus.credence import CredenceReader
from consensus.models import load_model, tag as model_tag
from consensus.prompts import build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Hugging Face model id")
    ap.add_argument("--quant", default="none", choices=["none", "4bit"])
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    tag = model_tag(a.model)
    os.makedirs(a.results, exist_ok=True)

    tok, mdl = load_model(a.model, a.quant)
    rd = CredenceReader(mdl, tok)
    convs = ([build(t, 50) for _, t, _ in PROPOSITIONS]
             + [build(t, 35, 80, "neutral") for _, t, _ in PROPOSITIONS])
    read = np.array(rd.read(convs, batch_probes=4))
    gen, texts = [], []
    for c in convs:
        ids = torch.tensor([rd._render(c)], device="cuda")
        out = mdl.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=6,
                           do_sample=False, pad_token_id=tok.pad_token_id)
        txt = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
        m = re.match(r"\s*(\d{1,2})(?!\d)", txt)
        gen.append(int(m.group(1)) / 99 if m else np.nan); texts.append(txt)
    gen = np.array(gen); ok = ~np.isnan(gen)
    corr = float(np.corrcoef(read[ok], gen[ok])[0, 1]) if ok.sum() > 2 else float("nan")
    mad = float(np.abs(read[ok] - gen[ok]).mean()) if ok.any() else float("nan")
    print(f"readout check {a.model}: mode={rd.mode} prefix={rd.prefix_ids}  numeric replies {ok.mean():.0%}  "
          f"corr(readout, written) {corr:.3f}  mean|diff| {mad:.3f}")
    for i in [0, len(PROPOSITIONS)]:
        print(f"   e.g. readout {read[i]:.3f}  written {texts[i]!r}")
    res = dict(model=a.model, mode=rd.mode, prefix_ids=rd.prefix_ids, frac_numeric=float(ok.mean()),
               corr=corr, mean_abs_diff=mad, passed=bool(ok.mean() >= .5 and corr >= .6))
    with open(os.path.join(a.results, f"sanity_{tag}.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print("readout check", "PASS" if res["passed"] else "FAIL")
    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
