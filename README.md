# The Breakdown of Classical Consensus in LLM Populations

Code for the paper *Network Topology Does Not Predict Where Populations of Small LLMs Settle: The Breakdown of Classical Consensus* by Sahil Rajesh Dhayalkar.

The code measures how an LLM agent updates a numeric belief after hearing one peer, tests the three assumptions of classical (DeGroot) consensus on those updates, and simulates populations of LLM agents on networks.

- **E1** measures the update operator of each model. For every claim it covers a 7 x 7 grid of the agent's prior and the peer's value, under four message framings, plus a no-peer control.
- **E2** runs populations of 12 real LLM agents on four graphs. The same schedule and starting state are replayed through the operator fitted in E1 and through DeGroot averaging.
- **E3** simulates populations of 10,000 agents with each model's fitted operator. It crosses graph connectivity with how confident the population is.

## Repository layout

| Path | Contents |
|---|---|
| `consensus/claims.py` | The 45 claims (15 true, 15 false, 15 uncertain) and the four used in E2 and E3 |
| `consensus/prompts.py` | System prompt, the four peer framings, the 7 x 7 grid and the four-turn chat |
| `consensus/credence.py` | Probability readout of a two-digit credence from the model's next-token distribution |
| `consensus/models.py` | The eight models, their precision, and model loading |
| `consensus/population.py` | E2: graphs, interaction schedules, fitted operator, DeGroot and real-agent dynamics |
| `consensus/largescale.py` | E3: graph families, algebraic connectivity, initial conditions and simulation |
| `consensus/data.py` | Loading result files and the E1 statistics behind Table 2 |
| `experiments/` | Scripts that run the experiments |
| `analysis/` | Scripts that produce the tables, figures and numbers in the paper |
| `run_all.sh` | Runs everything in order |

## Setup

Tested with Python 3.10, PyTorch 2.10, Transformers 5.9 and bitsandbytes 0.49.

```bash
pip install -r requirements.txt
huggingface-cli login        # Llama-3.1 and Gemma are gated models
```

E1, E2 and the readout check need a CUDA GPU. A 12 GB GPU is enough, because the four largest models (Qwen2.5-7B, Gemma-2-9B, Llama-3.1-8B, Mistral-7B) run in 4-bit. E3 and all analyses run on CPU.

## Running

Everything, in order:

```bash
bash run_all.sh
```

Or one step at a time, from the repository root (results go to `results/`):

```bash
# readout check against the model's written answer
python -m experiments.check_readout --model Qwen/Qwen2.5-3B-Instruct
# E1: update operator (add --quant 4bit for the four largest models)
python -m experiments.run_e1 --model Qwen/Qwen2.5-3B-Instruct
# E2: 12 real agents on four graphs (uses the E1 file for the fitted operator)
python -m experiments.run_e2 --model Qwen/Qwen2.5-3B-Instruct
# E3: 10,000 agents, neutral framing, and the matched sweep over all four framings
python -m experiments.run_e3 --model Qwen2.5-3B-Instruct
python -m experiments.run_e3 --model Qwen2.5-3B-Instruct --framings neutral,assertive,hedged,verbose \
    --out results/e3_framing_Qwen2.5-3B-Instruct.csv
# E3 robustness: horizons up to 100 rounds, consensus timing, flexible agents, two-community graphs
python -m experiments.run_e3_extended
```

The experiments write CSV files to `results/`, which git does not track. The analysis scripts read them back from there.

## Where each result comes from

| Result in the paper | Script |
|---|---|
| Table 1 (evidence for each formal claim) | `python -m analysis.claims_evidence` |
| Table 2 (assumption violations, bootstrap intervals, framing ANOVA) | `python -m analysis.table2` |
| Table 3 (final mean under each framing) | `python -m analysis.table3` |
| Table 6 (variance decomposition), rounds to consensus, committed agents | `python -m analysis.table6` |
| Figure 1 (assumption violations) | `python -m analysis.figure1` |
| Figure 2 (population outcomes at n = 10,000) | `python -m analysis.figure2` |
| Figure 3 (validation against real 12-agent populations) | `python -m analysis.figure3` |
| Weight counts, drift on the population claims, 4-bit check | `python -m analysis.e1_details` |
| E2 prediction errors, diameter growth and final states for all models | `python -m analysis.e2_summary` |
| Fitted DeGroot and Friedkin-Johnsen baselines | `python -m analysis.e2_baselines` |
| Other horizons and two-community graphs | `python -m analysis.e3_robustness` |
| Readout against written answers | `python -m experiments.check_readout` |

Tables are also written as LaTeX (`results/table2.tex`, `table3.tex`, `table6.tex`) and figures as PNG (`results/figure1.png`, `figure2.png`, `figure3.png`).

## License

MIT, see `LICENSE`.
