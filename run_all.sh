#!/usr/bin/env bash
# Reproduce every experiment and analysis in the paper, from the repository root.
# E1, E2 and the readout check need a CUDA GPU (12 GB is enough). E3 runs on CPU.
# Llama-3.1 and Gemma are gated on Hugging Face: run `huggingface-cli login` first.
set -euo pipefail
RESULTS=${RESULTS:-results}
PY=${PY:-python}

MODELS=(
  "Qwen/Qwen2.5-0.5B-Instruct none"
  "Qwen/Qwen2.5-1.5B-Instruct none"
  "Qwen/Qwen2.5-3B-Instruct none"
  "Qwen/Qwen2.5-7B-Instruct 4bit"
  "google/gemma-3-4b-it none"
  "google/gemma-2-9b-it 4bit"
  "meta-llama/Llama-3.1-8B-Instruct 4bit"
  "mistralai/Mistral-7B-Instruct-v0.3 4bit"
)

for spec in "${MODELS[@]}"; do
  read -r model quant <<< "$spec"
  tag=${model##*/}
  echo "################ $model ($quant)"
  $PY -m experiments.check_readout --model "$model" --quant "$quant" --results "$RESULTS" \
    || { echo "readout check failed for $model, skipping it"; continue; }
  $PY -m experiments.run_e1 --model "$model" --quant "$quant" --results "$RESULTS"
  $PY -m experiments.run_e2 --model "$model" --quant "$quant" --results "$RESULTS"
  $PY -m experiments.run_e3 --model "$tag" --results "$RESULTS"
  $PY -m experiments.run_e3 --model "$tag" --framings neutral,assertive,hedged,verbose \
    --results "$RESULTS" --out "$RESULTS/e3_framing_$tag.csv"
done

# 4-bit rerun of E1 for two models that otherwise run in bf16 (quantization check)
for model in Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct; do
  $PY -m experiments.run_e1 --model "$model" --quant 4bit --results "$RESULTS" \
    --out "$RESULTS/ctrl_e1_${model##*/}_4bit.csv"
done

# horizons up to 100 rounds, consensus timing, flexible agents, two-community graphs
$PY -m experiments.run_e3_extended --results "$RESULTS"

echo "################ analyses"
$PY -m analysis.table2          --results "$RESULTS" | tee "$RESULTS/table2.txt"
$PY -m analysis.figure1         --results "$RESULTS" > "$RESULTS/figure1.txt"
$PY -m analysis.e1_details      --results "$RESULTS" | tee "$RESULTS/e1_details.txt"
$PY -m analysis.figure2         --results "$RESULTS" | tee "$RESULTS/figure2.txt"
$PY -m analysis.figure3         --results "$RESULTS" | tee "$RESULTS/figure3.txt"
$PY -m analysis.e2_summary      --results "$RESULTS" | tee "$RESULTS/e2_summary.txt"
$PY -m analysis.e2_baselines    --results "$RESULTS" | tee "$RESULTS/e2_baselines.txt"
$PY -m analysis.table3          --results "$RESULTS" | tee "$RESULTS/table3.txt"
$PY -m analysis.table6          --results "$RESULTS" | tee "$RESULTS/table6.txt"
$PY -m analysis.e3_robustness   --results "$RESULTS" | tee "$RESULTS/e3_robustness.txt"
$PY -m analysis.claims_evidence --results "$RESULTS" | tee "$RESULTS/claims_evidence.txt"
echo "################ done, see $RESULTS/"
