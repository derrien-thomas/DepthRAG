#!/bin/bash
# Everything, in order:  ./run.sh qwen3-embedding-0.6b
# Finished work is skipped, so run it again after an interruption.
# With CUDA it needs two 94 GB GPUs, as LatentRAG. On a Mac, the baselines that need CUDA are not run.
set -e
retriever=${1:-qwen3-embedding-0.6b}
if command -v nvidia-smi > /dev/null; then
  train="uv run torchrun --nproc_per_node 2 train.py"; only=""
  evaluate="env CUDA_VISIBLE_DEVICES=0 uv run evaluate.py"
else
  train="uv run train.py"; evaluate="uv run evaluate.py"; only="--only-ours"
fi

uv run verify.py $retriever
$evaluate direct --retriever $retriever
$evaluate naive_rag --retriever $retriever
uv run report.py $retriever --check --only-ours    # stops here unless our harness gives the published scores
if [ -z "$only" ]; then
  ./baselines.sh $retriever
  uv run verify.py $retriever          # do we retrieve the same passages as LatentRAG's code?
  uv run report.py $retriever --check  # stops here unless every published score is reproduced
fi
for seed in 42 43 44; do
  for system in latent text_rag latent_one_search latent_no_null closed_book; do
    $train $system --retriever $retriever --seed $seed
    $evaluate $system --retriever $retriever --seed $seed
    uv run report.py $retriever > runs/$retriever/report.md
  done
done
uv run verify.py $retriever
cat runs/$retriever/report.md
