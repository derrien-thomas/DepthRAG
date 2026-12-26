#!/bin/bash
# Run every baseline with the code of LatentRAG, unmodified:  ./baselines.sh qwen3-embedding-0.6b
# Each one is run twice, as in the paper: on all questions for exact match, on 100 per dataset for latency.
# Finished files are skipped. Needs one 94 GB GPU.
set -e
retriever=$1
index=$(sed -n 's/^index: //p' "configs/retriever/$retriever.yaml")
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} USE_WANDB=false VLLM_WORKER_MULTIPROC_METHOD=spawn

if [ ! -f upstream/ready ]; then
  [ -d upstream ] || git clone https://github.com/zhengyijia/LatentRAG upstream
  git -C upstream checkout -q c2a368009197ee107e57bbf0c1ef1a76f161f2ff
  uv venv --seed --python 3.10 upstream/.venv
  (cd upstream && source .venv/bin/activate && bash install.sh)
  mkdir -p upstream/data/corpus
  uv run hf download RUC-NLPIR/FlashRAG_datasets --repo-type dataset --local-dir upstream/data/qa_data \
    {nq,triviaqa,popqa,bamboogle}/test.jsonl {hotpotqa,2wikimultihopqa,musique}/dev.jsonl
  uv run hf download RUC-NLPIR/FlashRAG_datasets --repo-type dataset --local-dir upstream/data retrieval-corpus/wiki18_100w.zip
  unzip -o upstream/data/retrieval-corpus/wiki18_100w.zip -d upstream/data/corpus
  touch upstream/ready
fi
uv run hf download "$index" --repo-type dataset --local-dir "upstream/data/corpus/${index#*/}"

out=$PWD/runs/$retriever/baselines
cd upstream
source .venv/bin/activate
export PYTHONPATH=$PWD/src
files="['nq/test.jsonl','triviaqa/test.jsonl','popqa/test.jsonl','hotpotqa/dev.jsonl','2wikimultihopqa/dev.jsonl','musique/dev.jsonl','bamboogle/test.jsonl']"

evaluate() {   # name, then the options that select the system
  local name=$1; shift
  python src/evaluate.py hydra.run.dir=. hydra.output_subdir=null "++data.data_path='$PWD/data/qa_data'" \
    "++data.eval_files=$files" "++data.save_path='$out/$name'" "++retriever.corpus_path='$PWD/data/corpus'" \
    ++training.overwrite_output_dir=false "$@"
}

baseline() {   # name, configuration, retriever, memory settings
  evaluate "$1" --config-path "$PWD/config" --config-name "$2" retriever="$3" gpu_env="$4/gpu_1_94g"
  evaluate "$1" --config-path "$PWD/config" --config-name "$2" retriever="$3" gpu_env=default \
    ++data.sampling=100 ++data.batch_size=1
}

latentrag() {   # name, trajectories it was trained on
  local model
  model=$(uv run --project .. hf download "zhengyijia142/LatentRAG_Qwen2.5-7B_${retriever}_$2")
  local options=(--config-path "$model" --config-name training_config "++model.lora.lora_name_or_path='$model'"
    "++model.projector_path='$model'" "++model.self_thought_projector_path='$model'"
    "++model.self_subquery_projector_path='$model'" "++retriever.custom_encoder_name_or_path='$model/encoder'"
    "++retriever.encoder_lora.lora_name_or_path='$model/encoder'" ++data.batch_size=1)
  evaluate "$1" "${options[@]}"
  evaluate "$1" "${options[@]}" ++data.sampling=100
}

qwen3=qwen3-embedding-0.6b   # the memory settings of LatentRAG are named after it
baseline direct direct_infer_qwen2.5-7b-instruct none direct_infer_qwen2.5-7b-instruct
baseline naive_rag few_shot_rag_qwen2.5-7b-instruct "$retriever" few_shot_rag_qwen2.5-7b-instruct_$qwen3
baseline iter_retgen iterretgen_qwen2.5-7b-instruct "$retriever" iterretgen_qwen2.5-7b-instruct_$qwen3
baseline search_o1 searcho1_qwen2.5-7b-instruct "$retriever" searcho1_qwen2.5-7b-instruct_$qwen3
baseline r1_searcher r1searcher_qwen2.5-7b-base "$retriever" r1searcher_qwen2.5-7b-base_$qwen3
baseline zerosearch zerosearch_qwen2.5-7b "$retriever" zerosearch_qwen2.5-7b_$qwen3
baseline deeprag deeprag_qwen2.5-7b "$retriever" deeprag_qwen2.5-7b_$qwen3
baseline search_r1 searchr1_qwen2.5-7b-em-ppo "$retriever" searchr1_qwen2.5-7b-em-ppo_$qwen3
baseline autorefine autorefine_qwen2.5-7b-base "$retriever" autorefine_qwen2.5-7b-base_$qwen3
latentrag latentrag_search_r1 Search-R1_Qwen2.5-7B
latentrag latentrag_autorefine AutoRefine_Qwen2.5-7B
