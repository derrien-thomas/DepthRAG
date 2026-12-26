"""Answer the test questions with one system. Scores are computed by report.py.

    uv run evaluate.py latent --retriever qwen3-embedding-0.6b --seed 42
"""
import argparse
import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file
from tqdm import tqdm

import baselines
import data
import retriever
from model import DepthRAG
from train import SYSTEMS, Encoder, folder


def load(name, retriever_name, seed):
    """A function from a question, and nothing else, to the prediction and what was read."""
    search = retriever.Retriever(retriever_name)
    if name not in SYSTEMS:
        return baselines.load(name, search)
    model = DepthRAG(search, **SYSTEMS[name]).eval()
    weights = load_file(folder(name, retriever_name, seed) / "model.safetensors")
    if weights.keys() != model.trained_weights().keys():
        raise RuntimeError("the checkpoint does not fit the model")
    model.load_state_dict(weights, strict=False)
    encoder = Encoder(name, model)

    @torch.inference_mode()
    def answer(question):
        device = model.retriever.device
        prompt = torch.tensor([encoder.prompt(question)], device=device)
        out = model.generate(prompt, torch.tensor([prompt.shape[1] - 1], device=device), max_new_tokens=512,
                             pad_token_id=encoder.tokenizer.pad_token_id)
        trace = {"passages": model.ids[0].tolist(), "gates": model.gates[0].tolist()} if model.T else {}
        return encoder.tokenizer.decode(out[0], skip_special_tokens=True), trace
    return answer


def evaluate(name, retriever_name, seed):
    """One line per question. An interrupted evaluation continues where it stopped."""
    output = Path("runs") / retriever_name / "results" / f"{name}-{seed}"
    output.mkdir(parents=True, exist_ok=True)
    answer = load(name, retriever_name, seed)
    for dataset, split in data.TEST.items():
        path = output / f"{dataset}.jsonl"
        done = len(path.read_text().splitlines()) if path.exists() else 0
        with open(path, "a") as file:
            for row in tqdm(data.load(dataset, split)[done:], desc=f"{name} {dataset}"):
                start = time.perf_counter()
                prediction, trace = answer(row["question"])
                latency = 1000 * (time.perf_counter() - start)   # one question at a time, retrieval included
                file.write(json.dumps({"id": row["id"], "prediction": prediction, "latency_ms": latency, **trace}) + "\n")
                file.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("system", choices=[*SYSTEMS, "direct", "naive_rag"])
    parser.add_argument("--retriever", choices=retriever.NAMES, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    evaluate(args.system, args.retriever, args.seed)
