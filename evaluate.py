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


def load(name, model, checkpoint):
    """A function from a question, and nothing else, to the prediction and what was read."""
    weights = load_file(checkpoint / "model.safetensors")
    if weights.keys() != model.trained_weights().keys():
        raise RuntimeError("the checkpoint does not fit the model")
    model.load_state_dict(weights, strict=False)
    model.eval()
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


def run(answer, rows, path):
    """Write one line per question. An interrupted evaluation continues where it stopped."""
    path.parent.mkdir(parents=True, exist_ok=True)
    done = len(path.read_text().splitlines()) if path.exists() else 0
    with open(path, "a") as file:
        for row in tqdm(rows[done:], desc=str(path)):
            start = time.perf_counter()
            prediction, trace = answer(row["question"])
            latency = 1000 * (time.perf_counter() - start)   # one question at a time, retrieval included
            line = {"id": row["id"], "prediction": prediction, "latency_ms": latency, **trace}
            file.write(json.dumps(line) + "\n")
            file.flush()


def evaluate(name, retriever_name, seed):
    search = retriever.Retriever(retriever_name)
    if name in SYSTEMS:
        answer = load(name, DepthRAG(search, **SYSTEMS[name]), folder(name, retriever_name, seed))
    else:
        answer = baselines.load(name, search)
    for dataset, split in data.TEST.items():
        run(answer, data.load(dataset, split), Path("runs") / retriever_name / "results" / f"{name}-{seed}" / f"{dataset}.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("system", choices=[*SYSTEMS, "direct", "naive_rag"])
    parser.add_argument("--retriever", choices=retriever.NAMES, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    evaluate(args.system, args.retriever, args.seed)
