"""The experiment in small, for one Mac: does the method learn to search? Every system is run at the same scale.

    uv run pilot.py                    # run it again after an interruption

HotpotQA questions, different ones for training and testing; a corpus made of the 10 paragraphs that HotpotQA gives with
each of them; Qwen2.5-0.5B. Search is much easier than in 21M passages: these scores cannot be compared with published
ones, only with each other.
"""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch

import baselines
import data
import evaluate
import retriever
from model import DepthRAG
from report import average, exact_match
from train import PASSAGES, SYSTEMS, fit

BACKBONE = "Qwen/Qwen2.5-0.5B"
READS = {"naive_rag": 3, "text_rag": PASSAGES}   # passages found with the question itself


class SmallRetriever(retriever.Retriever):
    """The same search, in the paragraphs of `rows`."""

    def __init__(self, name, rows, cache):
        self.rows, self.cache = rows, cache
        super().__init__(name)

    def load(self):
        paragraphs = {}
        for row in self.rows:
            context = row["metadata"]["context"]
            for title, sentences in zip(context["title"], context["sentences"]):
                paragraphs.setdefault(title, "".join(sentences))
        self.row_of = {title: i for i, title in enumerate(paragraphs)}
        corpus = [{"contents": f'"{title}"\n{text}'} for title, text in paragraphs.items()]
        if not self.cache.exists():
            print(f"Embedding {len(corpus)} passages")
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            vectors = self.embed([passage["contents"] for passage in corpus], "passage_prompt")
            np.save(self.cache, vectors.half().cpu().numpy())
        vectors = np.load(self.cache)
        return corpus, [vectors[i:i + 100_000] for i in range(0, len(vectors), 100_000)]


def gold_found(name, search, question, line):
    """Share of the paragraphs needed to answer that the system has read, or None if it reads nothing."""
    if name in READS:
        read = search.search(search.embed([question["question"]]), READS[name])[0].tolist()
    elif "passages" in line:
        found = zip(sum(line["passages"], []), sum(line["gates"], []))
        read = [passage for passage, gate in found if passage >= 0 and gate >= 0.5]
    else:
        return None
    gold = {search.row_of[title] for title in question["metadata"]["supporting_facts"]["title"]}
    return len(gold & set(read)) / len(gold)


def report(output, search, test):
    lines = ["| system | exact match (%) | needed passages read (%) | latency (ms) |", "|---|---|---|---|"]
    for name in ["direct", "naive_rag", *SYSTEMS]:
        path = output / "results" / f"{name}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        if [row["id"] for row in rows] != [question["id"] for question in test]:
            continue
        em = 100 * average(exact_match(row["prediction"], q["golden_answers"]) for row, q in zip(rows, test))
        found = [gold_found(name, search, q, row) for row, q in zip(rows, test)]
        found = "-" if None in found else f"{100 * average(found):.1f}"
        lines.append(f"| {name} | {em:.1f} | {found} | {average(row['latency_ms'] for row in rows):.0f} |")
    (output / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(args):
    setup = Path("runs/pilot") / f"{args.retriever}-{args.train}-{args.test}"
    output = setup / f"seed-{args.seed}"
    # Both from the train file: in the dev file of FlashRAG, most questions come without the paragraphs they need.
    rows = data.load("hotpotqa", "train")
    train, test = rows[:args.train], rows[args.train:args.train + args.test]
    search = SmallRetriever(args.retriever, train + test, setup / "index.npy")
    print(f"{len(train)} training questions, {len(test)} test questions, {len(search.corpus)} passages")
    # text_rag comes last: it reads 2,000 tokens per question, and takes longer than all the others together.
    for name in ["direct", "naive_rag", "closed_book", "latent", "latent_one_search", "latent_no_null", "text_rag"]:
        results, checkpoint = output / "results" / f"{name}.jsonl", output / "models" / name
        if name in SYSTEMS:
            torch.manual_seed(args.seed)
            model = DepthRAG(search, **SYSTEMS[name], backbone=BACKBONE)
            if not (checkpoint / "model.safetensors").exists():
                fit(name, model, train, checkpoint, args.seed, parts=4)
            answer = evaluate.load(name, model, checkpoint)
        else:
            model, answer = None, baselines.load(name, search, BACKBONE + "-Instruct")
        evaluate.run(answer, test, results)
        report(output, search, test)
        del model, answer
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retriever", choices=retriever.NAMES, default="e5-base-v2",
                        help="e5 by default: it embeds the corpus several times faster than Qwen3 on a Mac")
    parser.add_argument("--train", type=int, default=5000, help="number of training questions")
    parser.add_argument("--test", type=int, default=500, help="number of test questions")
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args())
