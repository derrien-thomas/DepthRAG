"""Check that nothing cheats, on the real data and results. Stops with an error at the first problem.

    uv run verify.py qwen3-embedding-0.6b
"""
import argparse
import json
from pathlib import Path

import torch

import data
import retriever
from model import DepthRAG
from report import average, exact_match
from train import PASSAGES, Encoder


def require(condition, claim):
    if not condition:
        raise SystemExit(f"FAILED  {claim}")
    print(f"ok      {claim}")


def check_questions():
    train = [row for dataset, split in data.TRAIN.items() for row in data.load(dataset, split)]
    test = [row for dataset, split in data.TEST.items() for row in data.load(dataset, split)]
    require(set(data.TRAIN.values()) == {"train"} and "train" not in data.TEST.values(), "we train on train files only")
    questions = {row["question"].strip().lower() for row in train}
    shared = sum(row["question"].strip().lower() in questions for row in test)
    print(f"note    {shared} of {len(test)} test questions are also in these train files, which the baselines use too")


def check_retriever(name, search):
    rows = torch.linspace(0, len(search.corpus) - 1, 50).long()
    search.embedder.max_seq_length = 512   # passages are longer than questions
    texts = search.embed([search.corpus[i]["contents"] for i in rows.tolist()], "passage_prompt")
    search.embedder.max_seq_length = 256
    require((texts * search.vectors(rows.to(search.device))).sum(-1).min() > 0.98,
            "50 passages embedded again give their row of the index")
    files = list((Path("runs") / name / "baselines/naive_rag").glob("EVAL_sampled_100_bs1_*"))
    same = total = 0
    for row in (row for file in files for row in json.loads(file.read_text())["results"]):
        theirs = {int(passage["chunk_id"]) for passage in row["chunk_items"][0]}
        ours = search.search(search.embed([row["query"].strip()]), len(theirs))[0].tolist()
        same, total = same + len(theirs & set(ours)), total + len(theirs)
    if files:
        require(same >= 0.98 * total, f"we retrieve the passages that LatentRAG's code retrieves ({same} of {total})")


def check_model(search):
    """During training the answer is in the input: the searches must not see it."""
    model = DepthRAG(search).eval()
    encoder, read = Encoder("latent", model), []
    for answer in ("yes", "no"):   # of the same length, so that rounding is the same
        rows = [{**row, "golden_answers": [answer]} for row in data.load("nq", "train")[:8]]
        with torch.no_grad():
            model(**{key: value.to(search.device) for key, value in encoder(rows).items()})
        read.append(model.ids.cpu())
    require(torch.equal(*read), "what is read does not depend on the answer")
    require("index" not in str(model.trained_weights().keys()), "the index is not trained")


def check_results(name):
    for folder in sorted((Path("runs") / name / "baselines").glob("*")):
        files = [json.loads(path.read_text()) for path in folder.glob("EVAL_bs*")]
        ours = [average(exact_match(r["answer"] or "", r["golden_answers"]) for r in file["results"]) for file in files]
        require(all(abs(a - file["avg_em_score"]) < 1e-3 for a, file in zip(ours, files)),
                f"{folder.name}: our exact match agrees with the one of LatentRAG's code")
    for folder in sorted((Path("runs") / name / "results").glob("*")):
        for path in folder.glob("*.jsonl"):
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            questions = data.load(path.stem, data.TEST[path.stem])[:len(rows)]   # report.py leaves unfinished runs out
            read = [[i for search in row.get("passages", []) for i in search if i >= 0] for row in rows]
            if [row["id"] for row in rows] != [question["id"] for question in questions]:
                raise SystemExit(f"FAILED  {path}: a question is missing, repeated or out of order")
            if not all(len(r) == len(set(r)) <= PASSAGES for r in read):
                raise SystemExit(f"FAILED  {path}: more than {PASSAGES} passages, or one read twice")
        print(f"ok      {folder.name}: each question answered once, at most {PASSAGES} passages, none read twice")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("retriever", choices=retriever.NAMES)
    name = parser.parse_args().retriever
    check_questions()
    check_results(name)
    search = retriever.Retriever(name)
    check_retriever(name, search)
    check_model(search)
