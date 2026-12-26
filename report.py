"""Score every system in the same way, ours and the baselines, and compare with the published results.

    uv run report.py qwen3-embedding-0.6b            # the tables
    uv run report.py qwen3-embedding-0.6b --check    # fail unless the baselines give their published scores
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from transformers.data.metrics.squad_metrics import compute_exact

import data

AVERAGE_WITHIN, DATASET_WITHIN = 1.5, 3   # points of exact match, fixed before any run


def exact_match(prediction, golden_answers):
    return max(compute_exact(gold, prediction) for gold in golden_answers)


def predictions(folder, dataset):
    """{id: prediction} of one system, from our files or from those of LatentRAG's code."""
    ours = folder / f"{dataset}.jsonl"
    if ours.exists():
        return {row["id"]: row["prediction"] for row in map(json.loads, ours.read_text().splitlines())}
    files = list(folder.glob(f"EVAL_bs*_{dataset}_{data.TEST[dataset]}.jsonl"))
    return {row["query_id"]: row["answer"] or "" for f in files for row in json.loads(f.read_text())["results"]}


def latency(folder, dataset):
    """Milliseconds per question, one at a time, on the 100 questions that LatentRAG's code draws."""
    drawn = f"EVAL_sampled_100_bs1_{dataset}_{data.TEST[dataset]}.jsonl"
    if (folder / drawn).exists():
        return 1000 * json.loads((folder / drawn).read_text())["avg_time_per_query"]
    if not (folder / f"{dataset}.jsonl").exists():
        return float("nan")
    rows, ids = map(json.loads, (folder / f"{dataset}.jsonl").read_text().splitlines()), data.timed(dataset)
    return average(row["latency_ms"] for row in rows if row["id"] in ids)


def average(values):
    values = list(values)
    return sum(values) / len(values)


def score(folder):
    """Exact match (%) and latency (ms) per dataset, or None unless every test question is answered."""
    result = {"em": [], "latency_ms": []}
    for dataset, split in data.TEST.items():
        answers = {row["id"]: row["golden_answers"] for row in data.load(dataset, split)}
        found = predictions(folder, dataset)
        if found.keys() != answers.keys():
            return None
        result["em"].append(100 * average(exact_match(found[i], answers[i]) for i in answers))
        result["latency_ms"].append(latency(folder, dataset))
    return result


def published(retriever):
    results = defaultdict(dict)
    with open(Path(__file__).parent / "published" / f"{retriever}.csv") as file:
        for row in csv.DictReader(file):
            results[row["system"]][row["metric"]] = [float(row[dataset]) for dataset in data.TEST]
    return results


def measured(retriever):
    """The scores of every complete system, one per seed."""
    runs, results = Path("runs") / retriever, defaultdict(list)
    for folder in [*sorted((runs / "baselines").glob("*")), *sorted((runs / "results").glob("*"))]:
        if result := score(folder):
            harness = " (LatentRAG's code)" if folder.parent.name == "baselines" else ""
            results[folder.name.split("-")[0] + harness].append(result)
        else:
            print(f"{folder}: incomplete, left out", file=sys.stderr)
    return results


def check(retriever, only_ours):
    """`direct` and `naive_rag` are run twice: by our harness and by LatentRAG's code."""
    ours, failed, reference_scores = measured(retriever), False, published(retriever)
    expected = [name for name in ("direct", "naive_rag") if name in reference_scores]
    expected += [] if only_ours else [f"{name} (LatentRAG's code)" for name in reference_scores]
    for system in expected:
        reference = reference_scores[system.split(" (")[0]]
        if system not in ours:
            print(f"{system}: NOT EVALUATED")
            failed = True
            continue
        gaps = [a - b for a, b in zip(ours[system][0]["em"], reference["em"])]
        good = abs(average(gaps)) <= AVERAGE_WITHIN and max(map(abs, gaps)) <= DATASET_WITHIN
        failed |= not good
        print(f"{system}: {'reproduced' if good else 'NOT REPRODUCED'}, average gap {average(gaps):+.2f},",
              ", ".join(f"{d} {g:+.2f}" for d, g in zip(data.TEST, gaps)))
    if failed:
        sys.exit("The published scores are not reproduced: do not train.")
    if not only_ours or not torch.cuda.is_available():   # with CUDA, every baseline must be reproduced
        (Path("runs") / retriever / "reproduced").touch()   # train.py asks for it


def tables(retriever):
    ours, reference = measured(retriever), published(retriever)
    for metric, title, digits in (("em", "Exact match (%)", 1), ("latency_ms", "Latency (ms per question)", 0)):
        print(f"\n## {title}, {retriever}\n\n| system | runs | " + " | ".join(data.TEST) + " | average |")
        print("|---" * (len(data.TEST) + 3) + "|")
        rows = [(s, len(runs), [average(d) for d in zip(*(run[metric] for run in runs))]) for s, runs in ours.items()]
        rows += [(s, "published", values[metric]) for s, values in reference.items()]
        for system, runs, values in rows:
            print(f"| {system} | {runs} | " + " | ".join(f"{x:.{digits}f}" for x in [*values, average(values)]) + " |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("retriever")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--only-ours", action="store_true", help="without the baselines that need CUDA")
    args = parser.parse_args()
    check(args.retriever, args.only_ours) if args.check else tables(args.retriever)
