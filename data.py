"""The questions: the FlashRAG files used by Search-R1 and LatentRAG."""
import json

from datasets import Dataset
from huggingface_hub import hf_hub_download

REPOSITORY = "RUC-NLPIR/FlashRAG_datasets"
TRAIN = {"nq": "train", "hotpotqa": "train"}
TEST = {"nq": "test", "triviaqa": "test", "popqa": "test", "hotpotqa": "dev", "2wikimultihopqa": "dev",
        "musique": "dev", "bamboogle": "test"}


def load(dataset, split):
    """Rows with `id`, `question` and `golden_answers`."""
    with open(hf_hub_download(REPOSITORY, f"{dataset}/{split}.jsonl", repo_type="dataset"), encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def timed(dataset):
    """Ids of the 100 questions on which LatentRAG's code measures latency (src/evaluate.py)."""
    ids = Dataset.from_dict({"id": [row["id"] for row in load(dataset, TEST[dataset])]})
    return set(ids.shuffle(seed=42).select(range(100))["id"])
