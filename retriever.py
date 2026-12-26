"""Exact search over the 21M passages of wiki-18, with the embedding model of configs/retriever/<name>.yaml."""
from pathlib import Path

import numpy as np
import torch
import yaml
from accelerate import PartialState
from datasets import load_dataset
from huggingface_hub import hf_hub_download, snapshot_download
from sentence_transformers import SentenceTransformer
from torch.nn.functional import normalize

from data import REPOSITORY

CONFIGS = Path(__file__).parent / "configs/retriever"
BLOCK = 1_000_000   # vectors, ten files of the index
NAMES = sorted(p.stem for p in CONFIGS.glob("*.yaml"))


class Retriever:
    def __init__(self, name):
        self.config = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())
        self.device = PartialState().device
        self.embedder = SentenceTransformer(self.config["model"], device=str(self.device))
        self.embedder.max_seq_length = 256   # as LatentRAG
        self.corpus, shards = self.load()

        size, self.dim, start = sum(map(len, shards)), shards[0].shape[1], 0
        if size != len(self.corpus):
            raise RuntimeError(f"{size} vectors for {len(self.corpus)} passages")
        # Half precision, as LatentRAG. In blocks, not one matrix of 40 GB: Apple GPUs limit the size of a matrix.
        self.index = [torch.empty(min(BLOCK, size - i), self.dim, dtype=torch.float16, device=self.device)
                      for i in range(0, size, BLOCK)]
        for shard in shards:
            vectors = normalize(torch.from_numpy(np.array(shard)).to(self.device).float(), dim=-1).half()
            self.index[start // BLOCK][start % BLOCK:start % BLOCK + len(shard)] = vectors
            start += len(shard)

    def load(self):
        """The passages, and their vectors in files of 100,000: row i of the index is passage i of the corpus."""
        corpus = hf_hub_download(REPOSITORY, "retrieval-corpus/wiki18_100w.zip", repo_type="dataset")
        folder = Path(snapshot_download(self.config["index"], repo_type="dataset"))
        return (load_dataset("json", data_files=corpus, split="train"),
                [np.load(path, mmap_mode="r") for path in sorted(folder.glob("shard_index_*.npy"))])

    def embed(self, texts, prompt="query_prompt"):
        return self.embedder.encode(texts, prompt=self.config[prompt], normalize_embeddings=True, convert_to_tensor=True,
                                    show_progress_bar=False).float()

    @torch.no_grad()
    def search(self, queries, k, seen=None):
        """Ids of the k best passages per query vector, best first, without the ids in `seen`."""
        margin = k if seen is None else k + seen.shape[1]
        best = [(queries.half() @ block.T).topk(min(margin, len(block))) for block in self.index]
        scores = torch.cat([b.values for b in best], 1)
        ids = torch.cat([b.indices + i * BLOCK for i, b in enumerate(best)], 1)
        if seen is not None:
            scores = scores.masked_fill((ids[..., None] == seen[:, None]).any(-1), -torch.inf)
        return ids.gather(1, scores.topk(k).indices)

    def vectors(self, ids):
        rows = [self.index[i // BLOCK][i % BLOCK] for i in ids.flatten().tolist()]
        return torch.stack(rows).view(*ids.shape, self.dim).float()

    def passages(self, question, k):
        """(title, text) of the k best passages for a question."""
        ids = self.search(self.embed([question]), k)[0].tolist()
        return [tuple(self.corpus[i]["contents"].split("\n", 1)) for i in ids]
