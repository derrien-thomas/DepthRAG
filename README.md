# DepthRAG

A language model that searches a passage index from its own hidden states, in one forward pass. At four of its layers, a
hidden state becomes a query; the vectors of the passages found are written into reserved positions, and the next layers
read them. A learned "null" option lets it ignore passages and stop early.

![The method and the order of the experiment](pipeline.svg)

```
./run.sh qwen3-embedding-0.6b      # everything; run it again after an interruption
```

It checks the setup, runs the baselines, **stops unless they give their published scores**, then trains and evaluates our
systems with three seeds and writes `runs/<retriever>/report.md`. `train.py` refuses to start before that check has passed.

| | CUDA: two H100 of 94 GB, as LatentRAG | Mac (MPS) |
|---|---|---|
| Baselines reproduced before training | all 11, with LatentRAG's code, and two of them with ours | Direct and Naive RAG, with our code |
| Exact match, against published scores | yes | yes |
| Latency, against published ones | yes | no: compare only what was measured on the same machine |

It needs [uv](https://docs.astral.sh/uv/). The index alone takes 43 GB, on disk and in GPU memory, and the 7B model 15 GB more.

## Pilot, on one Mac

The full experiment does not fit in a Mac of 32 GB. `pilot.py` runs the same code in small, to see whether the method learns
to search at all:

```
uv run pilot.py                    # run it again after an interruption
```

`text_rag` runs last, because it takes longer than all the others together. The report is updated after each system.

It uses Qwen2.5-0.5B, 5,000 HotpotQA questions for training, 500 others for testing, and their paragraphs as the corpus.
Direct, Naive RAG and our five systems all run at this scale. `report.md`, in `runs/pilot/`, gives exact match, latency, and
the share of the needed passages that each system reads.

- **Good sign:** `latent` beats `closed_book`, and reads more of the needed passages than `latent_one_search`.
- **Target:** `text_rag`, which reads the same number of passages as text.
- These scores cannot be compared with published ones, and nothing is reproduced here. A failure may only mean that the
  model or the training set is too small.

## Benchmark

The setup is the one of [LatentRAG](https://arxiv.org/abs/2605.06285): Qwen2.5-7B, wiki-18 (21M passages), 3 passages per
search, training questions from NQ and HotpotQA, seven test sets. Published averages with Qwen3-Embedding-0.6B:

| Baseline | Exact match | Latency (ms) |
|---|---|---|
| Direct, no retrieval | 17.8 | 200 |
| Naive RAG | 25.7 | 359 |
| Search-o1 | 27.5 | 4937 |
| Iter-RetGen | 30.3 | 1609 |
| ZeroSearch | 34.2 | 4220 |
| DeepRAG | 35.8 | 3224 |
| R1-Searcher | 39.1 | 8373 |
| Search-R1 | 42.5 | 5372 |
| AutoRefine | 42.7 | 4827 |
| LatentRAG, from Search-R1 data | 43.5 | 593 |
| **LatentRAG, from AutoRefine data** | **43.8** | **512** |

With CUDA, all of them are run here with LatentRAG's own code. The scores per dataset are in `published/`.

Our systems, all trained in the same way: `latent` is the method; `latent_one_search` and `latent_no_null` remove one part
of it; `text_rag` reads 12 passages as text, retrieved with the question; `closed_book` reads nothing.

## Why the numbers can be trusted

- The baselines run on LatentRAG's code, unmodified, at a fixed commit. Direct and Naive RAG also run on ours, which tests it. They must be within 1.5 points of their published
  average and 3 points on each dataset (`report.py --check`).
- One function scores every system, from the saved predictions (`report.py`).
- Our systems are given the question and nothing else (`answer(question)` in `evaluate.py`). The checkpoint is chosen on
  256 training questions, never on a test set, and all seeds are reported.
- `verify.py` stops the run if the index does not match the passages, if we do not retrieve the same passages as LatentRAG's
  code, if a search depends on the answer, if a question is missing or repeated, or if our metric differs from LatentRAG's.
- Latency is the time from question to answer, retrieval included, one question at a time, on the same 100 questions per
  dataset for every system.

## Changing a part

| To change | Edit |
|---|---|
| the retriever | nothing for the two in `configs/retriever/`: pass its name. For another one, add its file there and its published scores in `published/`; `baselines.sh` needs the same name in LatentRAG's `config/retriever/` |
| the language model, LoRA | `BACKBONE`, `LORA` in `model.py` |
| our systems, the prompt, the training settings | `train.py` |
| the datasets | `data.py` |
| a baseline | the end of `baselines.sh`, or `baselines.py` for the two in our code |

Results are stored per retriever, in `runs/<retriever>/`, so that two setups never mix.
