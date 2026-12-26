# Handoff

Test the idea of `README.md` in a fair environment: `./run.sh`, then report `runs/<retriever>/report.md`.

**No experiment has been run yet, and nothing shows that the method learns.** Our code was checked only with a tiny random
model and stand-in data, on a CPU and on MPS. `baselines.sh` has never been run: only its options were checked against LatentRAG's
configuration files. The 7B models, the full corpus and the full index have never been loaded.

## Rules from the user

- Do not assume: read what the baselines do, in their code, and do the same.
  [LatentRAG](https://github.com/zhengyijia/LatentRAG) (`config/`, `scripts/`, `src/dataset.py`),
  [Search-R1](https://github.com/PeterGriffinJin/Search-R1) (`scripts/nq_hotpotqa/`, `search_r1/llm_agent/generation.py`).
- Use existing libraries. Minimal, readable code: no test suite, no cryptic names, no single file that configures everything.
- Same GPUs as LatentRAG, or a Mac if possible, at full scale. The only small version is `pilot.py`. LoRA, not full fine-tuning.
- The code must be easy to trust, and each part easy to replace.

## First

**Do not train before `report.py --check` passes** (`train.py` refuses to), and do not loosen it: find the cause. Then compare the measured
latencies with the published ones; if they differ much, the machine is not equivalent to theirs, and only the latencies
measured here may be compared.

## Pilot

On a Mac of 32 GB, run `uv run pilot.py` and report its `report.md`. Never put its scores next to published ones. Search-R1,
AutoRefine and LatentRAG are not in it: they have no checkpoint of this size, and LatentRAG's code needs CUDA.

## Know this when reporting

- On a Mac, only Direct and Naive RAG are reproduced: LatentRAG's code needs CUDA. Say so, and that Search-R1, AutoRefine and
  LatentRAG are then published numbers only. Do not compare latencies with the published ones.
- LatentRAG learns from Search-R1's or AutoRefine's trajectories; our systems learn from the answers alone.
- Some training questions are also in the test files (`verify.py` counts them). We found no filter in the baselines' code,
  so we have none either.
- With e5-base-v2, the paper gives scores for Direct, Search-R1, AutoRefine and LatentRAG only: the others are run but
  cannot be checked.
- LatentRAG's script measures latency on 100 questions drawn with seed 42, not on the first 100.
