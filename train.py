"""Train one of our systems, from questions and answers only.

    uv run torchrun --nproc_per_node 2 train.py latent --retriever qwen3-embedding-0.6b --seed 42
"""
import argparse
import random
from pathlib import Path

import torch
from accelerate import PartialState
from safetensors.torch import save_file
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint

import data
import retriever
from model import DepthRAG

SYSTEMS = {
    "latent": {},                          # the method
    "latent_one_search": {"searches": 1},  # is searching again useful?
    "latent_no_null": {"null": False},     # is the null option useful?
    "text_rag": {"searches": 0},           # as many passages, retrieved with the question and read as text
    "closed_book": {"searches": 0},        # no passage
}
PASSAGES = 12                              # what `latent` can read: 4 searches of 3 passages
PROMPT = ("Answer the following question by reasoning step by step and retrieving necessary information "
          "at each step:\n{}\n")           # LatentRAG's


class Encoder:
    """Turns questions into the inputs of a system, for training and for evaluation."""

    def __init__(self, name, model):
        self.name, self.model = name, model
        self.tokenizer = AutoTokenizer.from_pretrained(model.lm.config.name_or_path)

    def prompt(self, question):
        text = PROMPT.format(question)
        if self.name == "text_rag":
            passages = self.model.retriever.passages(question, PASSAGES)
            text += "".join(f"Doc {n}(Title: {title}) {body}\n" for n, (title, body) in enumerate(passages, 1))
        ids = self.tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True)
        return ids + [self.tokenizer.pad_token_id] * (self.model.T * self.model.K + 1 if self.model.T else 0)

    def __call__(self, rows):
        """The collator of the trainer."""
        inputs, labels, ret = [], [], []
        for row in rows:
            prompt = self.prompt(row["question"])
            answer = self.tokenizer(row["golden_answers"][0]).input_ids + [self.tokenizer.eos_token_id]
            inputs.append(torch.tensor(prompt + answer))
            labels.append(torch.tensor([-100] * len(prompt) + answer))
            ret.append(len(prompt) - 1)
        return {"input_ids": pad_sequence(inputs, True, self.tokenizer.pad_token_id),
                "attention_mask": pad_sequence([torch.ones_like(i) for i in inputs], True, 0),
                "labels": pad_sequence(labels, True, -100), "ret": torch.tensor(ret)}


class SmallCheckpoints(Trainer):
    def _save(self, output_dir=None, state_dict=None):
        """Save what is trained, not the frozen backbone."""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        save_file(self.model.trained_weights(), Path(output_dir) / "model.safetensors")

    def _issue_warnings_after_load(self, load_result):
        """The backbone is always missing from these checkpoints."""


def folder(name, retriever_name, seed):
    return Path("runs") / retriever_name / "models" / f"{name}-{seed}"


def train(name, retriever_name, seed):
    output = folder(name, retriever_name, seed)
    if (output / "model.safetensors").exists():
        return
    if not (Path("runs") / retriever_name / "reproduced").exists():
        raise SystemExit("First reproduce the baselines: report.py --check has not passed.")
    set_seed(seed)
    model = DepthRAG(retriever.Retriever(retriever_name), **SYSTEMS[name])
    fit(name, model, [row for dataset, split in data.TRAIN.items() for row in data.load(dataset, split)], output, seed)


def fit(name, model, rows, output, seed, parts=1):
    """Train on `rows`, except 256 that select the checkpoint. `parts` splits each step, to use less memory."""
    rows = random.Random(seed).sample(rows, len(rows))
    # The settings of LatentRAG (config/latentrag_qwen2.5-7b-base.yaml and scripts/training): 16 questions per step.
    batch = 16 // PartialState().num_processes // parts
    trainer = SmallCheckpoints(
        model=model, data_collator=Encoder(name, model), train_dataset=rows[:-256], eval_dataset=rows[-256:],
        args=TrainingArguments(
            output_dir=output, seed=seed, bf16=True, num_train_epochs=5, per_device_train_batch_size=batch,
            per_device_eval_batch_size=batch, gradient_accumulation_steps=parts, learning_rate=1e-4, warmup_steps=500, max_grad_norm=1.0, logging_steps=10,
            eval_strategy="steps", eval_steps=200, save_strategy="best", metric_for_best_model="eval_loss",
            greater_is_better=False, load_best_model_at_end=True, save_total_limit=1, prediction_loss_only=True,
            remove_unused_columns=False, report_to="none"))
    trainer.train(resume_from_checkpoint=get_last_checkpoint(output) if output.exists() else None)
    trainer.save_model()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("system", choices=SYSTEMS)
    parser.add_argument("--retriever", choices=retriever.NAMES, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args.system, args.retriever, args.seed)
