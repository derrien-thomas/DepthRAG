"""The two simplest baselines of LatentRAG, with its prompts, so that our own harness is checked against published scores.

They follow src/model/direct_infer.py and src/model/few_shot_rag.py. All the others run on LatentRAG's code: baselines.sh.
"""
import json
import urllib.request

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from model import attention

BACKBONE = "Qwen/Qwen2.5-7B-Instruct"
EXAMPLES = ("https://raw.githubusercontent.com/zhengyijia/LatentRAG/c2a368009197ee107e57bbf0c1ef1a76f161f2ff/"
            "src/prompts/ircot_prompts/hotpotqa/gold_with_3_distractors_context_cot_qa_codex.json")
DIRECT = ("Answer the question based on your own knowledge. Only give me the answer and do not output any other words. "
          "Question: {}\n")
PASSAGE = "Wikipedia Title: {}\n\n"
QUESTION = "Query: Answer the following question. Only provide the final answer without any explanation or extra text.\n{}"


def one_shot_example():
    with urllib.request.urlopen(EXAMPLES) as file:
        example = json.load(file)[0]
    passages = [passage.split("\n", 1) for passage in example["retrieved"]]
    text = "".join(PASSAGE.format(f'"{title}"\n{body}') for title, body in passages)
    return [{"role": "user", "content": text + QUESTION.format(example["question"])},
            {"role": "assistant", "content": f"The answer is: {example['answer']}"}]


def load(name, search, backbone=BACKBONE):
    """A function from a question, and nothing else, to the prediction and what was read."""
    tokenizer = AutoTokenizer.from_pretrained(backbone)
    lm = AutoModelForCausalLM.from_pretrained(backbone, dtype=torch.bfloat16,
                                              attn_implementation=attention(search.device)).to(search.device).eval()
    example = one_shot_example() if name == "naive_rag" else []
    stop = [tokenizer.eos_token_id, tokenizer.pad_token_id]
    if name == "naive_rag":   # it stops at the end of the line
        stop += [i for i in range(tokenizer.vocab_size) if "\n" in tokenizer.decode([i])]

    @torch.inference_mode()
    def answer(question):
        if name == "naive_rag":
            passages = search.passages(question.strip(), 3)
            text = "".join(PASSAGE.format(f"{title}\n{body}") for title, body in passages) + QUESTION.format(question)
        else:
            text = DIRECT.format(question)
        prompt = tokenizer.apply_chat_template(example + [{"role": "user", "content": text}], add_generation_prompt=True,
                                               tokenize=False) + ("The answer is: " if name == "naive_rag" else "")
        ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(search.device)
        out = lm.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=512, do_sample=False, temperature=None,
                          top_p=None, top_k=None, repetition_penalty=1.0, eos_token_id=stop,
                          pad_token_id=tokenizer.pad_token_id)
        return tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip().split("\n")[0].strip(), {}
    return answer
