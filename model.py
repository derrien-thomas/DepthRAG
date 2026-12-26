"""The method: a language model that searches a frozen index from its hidden states.

    [ prompt ] [ slots of search 1 ] ... [ slots of search T ] [ RET ] [ answer ]

At T layers, RET's hidden state becomes a query, and the vectors found are written over that search's
slots. Later layers read them, so the next query already depends on this evidence.
"""
import torch
from peft import LoraConfig
from torch import nn
from torch.nn.functional import cross_entropy, normalize
from transformers import AutoModelForCausalLM

BACKBONE = "Qwen/Qwen2.5-7B"
# As LatentRAG: config/latentrag_qwen2.5-7b-base.yaml.
LORA = dict(r=16, lora_alpha=64, lora_dropout=0.1, target_modules=[
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
TAU = 0.05   # gate temperature


def attention(device):
    """On Apple GPUs, PyTorch's fast attention gives NaN for padded questions."""
    return "eager" if device.type == "mps" else "sdpa"


class DepthRAG(nn.Module):
    """With searches=0 it is a plain fine-tuned language model."""

    def __init__(self, retriever, searches=4, passages=3, null=True, backbone=None):
        super().__init__()
        self.retriever, self.T, self.K, self.null = retriever, searches, passages, null
        self.lm = AutoModelForCausalLM.from_pretrained(
            backbone or BACKBONE, dtype=torch.bfloat16, attn_implementation=attention(retriever.device)).to(retriever.device)
        hidden, dim, depth = self.lm.config.hidden_size, retriever.dim, self.lm.config.num_hidden_layers
        # Search layers, evenly spaced from a quarter to three quarters of the depth.
        self.layers = [round(depth / 4 + t * depth / 2 / max(1, searches - 1)) for t in range(searches)]

        self.lm.add_adapter(LoraConfig(**LORA))   # freezes the rest of the backbone
        for p in self.lm.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        if not searches:   # with searches, the hooks would run twice
            self.lm.gradient_checkpointing_enable({"use_reentrant": False})
        if searches:
            self.to_query = nn.Linear(hidden, dim, bias=False)
            self.to_slot = nn.Linear(dim, hidden, bias=False)
            self.slot_token = nn.Parameter(torch.empty(hidden))
            self.ret_token = nn.Parameter(torch.empty(hidden))
            if null:
                self.null_key = nn.Parameter(torch.zeros(dim))   # gates start open
                self.null_value = nn.Parameter(torch.empty(hidden))
            self._init_scales()
            self.to(retriever.device)
        for t, layer in enumerate(self.layers):
            self.lm.model.layers[layer - 1].register_forward_hook(self._hook(t))
        self._ret = None

    @torch.no_grad()
    def _init_scales(self):
        """New tokens start at the scale of embeddings, slot values at that of the states they replace."""
        embedding = self.lm.get_input_embeddings().weight
        for token in (self.slot_token, self.ret_token):
            nn.init.normal_(token, std=embedding.float().std().item())
        ids = torch.arange(100, 116, device=embedding.device)[None]
        states = self.lm(ids, output_hidden_states=True).hidden_states[self.layers[0]].float()
        rms = states.pow(2).mean(-1).sqrt().median().item()   # median: the first token is an outlier in Qwen
        nn.init.normal_(self.to_slot.weight, std=rms)
        if self.null:
            nn.init.normal_(self.null_value, std=rms)

    # ---- searching --------------------------------------------------------------------------

    def _hook(self, t):
        def hook(module, args, output):
            if self._ret is None:   # generating: the slots are already written, in the cache
                return None
            rows = torch.arange(len(output), device=output.device)
            slots = self._search(t, output[rows, self._ret].float())
            first = self._ret - (self.T - t) * self.K
            output = output.clone()
            output[rows[:, None], first[:, None] + torch.arange(self.K, device=output.device)] = slots.to(output.dtype)
            if t == self.T - 1:
                self._ret = None
            return output
        return hook

    def _search(self, t, state):
        """Run search t for the questions still searching; return the values of its slots."""
        if not state.isfinite().all():
            raise FloatingPointError(f"non-finite hidden state at search {t + 1}")   # else it looks like a stop
        with torch.autocast(state.device.type, enabled=False):
            active = torch.ones(len(state), dtype=torch.bool, device=state.device)
            slots = state.new_zeros(len(state), self.K, state.shape[1])
            if self.null:
                slots = self.null_value.expand_as(slots).clone()
                if t:   # stop once a search has closed all its gates
                    active = (self.gates[:, t - 1] >= 0.5).any(1)
            if active.any():
                query = normalize(self.to_query(state[active]), dim=-1)
                ids = self.retriever.search(query, self.K, self.ids[active, :t].flatten(1) if t else None)
                vectors, query = self.retriever.vectors(ids), query[:, None]
                values = self.to_slot(query + (vectors - query).detach())   # straight-through to the query
                gates = torch.ones_like(vectors[..., 0])
                if self.null:
                    gates = torch.sigmoid(((query * vectors).sum(-1) - query @ self.null_key) / TAU)
                    weight = (gates if self.training else (gates >= 0.5).float())[..., None]
                    values = weight * values + (1 - weight) * self.null_value
                slots[active] = values
                self.ids[active, t], self.gates[active, t] = ids, gates.detach()
            return slots

    # ---- running ----------------------------------------------------------------------------

    def _embed(self, input_ids, ret):
        """Embeddings, with the slot and RET tokens put before position `ret` and at it."""
        x = self.lm.get_input_embeddings()(input_ids)
        self._ret = ret if self.T else None
        if self.T:
            before = ret[:, None] - torch.arange(x.shape[1], device=x.device)
            x = torch.where((before == 0)[..., None], self.ret_token.to(x.dtype), x)
            x = torch.where(((before > 0) & (before <= self.T * self.K))[..., None], self.slot_token.to(x.dtype), x)
            shape = len(x), self.T, self.K
            self.ids = torch.full(shape, -1, device=x.device)       # passages read, -1 where none was
            self.gates = torch.zeros(shape, device=x.device)
        return x

    def forward(self, input_ids, attention_mask, labels, ret):
        """Cross-entropy of the answer. `labels` is -100 elsewhere; sequences are padded on the right."""
        states = self.lm.model(inputs_embeds=self._embed(input_ids, ret), attention_mask=attention_mask,
                               use_cache=False).last_hidden_state
        target = labels[:, 1:] != -100
        return {"loss": cross_entropy(self.lm.lm_head(states[:, :-1][target]).float(), labels[:, 1:][target])}

    @torch.no_grad()
    def generate(self, input_ids, ret, **options):
        """Answer one prompt, given with its slots and RET."""
        return self.lm.generate(inputs_embeds=self._embed(input_ids, ret), attention_mask=torch.ones_like(input_ids),
                                do_sample=False, **options)

    def trained_weights(self):
        return {name: p.detach() for name, p in self.named_parameters() if p.requires_grad}
