"""WatermarkGenerator: the batched counterpart of `generate_watermarked_text`, for any watermark that has a `logits_processor` (or a `custom_generate`).

Each algorithm's `generate_watermarked_text` takes one prompt and returns one text. This generator takes a list of prompts,
generates them as ONE batch (left padding), and returns one `GeneratedText` per prompt. Splitting the data into batches is
the caller's job (e.g. a torch DataLoader), so there is one place that decides the batch size. What else to do during generation is
added with hooks (`GenerationHook`), so one generator class serves every use:

    hf_kwargs()                        extra arguments for `model.generate` (e.g. output_scores=True)
    wrap_processor(processor)          wrap the watermark's logits processor (called with None when there is no watermark)
    before_batch(watermark, prompts)   called before each generate call (e.g. reset a stateful processor)
    collect(out, row, new_tokens, ntok) -> dict   per-sentence values stored in GeneratedText.extras

The generation itself is the same as `generate_watermarked_text`: `model.generate(**encoded_prompts,
logits_processor=[watermark.logits_processor], **gen_kwargs)`, with `return_dict_in_generate=True` so hooks can read the output.
A watermark that searches the text itself (NS-Watermark: a beam search over (words, green words), not a logits processor) has a
`custom_generate` callable, HF's own way to replace the decoding loop (`model.generate(..., custom_generate=fn)`: HF prepares the inputs,
then calls fn instead of its search); it is passed to `model.generate` and the rest is the same.

Where a generation ends: a model can have several end tokens (Llama-3: 128001, 128008, 128009; gemma: 1, 50, 106; Qwen3.5: the model config says 248044 but its chat template ends a turn with the
tokenizer's 248046). `stop_ids` is the union of the model's `generation_config.eos_token_id` (what HF `generate` stops at; without a generation_config.json HF makes it from config.json) and the tokenizer's
`eos_token_id`, or the `eos_token_id` given in `gen_kwargs`. HF `generate` is told to stop at all of them and `tokens` end at the first one (that token is kept as it is). Only one generation_config id was
looked at before (the tokenizer's), which counted the padding as tokens for a model that ends with another id. `GeneratedText.finished` says whether a text ended at a stop id (True) or was cut by the length limit (False).
`add_special_tokens` says whether the tokenizer adds its own special tokens (the BOS) to the prompt strings: True (the default) for plain text; False for a prompt that a chat template has already given its
special tokens (Llama-3's template starts with <|begin_of_text|>, which would be doubled).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import torch
from transformers import LogitsProcessorList


class GenerationHook:
    """Base class of hooks: every method does nothing by default; override only what is needed."""

    def hf_kwargs(self) -> Dict[str, Any]:
        return {}

    def wrap_processor(self, processor):
        return processor

    def before_batch(self, watermark, prompts: List[str]) -> None:
        pass

    def collect(self, out, row: int, new_tokens: torch.Tensor, ntok: int) -> Dict[str, Any]:
        return {}


@dataclass
class GeneratedText:
    prompt: str
    text: str            # prompt + generation, as generate_watermarked_text returns it
    completion: str      # the generation only
    tokens: List[int]    # generated token ids up to and including the first stop id (kept as it is)
    ntok: int
    extras: Dict[str, Any] = field(default_factory=dict)
    finished: bool = True   # the text ended at a stop id (True) or was cut by the length limit (False); a text built without it counts as finished


class WatermarkGenerator:
    def __init__(self, model, tokenizer, hooks: Sequence[GenerationHook] = (), device: Optional[str] = None, add_special_tokens: bool = True, **gen_kwargs):
        self.model, self.tokenizer = model, tokenizer
        self.hooks = list(hooks)
        self.device = device or str(next(model.parameters()).device)
        self.add_special_tokens = add_special_tokens
        self.gen_kwargs = gen_kwargs
        self.stop_ids = self._stop_ids(model, tokenizer, gen_kwargs.get("eos_token_id"))

    @staticmethod
    def _stop_ids(model, tokenizer, given=None) -> List[int]:
        """The ids that end a generation (see the module docstring), sorted. ``given``: the ``eos_token_id`` of gen_kwargs (an int or a list): used as it is when there is one."""
        def as_list(x):
            return [] if x is None else [int(i) for i in (x if isinstance(x, (list, tuple)) else [x])]

        if given is not None:
            return sorted(set(as_list(given)))
        return sorted(set(as_list(getattr(getattr(model, "generation_config", None), "eos_token_id", None))) | set(as_list(tokenizer.eos_token_id)))

    def _encode(self, prompts: List[str]):
        tok = self.tokenizer
        side, pad = tok.padding_side, tok.pad_token
        tok.padding_side = "left"  # decoder-only models generate after the last prompt token
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        try:
            return tok(prompts, return_tensors="pt", add_special_tokens=self.add_special_tokens, padding=True).to(self.device)
        finally:
            tok.padding_side, tok.pad_token = side, pad

    @torch.no_grad()
    def generate(self, prompts: Sequence[str], watermark=None) -> List[GeneratedText]:
        """The prompts are generated together as one batch."""
        prompts = list(prompts)
        tok = self.tokenizer
        processor = getattr(watermark, "logits_processor", None) if watermark is not None else None
        search = getattr(watermark, "custom_generate", None) if watermark is not None else None
        if watermark is not None and processor is None and search is None:
            raise NotImplementedError("%s has no logits_processor and no custom_generate" % type(watermark).__name__)
        for h in self.hooks:
            processor = h.wrap_processor(processor)
            h.before_batch(watermark, prompts)
        kwargs = dict(self.gen_kwargs)
        if self.stop_ids:
            kwargs.setdefault("eos_token_id", self.stop_ids)   # HF stops at every stop id, and the end of a text below is found with the same list
        for h in self.hooks:
            kwargs.update(h.hf_kwargs())
        if search is not None:
            kwargs["custom_generate"] = search   # HF calls it instead of its own decoding loop
        enc = self._encode(prompts)
        out = self.model.generate(**enc, logits_processor=LogitsProcessorList([processor]) if processor is not None else None,
                                  pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
                                  return_dict_in_generate=True, **kwargs)
        P = enc["input_ids"].shape[1]
        new = out.sequences[:, P:]
        texts = tok.batch_decode(out.sequences, skip_special_tokens=True)
        res = []
        stop = torch.tensor(self.stop_ids, device=new.device)
        for i, prompt in enumerate(prompts):
            is_eos = torch.isin(new[i], stop).nonzero()
            n = int(is_eos[0, 0]) + 1 if len(is_eos) else new.shape[1]
            extras = {}
            for h in self.hooks:
                extras.update(h.collect(out, i, new[i, :n], n))
            res.append(GeneratedText(prompt=prompt, text=texts[i], completion=tok.decode(new[i, :n], skip_special_tokens=True),
                                     tokens=new[i, :n].tolist(), ntok=n, extras=extras, finished=len(is_eos) > 0))
        return res
