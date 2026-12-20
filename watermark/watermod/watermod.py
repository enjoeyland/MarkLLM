# ==================================================
# watermod.py
# Description: WaterMod, zero-bit (AAAI 2026; github.com/enjoeyland/WaterMod, its code name SAM: zero_bit/watermark/sam/sam.py @ 692c7d0)
# ==================================================
"""WaterMod (zero-bit): at every step the tokens are ranked by the model's logits and the ranks are split by parity; an entropy gate and the key choose the
class (``choose_group``: the even ranks 2, 4, ... with probability (H / H_max)^H_scale, else the odd ranks 1, 3, ...), and ``delta`` is added to the chosen class.
Detection counts the generated tokens that fall in the chosen class of their step (a binomial z with p = 1/2).

Copied from the authors' ``sam.py`` (SAMConfig, SAMUtils, SAMLogitsProcessor); the rule of a step is unchanged. Changes, each so that detection rebuilds the classes the
generation used (the classes depend on the model's ranks, as SSG's green lists do):
  (1) detection reads the whole text in ONE forward (the authors forward ``toks[:i]`` once per token: the same logits up to float rounding, T forwards instead of one);
  (2) detection takes the prompt: ``detect_watermark(G, prompt=P)`` reads P + G (P tokenized as the generation tokenized it: ``add_special_tokens``) and scores every token
      of G with the context the generation had (the authors read G alone, so a step's ranks lacked the prompt, and they skip the first token);
  (3) a fixed length: the generation's ``min_new_tokens`` set the stop ids to -inf in the first ``min_new_tokens`` steps (HF ``MinNewTokensLengthLogitsProcessor``, before
      this processor); detection does the same at those positions, so the entropy and the ranks are those of the generation;
  (4) the ranks are sorted with ``stable=True`` in generation and detection: tokens with equal logits (frequent in bfloat16) get the same parity in both;
  (5) the logits are ranked in float32 (the generation's scores are float32; detection casts the model's logits).
The gate keeps the authors' units: the Shannon entropy H in nats against H_max = log2(vocab_size) in bits.
"""
from __future__ import annotations

import math
from typing import Any, Dict

import torch
from transformers import LogitsProcessor

from utils.transformers_config import TransformersConfig
from watermark.base import BaseConfig, BaseWatermark


class WaterModConfig(BaseConfig):
    """``delta``, ``prefix_length``, ``f_scheme`` (how the key seed is made from the last ``prefix_length`` ids), ``hash_key``, ``entropy_type`` (``shannon`` or the
    authors' other form with ``tau``), ``H_scale`` (the exponent of the gate), ``z_threshold`` (only ``is_watermarked``); from the generation: ``add_special_tokens``
    (how the prompt was tokenized), ``min_new_tokens`` and ``stop_ids`` (the stop ids blocked in the first ``min_new_tokens`` steps; None = none)."""

    def initialize_parameters(self) -> None:
        d = self.config_dict
        self.delta = d["delta"]
        self.z_threshold = d["z_threshold"]
        self.prefix_length = d["prefix_length"]
        self.f_scheme = d["f_scheme"]
        self.hash_key = d["hash_key"]
        self.entropy_type = d["entropy_type"]
        self.tau = d["tau"]
        self.H_scale = d["H_scale"]
        self.add_special_tokens = d.get("add_special_tokens")
        self.min_new_tokens = d.get("min_new_tokens") or 0
        self.stop_ids = list(d.get("stop_ids") or [])

    @property
    def algorithm_name(self) -> str:
        return "WaterMod"


class WaterModUtils:
    """The authors' SAMUtils: the key seed, the entropy gate, the z."""

    def __init__(self, config: WaterModConfig):
        self.config = config
        self._f_map = {"additive": self._f_additive, "time": self._f_time, "skip": self._f_skip, "min": self._f_min}

    def _f_additive(self, ids): return int(ids[-self.config.prefix_length:].sum())
    def _f_time(self, ids): return int(torch.prod(ids[-self.config.prefix_length:]))
    def _f_skip(self, ids): return int(ids[-self.config.prefix_length].item())
    def _f_min(self, ids): return int(ids[-self.config.prefix_length:].min())

    def f(self, ids: torch.LongTensor) -> int:
        return self._f_map[self.config.f_scheme](ids)

    def _hash_to_uniform(self, seed: int) -> float:
        g = torch.Generator(device="cpu")
        g.manual_seed(seed ^ self.config.hash_key)
        return float(torch.rand((), generator=g))

    def choose_group(self, logits: torch.Tensor, prefix_ids: torch.LongTensor) -> int:
        probs = torch.softmax(logits.float(), dim=-1)
        if self.config.entropy_type == "shannon":
            H = float(-(probs * torch.log(probs + 1e-12)).sum())
            H_max = math.log2(self.config.vocab_size)
        else:
            tau = self.config.tau
            H = float((probs / (1.0 + tau * probs)).sum())
            H_max = 1.0 / (1.0 + (tau / self.config.vocab_size))
        p_even = min(1.0, max(0.0, (H / H_max) ** self.config.H_scale))
        u = self._hash_to_uniform(self.f(prefix_ids))
        return 0 if u < p_even else 1

    def green_ids(self, logits: torch.Tensor, prefix_ids: torch.LongTensor) -> torch.LongTensor:
        """The ids of the chosen rank class at a step (``logits``: one row, float32)."""
        gid = self.choose_group(logits, prefix_ids)
        rank = torch.argsort(logits, descending=True, stable=True)
        idx = torch.arange(len(rank), device=rank.device)
        return rank[(idx + 1) % 2 == gid]

    @staticmethod
    def z_score(g_count: int, T: int) -> float:
        p_null = 1.0 / 2
        sigma = math.sqrt(p_null * (1 - p_null) * T) if T > 0 else 1e-8
        return (g_count - p_null * T) / sigma


class WaterModLogitsProcessor(LogitsProcessor):
    """The authors' SAMLogitsProcessor: ``delta`` added to the chosen rank class of each row."""

    def __init__(self, config: WaterModConfig, utils: WaterModUtils):
        self.config = config
        self.utils = utils

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if input_ids.size(-1) < self.config.prefix_length:
            return scores
        for b in range(scores.size(0)):
            scores[b, self.utils.green_ids(scores[b], input_ids[b])] += self.config.delta
        return scores


class WaterMod(BaseWatermark):
    """Generation needs ``transformers_config.model``; detection needs it too (the ranks)."""

    def __init__(self, algorithm_config: str | WaterModConfig, transformers_config: TransformersConfig | None = None, *args, **kwargs) -> None:
        if isinstance(algorithm_config, str):
            self.config = WaterModConfig(algorithm_config, transformers_config)
        elif isinstance(algorithm_config, WaterModConfig):
            self.config = algorithm_config
        else:
            raise TypeError("algorithm_config must be a path or a WaterModConfig")
        self.utils = WaterModUtils(self.config)
        self.logits_processor = WaterModLogitsProcessor(self.config, self.utils)

    def _ids(self, text: str, prompt: str | None) -> tuple[torch.LongTensor, int]:
        """The ids the model reads and the index of the first scored one: P + G with a prompt (every token of G scored), G alone without (from ``prefix_length``, as the authors)."""
        if prompt is not None and self.config.add_special_tokens is None:
            raise ValueError("WaterMod detection with a prompt needs add_special_tokens (how the generation tokenized the prompt)")
        tok = self.config.generation_tokenizer
        gen = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        if prompt is None:
            return gen, self.config.prefix_length
        p = tok(prompt, return_tensors="pt", add_special_tokens=bool(self.config.add_special_tokens))["input_ids"][0]
        return torch.cat([p, gen]), len(p)

    def detect_watermark(self, text: str, prompt: str | None = None, return_dict: bool = True, *args, **kwargs) -> Dict[str, Any]:
        ids, start = self._ids(text, prompt)
        g_count, T = self.count_green(ids, start, blocked_steps=self.config.min_new_tokens if prompt is not None else 0)
        z = self.utils.z_score(g_count, T)
        if return_dict:
            return {"is_watermarked": z > self.config.z_threshold, "score": z, "green": g_count, "n_tokens": T}
        return (z > self.config.z_threshold, z)

    @torch.no_grad()
    def count_green(self, ids: torch.LongTensor, start: int, blocked_steps: int = 0) -> tuple[int, int]:
        """``(green, T)``: how many of ``ids[start:]`` fall in the chosen class of their step, the model reading ``ids`` in one forward; in the first ``blocked_steps`` scored
        steps the stop ids are -inf, as the generation's ``min_new_tokens`` made them (change (3))."""
        T = len(ids) - start
        if T <= 0 or start < self.config.prefix_length:
            raise ValueError(f"WaterMod: nothing to score ({len(ids)} ids, first scored {start}, prefix_length {self.config.prefix_length})")
        ids = ids.to(self.config.device)
        logits = self.config.generation_model(ids.unsqueeze(0)).logits[0].float()   # position i predicts token i + 1
        stops = torch.tensor(self.config.stop_ids, dtype=torch.long, device=logits.device)
        g_count = 0
        for j, i in enumerate(range(start, len(ids))):
            row = logits[i - 1].clone()
            if j < blocked_steps and len(stops):
                row[stops] = float("-inf")
            g_count += int(bool((self.utils.green_ids(row, ids[:i]) == ids[i]).any()))
        return g_count, T
