# ==================================================
# ns_watermark.py
# Description: NS-Watermark, the Necessary and Sufficient Watermark (Takezawa et al., TMLR 2025, arXiv 2310.00833; the authors' code
#              github.com/enjoeyland/necessary_and_sufficient_watermark ns_watermark.py and util.py @ 0bc533d)
# ==================================================
"""NS-Watermark: the text is searched, not sampled. With the z-score of the green words (the green list of a step is seeded by the previous token, a fraction ``gamma``
of the vocabulary), the generation is the most probable text whose z reaches ``z`` (eq. 4-5 of the paper). A table indexed by (number of words t, number of green
words g) keeps ``beams_per_cell`` hypotheses per cell (the paper's k); the authors' Alg. 2 keeps only the cells near the line of the needed green ratio, ``alpha`` cells on either side,
with the length estimated beforehand by a plain beam search without the watermark. Detection is the z of the green words of the generated tokens (the first token
has no previous token in the generation and is not scored, as in the authors' ``compute_z_score(..., num_bos_tokens=0)``).

Copied from the authors' ``NecessaryAndSufficientWatermark`` (the search) and ``util.generate_mask`` / ``util.compute_z_score`` (the green list and the z); the rule
of a step is unchanged. Changes:
  (1) the end ids are a list: the authors compare a token with ``model.config.eos_token_id`` as one integer, and Llama-3.1's config has three
      ([128001, 128008, 128009]); a hypothesis ends on any of ``stop_ids`` (default: the model config's ids);
  (2) the search reads the model from ``transformers_config`` (the authors pass the model to ``generate``), one search per prompt: the authors' table holds a row per
      prompt but stops every row when row 0 can stop, and their prompts must have one length; here a padded batch is split into its prompts;
  (3)-(5) speed (NSWatermarkSearch): a KV cache shared by the hypotheses of a step, the hypotheses of all cells in one forward, the green list of a token computed once.
      The table, the cells, the scores and the choices are the authors'; only the rounding of a cached batched forward differs from their full forward;
  (6) a minimum length: in the first ``min_new_tokens`` tokens the end ids get -inf logits before the softmax (as HF's MinNewTokensLengthLogitsProcessor), in the search and in its
      length estimate; with min_new_tokens = max_new_tokens (a fixed length) no text ends and the result is the best hypothesis of the last cell (the authors' own fallback).
The green list has no key: it is seeded by the previous token only (the authors' design); ``hash_key`` is accepted and not used.
In the HMM_Watermarking pipeline the generation's values come from its record (FROM_GENERATION): ``max_new_tokens``, ``min_new_tokens`` and ``stop_ids``. ``beams_per_cell`` (k) is this
method's own parameter, not HF's ``num_beams`` (the hypotheses of the whole search; user decision 2026-12-26: a different name and not taken from the generation): with alpha 1 a step has 2-3
cells, so 2-3 k hypotheses (counted in ``n_hypotheses``).
The vocabulary size of the green list is the model config's ``vocab_size`` (as the authors), not the tokenizer's length.
"""
from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List

import torch

from utils.transformers_config import TransformersConfig
from watermark.base import BaseConfig, BaseWatermark


class NSWatermarkConfig(BaseConfig):
    """``gamma`` (the green fraction), ``z`` (the z threshold the search must reach, also the detection threshold), ``alpha`` (Alg. 2's width; ``inf`` = Alg. 1, no
    length estimate), ``beams_per_cell`` (k, the hypotheses kept per cell; the authors' ``num_beams``), ``max_new_tokens`` (T_max), ``min_new_tokens`` (0 = none), ``stop_ids`` (the end ids; None = the model config's)."""

    def initialize_parameters(self) -> None:
        d = self.config_dict
        self.gamma = d["gamma"]
        self.z = d["z"]
        self.alpha = math.inf if d["alpha"] is None else d["alpha"]
        self.beams_per_cell = d["beams_per_cell"]
        self.max_new_tokens = d["max_new_tokens"]
        self.min_new_tokens = d.get("min_new_tokens") or 0
        eos = d.get("stop_ids")
        if eos is None and self.generation_model is not None:
            eos = self.generation_model.config.eos_token_id
        self.stop_ids = [] if eos is None else (list(eos) if isinstance(eos, (list, tuple)) else [eos])

    @property
    def algorithm_name(self) -> str:
        return "NSWatermark"


class NSWatermarkUtils:
    """The green list and the z (the authors' ``util.generate_mask`` and ``util.compute_z_score``)."""

    def __init__(self, gamma: float, vocab_size: int):
        self.gamma = gamma
        self.vocab_size = vocab_size

    def green_mask(self, last_word_id: int) -> torch.Tensor:
        """[vocab_size] float, 1 for green: a normal draw seeded by the previous token, the ``int(V * gamma)`` smallest are green (on the CPU)."""
        g = torch.Generator()
        g.manual_seed(int(last_word_id) % (2**32 - 1))
        u = torch.randn(self.vocab_size, generator=g)
        return (u <= torch.sort(u)[0][int(self.vocab_size * self.gamma) - 1]).float()

    def count_green(self, ids: List[int]) -> tuple[int, int]:
        """``(green, n)``: how many of ``ids[1:]`` are green after their previous token, n = len(ids) - 1."""
        green = sum(int(self.green_mask(ids[t])[ids[t + 1]] == 1.0) for t in range(len(ids) - 1))
        return green, len(ids) - 1

    def z_score(self, green: int, n: int) -> float:
        return (green - self.gamma * n) / math.sqrt(self.gamma * (1 - self.gamma) * n)


class NSWatermarkSearch:
    """The authors' search (``NecessaryAndSufficientWatermark.generate``) for ONE prompt, with the same table, cells, scores and choices, computed faster:
      (3) a KV cache: the hypotheses of a step all have ``prompt + t`` tokens, so they share one batched cache; a step reads only their last token, and the
          cache rows are reordered to the chosen hypotheses (the authors read the prompt and the whole hypothesis again for every cell and beam);
      (4) the hypotheses of all the cells of a step go through the model in one batch (the authors: one forward per cell and beam);
      (5) the green list of a token is computed once and kept (the same normal draw as the authors', seeded by the token).
    The scores are those of the authors (``log(mask * softmax)`` in the model's dtype plus the hypothesis score); a cached forward rounds differently from a full one,
    so a near tie between two candidates can be ordered differently (measured in the step-2 check). Change (1): ``eos_ids`` is a list."""

    def __init__(self, gamma: float, z: float, eos_ids: List[int], utils: NSWatermarkUtils, min_new_tokens: int = 0):
        self.gamma, self.z, self.eos_ids, self.utils, self.min_new_tokens = gamma, z, list(eos_ids), utils, int(min_new_tokens)
        self._green: Dict[int, torch.Tensor] = {}
        self.n_hypotheses: List[int] = []   # the hypotheses read at each step (the rows of each forward after the first)

    def _probs(self, logits, n: int):
        """softmax of the last logits; while the token made is one of the first ``min_new_tokens`` (n, counted from 1), the end ids get -inf first (change 6)."""
        logits = logits[:, -1, :]
        if n <= self.min_new_tokens and self.eos_ids:
            logits = logits.clone()
            logits[:, self.eos_ids] = float("-inf")
        return torch.softmax(logits, dim=-1)

    def _green_mask(self, token: int, device) -> torch.Tensor:
        if token not in self._green:
            self._green[token] = self.utils.green_mask(token).to(device)
        return self._green[token]

    def _range_green(self, t, ref_length):
        tmp = min(1, self.gamma + self.z * math.sqrt(self.gamma * (1 - self.gamma) / (ref_length - 1))) * (t - 1)
        min_g = min(math.ceil(max(0, tmp - self.alpha)), self.g_max)
        max_g = min(math.floor(min(tmp + self.alpha, self.g_max)), t - 1)
        return range(min_g, max_g + 1)

    def _threshold_z(self, num_words):
        if num_words == 1:   # the first word is an end id
            return math.inf
        return self.gamma * (num_words - 1) + self.z * math.sqrt(self.gamma * (1 - self.gamma) * (num_words - 1))

    def _select(self, t, g, parts):
        """The authors' ``_update_table`` for one cell: ``parts`` = [(row, scores [V])] in the order the authors appended them; keep the best ``num_beams``
        candidates that are not an end id (an end id with g >= the needed green count ends the text). Returns [(row, token, score)]."""
        all_scores = torch.cat([s for _, s in parts])   # (len(parts) * V)
        need = min(all_scores.numel(), self.num_beams + len(parts) * len(self.eos_ids))   # enough to find num_beams that are not end ids
        top = torch.topk(all_scores, need).indices if need < all_scores.numel() else torch.argsort(all_scores, descending=True)
        top_scores = all_scores[top].tolist()
        chosen = []
        for idx, score in zip(top.tolist(), top_scores):
            if len(chosen) == self.num_beams:
                break
            row, token = parts[idx // self.vocab_size][0], idx % self.vocab_size
            if token in self.eos_ids:
                if g >= self._threshold_z(t):
                    self.complete.append((self.hyps[row] + [token], score))
            else:
                chosen.append((row, token, score))
        return chosen

    @torch.no_grad()
    def generate(self, model, input_ids, alpha=math.inf, num_beams=1, max_length=100, attention_mask=None) -> List[torch.LongTensor]:
        """``input_ids``: [1, prompt length]. The generated ids (without the prompt)."""
        assert input_ids.shape[0] == 1, "one prompt per search"
        from transformers import DynamicCache
        self.vocab_size, self.num_beams, self.alpha = model.config.vocab_size, num_beams, alpha
        self.g_max = math.ceil(self.gamma * (max_length - 1) + self.z * math.sqrt(self.gamma * (1 - self.gamma) * (max_length - 1)))
        device = model.device
        if self.alpha == math.inf:
            ref_length = max_length
        else:   # the length of the text, estimated by a plain beam search
            kw = {} if attention_mask is None else {"attention_mask": attention_mask}
            if self.min_new_tokens:   # change (6): the estimate obeys the same minimum length
                kw.update(min_new_tokens=self.min_new_tokens, eos_token_id=self.eos_ids)
            output_wo_watermark = model.generate(input_ids, max_new_tokens=max_length, num_beams=num_beams, length_penalty=0.0, **kw)
            ref_length = output_wo_watermark.shape[1] - input_ids.shape[1]
            if ref_length == 1:
                warnings.warn("The generated text without watermarks is only single token.")
                ref_length = 2

        self.complete: List[tuple] = []          # (ids, score) of the texts that ended
        cache = DynamicCache()
        mask = attention_mask
        out = model(input_ids, attention_mask=mask, past_key_values=cache, use_cache=True)
        probs = self._probs(out.logits, 1)
        self.hyps = [[]]                          # the hypotheses of the rows of the cache
        cells = {0: self._select(1, 0, [(0, (torch.log(probs) + 0.0)[0])])}   # t = 1: the first word, no green yet (the authors' t == 0)
        t = 1
        while True:
            # the rows of the next forward: the hypotheses of every kept cell, in cell order (g ascending) and beam order
            rows, new_hyps, scores, cell_of = [], [], [], []
            for g in sorted(cells):
                for row, token, score in cells[g]:
                    rows.append(row); new_hyps.append(self.hyps[row] + [token]); scores.append(score); cell_of.append(g)
            if self._stop(cells, scores, cell_of) or t == max_length:
                break
            active = [i for i, g in enumerate(cell_of) if g in self._range_green(t, ref_length)]
            cache.reorder_cache(torch.tensor([rows[i] for i in active], device=device))
            self.hyps = [new_hyps[i] for i in active]
            last = torch.tensor([[h[-1]] for h in self.hyps], device=device)
            if mask is not None:
                mask = torch.cat([attention_mask.expand(len(active), -1), torch.ones(len(active), t, dtype=attention_mask.dtype, device=device)], dim=1)
            out = model(last, attention_mask=mask, past_key_values=cache, use_cache=True)
            probs = self._probs(out.logits, t + 1)
            self.n_hypotheses.append(len(active))
            hyp_scores = torch.tensor([[scores[i]] for i in active], device=device)   # float32, as the authors' score table
            parts: Dict[int, list] = {}
            green_parts: Dict[int, list] = {}
            for r, i in enumerate(active):
                g = cell_of[i]
                p, s = probs[r:r + 1], hyp_scores[r:r + 1]
                if g < self.g_max:
                    green = self._green_mask(self.hyps[r][-1], device).view(1, -1)
                    parts.setdefault(g, []).append((r, (torch.log((1.0 - green) * p) + s)[0]))          # a red word
                    green_parts.setdefault(g + 1, []).append((r, (torch.log(green * p) + s)[0]))        # a green word
                else:   # g == g_max: red or green, the count stays
                    parts.setdefault(g, []).append((r, (torch.log(p) + s)[0]))
            t += 1
            cells = {}
            for g in sorted(set(parts) | set(green_parts)):
                # the authors' order of appends to cell g: the green words from cell g - 1 (it comes first in their loop over g), then the words of cell g
                cells[g] = self._select(t, g, green_parts.get(g, []) + parts.get(g, []))
        return [torch.tensor(self._result(cells, scores, new_hyps, cell_of), dtype=torch.long)]

    def _best_open(self, scores, cell_of):
        """The best hypothesis of the last cell (g_max) and its score, as the authors' ``score_table[-1][-1]``; None if that cell is empty."""
        last = [i for i, g in enumerate(cell_of) if g == self.g_max]
        if not last:
            return None
        return max(last, key=lambda i: scores[i])

    def _stop(self, cells, scores, cell_of) -> bool:
        """The authors' ``is_stop``: an ended text scores higher than every open hypothesis of the step."""
        if not self.complete or not scores:
            return False
        return max(s for _, s in self.complete) > max(scores)

    def _result(self, cells, scores, hyps, cell_of) -> List[int]:
        best_c = max(self.complete, key=lambda c: c[1]) if self.complete else None
        if self._stop(cells, scores, cell_of):
            return best_c[0]
        i = self._best_open(scores, cell_of)
        if i is None:
            if best_c is None:
                raise RuntimeError("NSWatermark: no hypothesis reached the needed green count")
            return best_c[0]
        if best_c is None or scores[i] > best_c[1]:
            return hyps[i]
        return best_c[0]


class NSWatermark(BaseWatermark):
    """Generation and detection: generation needs ``transformers_config.model`` (the search reads it), detection only the tokenizer."""

    def __init__(self, algorithm_config: str | NSWatermarkConfig, transformers_config: TransformersConfig | None = None, *args, **kwargs) -> None:
        if isinstance(algorithm_config, str):
            self.config = NSWatermarkConfig(algorithm_config, transformers_config)
        elif isinstance(algorithm_config, NSWatermarkConfig):
            self.config = algorithm_config
        else:
            raise TypeError("algorithm_config must be a path or a NSWatermarkConfig")
        self.utils = NSWatermarkUtils(self.config.gamma, self.config.vocab_size)   # the width of the logits (the authors: the model config's vocab_size, the same number)
        self.n_hypotheses: List[List[int]] = []   # of the last generate_ids call: per prompt, the hypotheses read at each step

    def generate_ids(self, input_ids: torch.LongTensor, attention_mask: torch.LongTensor | None = None) -> List[torch.LongTensor]:
        """The generated ids of each prompt row (without the prompt; ends with an end id if the text ended). ``self.n_hypotheses`` keeps the hypotheses each step read, per prompt."""
        out, self.n_hypotheses = [], []
        for b in range(input_ids.shape[0]):   # one search per prompt (the authors' batch stops every row when row 0 can stop)
            m = None if attention_mask is None else attention_mask[b:b + 1]
            ids = input_ids[b:b + 1] if m is None else input_ids[b:b + 1, m[0].bool()]   # the prompt without its padding
            search = NSWatermarkSearch(self.config.gamma, self.config.z, self.config.stop_ids, self.utils, self.config.min_new_tokens)
            out += search.generate(self.config.generation_model, ids, alpha=self.config.alpha, num_beams=int(self.config.beams_per_cell), max_length=int(self.config.max_new_tokens))
            self.n_hypotheses.append(search.n_hypotheses)
        return out

    def custom_generate(self, model, input_ids, logits_processor=None, stopping_criteria=None, generation_config=None, synced_gpus=False, streamer=None, **model_kwargs):
        """HF's custom decoding loop (``model.generate(..., custom_generate=wm.custom_generate)``; the fork's WatermarkGenerator passes it): HF has prepared ``input_ids`` (left padded) and
        ``attention_mask``, and this search replaces HF's. Its settings are this object's (the pipeline gives it the generation's length and end ids, FROM_GENERATION); HF's processors and
        stopping criteria are not used. Returns what HF returns with ``return_dict_in_generate``: ``sequences`` = the prompts and the texts, right padded with ``pad_token_id``."""
        from transformers.generation.utils import GenerateDecoderOnlyOutput
        gens = self.generate_ids(input_ids, model_kwargs.get("attention_mask"))
        pad = generation_config.pad_token_id if generation_config is not None and generation_config.pad_token_id is not None else self.config.stop_ids[0]
        new = torch.full((len(gens), max((len(g) for g in gens), default=0)), int(pad), dtype=torch.long, device=input_ids.device)
        for i, g in enumerate(gens):   # a text that ended is followed by pad ids
            new[i, :len(g)] = g.to(new.device)
        sequences = torch.cat([input_ids, new], dim=1)
        if generation_config is not None and not generation_config.return_dict_in_generate:
            return sequences
        return GenerateDecoderOnlyOutput(sequences=sequences)

    def generate_watermarked_text(self, prompt: str, *args, **kwargs) -> str:
        tok = self.config.generation_tokenizer
        ids = tok(prompt, return_tensors="pt", add_special_tokens=True)["input_ids"].to(self.config.generation_model.device)
        return tok.decode(self.generate_ids(ids)[0], skip_special_tokens=True)

    def detect_watermark(self, text: str, return_dict: bool = True, *args, **kwargs) -> Dict[str, Any] | tuple:
        ids = self.config.generation_tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) < 2:
            raise ValueError(f"NSWatermark: nothing to score ({len(ids)} ids)")
        green, n = self.utils.count_green(ids)
        z = self.utils.z_score(green, n)
        if return_dict:
            return {"is_watermarked": z >= self.config.z, "score": z, "green": green, "n_tokens": n}
        return (z >= self.config.z, z)
