# Copyright 2024 THU-BPM MarkLLM.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# ============================================
# SSG.py
# Description: Implementation of SSG algorithm
# Source: https://github.com/enjoeyland/SSG (fork of the SSG authors' code, commit e3ad2f0),
#   watermark/ssg/ssg.py. Changes in this copy:
#   (1) compute_watermark_strength comes from the SSG repo's watermark/base.py (copied below, unchanged)
#       so that the shared base.py stays as upstream MarkLLM;
#   (2) detect_watermark(text, prompt): text is the generation G only. With a prompt, P (with the
#       special tokens) and G are tokenized separately and joined by token ids, as the model read them
#       at generation; the original tokenized the string prompt+G again (its detect.py passes
#       prompt+gen). Without a prompt nothing changes: the model reads BOS + G.
#   (3) SSGLogitsProcessor passes each row its own logits; the original passed the whole batch [B, V], which
#       get_greenlist_ids flattens, so its top-k ran over B*V and indexed past the vocabulary for B > 1
#       (the authors' gen.py generates one prompt at a time). Batch 1 is unchanged.
#   (4) detect_watermark takes the softmax for p_max and ws in float32. The authors' scripts load the model
#       in float32; with a bfloat16 model, .numpy() of p_max raised. z does not use these probabilities.
#   (5) group_size (config/SSG.json: 2): the top-k tokens are grouped by group_size and one of each group is green, so the top tokens are green with
#       probability 1/group_size; with gamma = 1/group_size the z's null holds there (gamma 0.25: groups of 4). group_size 2 is the authors' code
#       exactly (same seed t1 + t2, same 0/1 draw, the same green id).
#   (6) with a prompt, P is tokenized as the generation tokenized it (config add_special_tokens; None = True, the behaviour of (2)): a chat
#       prompt already holds its BOS, and add_special_tokens=True gave Llama-3 a second one (Qwen has no BOS) (2026-12-21).
#   (7) with a prompt and the generation's min_new_tokens (config min_new_tokens, stop_ids): the stop ids are -inf in the logits of the first
#       min_new_tokens steps of G, as HF's MinNewTokensLengthLogitsProcessor made them before SSGLogitsProcessor, so the top-k are the
#       generation's (2026-12-21). The entropy weights stay those of the model's own logits.
# ============================================

import torch
from functools import partial
from ..base import BaseWatermark, BaseConfig
from utils.utils import load_config_file
from utils.transformers_config import TransformersConfig
from exceptions.exceptions import AlgorithmNameMismatchError
from transformers import LogitsProcessor, LogitsProcessorList
from visualize.data_for_visualization import DataForVisualization
from tqdm import tqdm
import math

import numpy as np
def compute_watermark_strength(probs, greenlist_ids, delta):
    """
    Compute watermark strength (closed-form) for each token.

    Args:
        probs: np.ndarray of shape (N, V)
            Original LLM probabilities for each position.
        greenlist_ids: list of length N
            Each element is a list of green token IDs for that position.
        delta: float
            Bias parameter.

    Returns:
        ws_values: np.ndarray of shape (N,)
            Watermark strength per token.
    """
# Detect backend
    is_torch = hasattr(probs, "device")  # crude but reliable
    factor_float = math.exp(delta) - 1.0

    if is_torch:
        import torch
        N, V = probs.shape
        ws = torch.empty(N, dtype=probs.dtype, device=probs.device)
        factor = torch.tensor(factor_float, dtype=probs.dtype, device=probs.device)

        for i in range(N):
            idx = torch.as_tensor(greenlist_ids[i], dtype=torch.long, device=probs.device)
            # p_g: mass on the green set at position i
            p_g = probs[i].index_select(0, idx).sum() if idx.numel() > 0 else probs[i].new_zeros(())
            # WS formula
            numerator = factor * torch.sqrt(torch.clamp(p_g * (1.0 - p_g), min=0.0))
            denom = 1.0 + factor * p_g
            ws[i] = numerator / torch.clamp(denom, min=torch.finfo(probs.dtype).eps)

        return ws

    else:
        import numpy as np
        probs = probs.astype(float, copy=False)
        N, V = probs.shape
        ws = np.empty(N, dtype=float)
        factor = factor_float

        eps = np.finfo(float).eps
        for i in range(N):
            idx = greenlist_ids[i]
            p_g = probs[i, idx].sum() if len(idx) > 0 else 0.0
            numerator = factor * math.sqrt(max(p_g * (1.0 - p_g), 0.0))
            denom = 1.0 + factor * p_g
            ws[i] = numerator / max(denom, eps)

        return ws


class SSGConfig(BaseConfig):
    """Config class for SSG algorithm, load config file and initialize parameters."""
    
    def initialize_parameters(self) -> None:
        """Initialize algorithm-specific parameters."""
        self.gamma = self.config_dict['gamma']
        self.delta = self.config_dict['delta']
        self.hash_key = self.config_dict['hash_key']
        self.z_threshold = self.config_dict['z_threshold']
        self.prefix_length = self.config_dict['prefix_length']
        self.debug_mode = self.config_dict['debug_mode']
        self.topk=self.config_dict['topk']
        self.group_size=self.config_dict['group_size']   # change (5): top tokens per group, one of each group green (the authors' pairs: 2)
        if self.group_size < 2:
            raise ValueError(f'group_size must be at least 2, got {self.group_size}')
        self.detection_method=self.config_dict['detection_method']
        self.detection_entropy_threshold=self.config_dict['detection_entropy_threshold']
        self.add_special_tokens = self.config_dict.get('add_special_tokens')   # change (6): how the generation tokenized the prompt (None: True)
        self.min_new_tokens = self.config_dict.get('min_new_tokens') or 0     # change (7)
        self.stop_ids = list(self.config_dict.get('stop_ids') or [])
    @property
    def algorithm_name(self) -> str:
        """Return the algorithm name."""
        return 'SSG'


class SSGUtils:
    """Utility class for SSG algorithm, contains helper functions."""

    def __init__(self, config: SSGConfig, *args, **kwargs) -> None:

        self.config = config
        self.rng = torch.Generator(device=self.config.device)
        alpha = torch.exp(torch.tensor(self.config.delta)).item()
        self.z_value = ((1 - self.config.gamma) * (alpha - 1))/(1 - self.config.gamma + (alpha * self.config.gamma))

    def _seed_rng(self, input_ids: torch.LongTensor,t1,t2) -> None:
        """Seed the random number generator with the last token in the input_ids."""
        time_result = 1
        for i in range(0, self.config.prefix_length):
            time_result *= input_ids[-1 - i].item()
        prev_token = time_result % self.config.vocab_size
        temp=self.config.hash_key * prev_token 
        # temp=temp*t1 % self.config.vocab_size
        # temp=temp*t2 % self.config.vocab_size
        temp+=(t1+t2)%self.config.vocab_size
        # print(f'temp:::{temp}')
        self.rng.manual_seed(temp)
        return
    
    def get_greenlist_ids(self, input_ids: torch.LongTensor,scores: torch.FloatTensor) -> list[int]:


        def stable_topk(scores: torch.Tensor, k: int):
            v = scores.numel()
            ids = torch.arange(v, device=scores.device, dtype=torch.float32)
            eps = (ids / (v + 1.0)) * 1e-12   # tiny, monotone by id
            scores_adj = scores.to(torch.float32)
            # scores_adj = scores.to(torch.float32) + eps
            top_vals, top_ids = torch.topk(scores_adj, k=k, largest=True, sorted=True)
            return top_vals, top_ids.to(torch.long)

        topk=self.config.topk
        # print(scores.shape)
        scores = scores.view(-1)  # [v]
        v = self.config.vocab_size
        # print(scores.shape,v)

        # total greens we want (exact-count version, like KGW)
        target_green = int(v * self.config.gamma)

        # --- top-K sort only ---
        k = min(topk, v)
        g = self.config.group_size
        # make k a multiple of the group size so the groups are full; the top tokens left over go to the tail (the authors' pairs: an odd k drops its last one)
        k -= k % g

        top_vals, top_ids = stable_topk(scores, k)  # [k]
        vocab_ids = torch.arange(v, device=scores.device, dtype=torch.long)
        tail_mask = torch.ones(v, dtype=torch.bool, device=scores.device)
        tail_mask.scatter_(0, top_ids, False)
        tail_ids = vocab_ids[tail_mask].cpu()  # ascending by construction

        green_ids = []

        # --- groupwise keyed assignment on top-K ---
        # (loop over k/g groups; K is small so loop is fine). For g = 2 this is the authors' pairwise code: the seed adds t1 + t2, the draw is 0/1 and
        # 0 => the smaller id goes green, 1 => the larger one
        for i in range(0, k, g):
            group = sorted(int(t) for t in top_ids[i:i + g].tolist())
            self._seed_rng(input_ids,sum(group),0)
            choice = int(torch.randint(0, g, (1,), device="cuda",generator=self.rng).item())
            green_ids.append(group[choice])

        # if K was odd originally, we dropped the last top token → red (do nothing)

        # --- random keyed split for tail to meet the green budget exactly ---
        greens_so_far = len(green_ids)
        remaining_green = max(0, min(target_green - greens_so_far, tail_ids.numel()))

        if remaining_green > 0:
            # keyed RNG for tail selection (use a different nonce to decorrelate from pairs)
            self._seed_rng(input_ids,0,0)
            # sample a random subset of tail ids of size `remaining_green`
            perm = torch.randperm(tail_ids.numel(),device="cuda", generator=self.rng).cpu()
            chosen_tail = tail_ids[perm[:remaining_green]].tolist()
            green_ids.extend(chosen_tail)

        if self.config.debug_mode==1:
            print(f'prev_token::: {input_ids[-1]}') 
            print(f'top_ids:::{top_ids.cpu().tolist()}')
            print(f'green_ids:::{green_ids[:20]} ')
        # assert False


        # If target_green > greens_so_far + tail_ids.numel(), we simply cap (shouldn't happen if gamma <= 1/group_size)

        return green_ids
    
    def calculate_entropy(self, model, tokenized_text) -> list[float]:

        with torch.no_grad():
            output = model(torch.unsqueeze(tokenized_text, 0), return_dict=True)
            probs = torch.softmax(output.logits, dim=-1)
            denoms = 1+(self.z_value * probs)
            renormed_probs = probs / denoms
            sum_renormed_probs = renormed_probs.sum(dim=-1)
            entropy=sum_renormed_probs[0].cpu().tolist()
            entropy.insert(0, -10000.0)
            return entropy[:-1],output.logits
    
    def _get_weight_from_entropy(self, entropy_list: list[float]) -> list:
        """Compute the weights from the entropy list."""

        # Convert the entropy list to a tensor
        entropy_tensor = torch.tensor(entropy_list)

        # Compute the minimum entropy from the elements beyond the prefix length
        min_entropy = torch.min(entropy_tensor[self.config.prefix_length:])

        # Subtract this minimum entropy from all entropy values
        adjusted_entropies = entropy_tensor - min_entropy

        # Create a list where the prefix part is filled with -1, and the rest with adjusted entropies
        if self.config.detection_method=='EWD':
            weights = [-1] * self.config.prefix_length + adjusted_entropies[self.config.prefix_length:].tolist()
        elif self.config.detection_method=='KGW':
            weights = [-1] * self.config.prefix_length + [1]*len(adjusted_entropies[self.config.prefix_length:].tolist())
        elif self.config.detection_method=='SWEET':
            weights = (
                    [-1] * self.config.prefix_length
                    + [
                        1 if e > self.config.detection_entropy_threshold else 0.01
                        for e in entropy_tensor[self.config.prefix_length:].tolist()
                    ]
                )
        return weights
    
    def _compute_z_score(self, observed_count: float, weight: list) -> float:
        """Compute the z-score for the given observed count and weight."""

        weight_tensor = torch.tensor(weight, dtype=torch.float)
        expected_count = self.config.gamma
        numer = observed_count - expected_count * torch.sum(weight_tensor)
        denom = torch.sqrt(torch.sum(torch.square(weight_tensor)) * expected_count * (1 - expected_count))
        
        z = numer / denom
        if math.isnan(z.item()):
            return -1.0
        return z.item()

    def score_sequence(self, input_ids: torch.Tensor, entropy_list,scores) -> tuple[float, list[int], list]:
        """Score the input_ids using the entropy list."""



        num_tokens_scored = len(input_ids) - self.config.prefix_length
        if num_tokens_scored < 1:
            raise ValueError(
                (
                    f"Must have at least {1} token to score after "
                )
            )

        green_token_count = 0
        green_token_flags = [-1 for _ in range(self.config.prefix_length)]
        all_greenlist_ids=[[] for _ in range(self.config.prefix_length)]
        if self.config.debug_mode:
            st=len(input_ids)-10
        else:
            st=self.config.prefix_length
        for idx in range(st, len(input_ids)):
            curr_token = input_ids[idx]

            greenlist_ids = self.get_greenlist_ids(input_ids[:idx],scores[:,idx-1,:])
            all_greenlist_ids.append(greenlist_ids)
            # inside get_greenlist_ids() at the end
            green_mask = torch.zeros(self.config.vocab_size, dtype=torch.bool, device=scores.device)
            green_idx = torch.tensor(greenlist_ids, dtype=torch.long, device=scores.device)
            green_mask[green_idx] = True


            green_token_flags.append(int(green_mask[curr_token].cpu().item()))


        # calculate weights
        weights = self._get_weight_from_entropy(entropy_list)
        # sum up weights where green_token_flags = 1 to get green_token_count
        if self.config.detection_method=='SWEET':
            green_token_count = sum([1 for i in range(len(green_token_flags)) if green_token_flags[i] == 1])
        elif self.config.detection_method=='KGW':
            green_token_count = sum([1 for i in range(len(green_token_flags)) if green_token_flags[i] == 1])       
        elif self.config.detection_method=='EWD':
            green_token_count = sum(weights[i] for i in range(len(green_token_flags)) if green_token_flags[i] == 1)

        # compute z_score
        z_score = self._compute_z_score(green_token_count, weights[self.config.prefix_length:])
        return z_score, all_greenlist_ids, weights


class SSGLogitsProcessor(LogitsProcessor):
    """Logits processor for SSG algorithm, contains logits processing functions."""

    def __init__(self, config: SSGConfig, utils: SSGUtils, *args, **kwargs) -> None:

        self.config = config
        self.utils = utils

    def _calc_greenlist_mask(self, scores: torch.FloatTensor, greenlist_token_ids: torch.LongTensor) -> torch.BoolTensor:
        """Calculate greenlist mask for the given scores and greenlist token ids."""
        green_tokens_mask = torch.zeros_like(scores)
        for b_idx in range(len(greenlist_token_ids)):
            green_tokens_mask[b_idx][greenlist_token_ids[b_idx]] = 1
        final_mask = green_tokens_mask.bool()
        return final_mask

    def _bias_greenlist_logits(self, scores: torch.Tensor, greenlist_mask: torch.Tensor, greenlist_bias: float) -> torch.Tensor:
        """Bias the scores for the greenlist tokens."""
        scores[greenlist_mask] = scores[greenlist_mask] + greenlist_bias
        return scores

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """Process logits to add watermark."""
        if input_ids.shape[-1] < self.config.prefix_length:
            return scores

        batched_greenlist_ids = [None for _ in range(input_ids.shape[0])]

        for b_idx in range(input_ids.shape[0]):
            greenlist_ids = self.utils.get_greenlist_ids(input_ids[b_idx],scores[b_idx:b_idx + 1])   # the row's logits (the original passed the whole batch, which get_greenlist_ids flattens: right only for batch 1)
            batched_greenlist_ids[b_idx] = greenlist_ids

        green_tokens_mask = self._calc_greenlist_mask(scores=scores, greenlist_token_ids=batched_greenlist_ids)

        scores = self._bias_greenlist_logits(scores=scores, greenlist_mask=green_tokens_mask, greenlist_bias=self.config.delta)
        return scores


class SSG(BaseWatermark):
    """Top-level class for SSG algorithm."""

    def __init__(self, algorithm_config: str | SSGConfig, transformers_config: TransformersConfig | None = None, *args, **kwargs) -> None:



        if isinstance(algorithm_config, str):
            self.config = SSGConfig(algorithm_config, transformers_config)
        elif isinstance(algorithm_config, SSGConfig):
            self.config = algorithm_config
        else:
            raise TypeError("algorithm_config must be either a path string or a SSGConfig instance")
        
        self.utils = SSGUtils(self.config)
        self.logits_processor = SSGLogitsProcessor(self.config, self.utils)
    
    def generate_watermarked_text(self, prompt: str, *args, **kwargs) -> str:
        """Generate watermarked text."""

        # Configure generate_with_watermark
        generate_with_watermark = partial(
            self.config.generation_model.generate,
            logits_processor=LogitsProcessorList([self.logits_processor]), 
            **self.config.gen_kwargs
        )
        
        # encode prompt
        encoded_prompt = self.config.generation_tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(self.config.device)
        # generate watermarked text
        encoded_watermarked_text = generate_with_watermark(**encoded_prompt)
        # decode
        watermarked_text = self.config.generation_tokenizer.batch_decode(encoded_watermarked_text, skip_special_tokens=True)[0]
        return watermarked_text


    def detect_watermark(self, text: str, prompt=None,return_dict: bool = True, *args, **kwargs):
        """Detect watermark in text.

        text: the generation G only. prompt: the prompt P the model read before G at generation, or None.
        With a prompt the model reads BOS + P + G (P and G tokenized separately and joined by ids) and only
        G is scored; without one it reads BOS + G and all of G is scored (as the original without a prompt).
        """

        tok = self.config.generation_tokenizer
        if prompt is None:
            encoded_text = tok(text, return_tensors="pt", add_special_tokens=True)["input_ids"][0].to(self.config.device)
            prompt_len=0
        else:
            special = True if self.config.add_special_tokens is None else bool(self.config.add_special_tokens)   # change (6)
            encoded_prompt = tok(prompt, return_tensors="pt", add_special_tokens=special)["input_ids"][0]
            encoded_gen = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
            encoded_text = torch.cat([encoded_prompt, encoded_gen]).to(self.config.device)
            prompt_len=encoded_prompt.shape[0]
        return self.detect_ids(encoded_text, prompt_len if prompt is not None else None, return_dict)

    def detect_ids(self, encoded_text: torch.LongTensor, prompt_len=None, return_dict: bool = True):
        """The detection of ``detect_watermark`` on token ids: ``encoded_text`` = P + G with ``prompt_len`` = len(P), or BOS + G with ``prompt_len`` None."""
        prompt = None if prompt_len is None else True
        prompt_len = prompt_len or 0
        encoded_text = encoded_text.to(self.config.device)
        # calculate entropy
        entropy_list,scores = self.utils.calculate_entropy(self.config.generation_model, encoded_text)
        if prompt is not None and self.config.min_new_tokens and self.config.stop_ids:   # change (7): row prompt_len-1+j predicts token j of G
            rows = slice(prompt_len - 1, prompt_len - 1 + self.config.min_new_tokens)
            scores = scores.clone()
            scores[0, rows, torch.tensor(self.config.stop_ids, device=scores.device)] = float("-inf")
        probs = torch.softmax(scores[0,prompt_len:,:].float(), dim=-1)               # [seq_len, vocab_size]
        # Max prob per token
        p_max = probs.max(dim=-1).values.cpu().numpy()
        # compute z_score
        try:
            if prompt is None:
                z_score, all_greenlist_ids, _ = self.utils.score_sequence(encoded_text, entropy_list,scores)
            else:
                z_score, all_greenlist_ids, _ = self.utils.score_sequence(encoded_text[prompt_len:], entropy_list[prompt_len:],scores[:,prompt_len:,:])
        except Exception as e:
            print(e)
            z_score=-1.0
        ws=compute_watermark_strength(probs,all_greenlist_ids,self.config.delta)
        # Determine if the z_score indicates a watermark
        is_watermarked = z_score > self.config.z_threshold


        # Return results based on the return_dict flag
        if return_dict:
            return {"is_watermarked": is_watermarked, "score": z_score,'p_max':p_max,'ws':ws.tolist(), 'greenlist_ids': all_greenlist_ids}
        else:
            return (is_watermarked, z_score)

    def get_data_for_visualization(self, text: str, *args, **kwargs):
        """Get data for visualization."""
        
        # encode text
        encoded_text = self.config.generation_tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0].to(self.config.device)

        # calculate entropy
        entropy_list = self.utils.calculate_entropy(self.config.generation_model, encoded_text)
        
        # compute z-score, highlight values, and weights
        z_score, highlight_values, weights = self.utils.score_sequence(encoded_text, entropy_list)
        
        # decode single tokens
        decoded_tokens = []
        for token_id in encoded_text:
            token = self.config.generation_tokenizer.decode(token_id.item())
            decoded_tokens.append(token)
        
        return DataForVisualization(decoded_tokens, highlight_values, weights)