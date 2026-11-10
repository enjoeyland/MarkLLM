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

# ==================================================
# exp_gumbel.py
# Description: Implementation of EXPGumbel algorithm
# ==================================================

import scipy
import torch
from math import log
from ..base import BaseWatermark, BaseConfig
from utils.utils import load_config_file
from transformers import LogitsProcessor
from utils.transformers_config import TransformersConfig
from exceptions.exceptions import AlgorithmNameMismatchError
from visualize.data_for_visualization import DataForVisualization

class EXPGumbelConfig(BaseConfig):
    """Config class for EXPGumbel algorithm, load config file and initialize parameters."""
    
    def initialize_parameters(self) -> None:
        """Initialize algorithm-specific parameters."""
        self.prefix_length = self.config_dict['prefix_length']
        self.eps = self.config_dict['eps']
        self.threshold = self.config_dict['threshold']
        self.sequence_length = self.config_dict['sequence_length']
        self.temperature = self.config_dict['temperature']
        self.hash_key = self.config_dict['hash_key']          # seeds the random numbers of a context (was ``seed``, the seed of the table)
        self.top_p = self.config_dict.get('top_p', 1.0)       # nucleus filter before the Gumbel choice (1.0 = off)
    
    @property
    def algorithm_name(self) -> str:
        """Return the algorithm name."""
        return 'EXPGumbel'


class EXPGumbelUtils:
    """Utility class for EXPGumbel algorithm, contains helper functions.

    The random numbers of a context are made when they are needed, the way ``EXP`` makes them (``EXPUtils.seed_rng``): the generator is seeded with ``hash_key`` times the product of the last ``prefix_length`` tokens
    modulo the vocabulary size, and ``vocab_size`` uniform numbers are drawn. The first version of EXPGumbel kept a table of (vocab_size * prefix_length) x vocab_size numbers (20 GB for a 50k vocabulary, 130 GB for 128k,
    490 GB for 248k), so it only ran with a small vocabulary; the numbers are different from that table's, the rule (argmax of the Gumbel-perturbed logits = EXP's argmax of u^(1/p)) is the same.
    """

    def __init__(self, config: EXPGumbelConfig, *args, **kwargs) -> None:
        """
            Initialize the EXPGumbel utility class.

            Parameters:
                config (EXPGumbelConfig): Configuration for the EXPGumbel algorithm.
        """
        self.config = config
        self.rng = torch.Generator()   # on the CPU: the same numbers on every device, so a text is detected with the numbers it was made with

    def uniform_row(self, prefix_ids) -> torch.Tensor:
        """The ``vocab_size`` uniform numbers (>= eps) of the context given by the last ``prefix_length`` ids of ``prefix_ids`` (a sequence of ints)."""
        product = 1
        for token in prefix_ids[-self.config.prefix_length:]:
            product *= int(token)
        self.rng.manual_seed(self.config.hash_key * (product % self.config.vocab_size))
        return torch.clamp(torch.rand(self.config.vocab_size, generator=self.rng, dtype=torch.float32), min=self.config.eps)

    def gumbel_rows(self, input_ids: torch.LongTensor) -> torch.Tensor:
        """Gumbel noise, one row per sequence of ``input_ids`` (batch, vocab_size), on the device of ``input_ids``."""
        last = input_ids[:, -self.config.prefix_length:].tolist()
        u = torch.stack([self.uniform_row(row) for row in last]).to(input_ids.device)   # the numbers come from the CPU generator; the logarithms are taken on the device
        return -torch.log(torch.clamp(-torch.log(u), min=self.config.eps))

    def _value_transformation(self, value):
        """Transform the value to a range between 0 and 1."""
        return value/(value + 1)


class EXPGumbelLogitsProcessor(LogitsProcessor):
    """LogitsProcessor for EXPGumbel algorithm, process logits to add watermark."""

    def __init__(self, config: EXPGumbelConfig, utils: EXPGumbelUtils, *args, **kwargs) -> None:
        """
            Initialize the EXPGumbel logits processor.

            Parameters:
                config (EXPGumbelConfig): Configuration for the KGW algorithm.
                utils (EXPGumbelUtils): Utility class for the KGW algorithm.
        """
        self.config = config
        self.utils = utils

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """Pick the token by Gumbel-max and force it: the returned scores are 0 at the chosen token and -inf elsewhere, so the sampling that follows (HF ``generate`` with ``do_sample``) takes exactly that token.
        ``temperature`` divides the logits and ``top_p`` keeps the smallest set of tokens whose probabilities add up to ``top_p`` (1.0: all) before the choice."""
        if input_ids.shape[-1] < self.config.prefix_length:
            return scores
        logits = scores[..., :self.config.vocab_size].float() / self.config.temperature
        if self.config.top_p < 1.0:
            probs = torch.softmax(logits, dim=-1)
            sorted_probs, sorted_ids = torch.sort(probs, dim=-1, descending=True)
            drop_sorted = (torch.cumsum(sorted_probs, dim=-1) - sorted_probs) >= self.config.top_p
            drop = torch.zeros_like(drop_sorted).scatter(-1, sorted_ids, drop_sorted)
            logits = logits.masked_fill(drop, float("-inf"))
        chosen = torch.argmax(logits + self.utils.gumbel_rows(input_ids), dim=-1, keepdim=True)
        forced = torch.full_like(scores, float("-inf"))
        forced.scatter_(-1, chosen, 0.0)
        return forced


class EXPGumbel(BaseWatermark):
    """Top-level class for the EXPGumbel algorithm."""

    def __init__(self, algorithm_config: str | EXPGumbelConfig, transformers_config: TransformersConfig | None = None, *args, **kwargs) -> None:
        """
            Initialize the EXPGumbel algorithm.

            Parameters:
                algorithm_config (str | EXPGumbelConfig): Path to the algorithm configuration file or EXPGumbelConfig instance.
                transformers_config (TransformersConfig): Configuration for the transformers model.
        """
        if isinstance(algorithm_config, str):
            self.config = EXPGumbelConfig(algorithm_config, transformers_config)
        elif isinstance(algorithm_config, EXPGumbelConfig):
            self.config = algorithm_config
        else:
            raise TypeError("algorithm_config must be either a path string or a EXPGumbelConfig instance")
        
        self.utils = EXPGumbelUtils(self.config)
        self.logits_processor = EXPGumbelLogitsProcessor(self.config, self.utils)
    
    def watermark_logits_argmax(self, input_ids: torch.LongTensor, logits: torch.FloatTensor) -> torch.LongTensor:
        """
        Applies watermarking to the last token's logits and returns the argmax for that token.
        Returns tensor of shape (batch,), where each element is the index of the selected token.
        """
        
        # Get the logits for the last token
        last_logits = logits[:, -1, :]  # (batch, vocab_size)
        
        # Get the argmax of the logits
        last_token = torch.argmax(last_logits, dim=-1).unsqueeze(-1)  # (batch,)
        return last_token

    def generate_watermarked_text(self, prompt: str, *args, **kwargs) -> str:
        """Generate watermarked text using the EXPGumbel algorithm."""

        # Encode prompt
        encoded_prompt = self.config.generation_tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=True).to(self.config.device)

        # Initialize
        inputs = encoded_prompt
        attn = torch.ones_like(encoded_prompt)
        past = None

        # Generate tokens
        for i in range(self.config.sequence_length):
            with torch.no_grad():
                if past:
                    output = self.config.generation_model(inputs[:,-1:], past_key_values=past, attention_mask=attn)
                    output_gumbel = self.logits_processor(input_ids=inputs, scores=output.logits)
                else:
                    output = self.config.generation_model(inputs)
                    output_gumbel = self.logits_processor(input_ids=inputs, scores=output.logits)

            # Sample token
            token = self.watermark_logits_argmax(inputs, output_gumbel)

            # Update past
            past = output.past_key_values

            # Update inputs
            inputs = torch.cat([inputs, token], dim=-1)

            # Update attention mask
            attn = torch.cat([attn, attn.new_ones((attn.shape[0], 1))], dim=-1)

        watermarked_tokens = inputs[0].detach().cpu()
        watermarked_text = self.config.generation_tokenizer.decode(watermarked_tokens, skip_special_tokens=True)

        return watermarked_text

    def detect_watermark(self, text: str, return_dict: bool = True, *args, **kwargs) -> dict:
        """Detect watermark in the text."""

        # Encode the text into tokens using the configured tokenizer
        encoded_text = self.config.generation_tokenizer.encode(text, return_tensors='pt', add_special_tokens=False)[0]

        seq_len = len(encoded_text)
        score = 0
        for i in range(self.config.prefix_length, seq_len):
            u = self.utils.uniform_row(encoded_text[:i].tolist())[encoded_text[i]]
            score += log(1 / (1 - u))
        
        p_value = scipy.stats.gamma.sf(score, seq_len - self.config.prefix_length, loc=0, scale=1)
        
        # Determine if the computed score exceeds the threshold for watermarking
        is_watermarked = bool(p_value < self.config.threshold)

        # Return results based on the `return_dict` flag
        if return_dict:
            return {"is_watermarked": is_watermarked, "score": p_value}
        else:
            return (is_watermarked, p_value)
    
    def get_data_for_visualization(self, text: str, *args, **kwargs) -> DataForVisualization:
        """Get data for visualization."""
        
        # Encode the text into tokens using the configured tokenizer
        encoded_text = self.config.generation_tokenizer.encode(text, return_tensors='pt', add_special_tokens=False)[0]

        # Initialize the list of values with None for the prefix length
        highlight_values = [None] * self.config.prefix_length

        # Calculate the value for each token beyond the prefix
        for i in range(self.config.prefix_length, len(encoded_text)):
            u = self.utils.uniform_row(encoded_text[:i].tolist())[encoded_text[i]]
            score = log(1 / (1 - u))
            highlight_values.append(self.utils._value_transformation(score))

        # Decode each token id to its corresponding token
        decoded_tokens = [self.config.generation_tokenizer.decode([token_id]) for token_id in encoded_text]

        return DataForVisualization(decoded_tokens, highlight_values)
            