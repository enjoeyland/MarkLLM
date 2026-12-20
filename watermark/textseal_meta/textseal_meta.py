# ==================================================
# textseal_meta.py
# Description: Meta's TextSeal, TextSeal2 and textGrain (facebookresearch/textseal) as MarkLLM watermarks, by CALLING Meta's own code
# ==================================================
"""Three generation-time watermarks of Meta's textseal toolkit, run through HF ``generate`` with MarkLLM's interface.

Nothing of the methods is written again here: the logits processor builds Meta's generator object (``textseal.watermarking.generator.build_generator``)
and, at every step, calls its ``sample_next(logits, ngram_tokens, temperature, top_p)``, the whole rule of one position in Meta's own generation loop
(``WmGenerator.generate``); the chosen token is forced (0 at it, -inf elsewhere), so the sampling of HF ``generate`` that follows takes exactly it (as
``EXPGumbel`` does). The detection builds Meta's detector (``build_detector``) WITHOUT the model and computes the p-value the way Meta's evaluator does
(``WatermarkEvaluator._evaluate_single_watermark_test_with_entropies`` without an entropy threshold: per-token scores of the kept positions, the two
keys fused for the dual-key methods, the Gamma test); ``score`` is that p-value (smaller = more watermarked).

What differs from Meta's loop, and why it does not change the rule:
  * the logits: HF hands the processor float32 logits (the exact upcast of the model's bfloat16 logits when no processor before it changed them); they are
    cast back to the model's dtype before ``sample_next``, so TextSeal's softmax runs in the dtype it runs in Meta's loop (TextSeal2 and textGrain cast to
    float32 themselves, ``topp_law``);
  * the random numbers: ``sample_next`` draws from torch's global generator as in Meta's loop, but HF's own sampling also draws one number per step, so a
    whole text is not the same token for token as Meta's loop with the same seed (one position is: the rule is the same);
  * the detection without the model: Meta's main builds its detector with the model (TextSeal2 then runs its centred test); the model-free Gamma test is
    Meta's own test without a model.

Needs the ``textseal`` package importable (``pip install -e`` of the repository, or the repository on ``sys.path``). Only ``repeated_windows: reuse``
(Meta's default) is supported: ``skip`` and ``per_key`` keep a per-answer memory inside Meta's loop that a logits processor does not have.
"""

import dataclasses

import numpy as np
import torch
from transformers import LogitsProcessor

from exceptions.exceptions import AlgorithmNameMismatchError
from utils.transformers_config import TransformersConfig
from watermark.base import BaseConfig, BaseWatermark

# keys of the config that are not fields of Meta's WatermarkConfig
OWN_KEYS = ("algorithm_name", "hash_key", "temperature", "top_p", "threshold", "z_threshold")


class TextSealMetaFamilyConfig(BaseConfig):
    """The config of one of the three methods. ``hash_key`` is Meta's ``secret_key`` (key A; key B = key A + Meta's offset unless ``secret_key_b`` is given);
    ``temperature`` and ``top_p`` are the generation's (Meta's ``sample_next`` applies them); ``threshold`` only decides ``is_watermarked`` (p < threshold);
    every other key is a field of Meta's ``WatermarkConfig`` (a key that is not one is an error, so a misspelt setting does not pass silently)."""
    WATERMARK_TYPE = None

    def initialize_parameters(self) -> None:
        from textseal.watermarking.config import WatermarkConfig
        d = self.config_dict
        if d.get("algorithm_name", self.algorithm_name) != self.algorithm_name:
            raise AlgorithmNameMismatchError(self.algorithm_name, d["algorithm_name"])
        fields = {f.name for f in dataclasses.fields(WatermarkConfig)} - {"watermark_type", "secret_key"}
        unknown = set(d) - fields - set(OWN_KEYS)
        if unknown:
            raise KeyError(f"{self.algorithm_name}: unknown settings {sorted(unknown)} (not fields of textseal's WatermarkConfig)")
        self.hash_key = int(d["hash_key"])
        self.temperature = float(d["temperature"])
        self.top_p = float(d["top_p"])
        self.threshold = float(d.get("threshold", 1e-3))
        self.wm_args = WatermarkConfig(watermark_type=self.WATERMARK_TYPE, secret_key=self.hash_key, **{k: v for k, v in d.items() if k in fields})
        if self.wm_args.repeated_windows != "reuse":
            raise ValueError(f"{self.algorithm_name}: repeated_windows {self.wm_args.repeated_windows!r} keeps a memory per answer inside Meta's loop; only 'reuse' runs as a logits processor")

    @property
    def algorithm_name(self) -> str:
        return type(self).__name__[:-len("Config")]


class TextSealMetaConfig(TextSealMetaFamilyConfig):
    WATERMARK_TYPE = "textseal"


class TextSeal2Config(TextSealMetaFamilyConfig):
    WATERMARK_TYPE = "textseal2"


class TextGrainConfig(TextSealMetaFamilyConfig):
    WATERMARK_TYPE = "textgrain"


class TextSealMetaLogitsProcessor(LogitsProcessor):
    """Meta's ``sample_next`` at every step, its token forced."""

    def __init__(self, config: TextSealMetaFamilyConfig) -> None:
        from textseal.watermarking.generator import build_generator
        self.config = config
        self.generator = build_generator(config.generation_model, config.generation_tokenizer, config.wm_args)
        self.dtype = config.generation_model.dtype

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        ngram = self.config.wm_args.ngram
        if input_ids.shape[-1] < ngram:
            return scores
        chosen = self.generator.sample_next(scores.to(self.dtype), input_ids[:, -ngram:], self.config.temperature, self.config.top_p)
        forced = torch.full_like(scores, float("-inf"))
        forced.scatter_(-1, chosen.view(-1, 1).to(scores.device), 0.0)
        return forced


class TextSealMetaFamily(BaseWatermark):
    """One of Meta's three methods (the subclass names it). Generation needs ``transformers_config.model``; detection does not."""
    CONFIG = None

    def __init__(self, algorithm_config: str | TextSealMetaFamilyConfig, transformers_config: TransformersConfig | None = None, *args, **kwargs) -> None:
        if isinstance(algorithm_config, str):
            self.config = self.CONFIG(algorithm_config, transformers_config)
        elif isinstance(algorithm_config, self.CONFIG):
            self.config = algorithm_config
        else:
            raise TypeError(f"algorithm_config must be a path or a {self.CONFIG.__name__}")
        self.logits_processor = TextSealMetaLogitsProcessor(self.config) if self.config.generation_model is not None else None
        self._detector = None

    @property
    def detector(self):
        """Meta's detector of this method, without the model (built once)."""
        if self._detector is None:
            from textseal.watermarking.detector import build_detector
            self._detector = build_detector(self.config.generation_tokenizer, self.config.wm_args, None)
        return self._detector

    def p_value(self, text) -> tuple[float, int]:
        """``(p_value, n)`` of ``text`` (a string, or a list of token ids): Meta's evaluator without an entropy threshold, n = the scored positions."""
        from textseal.watermarking.detector import fuse_key_scores
        det, wm = self.detector, self.config.wm_args
        seen = set() if wm.scoring_method in ("v1", "v2") else None
        scores = det.get_scores_by_t([text], scoring_method=wm.scoring_method, seen_windows=seen, per_key=wm.dual_key)[0]
        scores = np.array(scores)
        if wm.dual_key:
            scores = fuse_key_scores(det, scores)
        return float(det.get_pvalue(float(np.sum(scores)), int(len(scores)), eps=1e-200)), int(len(scores))

    def detect_watermark(self, text: str, return_dict: bool = True, *args, **kwargs):
        p, n = self.p_value(text)
        if return_dict:
            return {"is_watermarked": p < self.config.threshold, "score": p, "p_value": p, "n_tokens": n}
        return (p < self.config.threshold, p)


class TextSealMeta(TextSealMetaFamily):
    CONFIG = TextSealMetaConfig


class TextSeal2(TextSealMetaFamily):
    CONFIG = TextSeal2Config


class TextGrain(TextSealMetaFamily):
    CONFIG = TextGrainConfig
