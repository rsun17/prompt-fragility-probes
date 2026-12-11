"""Drop unused measurement diagnostics without changing the sampling computation."""
from __future__ import annotations

import random
import time

import numpy as np

from ..stochastic_runner import SamplingBackend


class LabelOnlyBackend(SamplingBackend):
    """Feature responses use the original implementation, including confidence."""

    def _generate_labels(self, inputs, max_tokens):
        # Delegate to the SAME sampler. Only intercept its output-retention flag.
        # This wrapper is scoped to one serial call and restored even on failure.
        # It does not alter logits, logits processors, RNG, or stopping rules.
        original_generate = self.model.generate

        def without_logit_history(**kwargs):
            kwargs["output_logits"] = False
            return original_generate(**kwargs)

        # Preserve whether generate was originally an instance attribute.
        had_instance_attribute = "generate" in self.model.__dict__
        instance_attribute = self.model.__dict__.get("generate")
        self.model.generate = without_logit_history
        try:
            return super()._generate(inputs, max_tokens)
        finally:
            if had_instance_attribute:
                self.model.generate = instance_attribute
            else:
                del self.model.generate

    def infer(self, record, capture_features, *, max_new_tokens=None):
        if capture_features:
            return super().infer(record, True, max_new_tokens=max_new_tokens)
        limit = self.max_new_tokens if max_new_tokens is None else max_new_tokens
        if type(limit) is not int or limit < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        seed = record["sample_seed"]
        random.seed(seed)
        np.random.seed(seed % (2**32))
        self.torch.manual_seed(seed)
        if self.device == "mps":
            self.torch.mps.manual_seed(seed)
        start = time.perf_counter()
        with self.torch.inference_mode():
            inputs = self._inputs(record["prompt"])
            input_len = int(inputs["input_ids"].shape[1])
            generated, elapsed = self._timed(lambda: self._generate_labels(inputs, limit))
            ids = generated.sequences[0, input_len:].tolist()
            eos = getattr(self.model.generation_config, "eos_token_id", None)
            eos = self.tokenizer.eos_token_id if eos is None else eos
            eos_set = set(eos if isinstance(eos, (list, tuple)) else [eos])
            truncated = len(ids) >= limit and (not ids or ids[-1] not in eos_set)
            response = self._decode(ids)
            self._sync()
            overhead = max(0., time.perf_counter() - start - elapsed)
        if time.monotonic() >= self.deadline:
            raise TimeoutError("Budget-interrupted answer is not a scored model error")
        # Missing diagnostics are explicit, never fabricated confidence values.
        return {"response": response, "truncated": truncated, "input_tokens": input_len,
                "output_tokens": len(ids), "generated_token_ids": ids, "elapsed_s": elapsed,
                "observables": {}, "token_alignment": None, "features": {},
                "feature_costs": {"prompt_s": 0., "answer_s": 0., "confidence_s": 0.,
                                  "overhead_s": overhead},
                "measurement_diagnostics": "not_collected_label_only_v2"}


class ComparisonBackend(LabelOnlyBackend):
    """Counterbalanced reference/candidate calls share one loaded model, batch one."""

    def infer(self, record, capture_features, **kwargs):
        if record["engine_kind"] == "reference":
            result = SamplingBackend.infer(self, record, capture_features, **kwargs)
        elif record["engine_kind"] == "label_only_v2":
            result = super().infer(record, capture_features, **kwargs)
        else:
            raise ValueError("Unknown comparison engine")
        result.update({key: record[key] for key in
                       ("engine_kind", "pair_id", "source_record_id", "validation_repeat")})
        result["validation_only"] = True
        return result
