"""Full fine-tuning: every weight in the decoder blocks is trained.

The token embedding stays frozen. Qwen3.5 ties it to the unembedding, which `Implant.loss` needs
frozen, and NF4 only quantizes the decoder blocks -- so every weight this method changes is one
the quantization experiment then compresses.

Compute always runs under bfloat16 autocast. By default (`full.dtype=float32`) the stored weights
and optimizer state are float32: updates at full fine-tuning learning rates (~1e-5) are often below
bfloat16's resolution and would be rounded away if the weights themselves were bfloat16.

The saved implant is a standalone checkpoint (`save_pretrained`), so evaluation loads it directly
at each precision -- `nf4` then quantizes the fine-tuned weights, like LoRA's `nf4_merged`.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForCausalLM

from ..modeling import decoder_layers
from .base import Implant


class FullImplant(Implant):
    method = "full"

    def __init__(self, model, tokenizer, gradient_checkpointing: bool = False):
        super().__init__(model, tokenizer)
        decoder_layers(model).requires_grad_(True)
        self.backbone.norm.requires_grad_(True)  # final norm before the unembedding
        self._amp = self.device.type == "cuda"  # bf16 compute even though the weights are fp32
        self.gradient_checkpointing = gradient_checkpointing
        if gradient_checkpointing:
            self.core.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.model.parameters() if p.requires_grad]

    def meta(self) -> dict:
        return {
            "method": self.method,
            "trained": "decoder blocks + final norm (embedding / tied unembedding frozen)",
            "dtype": str(self.embed.weight.dtype).removeprefix("torch."),
            "gradient_checkpointing": self.gradient_checkpointing,
        }

    def save(self, path: str | Path) -> None:
        super().save(path)
        self.core.save_pretrained(str(path))

    @classmethod
    def load(cls, path: str | Path, model, tokenizer) -> "FullImplant":
        """Copy a saved checkpoint's weights into `model` (an unquantized model of the same
        architecture). Evaluation instead loads the checkpoint directly with `load_model`."""
        source = AutoModelForCausalLM.from_pretrained(str(path), dtype=model.dtype)
        model.load_state_dict(source.state_dict())
        del source
        with torch.no_grad():
            model.requires_grad_(False)
        return cls(model, tokenizer)
