"""Full fine-tuning: every weight in the decoder blocks is trained.

The token embedding stays frozen. Qwen3.5 ties it to the unembedding, which `Implant.loss` needs
frozen, and NF4 only quantizes the decoder blocks -- so every weight this method changes is one
the quantization experiment then compresses.

Compute always runs under bfloat16 autocast. By default (`full.dtype=float32`) the stored weights
and optimizer state are float32: updates at full fine-tuning learning rates (~1e-5) are often below
bfloat16's resolution and would be rounded away if the weights themselves were bfloat16.

The saved implant is a standalone checkpoint (`save_pretrained`), so evaluation loads it directly
at each precision -- `nf4` then quantizes the fine-tuned weights, like LoRA's `nf4_merged`.

Models too large for one GPU (Qwen3.5-9B) are trained under torchrun with `shard_model`: FSDP
keeps 1/world of the float32 master weights, gradients and AdamW state on each GPU and gathers
each decoder block in bfloat16 for compute (reductions in float32). The frozen embedding and
unembedding are kept whole on every GPU in bfloat16, which changes no result: they only ever feed
bfloat16 matmuls (the unembedding under autocast, the embedding through the blocks' bf16 inputs).
That checkpoint is saved in bfloat16, the precision evaluation loads it at.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.distributed.tensor import DTensor
from transformers import AutoModelForCausalLM

from .. import distributed
from ..modeling import decoder_layers
from .base import Implant


def _local(p: torch.Tensor) -> torch.Tensor:
    """This rank's shard of an FSDP parameter (the parameter itself when not sharded)."""
    return p.to_local() if isinstance(p, DTensor) else p


def shard_model(model, device: torch.device):
    """Shard a float32 model (on the CPU) over the torchrun process group and move it to `device`.

    Each decoder block is its own FSDP unit; the backbone (final norm, rotary buffers) is the root
    unit. The embedding and unembedding stay unsharded, frozen and in bfloat16: `Implant.loss`
    applies the unembedding outside the model's forward, where a sharded weight is unavailable."""
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    core = model.get_base_model() if hasattr(model, "get_base_model") else model
    embed, head = core.get_input_embeddings(), core.get_output_embeddings()
    embed.to(torch.bfloat16)
    head.to(torch.bfloat16)
    decoder_layers(model).requires_grad_(True)
    core.base_model.norm.requires_grad_(True)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in decoder_layers(model):
        fully_shard(layer, mp_policy=mp)
    fully_shard(core.base_model, mp_policy=mp, ignored_params=set(embed.parameters()))
    return model.to(device)


class FullImplant(Implant):
    method = "full"

    def __init__(self, model, tokenizer, gradient_checkpointing: bool = False):
        super().__init__(model, tokenizer)
        decoder_layers(model).requires_grad_(True)
        self.backbone.norm.requires_grad_(True)  # final norm before the unembedding
        self._amp = self.device.type == "cuda"  # bf16 compute even though the weights are fp32
        self.gradient_checkpointing = gradient_checkpointing
        self.sharded = any(isinstance(p, DTensor) for p in self.trainable_parameters())
        if gradient_checkpointing:
            self.core.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.model.parameters() if p.requires_grad]

    # Under FSDP every rank keeps (and restores) only its own shard of the best state.
    def get_state(self) -> list[torch.Tensor]:
        return [_local(p).detach().cpu().clone() for p in self.trainable_parameters()]

    def set_state(self, state: list[torch.Tensor]) -> None:
        with torch.no_grad():
            for p, saved in zip(self.trainable_parameters(), state, strict=True):
                _local(p).copy_(saved.to(_local(p).device, _local(p).dtype))

    def meta(self) -> dict:
        return {
            "method": self.method,
            "trained": "decoder blocks + final norm (embedding / unembedding frozen)",
            "dtype": "float32" if self.sharded else str(self.embed.weight.dtype).removeprefix("torch."),
            "gradient_checkpointing": self.gradient_checkpointing,
            **({"fsdp_world_size": distributed.world_size(), "saved_dtype": "bfloat16"} if self.sharded else {}),
        }

    def save(self, path: str | Path) -> None:
        if not self.sharded:
            super().save(path)
            self.core.save_pretrained(str(path))
            return
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

        # collective: every rank takes part, rank 0 receives the whole model on the CPU
        state = get_model_state_dict(self.core, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
        if distributed.is_main():
            super().save(path)
            self.core.save_pretrained(str(path), state_dict={k: v.to(torch.bfloat16) for k, v in state.items()})
        torch.distributed.barrier()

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
