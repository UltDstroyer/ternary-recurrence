"""Training-only attention supervision; inference and learned parameters are unchanged."""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from trlm.branch_text import TextAttention


def supporting_value_position(tokens: Tensor, mask: Tensor, hops: int) -> Tensor:
    lengths = mask.long().sum(-1)
    if not bool((lengths == lengths[0]).all()):
        raise ValueError("teacher batches must have equal fact counts")
    count = int((lengths[0] - 5) // 4)
    keys, values = tokens[:, 1 : 1 + count * 4 : 4], tokens[:, 3 : 3 + count * 4 : 4]
    cursor = tokens.gather(1, (lengths - 3)[:, None]).squeeze(1)
    index = None
    for _ in range(hops):
        matches = keys == cursor[:, None]
        if not bool((matches.sum(-1) == 1).all()):
            raise ValueError("required path is missing or ambiguous")
        index = matches.long().argmax(-1)
        cursor = values.gather(1, index[:, None]).squeeze(1)
    if index is None:
        raise ValueError("hops must be positive")
    return 3 + 4 * index


class AttentionTeacher:
    """Observe Q/K activations and supervise the final pass's supporting read.

    The final (lowest position-bias) head is supervised in each branch that can
    see the supporting fact. Other heads remain unconstrained by this objective.
    Labels affect the training loss only. Hooks never modify activations, masks,
    predictions, routing, or the inference-time forward pass.
    """

    def __init__(self, model):
        self.latest = None
        self.handles = []
        for module in model.modules():
            if isinstance(module, TextAttention):

                def capture(_layer, _inputs, output, parent=module):
                    self.latest = (parent, output)

                self.handles.append(module.qkv.register_forward_hook(capture))
        if not self.handles:
            raise ValueError("no attention modules found")

    def clear(self):
        self.latest = None

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.clear()

    def loss(self, tokens: Tensor, mask: Tensor, hops: int) -> Tensor:
        if self.latest is None:
            raise ValueError("run a training forward pass before requesting teacher loss")
        attention, activations = self.latest
        batch, branches, length, triple_width = activations.shape
        heads, width = attention.config.heads, triple_width // 3
        qkv = activations.reshape(batch, branches, length, 3, heads, width // heads)
        query, key, _ = qkv.unbind(3)
        last = mask.long().sum(-1) - 1
        indices = last[:, None, None, None, None].expand(batch, branches, 1, heads, width // heads)
        query = query.gather(2, indices).squeeze(2)
        scores = torch.einsum("bkhd,bkthd->bkht", query, key) / math.sqrt(width // heads)
        positions = torch.arange(length, device=tokens.device)
        distance = last[:, None] - positions[None, :]
        allowed = mask.bool()[:, None, :] & (distance >= 0)[:, None, :]
        allowed = allowed.expand(-1, branches, -1)
        if attention.config.context_lanes and branches > 1:
            lanes = positions.div(attention.config.lane_width, rounding_mode="floor")
            lanes = lanes.remainder(attention.config.branches)
            ids = torch.arange(branches, device=tokens.device)
            allowed = allowed & (
                (distance < attention.config.local_window)[:, None, :]
                | (lanes[None, None, :] == ids[None, :, None])
                | (positions == 0)[None, None, :]
            )
        scores = scores - attention.slopes[None, None, :, None] * distance[:, None, None, :]
        scores = scores.masked_fill(~allowed[:, :, None, :], float("-inf"))
        log_probabilities = F.log_softmax(scores, -1)
        target = supporting_value_position(tokens, mask, hops)
        target = target[:, None, None, None].expand(batch, branches, heads, 1)
        correct = log_probabilities.gather(-1, target).squeeze(-1)[:, :, -1]
        visible = allowed.gather(-1, target[:, :, 0]).squeeze(-1)
        if not bool(visible.any()):
            raise ValueError("no branch can see the supporting fact")
        return -correct[visible].mean()
