"""Causal text models for the first, differentiable branching training stage.

Branches are private activations, not separately parameterized networks. Every
branch and reasoning pass reuses one attention/FFN core. Memory has a separate
snapshot at every token position: a suffix can never enter an earlier prefix.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class BranchTextConfig:
    vocab_size: int = 2048
    width: int = 128
    heads: int = 4
    ffn_width: int = 384
    branches: int = 4
    passes: int = 3
    memory_slots: int = 8
    local_window: int = 32
    lane_width: int = 16
    context_lanes: bool = True
    master_cap: float = 1.0
    effective_cap: float = 0.125

    def __post_init__(self) -> None:
        for name in (
            "vocab_size",
            "width",
            "heads",
            "ffn_width",
            "branches",
            "passes",
            "memory_slots",
            "local_window",
            "lane_width",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")
        if not 0 < self.effective_cap <= self.master_cap:
            raise ValueError("require 0 < effective_cap <= master_cap")

    def to_dict(self) -> dict:
        return asdict(self)


def rms_norm(x: Tensor) -> Tensor:
    return x * x.square().mean(-1, keepdim=True).add(1e-6).rsqrt()


class BoundedTernaryMatrix(nn.Module):
    """Float masters for optimization, row-scaled {-1,0,+1} at full strength.

    No full precision learned scale is hidden in the quantized parameter count.
    Scales are derived from each row. Both the float warmup and projected weights
    respect effective_cap; project_parameters_ enforces the master bound.
    """

    def __init__(self, rows: int, cols: int, config: BranchTextConfig, *, std=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(rows, cols))
        nn.init.normal_(self.weight, std=std if std is not None else 0.5 / math.sqrt(cols))
        self.master_cap = config.master_cap
        self.effective_cap = config.effective_cap
        self.strength = 1.0

    def symbols_and_scale(self) -> tuple[Tensor, Tensor]:
        w = self.weight.clamp(-self.master_cap, self.master_cap)
        scale = w.abs().mean(-1, keepdim=True).clamp(1e-6, self.effective_cap)
        return (w / scale).round().clamp(-1, 1), scale

    def effective_weight(self) -> Tensor:
        symbols, scale = self.symbols_and_scale()
        float_weight = self.weight.clamp(-self.effective_cap, self.effective_cap)
        target = torch.lerp(float_weight, symbols * scale, self.strength)
        return self.weight + (target - self.weight).detach()

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.effective_weight())


def _linear(rows: int, cols: int, config: BranchTextConfig, ternary: bool) -> nn.Module:
    if ternary:
        return BoundedTernaryMatrix(rows, cols, config)
    layer = nn.Linear(cols, rows, bias=False)
    nn.init.normal_(layer.weight, std=0.5 / math.sqrt(cols))
    return layer


class TextAttention(nn.Module):
    def __init__(self, config: BranchTextConfig, *, ternary: bool):
        super().__init__()
        self.config = config
        self.qkv = _linear(3 * config.width, config.width, config, ternary)
        self.out = _linear(config.width, config.width, config, ternary)
        # Fixed relative-position bias supports lengths beyond training context.
        self.register_buffer(
            "slopes",
            2.0 ** (-8 * torch.arange(1, config.heads + 1) / config.heads),
            persistent=False,
        )

    def forward(
        self, hidden: Tensor, attention_mask: Tensor, branch_ids: list[int], *, use_lanes: bool
    ) -> Tensor:
        batch, count, length, width = hidden.shape
        heads, head_width = self.config.heads, width // self.config.heads
        qkv = self.qkv(hidden).reshape(batch * count, length, 3, heads, head_width)
        q, k, v = (z.transpose(1, 2) for z in qkv.unbind(2))
        positions = torch.arange(length, device=hidden.device)
        distance = positions[:, None] - positions[None, :]
        allowed = (distance >= 0)[None].expand(count, -1, -1)
        if use_lanes and self.config.branches > 1:
            lanes = positions.div(self.config.lane_width, rounding_mode="floor")
            lanes = lanes.remainder(self.config.branches)
            ids = torch.tensor(branch_ids, device=hidden.device)
            lane_keys = lanes[None, None, :] == ids[:, None, None]
            local = (distance < self.config.local_window)[None]
            allowed = allowed & (local | lane_keys | (positions == 0)[None, None, :])
        allowed = allowed[None] & attention_mask[:, None, None, :].bool()
        allowed = allowed.reshape(batch * count, 1, length, length)
        bias = -self.slopes[None, :, None, None] * distance.clamp_min(0)[None, None]
        bias = bias.expand(batch * count, -1, -1, -1).masked_fill(~allowed, float("-inf"))
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        attended = attended.transpose(1, 2).reshape(batch, count, length, width)
        return self.out(attended)


class SharedTextCore(nn.Module):
    def __init__(self, config: BranchTextConfig):
        super().__init__()
        self.attention = TextAttention(config, ternary=True)
        self.up = BoundedTernaryMatrix(2 * config.ffn_width, config.width, config)
        self.down = BoundedTernaryMatrix(config.width, config.ffn_width, config)

    def forward(
        self, hidden: Tensor, memory_context: Tensor, attention_mask: Tensor, branch_ids: list[int]
    ) -> Tensor:
        hidden = hidden + 0.5 * memory_context
        hidden = hidden + 0.5 * self.attention(
            rms_norm(hidden),
            attention_mask,
            branch_ids,
            use_lanes=self.attention.config.context_lanes,
        )
        gate, value = self.up(rms_norm(hidden)).chunk(2, -1)
        return hidden + 0.5 * self.down(F.silu(gate) * value)


@dataclass
class TextOutput:
    logits: Tensor
    diagnostics: dict[str, float]


class CausalBranchLM(nn.Module):
    def __init__(self, config: BranchTextConfig):
        super().__init__()
        self.config = config
        self.embedding = BoundedTernaryMatrix(config.vocab_size, config.width, config, std=0.03)
        self.roles = BoundedTernaryMatrix(config.branches, config.width, config, std=0.05)
        self.core = SharedTextCore(config)
        self.read_query = BoundedTernaryMatrix(config.width, config.width, config)
        self.read_out = BoundedTernaryMatrix(config.width, config.width, config)
        self.write_value = BoundedTernaryMatrix(config.width, config.width, config)
        self.write_gate = BoundedTernaryMatrix(1, config.width, config)
        self.router = BoundedTernaryMatrix(1, config.width, config)

    def set_quantization_strength(self, strength: float) -> None:
        if not 0 <= strength <= 1:
            raise ValueError("strength must be in [0,1]")
        for module in self.modules():
            if isinstance(module, BoundedTernaryMatrix):
                module.strength = strength

    @torch.no_grad()
    def project_parameters_(self) -> None:
        for module in self.modules():
            if isinstance(module, BoundedTernaryMatrix):
                module.weight.clamp_(-module.master_cap, module.master_cap)

    @torch.no_grad()
    def weight_stats(self) -> dict[str, float]:
        matrices = [m for m in self.modules() if isinstance(m, BoundedTernaryMatrix)]
        return {
            "master_abs_max": max(float(m.weight.abs().max()) for m in matrices),
            "effective_abs_max": max(float(m.effective_weight().abs().max()) for m in matrices),
            "ternary_zero_fraction": sum(
                int((m.symbols_and_scale()[0] == 0).sum()) for m in matrices
            )
            / sum(m.weight.numel() for m in matrices),
            "quantization_strength": matrices[0].strength,
        }

    def forward(
        self,
        tokens: Tensor,
        attention_mask: Tensor | None = None,
        *,
        passes: int | None = None,
        branch_ids: list[int] | None = None,
        use_memory: bool = True,
        diagnostics: bool = False,
    ) -> TextOutput:
        if tokens.ndim != 2 or tokens.shape[1] < 1:
            raise ValueError("tokens must have shape [batch, nonempty sequence]")
        mask = (
            torch.ones_like(tokens, dtype=torch.bool) if attention_mask is None else attention_mask
        )
        if mask.shape != tokens.shape or not bool(mask[:, 0].all()):
            raise ValueError(
                "mask must match tokens and each example must start with a valid token"
            )
        ids = list(range(self.config.branches)) if branch_ids is None else branch_ids
        if not ids or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= self.config.branches:
            raise ValueError("branch_ids must be distinct valid branch indices")
        steps = self.config.passes if passes is None else passes
        if steps < 1:
            raise ValueError("passes must be positive")
        emb = F.embedding(tokens, self.embedding.effective_weight())
        roles = self.roles.effective_weight()[ids]
        hidden = rms_norm(emb[:, None] + roles[None, :, None])
        memory: list[Tensor] = []
        for _ in range(steps):
            context = torch.zeros_like(hidden)
            if memory and use_memory:
                # Read-only pre-pass snapshot; every branch reads before any writes.
                snapshot = torch.stack(memory, dim=2)  # [batch, position, slot, width]
                query = self.read_query(rms_norm(hidden))
                scores = torch.einsum("bktd,btsd->bkts", query, rms_norm(snapshot))
                weights = F.softmax(scores / math.sqrt(self.config.width), -1)
                context = self.read_out(torch.einsum("bkts,btsd->bktd", weights, snapshot))
            hidden = self.core(hidden, context, mask, ids)
            route = F.softmax(self.router(rms_norm(hidden)).squeeze(-1), dim=1)
            combined = (hidden * route[..., None]).sum(1)
            if use_memory:
                write = self.write_value(rms_norm(combined))
                write = write * torch.sigmoid(self.write_gate(rms_norm(combined)))
                memory = (memory + [write])[-self.config.memory_slots :]
        logits = F.linear(rms_norm(combined), self.embedding.effective_weight())
        stats = {}
        if diagnostics:
            with torch.no_grad():
                valid = mask.bool()
                entropy = -(route * route.clamp_min(1e-9).log()).sum(1)
                stats["router_entropy"] = float(entropy[valid].mean())
                stats["router_effective_branches"] = float(entropy[valid].exp().mean())
                for index, branch in enumerate(ids):
                    stats[f"branch_{branch}_weight"] = float(route[:, index][valid].mean())
                if len(ids) > 1:
                    states = F.normalize(hidden, dim=-1)
                    cosine = torch.einsum("bktd,bjtd->btkj", states, states)
                    pairs = ~torch.eye(len(ids), device=tokens.device, dtype=torch.bool)
                    stats["branch_cosine"] = float(cosine[valid][:, pairs].mean())
                stats["passes"] = steps
        return TextOutput(logits, stats)


class DenseBlock(nn.Module):
    def __init__(self, config: BranchTextConfig, ffn_width: int):
        super().__init__()
        self.attention = TextAttention(config, ternary=False)
        self.up = _linear(ffn_width, config.width, config, False)
        self.down = _linear(config.width, ffn_width, config, False)

    def forward(self, hidden: Tensor, mask: Tensor) -> Tensor:
        hidden = hidden + 0.5 * self.attention(rms_norm(hidden), mask, [0], use_lanes=False)
        return hidden + 0.5 * self.down(F.gelu(self.up(rms_norm(hidden))))


class MatchedDenseLM(nn.Module):
    """Independent full precision Transformer blocks, exactly count matched.

    All parameters take part in the forward pass; no padding parameters are used.
    This matches learned parameter count, not training FLOPs or deployment bits.
    """

    def __init__(self, config: BranchTextConfig, *, layers: int = 2):
        super().__init__()
        self.config = config
        numerator = 3 * config.ffn_width + (7 - 4 * layers) * config.width + config.branches + 2
        if numerator % 2 or layers < 1:
            raise ValueError("choose dimensions permitting an exact dense parameter match")
        total_ffn = numerator // 2
        if total_ffn < layers:
            raise ValueError("parameter budget too small for requested dense depth")
        base, remainder = divmod(total_ffn, layers)
        self.ffn_widths = tuple(base + int(i >= layers - remainder) for i in range(layers))
        self.embedding = nn.Embedding(config.vocab_size, config.width)
        nn.init.normal_(self.embedding.weight, std=0.03)
        self.blocks = nn.ModuleList(DenseBlock(config, f) for f in self.ffn_widths)

    def forward(
        self, tokens: Tensor, attention_mask: Tensor | None = None, *, diagnostics: bool = False
    ) -> TextOutput:
        mask = (
            torch.ones_like(tokens, dtype=torch.bool) if attention_mask is None else attention_mask
        )
        if tokens.ndim != 2 or mask.shape != tokens.shape or not bool(mask[:, 0].all()):
            raise ValueError("expected tokens/mask [batch, length] with a valid first token")
        hidden = rms_norm(self.embedding(tokens))[:, None]
        for block in self.blocks:
            hidden = block(hidden, mask)
        logits = F.linear(rms_norm(hidden[:, 0]), self.embedding.weight)
        return TextOutput(logits, {"layers": len(self.blocks)} if diagnostics else {})


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
