"""Behavioral checks for all-position causality and fair parameter accounting."""

from dataclasses import replace

import pytest
import torch

from trlm.branch_text import (
    BoundedTernaryMatrix,
    BranchTextConfig,
    CausalBranchLM,
    MatchedDenseLM,
    parameter_count,
)


@pytest.fixture
def config():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    return BranchTextConfig(
        vocab_size=72,
        width=16,
        heads=4,
        ffn_width=48,
        branches=4,
        passes=3,
        local_window=4,
        lane_width=2,
    )


@pytest.mark.parametrize("kind", [CausalBranchLM, MatchedDenseLM])
def test_suffix_cannot_change_prefix_logits(config, kind):
    model = kind(config).eval()
    x = torch.randint(0, config.vocab_size, (2, 15))
    altered = x.clone()
    altered[:, 7:] = torch.randint(0, config.vocab_size, altered[:, 7:].shape)
    with torch.no_grad():
        original = model(x).logits
        changed = model(altered).logits
    torch.testing.assert_close(original[:, :7], changed[:, :7], rtol=0, atol=1e-6)
    assert not torch.allclose(original[:, 9:], changed[:, 9:])


def test_padding_and_other_batch_examples_cannot_change_prediction(config):
    model = CausalBranchLM(config).eval()
    prefix = torch.randint(0, config.vocab_size, (1, 9))
    padded = torch.cat([prefix, torch.randint(0, config.vocab_size, (1, 6))], dim=1)
    mask = torch.arange(15)[None] < 9
    with torch.no_grad():
        reference = model(prefix).logits
        after_padding = model(padded, mask).logits[:, :9]
        other = torch.randint(0, config.vocab_size, (1, 15))
        batched = model(torch.cat([padded, other]), torch.cat([mask, torch.ones_like(mask)])).logits
    torch.testing.assert_close(reference, after_padding, rtol=0, atol=1e-6)
    torch.testing.assert_close(reference, batched[:1, :9], rtol=0, atol=1e-6)


def test_shared_core_and_exact_dense_parameter_match(config):
    model = CausalBranchLM(config)
    baseline = MatchedDenseLM(config)
    assert parameter_count(model) == parameter_count(baseline)
    assert not hasattr(model, "additional_cores")
    more_passes = CausalBranchLM(replace(config, passes=9))
    assert parameter_count(more_passes) == parameter_count(model)


def test_three_layer_dense_control_preserves_parameter_budget_and_causality(config):
    model = MatchedDenseLM(config, layers=3).eval()
    assert parameter_count(model) == parameter_count(CausalBranchLM(config))
    assert len(model.blocks) == 3
    x = torch.randint(config.vocab_size, (2, 14))
    changed = x.clone()
    changed[:, 7:] = torch.randint(config.vocab_size, changed[:, 7:].shape)
    torch.testing.assert_close(
        model(x).logits[:, :7], model(changed).logits[:, :7], rtol=0, atol=1e-6
    )
    assert model(x, diagnostics=True).diagnostics["layers"] == 3


def test_all_branch_and_memory_paths_get_gradients(config):
    model = CausalBranchLM(config)
    x = torch.randint(0, config.vocab_size, (2, 12))
    model(x).logits.square().mean().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name
    assert (model.roles.weight.grad.abs().sum(1) > 0).all()


def test_ternary_alphabet_and_both_weight_bounds(config):
    model = CausalBranchLM(config)
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(300)
    model.project_parameters_()
    for strength in (0, 0.37, 1):
        model.set_quantization_strength(strength)
        for matrix in model.modules():
            if isinstance(matrix, BoundedTernaryMatrix):
                assert float(matrix.weight.abs().max().detach()) <= config.master_cap
                assert (
                    float(matrix.effective_weight().abs().max().detach())
                    <= config.effective_cap + 1e-7
                )
                if strength == 1:
                    symbols, scale = matrix.symbols_and_scale()
                    assert set(symbols.unique().tolist()) <= {-1, 0, 1}
                    torch.testing.assert_close(matrix.effective_weight(), symbols * scale)


def test_longer_context_and_passes_and_branch_ablation(config):
    model = CausalBranchLM(config)
    x = torch.randint(0, config.vocab_size, (1, 30))
    output = model(x, passes=5, branch_ids=[1, 3], diagnostics=True)
    assert output.logits.shape == (1, 30, config.vocab_size)
    assert 1 <= output.diagnostics["router_effective_branches"] <= 2.00001
    assert torch.isfinite(model(x, use_memory=False).logits).all()


@pytest.mark.parametrize("change", [{"width": 17}, {"branches": 0}, {"master_cap": 0.01}])
def test_invalid_config_rejected(config, change):
    with pytest.raises(ValueError):
        replace(config, **change)
