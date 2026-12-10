import pytest
import torch

from trlm.attention_teacher import AttentionTeacher, supporting_value_position
from trlm.branch_text import BranchTextConfig, CausalBranchLM, MatchedDenseLM, parameter_count
from trlm.text_data import TextData


def data():
    d = TextData.__new__(TextData)
    special = ["[PAD]", "[BOS]", "[EDGE]", "[END]", "[QUERY]", "[ANSWER]"]
    special += [f"[HOPS_{i}]" for i in range(1, 17)]
    special += [f"[NODE_{i}]" for i in range(32)]
    d.ids = dict(zip(special, range(len(special))))
    d.nodes = [d.ids[f"[NODE_{i}]"] for i in range(32)]
    return d


@pytest.mark.parametrize("kind", [CausalBranchLM, MatchedDenseLM])
def test_teacher_does_not_change_predictions_or_parameter_count_and_has_gradients(kind):
    torch.set_num_threads(1)
    torch.manual_seed(19)
    config = BranchTextConfig(
        vocab_size=64, width=16, heads=4, ffn_width=48, local_window=4, lane_width=4
    )
    model = kind(config)
    x, y, mask, _ = data().graph_batch("train", 32, 2, 4, 19)
    before = model(x, mask).logits.detach()
    count = parameter_count(model)
    teacher = AttentionTeacher(model)
    after = model(x, mask).logits
    torch.testing.assert_close(before, after.detach(), rtol=0, atol=0)
    assert parameter_count(model) == count
    loss = teacher.loss(x, mask, 2)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    positions = supporting_value_position(x, mask, 2)
    torch.testing.assert_close(x.gather(1, positions[:, None]).squeeze(1), y)
    teacher.close()
    torch.testing.assert_close(before, model(x, mask).logits.detach(), rtol=0, atol=0)
