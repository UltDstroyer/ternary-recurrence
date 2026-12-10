import copy
import json

import torch

from trlm.branch_text import BranchTextConfig, CausalBranchLM
from trlm.graph_diagnostics import MasteryGate, run_one, strength_for
from trlm.text_data import TextData


def test_mastery_requires_consecutive_eligible_checks():
    gate = MasteryGate(0.9)
    assert not gate.observe(1, eligible=False)
    assert not gate.observe(0.95)
    assert not gate.observe(0.4)
    assert not gate.observe(0.9)
    assert gate.observe(0.99)


def test_quantization_ramp_cannot_finish_early():
    experiment = {"precision": "ramp"}
    stage = {"ramp_steps": 10}
    assert strength_for(experiment, stage, 0) == 0.1
    assert strength_for(experiment, stage, 8) < 1
    assert strength_for(experiment, stage, 9) == 1
    assert strength_for(experiment, stage, 20) == 1


def test_precision_controls_have_identical_initialization_and_parameter_count():
    config = BranchTextConfig(vocab_size=64, width=16, heads=4, ffn_width=48)
    torch.manual_seed(19)
    a = CausalBranchLM(config)
    b = copy.deepcopy(a)
    a.set_quantization_strength(0)
    b.set_quantization_strength(1)
    for x, y in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    x = torch.randint(0, 64, (1, 12))
    assert not torch.equal(a(x).logits, b(x).logits)


def tiny_data():
    # Real graph generator with token IDs, without fitting or reading a corpus.
    data = TextData.__new__(TextData)
    tokens = ["[PAD]", "[BOS]", "[EDGE]", "[END]", "[QUERY]", "[ANSWER]"]
    tokens += [f"[HOPS_{i}]" for i in range(1, 17)]
    tokens += [f"[NODE_{i}]" for i in range(16)]
    data.ids = dict(zip(tokens, range(len(tokens))))
    data.nodes = [data.ids[f"[NODE_{i}]"] for i in range(16)]
    data.manifest = {"vocab_size": 64, "test_accessed": False}
    return data


def test_failed_mastery_prevents_harder_training_and_completed_resume_is_exact(tmp_path):
    torch.set_num_threads(1)
    experiment = {
        "name": "probe",
        "kind": "branch",
        "precision": "ternary",
        "lr": 0.001,
        "stages": [
            {
                "name": "one",
                "context": 16,
                "hops": 1,
                "max_steps": 2,
                "min_steps": 5,
                "threshold": 0.0,
            },
            {"name": "harder", "context": 32, "hops": 2, "max_steps": 1},
        ],
    }
    spec = {
        "seed": 7,
        "model": {"width": 16, "heads": 4, "ffn_width": 48, "branches": 4, "passes": 2},
        "batch_size": 2,
        "gate_examples": 4,
        "final_examples": 4,
        "check_every": 1,
        "eval_contexts": [16],
        "eval_hops": [1, 4],
        "eval_passes": [2],
    }
    data = tiny_data()
    result = run_one(experiment, spec, data, tmp_path, torch.device("cpu"), {}, resume=False)
    assert result["status"] == "stopped_at_one"
    assert [s["name"] for s in result["stages"]] == ["one"]
    assert result["counters"]["updates"] == 2
    assert result["final_strength"] == 1
    assert not any("hops4" in key for key in result["final"])
    resumed = run_one(experiment, spec, data, tmp_path, torch.device("cpu"), {}, resume=True)
    assert resumed == result
    # Warm-start loading preserves parameters and records a verifiable parent hash.
    child = {**experiment, "name": "child", "init_from": "probe"}
    child_result = run_one(child, spec, data, tmp_path, torch.device("cpu"), {}, resume=False)
    assert child_result["metadata"]["warm_start"]["parent"] == "probe"
    assert (
        run_one(child, spec, data, tmp_path, torch.device("cpu"), {}, resume=True) == child_result
    )
    assert json.loads((tmp_path / "child/result.json").read_text())["final_strength"] == 1
