import copy
import json

import pytest
import torch

import trlm.graph_diagnostics as diagnostics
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


@pytest.mark.parametrize("boundary", ["step", "failed_gate"])
def test_interrupted_resume_matches_uninterrupted_training(tmp_path, monkeypatch, boundary):
    torch.set_num_threads(1)
    experiment = {
        "name": "exact",
        "kind": "branch",
        "precision": "float",
        "lr": 0.001,
        "stages": [
            {"name": "one", "context": 16, "hops": 1, "max_steps": 4, "min_steps": 10},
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
        "eval_hops": [1],
        "eval_passes": [2],
    }
    data = tiny_data()
    reference = run_one(
        experiment, spec, data, tmp_path / "full", torch.device("cpu"), {}, resume=False
    )
    original = diagnostics.checkpoint
    fired = False

    def interrupt(path, *args, **kwargs):
        nonlocal fired
        original(path, *args, **kwargs)
        stage_index, completed = args[4], args[5]
        eligible = (
            (stage_index == 0 and completed == 2)
            if boundary == "step"
            else (stage_index == 1 and completed == 0)
        )
        if path.name == "last.pt" and eligible and not fired:
            fired = True
            raise InterruptedError("simulated interruption after a durable checkpoint")

    monkeypatch.setattr(diagnostics, "checkpoint", interrupt)
    with pytest.raises(InterruptedError):
        run_one(experiment, spec, data, tmp_path / "resumed", torch.device("cpu"), {}, resume=False)
    recovered = run_one(
        experiment, spec, data, tmp_path / "resumed", torch.device("cpu"), {}, resume=True
    )
    assert recovered["counters"] == reference["counters"]
    assert recovered["stages"] == reference["stages"]
    assert recovered["final"] == reference["final"]
    a = torch.load(tmp_path / "full/exact/last.pt", weights_only=False)
    b = torch.load(tmp_path / "resumed/exact/last.pt", weights_only=False)
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)


def test_commit_moves_do_not_change_resume_identity_but_changed_source_does():
    a = {"source": {"base_commit": "old", "files": {"model.py": "same"}}, "parameters": 3}
    b = {"source": {"base_commit": "new", "files": {"model.py": "same"}}, "parameters": 3}
    assert diagnostics.resume_identity(a) == diagnostics.resume_identity(b)
    b["source"]["files"]["model.py"] = "changed"
    assert diagnostics.resume_identity(a) != diagnostics.resume_identity(b)


def test_single_fact_copy_curriculum_has_a_valid_answer():
    data = tiny_data()
    x, y, mask, _ = data.graph_batch("train", 9, 1, 4, 19)
    assert bool(mask.all())
    assert torch.equal(x[:, 3], y)
    assert torch.equal(x[:, 1], x[:, 6])
    with pytest.raises(ValueError, match="too short"):
        data.graph_batch("train", 9, 2, 4, 19)


def test_one_fact_validation_sets_are_unique_and_disjoint():
    data = tiny_data()
    a = diagnostics.graph_examples(data, "valid", 9, 1, 6, 19)
    b = diagnostics.graph_examples(data, "valid", 9, 1, 6, 23, exclude=a[3])
    assert len(set(a[3])) == len(set(b[3])) == 6
    assert not set(a[3]) & set(b[3])
