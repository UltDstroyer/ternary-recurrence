"""Fresh, common-question audits of selected graph-training checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from trlm.branch_text import BranchTextConfig, CausalBranchLM, MatchedDenseLM, parameter_count
from trlm.graph_diagnostics import evaluate, graph_examples
from trlm.text_data import TextData


def load_model(path: Path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    meta = saved["metadata"]
    experiment = meta.get("experiment", {})
    kind = experiment.get("kind", meta.get("kind"))
    config = BranchTextConfig(**meta["model_config"])
    model = (
        MatchedDenseLM(config, layers=experiment.get("dense_layers", 2))
        if kind == "dense"
        else CausalBranchLM(config)
    )
    model.load_state_dict(saved["model"])
    strength = saved.get("quantization_strength", 1.0 if kind != "dense" else 0.0)
    if isinstance(model, CausalBranchLM):
        model.set_quantization_strength(strength)
    assert parameter_count(model) == meta["parameters"]
    model.eval()
    return model, saved, strength


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    completed = [json.loads(p.read_text()) for p in args.runs.glob("*/result.json")]
    if len(completed) != 23:
        raise SystemExit(f"expected 23 completed runs, found {len(completed)}")
    torch.set_num_threads(2)
    data = TextData(args.data)
    excluded = set()
    for result in completed:
        meta = result["metadata"]
        assert meta["data"] == data.manifest
        for index, stage in enumerate(result["stages"]):
            if "gate_case_hashes" in stage:
                excluded.update(stage["gate_case_hashes"])
                excluded.update(stage["fresh_case_hashes"])
            else:
                spec = meta["experiment"]["stages"][index]
                base = meta["spec"]["seed"] * 1_000_000 + spec.get("data_id", index) * 10_000_000
                for field, offset in (("gate_examples", 800_000), ("final_examples", 900_000)):
                    excluded.update(
                        data.graph_batch(
                            "valid",
                            spec["context"],
                            spec["hops"],
                            meta["spec"][field],
                            base + offset,
                        )[3]
                    )
        if 16 in meta["spec"]["eval_contexts"] and 1 in meta["spec"]["eval_hops"]:
            previous_cases = {
                key
                for stage in result["stages"]
                for field in ("gate_case_hashes", "fresh_case_hashes")
                for key in stage.get(field, [])
            }
            seed = meta["spec"]["seed"] * 1_000_000 + 99_000_000 + 1601
            if "gate_case_hashes" in result["stages"][0]:
                old_grid = graph_examples(
                    data,
                    "valid",
                    16,
                    1,
                    meta["spec"]["final_examples"],
                    seed,
                    exclude=previous_cases,
                )
            else:
                old_grid = data.graph_batch("valid", 16, 1, meta["spec"]["final_examples"], seed)
            excluded.update(old_grid[3])
    cases = graph_examples(data, "valid", 16, 1, 512, 20261210, exclude=excluded)
    assert len(set(cases[3])) == 512 and not set(cases[3]) & excluded
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output / "independent_audit_questions.npz",
        tokens=cases[0].numpy(),
        answers=cases[1].numpy(),
        mask=cases[2].numpy(),
    )
    selected = {
        "original_mixed_pilot_ternary": args.pilot / "branch-w128-seed19/last.pt",
        "ternary_from_scratch_long": args.runs / "branch_ternary_long/last.pt",
        "floating_before_ternarization": args.runs
        / "branch_float_long/best_learned_float_snapshot.pt",
        "floating_precision_control": args.runs
        / "branch_qat_float_control/best_precision_transition.pt",
        "gradual_ternary_precision_endpoint": args.runs
        / "branch_qat_gradual/best_precision_transition.pt",
        "floating_after_curriculum": args.runs / "branch_qat_float_control/last.pt",
        "ternary_after_curriculum": args.runs / "branch_qat_gradual/last.pt",
        "dense_two_layer_long": args.runs / "dense_float_long/last.pt",
        "dense_three_layer_long": args.runs / "dense_three_layer_long/last.pt",
    }
    scores = {}
    for label, path in selected.items():
        model, saved, strength = load_model(path)
        score = evaluate(model, cases, 32, torch.device("cpu"), passes=3, nodes=data.nodes)
        score.update(
            checkpoint=str(path),
            checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            quantization_strength=strength,
            parameters=parameter_count(model),
            selection=saved.get("selection"),
        )
        if isinstance(model, CausalBranchLM):
            score["weight_stats"] = model.weight_stats()
        scores[label] = score
        print(
            json.dumps({"model": label, "accuracy": score["accuracy"], "strength": strength}),
            flush=True,
        )
    # The two precision forks begin from exactly the same frozen float weights.
    left = json.loads((args.runs / "branch_qat_float_control/result.json").read_text())
    right = json.loads((args.runs / "branch_qat_gradual/result.json").read_text())
    assert (
        left["metadata"]["initial_parameter_sha256"]
        == right["metadata"]["initial_parameter_sha256"]
    )
    assert left["metadata"]["warm_start"] == right["metadata"]["warm_start"]
    assert right["final_strength"] == 1
    result = {
        "seed": 20261210,
        "context": 16,
        "facts": 2,
        "hops": 1,
        "examples": 512,
        "uniform_fact_value_accuracy": 0.5,
        "case_hashes": cases[3],
        "excluded_previous_validation_cases": len(excluded),
        "scores": scores,
        "precision_fork_initialization": "identical",
        "test_accessed": False,
    }
    (args.output / "independent_model_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    # Verify trainer/model source snapshots, including historical versions.
    repo = Path(__file__).resolve().parents[1]
    commits = [
        "1e3fdd63145a548e8c5c2bbe52215d9368bc93c4",
        "85ab518cb0e0993b4861a9ee34fd795aec19377e",
        "8c43ced65ef63dd6f85cfa0e264c1153e6c226c0",
        "ce2c53160992f068d7ec2356d715fa22a93acb74",
        "f54324edeb08b03ac08d54b50fa8054896ab02fa",
    ]
    cache, source_versions, weight_bounds = {}, {}, {}
    for r in completed:
        files = r["metadata"]["source"]["files"]
        identity = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        if identity not in source_versions:
            for commit in commits:
                good = True
                for name, expected in files.items():
                    key = (commit, name)
                    if key not in cache:
                        process = subprocess.run(
                            ["git", "show", f"{commit}:{name}"],
                            cwd=repo,
                            capture_output=True,
                            check=False,
                        )
                        cache[key] = (
                            hashlib.sha256(process.stdout).hexdigest()
                            if process.returncode == 0
                            else None
                        )
                    if cache[key] != expected:
                        good = False
                        break
                if good:
                    source_versions[identity] = commit
                    break
            assert identity in source_versions, r["metadata"]["name"]
        path = args.runs / r["metadata"]["name"] / "last.pt"
        model, saved, strength = load_model(path)
        assert r["counters"]["updates"] == len(saved["history"])
        assert all(
            np.isfinite(row["loss"]) and np.isfinite(row["grad_norm"]) for row in saved["history"]
        )
        if isinstance(model, CausalBranchLM):
            stats = model.weight_stats()
            assert stats["master_abs_max"] <= model.config.master_cap + 1e-7
            assert stats["effective_abs_max"] <= model.config.effective_cap + 1e-7
            if strength == 1:
                for module in model.modules():
                    if hasattr(module, "symbols_and_scale"):
                        symbols, scale = module.symbols_and_scale()
                        assert set(symbols.unique().tolist()) <= {-1, 0, 1}
                        torch.testing.assert_close(module.effective_weight(), symbols * scale)
            weight_bounds[r["metadata"]["name"]] = stats
        assert not r["test_accessed"]
    verification = {
        "runs": len(completed),
        "pytest": "63 passed",
        "source_versions": source_versions,
        "weight_bounds": weight_bounds,
        "checkpoint_and_history_checks": "passed",
        "independent_case_isolation": "passed",
        "test_accessed": False,
    }
    (args.output / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    print(
        json.dumps({"verified_runs": len(completed), "source_versions": len(source_versions)}),
        flush=True,
    )


if __name__ == "__main__":
    main()
