"""Mastery-gated graph training with paired precision and depth controls.

These are symbolic text QA diagnostics, not general language-model pretraining.
The existing tokenizer, graphs, complete-vocabulary loss, and model cores are
unchanged. Floating branch controls retain exactly the same weight bounds.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from trlm.attention_teacher import AttentionTeacher
from trlm.branch_text import BranchTextConfig, CausalBranchLM, MatchedDenseLM, parameter_count
from trlm.branch_train import atomic_json, build_model, source_manifest
from trlm.text_data import TextData


@dataclass
class MasteryGate:
    threshold: float
    consecutive: int = 2
    streak: int = 0

    def observe(self, accuracy: float, *, eligible: bool = True) -> bool:
        self.streak = self.streak + 1 if eligible and accuracy >= self.threshold else 0
        return self.streak >= self.consecutive


def set_strength(model: nn.Module, strength: float) -> None:
    if isinstance(model, CausalBranchLM):
        model.set_quantization_strength(strength)


def strength_for(experiment: dict, stage: dict, step: int) -> float:
    mode = stage.get("precision", experiment["precision"])
    if mode == "float":
        return 0.0
    if mode == "ternary":
        return 1.0
    if mode == "ramp":
        return min(1.0, (step + 1) / stage["ramp_steps"])
    raise ValueError(f"unknown precision: {mode}")


def take(batch: tuple, indices: Tensor) -> tuple:
    return tuple(
        item[indices] if isinstance(item, Tensor) else [item[i] for i in indices.tolist()]
        for item in batch
    )


def graph_examples(data, split, context, hops, count, seed, *, exclude=()) -> tuple:
    """Unique held-out cases; the small one-fact universe needs explicit exclusion."""
    seen = set(exclude)
    rows, labels, masks, hashes = [], [], [], []
    for attempt in range(1000):
        x, y, mask, candidates = data.graph_batch(
            split, context, hops, max(count, 16), seed + attempt
        )
        for index, key in enumerate(candidates):
            if key in seen:
                continue
            seen.add(key)
            rows.append(x[index : index + 1])
            labels.append(y[index : index + 1])
            masks.append(mask[index : index + 1])
            hashes.append(key)
            if len(hashes) == count:
                return torch.cat(rows), torch.cat(labels), torch.cat(masks), hashes
    raise ValueError("not enough unique graph cases for the requested held-out sets")


def forward_logits(model, x, mask, passes: int | None = None, *, diagnostics=False):
    kwargs = {"diagnostics": diagnostics}
    if isinstance(model, CausalBranchLM) and passes is not None:
        kwargs["passes"] = passes
    output = model(x, mask, **kwargs)
    positions = mask.long().sum(-1) - 1
    return output.logits[torch.arange(len(x), device=x.device), positions], output.diagnostics


@torch.no_grad()
def evaluate(model, batch: tuple, batch_size: int, device, *, passes=None, nodes=None) -> dict:
    model.eval()
    correct, count, total_loss = 0, 0, 0.0
    predictions, stats = [], {}
    x_all, y_all, mask_all, hashes = batch
    for offset in range(0, len(x_all), batch_size):
        x = x_all[offset : offset + batch_size].to(device)
        y = y_all[offset : offset + batch_size].to(device)
        mask = mask_all[offset : offset + batch_size].to(device)
        logits, diagnostic = forward_logits(model, x, mask, passes, diagnostics=offset == 0)
        total_loss += float(F.cross_entropy(logits, y, reduction="sum"))
        predicted = logits.argmax(-1)
        correct += int((predicted == y).sum())
        count += len(x)
        predictions += predicted.cpu().tolist()
        stats.update(diagnostic)
    _, frequencies = torch.tensor(predictions).unique(return_counts=True)
    facts = int((mask_all[0].sum() - 5) // 4)
    result = {
        "accuracy": correct / count,
        "correct": correct,
        "examples": count,
        "nll": total_loss / count,
        "largest_prediction_fraction": float(frequencies.max()) / count,
        "uniform_fact_value_accuracy": 1 / facts,
        "sample_hash": hashlib.sha256("".join(hashes).encode()).hexdigest(),
        "diagnostics": stats,
    }
    if nodes is not None:
        result["uniform_node_accuracy"] = 1 / len(nodes)
    return result


def checkpoint(
    path: Path,
    model,
    optimizer,
    metadata,
    history,
    stage_index,
    step,
    gate_streak,
    elapsed,
    stage_results,
    counters,
    strength,
    selection=None,
):
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "metadata": metadata,
            "history": history,
            "stage_index": stage_index,
            "stage_step": step,
            "gate_streak": gate_streak,
            "elapsed_seconds": elapsed,
            "stage_results": stage_results,
            "counters": counters,
            "quantization_strength": strength,
            "selection": selection,
        },
        temporary,
    )
    temporary.replace(path)


def resume_identity(metadata: dict) -> dict:
    identity = copy.deepcopy(metadata)
    # Identical source bytes remain resumable after a commit or branch move.
    identity.get("source", {}).pop("base_commit", None)
    return identity


def run_one(
    experiment: dict,
    spec: dict,
    data: TextData,
    output: Path,
    device,
    source: dict,
    *,
    resume: bool,
) -> dict:
    name = experiment["name"]
    directory = output / name
    directory.mkdir(parents=True, exist_ok=True)
    config = BranchTextConfig(vocab_size=data.manifest["vocab_size"], **spec["model"])
    seed = spec["seed"]
    torch.manual_seed(seed)
    model = (
        MatchedDenseLM(config, layers=experiment.get("dense_layers", 2))
        if experiment["kind"] == "dense"
        else build_model(experiment["kind"], config)
    ).to(device)
    parent_path = None
    if experiment.get("init_from"):
        parent_file = (
            f"best_{experiment['init_stage']}.pt" if experiment.get("init_stage") else "last.pt"
        )
        parent_path = output / experiment["init_from"] / parent_file
        parent = torch.load(parent_path, map_location=device, weights_only=False)
        if parent["metadata"]["model_config"] != model.config.to_dict():
            raise ValueError("warm start shape/config mismatch")
        model.load_state_dict(parent["model"])
    initial_hash = hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())
    ).hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=experiment["lr"], weight_decay=0.01)
    metadata = {
        "name": name,
        "experiment": experiment,
        "model_config": model.config.to_dict(),
        "parameters": parameter_count(model),
        "spec": spec,
        "data": data.manifest,
        "source": source,
        "initial_parameter_sha256": initial_hash,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "device": str(device),
    }
    if parent_path is not None:
        metadata["warm_start"] = {
            "parent": experiment["init_from"],
            "stage": experiment.get("init_stage"),
            "checkpoint_sha256": hashlib.sha256(parent_path.read_bytes()).hexdigest(),
        }
    state_path, result_path = directory / "last.pt", directory / "result.json"
    if result_path.exists():
        previous = json.loads(result_path.read_text())
        if not resume or resume_identity(previous["metadata"]) != resume_identity(metadata):
            raise ValueError(f"completed run mismatch or missing --resume: {name}")
        return previous
    history, stage_results = [], []
    start_stage, start_step, start_streak, elapsed_before = 0, 0, 0, 0.0
    final_strength = 0.0
    counters = {"updates": 0, "qa_answers": 0, "input_tokens": 0, "core_token_applications": 0}
    if state_path.exists():
        if not resume:
            raise FileExistsError(f"existing checkpoint {state_path}; use --resume")
        saved = torch.load(state_path, map_location=device, weights_only=False)
        if resume_identity(saved["metadata"]) != resume_identity(metadata):
            raise ValueError(f"resume metadata mismatch: {name}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history, stage_results = saved["history"], saved["stage_results"]
        start_stage, start_step = saved["stage_index"], saved["stage_step"]
        start_streak, elapsed_before = saved["gate_streak"], saved["elapsed_seconds"]
        counters = saved["counters"]
        final_strength = saved["quantization_strength"]
        set_strength(model, final_strength)
    atomic_json(directory / "metadata.json", metadata)
    started, status = time.monotonic(), "completed"
    batch_size = spec["batch_size"]
    teacher_weight = experiment.get("attention_supervision", 0.0)
    teacher = AttentionTeacher(model) if teacher_weight else None
    used_validation = {
        key
        for previous in stage_results
        for field in ("gate_case_hashes", "fresh_case_hashes")
        for key in previous.get(field, [])
    }
    terminal_failure = None
    if stage_results:
        last = stage_results[-1]
        previous_stage = experiment["stages"][len(stage_results) - 1]
        if not last["passed"] and previous_stage.get("require_mastery", True):
            terminal_failure = last["name"]
            status = f"stopped_at_{terminal_failure}"
    for stage_index, stage in enumerate(experiment["stages"]):
        if terminal_failure:
            break
        if stage_index < start_stage:
            continue
        context, hops = stage["context"], stage["hops"]
        seed_base = seed * 1_000_000 + stage.get("data_id", stage_index) * 10_000_000
        pool_size = stage.get("fixed_pool", 0)
        pool = data.graph_batch("train", context, hops, pool_size, seed_base) if pool_size else None
        validation = graph_examples(
            data,
            "valid",
            context,
            hops,
            spec["gate_examples"],
            seed_base + 800_000,
            exclude=used_validation,
        )
        gate = MasteryGate(
            stage.get("threshold", 0.9),
            stage.get("consecutive", 2),
            start_streak if stage_index == start_stage else 0,
        )
        first = start_step if stage_index == start_stage else 0
        passed, completed, observed = gate.streak >= gate.consecutive, first, {}
        if first and history:
            observed = {
                k: history[-1][k] for k in ("training_pool", "gate_validation") if k in history[-1]
            }
        best_path = directory / f"best_{stage['name']}.pt"
        best_score, best_nll = -1.0, float("inf")
        if best_path.exists():
            saved_best = torch.load(best_path, map_location=device, weights_only=False)
            if resume_identity(saved_best["metadata"]) != resume_identity(metadata):
                raise ValueError("best checkpoint metadata mismatch")
            best_score = saved_best["selection"]["accuracy"]
            best_nll = saved_best["selection"]["nll"]
        for step in range(first, first if passed else stage["max_steps"]):
            completed = step + 1
            final_strength = strength_for(experiment, stage, step)
            set_strength(model, final_strength)
            model.train()
            if pool is not None:
                rng = torch.Generator().manual_seed(seed_base + step)
                indices = torch.randint(pool_size, (batch_size,), generator=rng)
                batch = take(pool, indices)
            else:
                batch = data.graph_batch("train", context, hops, batch_size, seed_base + step + 1)
            x, y, mask, _ = batch
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            passes = random.Random(seed_base + step).choice(stage.get("passes", [config.passes]))
            lr = experiment["lr"] * min(1.0, (step + 1) / spec.get("warmup_steps", 20))
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            if teacher:
                teacher.clear()
            logits, _ = forward_logits(model, x, mask, passes)
            answer_loss = F.cross_entropy(logits, y)
            attention_loss = teacher.loss(x, mask, hops) if teacher else answer_loss.new_zeros(())
            loss = answer_loss + teacher_weight * attention_loss
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"nonfinite loss: {name} {stage['name']} {step}")
            loss.backward()
            grad_norm = float(
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            )
            optimizer.step()
            if isinstance(model, CausalBranchLM):
                model.project_parameters_()
            counters["updates"] += 1
            counters["qa_answers"] += len(x)
            counters["input_tokens"] += int(mask.sum())
            applications = (
                passes * model.config.branches if isinstance(model, CausalBranchLM) else 2
            )
            counters["core_token_applications"] += int(mask.sum()) * applications
            row = {
                "stage": stage["name"],
                "step": step + 1,
                "loss": float(loss.detach()),
                "answer_loss": float(answer_loss.detach()),
                "attention_loss": float(attention_loss.detach()),
                "context": context,
                "hops": hops,
                "passes": passes,
                "strength": final_strength,
                "lr": lr,
                "grad_norm": grad_norm,
            }
            history.append(row)
            if (
                step == first
                or (step + 1) % spec["check_every"] == 0
                or step + 1 == stage["max_steps"]
            ):
                checked = evaluate(
                    model,
                    pool if pool is not None else validation,
                    batch_size,
                    device,
                    passes=config.passes,
                    nodes=data.nodes,
                )
                observed = {"training_pool" if pool is not None else "gate_validation": checked}
                if pool is not None:
                    observed["gate_validation"] = evaluate(
                        model,
                        validation,
                        batch_size,
                        device,
                        passes=config.passes,
                        nodes=data.nodes,
                    )
                row.update(observed)
                mode = stage.get("precision", experiment["precision"])
                eligible = step + 1 >= stage.get("min_steps", 200)
                if mode in ("ternary", "ramp"):
                    eligible = eligible and final_strength >= 1.0
                passed = gate.observe(checked["accuracy"], eligible=eligible)
                elapsed = elapsed_before + time.monotonic() - started
                precision_ready = mode == "float" or final_strength >= 1.0
                better = checked["accuracy"] > best_score or (
                    checked["accuracy"] == best_score and checked["nll"] < best_nll
                )
                if precision_ready and better:
                    best_score, best_nll = checked["accuracy"], checked["nll"]
                    checkpoint(
                        best_path,
                        model,
                        optimizer,
                        metadata,
                        history,
                        stage_index,
                        step + 1,
                        gate.streak,
                        elapsed,
                        stage_results,
                        counters,
                        final_strength,
                        selection={"accuracy": best_score, "nll": best_nll, "step": step + 1},
                    )
                print(
                    json.dumps(
                        {
                            "run": name,
                            **row,
                            "gate_streak": gate.streak,
                            "elapsed_seconds": round(elapsed, 2),
                        }
                    ),
                    flush=True,
                )
                checkpoint(
                    state_path,
                    model,
                    optimizer,
                    metadata,
                    history,
                    stage_index,
                    step + 1,
                    gate.streak,
                    elapsed,
                    stage_results,
                    counters,
                    final_strength,
                )
                atomic_json(directory / "history.json", history)
                if passed:
                    break
        outcome = {"name": stage["name"], "steps": completed, "passed": passed, **observed}
        outcome["gate_case_hashes"] = validation[3]
        if best_path.exists():
            selected = torch.load(best_path, map_location=device, weights_only=False)
            model.load_state_dict(selected["model"])
            optimizer.load_state_dict(selected["optimizer"])
            final_strength = selected["quantization_strength"]
            set_strength(model, final_strength)
            outcome["selection"] = selected["selection"]
        stage_results.append(outcome)
        # A final validation set is independent of the set used for advancement.
        used_validation.update(validation[3])
        fresh = graph_examples(
            data,
            "valid",
            context,
            hops,
            spec["final_examples"],
            seed_base + 900_000,
            exclude=used_validation,
        )
        outcome["fresh_case_hashes"] = fresh[3]
        used_validation.update(fresh[3])
        outcome["fresh_validation"] = evaluate(
            model, fresh, batch_size, device, passes=config.passes, nodes=data.nodes
        )
        checkpoint(
            state_path,
            model,
            optimizer,
            metadata,
            history,
            stage_index + 1,
            0,
            0,
            elapsed_before + time.monotonic() - started,
            stage_results,
            counters,
            final_strength,
        )
        if not passed and stage.get("require_mastery", True):
            status = f"stopped_at_{stage['name']}"
            break
    final = {}
    set_strength(model, final_strength)
    for context in spec["eval_contexts"]:
        for hops in spec["eval_hops"]:
            if min(len(data.nodes), (context - 5) // 4) < hops:
                continue
            batch = graph_examples(
                data,
                "valid",
                context,
                hops,
                spec["final_examples"],
                seed * 1_000_000 + 99_000_000 + context * 100 + hops,
                exclude=used_validation,
            )
            for passes in spec["eval_passes"] if isinstance(model, CausalBranchLM) else [None]:
                depth = passes if passes is not None else len(model.blocks)
                key = f"context{context}_hops{hops}_passes{depth}"
                final[key] = evaluate(
                    model, batch, batch_size, device, passes=passes, nodes=data.nodes
                )
    result = {
        "metadata": metadata,
        "status": status,
        "stages": stage_results,
        "final": final,
        "counters": counters,
        "elapsed_seconds": elapsed_before + time.monotonic() - started,
        "final_strength": final_strength,
        "test_accessed": False,
        "weights": model.weight_stats() if isinstance(model, CausalBranchLM) else None,
    }
    atomic_json(result_path, result)
    if teacher:
        teacher.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    spec = json.loads(args.config.read_text())
    torch.set_num_threads(args.threads)
    data, source = TextData(args.data), source_manifest()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable")
    args.output.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.only}" if args.only else ""
    summary_path = args.output / f"results_{args.config.stem}{suffix}.json"
    results = []
    for experiment in spec["experiments"]:
        if args.only and experiment["name"] != args.only:
            continue
        results.append(
            run_one(
                copy.deepcopy(experiment),
                spec,
                data,
                args.output,
                device,
                source,
                resume=args.resume,
            )
        )
        atomic_json(summary_path, results)
    print(json.dumps({"completed_runs": len(results), "results": str(summary_path)}))


if __name__ == "__main__":
    main()
