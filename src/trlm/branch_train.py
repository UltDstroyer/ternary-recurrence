"""Train paired causal branching, serial-core, and dense text controls.

No test data is used. Validation is for development; runs are resumable and keep
the exact tokenizer, data hashes, source hashes, optimizer, and learning history.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from trlm.branch_text import BranchTextConfig, CausalBranchLM, MatchedDenseLM, parameter_count
from trlm.text_data import TextData, digest


def atomic_json(path: Path, value: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def quantization_strength(step: int, steps: int) -> float:
    return min(1.0, max(0.0, ((step + 1) / steps - 0.15) / 0.70))


def curriculum(step: int, steps: int, stages: list[dict]) -> dict:
    progress = step / steps
    return next(stage for stage in stages if progress < stage["until"])


def build_model(kind: str, config: BranchTextConfig) -> nn.Module:
    if kind == "branch":
        return CausalBranchLM(config)
    if kind == "serial":
        return CausalBranchLM(replace(config, branches=1, context_lanes=False))
    if kind == "dense":
        return MatchedDenseLM(config)
    raise ValueError(f"unknown model kind: {kind}")


def move(batch, device):
    return tuple(item.to(device) if isinstance(item, torch.Tensor) else item for item in batch)


@torch.no_grad()
def evaluate_lm(model, data, length, batch_size, batches, device, **kwargs):
    model.eval()
    nll, count = 0.0, 0
    for index in range(batches):
        x, y, mask = move(data.lm_batch("valid", length, batch_size, 800_000 + index), device)
        logits = model(x, mask, **kwargs).logits
        nll += float(F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum"))
        count += y.numel()
    return {"nll": nll / count, "bpe_perplexity": math.exp(nll / count), "scored_tokens": count}


@torch.no_grad()
def evaluate_graph(model, data, length, hops, batch_size, batches, device, **kwargs):
    model.eval()
    correct, node_correct, frequent_correct, count, nll = 0, 0, 0, 0, 0.0
    stats, hashes = {}, []
    node_ids = torch.tensor(data.nodes, device=device)
    for index in range(batches):
        x, y, mask, sample_hashes = move(
            data.graph_batch("valid", length, hops, batch_size, 900_000 + index), device
        )
        output = model(x, mask, diagnostics=index == 0, **kwargs)
        positions = mask.long().sum(-1) - 1
        logits = output.logits[torch.arange(len(x), device=device), positions]
        nll += float(F.cross_entropy(logits, y, reduction="sum"))
        correct += int((logits.argmax(-1) == y).sum())
        node_predictions = node_ids[logits[:, node_ids].argmax(-1)]
        node_correct += int((node_predictions == y).sum())
        # An empirical query-ignoring control, using only the fact section.
        for row, target, last in zip(x, y, positions):
            facts = row[1 : int(last) - 3]
            frequencies = (facts[:, None] == node_ids[None, :]).sum(0)
            frequent_correct += int(node_ids[frequencies.argmax()] == target)
        count += len(x)
        hashes += sample_hashes
        stats.update(output.diagnostics)
    return {
        "exact_accuracy": correct / count,
        "node_only_accuracy": node_correct / count,
        "query_ignoring_accuracy": frequent_correct / count,
        "nll": nll / count,
        "examples": count,
        "correct": correct,
        "sample_hash": hashlib.sha256("".join(hashes).encode()).hexdigest(),
        "diagnostics": stats,
    }


def source_manifest() -> dict:
    root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    files = {str(p.relative_to(root)): digest(p) for p in (root / "src" / "trlm").glob("*.py")}
    return {"base_commit": commit, "files": files}


def save_checkpoint(path, model, optimizer, step, history, metadata, elapsed):
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "history": history,
            "metadata": metadata,
            "elapsed_seconds": elapsed,
            "torch_rng": torch.get_rng_state(),
        },
        temporary,
    )
    temporary.replace(path)


def train_one(kind, width, seed, spec, data, output, device, resume):
    run_name = f"{kind}-w{width}-seed{seed}"
    run_dir = output / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    config = BranchTextConfig(
        vocab_size=data.manifest["vocab_size"],
        width=width,
        heads=spec["heads"],
        ffn_width=spec.get("ffn_width", 3 * width),
        branches=spec["branches"],
        passes=spec["passes"],
        memory_slots=spec.get("memory_slots", 8),
        local_window=spec.get("local_window", 32),
        lane_width=spec.get("lane_width", 16),
        context_lanes=spec.get("context_lanes", True),
    )
    torch.manual_seed(seed)
    model = build_model(kind, config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=0.01)
    metadata = {
        "run_name": run_name,
        "kind": kind,
        "seed": seed,
        "model_config": model.config.to_dict(),
        "run_spec": spec,
        "parameters": parameter_count(model),
        "data": data.manifest,
        "source": source_manifest(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
        "dense_ffn_widths": list(model.ffn_widths) if kind == "dense" else None,
    }
    metadata_path = run_dir / "metadata.json"
    checkpoint_path = run_dir / "last.pt"
    history, first_step, elapsed_before = [], 0, 0.0
    if checkpoint_path.exists():
        if not resume:
            raise FileExistsError(f"existing run {run_dir}; use --resume or a fresh output path")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        previous = checkpoint["metadata"]
        for key in ("kind", "seed", "model_config", "run_spec", "data", "source"):
            if previous[key] != metadata[key]:
                raise ValueError(f"resume metadata mismatch: {key}")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        first_step, history = checkpoint["step"], checkpoint["history"]
        elapsed_before = checkpoint["elapsed_seconds"]
    atomic_json(metadata_path, metadata)
    started = time.monotonic()
    steps, batch_size = spec["steps"], spec["batch_size"]
    grad_accum = spec.get("gradient_accumulation", 1)
    for step in range(first_step, steps):
        model.train()
        stage = curriculum(step, steps, spec["curriculum"])
        length = stage["context"]
        strength = quantization_strength(step, steps)
        if isinstance(model, CausalBranchLM):
            model.set_quantization_strength(strength)
        progress = step / max(steps - 1, 1)
        warmup = min(1.0, (step + 1) / max(1, int(steps * 0.05)))
        lr = spec["lr"] * warmup * (0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        task = "text" if step % 2 == 0 else "graph"
        # Revisit easier hops after each curriculum increase.
        choices = stage["hops"]
        hops = choices[(step // 2) % len(choices)]
        losses = []
        for micro in range(grad_accum):
            example_seed = seed * 1_000_000 + step * grad_accum + micro
            if task == "text":
                x, y, mask = move(data.lm_batch("train", length, batch_size, example_seed), device)
                logits = model(x, mask).logits
                loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
            else:
                x, y, mask, _ = move(
                    data.graph_batch("train", length, hops, batch_size, example_seed), device
                )
                logits = model(x, mask).logits
                positions = mask.long().sum(-1) - 1
                loss = F.cross_entropy(
                    logits[torch.arange(batch_size, device=device), positions], y
                )
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"nonfinite loss at {run_name} step {step + 1}")
            (loss / grad_accum).backward()
            losses.append(float(loss.detach()))
        grad_norm = float(
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        )
        optimizer.step()
        if isinstance(model, CausalBranchLM):
            model.project_parameters_()
        log = {
            "step": step + 1,
            "task": task,
            "context": length,
            "hops": hops if task == "graph" else None,
            "train_loss": sum(losses) / len(losses),
            "lr": lr,
            "quantization_strength": strength if kind != "dense" else None,
            "grad_norm_before_clipping": grad_norm,
        }
        history.append(log)
        if step == first_step or (step + 1) % spec["log_every"] == 0 or step + 1 == steps:
            elapsed = elapsed_before + time.monotonic() - started
            print(
                json.dumps({"run": run_name, **log, "elapsed_seconds": round(elapsed, 2)}),
                flush=True,
            )
        if (step + 1) % spec["checkpoint_every"] == 0 or step + 1 == steps:
            # During warmup, this is a mixed-weight development score. Final is fully ternary.
            log["validation_text"] = evaluate_lm(model, data, 128, batch_size, 2, device)
            log["validation_graph_1hop"] = evaluate_graph(
                model, data, 128, 1, batch_size, 2, device
            )
            elapsed = elapsed_before + time.monotonic() - started
            save_checkpoint(checkpoint_path, model, optimizer, step + 1, history, metadata, elapsed)
            atomic_json(run_dir / "history.json", history)
    if isinstance(model, CausalBranchLM):
        model.set_quantization_strength(1.0)
    evaluation = {"text": {}, "graph": {}, "ablations": {}}
    eval_batches = spec["eval_batches"]
    for length in spec["eval_contexts"]:
        evaluation["text"][str(length)] = evaluate_lm(
            model, data, length, batch_size, eval_batches, device
        )
        for hops in spec["eval_hops"]:
            evaluation["graph"][f"context{length}_hops{hops}"] = evaluate_graph(
                model, data, length, hops, batch_size, eval_batches, device
            )
    if isinstance(model, CausalBranchLM):
        evaluation["weights"] = model.weight_stats()
        diagnostic_batches = max(2, eval_batches // 2)
        probe_length = spec["diagnostic_context"]
        probe_hops = spec["diagnostic_hops"]
        for passes in spec["eval_passes"]:
            evaluation["ablations"][f"passes{passes}"] = evaluate_graph(
                model,
                data,
                probe_length,
                probe_hops,
                batch_size,
                diagnostic_batches,
                device,
                passes=passes,
            )
        if kind == "branch":
            for branch in range(config.branches):
                evaluation["ablations"][f"only_branch{branch}"] = evaluate_graph(
                    model,
                    data,
                    probe_length,
                    probe_hops,
                    batch_size,
                    diagnostic_batches,
                    device,
                    branch_ids=[branch],
                )
            evaluation["ablations"]["no_memory"] = evaluate_graph(
                model,
                data,
                probe_length,
                probe_hops,
                batch_size,
                diagnostic_batches,
                device,
                use_memory=False,
            )
    result = {
        "metadata": metadata,
        "evaluation": evaluation,
        "steps_completed": steps,
        "elapsed_seconds": elapsed_before + time.monotonic() - started,
        "test_accessed": False,
        "checkpoint": str(checkpoint_path.resolve()),
    }
    atomic_json(run_dir / "result.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--only", choices=["branch", "serial", "dense"])
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    spec = json.loads(args.config.read_text())
    if not spec["curriculum"] or spec["curriculum"][-1]["until"] != 1.0:
        raise ValueError("curriculum must end at fraction 1.0")
    data = TextData(args.data)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested GPU is unavailable; no silent CPU fallback")
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for width in spec["widths"]:
        for seed in spec["seeds"]:
            for kind in spec["models"]:
                if args.only and kind != args.only:
                    continue
                result_path = args.output / f"{kind}-w{width}-seed{seed}" / "result.json"
                if args.resume and result_path.exists():
                    result = json.loads(result_path.read_text())
                    if (
                        result["metadata"]["run_spec"] != spec
                        or result["metadata"]["data"] != data.manifest
                    ):
                        raise ValueError(
                            "completed result does not match current run specification/data"
                        )
                    print(f"already completed: {result_path}", flush=True)
                else:
                    result = train_one(
                        kind, width, seed, spec, data, args.output, device, args.resume
                    )
                results.append(result)
                atomic_json(args.output / "results.json", results)
    print(
        json.dumps({"completed_runs": len(results), "results": str(args.output / "results.json")})
    )


if __name__ == "__main__":
    main()
