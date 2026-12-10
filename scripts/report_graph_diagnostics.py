"""Export all completed graph-training diagnostics without hiding unsuccessful runs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def wilson(correct, total):
    p, z = correct / total, 1.959963984540054
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0, center - margin), min(1, center + margin)


def phase(name):
    if name.endswith("_long"):
        return "D: longer answer-only training"
    if "qat" in name:
        return "E: gradual ternarization"
    if name in {
        "branch_answer_continue",
        "branch_attention_supervised",
        "branch_attention_varied",
        "ternary_attention_supervised",
        "dense_attention_supervised",
    }:
        return "C: attention supervision and continuation"
    if name.endswith("curriculum"):
        return "B: copy-first curriculum"
    return "A: memorization-first controls"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = [json.loads(p.read_text()) for p in sorted(args.runs.glob("*/result.json"))]
    args.output.mkdir(parents=True, exist_ok=True)
    records, stages = [], []
    for r in results:
        meta = r["metadata"]
        for stage in r["stages"]:
            score = stage["fresh_validation"]
            stages.append(
                {
                    "phase": phase(meta["name"]),
                    "run": meta["name"],
                    "stage": stage["name"],
                    "passed": stage["passed"],
                    "gate_accuracy": stage.get("training_pool", stage["gate_validation"])[
                        "accuracy"
                    ],
                    "gate_metric": "training_pool" if "training_pool" in stage else "validation",
                    "updates_in_stage": stage["steps"],
                    "selected_update": stage.get("selection", {}).get("step", stage["steps"]),
                    "accuracy": score["accuracy"],
                    "correct": score["correct"],
                    "examples": score["examples"],
                    "nll": score["nll"],
                    "query_ignoring_value_copy": score["uniform_fact_value_accuracy"],
                    "sample_hash": score["sample_hash"],
                }
            )
        for key, score in r["final"].items():
            context, rest = key.replace("context", "").split("_hops")
            hops, passes = rest.split("_passes")
            low, high = wilson(score["correct"], score["examples"])
            records.append(
                {
                    "phase": phase(meta["name"]),
                    "run": meta["name"],
                    "precision": meta["experiment"]["precision"],
                    "parameters": meta["parameters"],
                    "context": int(context),
                    "hops": int(hops),
                    "passes": int(passes),
                    "accuracy": score["accuracy"],
                    "correct": score["correct"],
                    "examples": score["examples"],
                    "wilson95_low": low,
                    "wilson95_high": high,
                    "nll": score["nll"],
                    "largest_prediction_fraction": score["largest_prediction_fraction"],
                    "query_ignoring_value_copy": score["uniform_fact_value_accuracy"],
                    "sample_hash": score["sample_hash"],
                    "training_updates": r["counters"]["updates"],
                    "training_answers": r["counters"]["qa_answers"],
                    "core_token_applications": r["counters"]["core_token_applications"],
                    "status": r["status"],
                    "final_quantization_strength": r["final_strength"],
                }
            )
    for name, rows in (
        ("graph_diagnostics_scores.csv", records),
        ("graph_diagnostics_stages.csv", stages),
    ):
        with (args.output / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.output / "graph_diagnostics_results.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
    lines = [
        "# Branching-model training diagnostics",
        "",
        f"Completed {len(results)} symbolic graph QA runs. These experiments examine training, "
        "precision, clipping bounds, curricula, and recurrent depth at roughly 525,000 parameters. "
        "They do not measure general language-model quality or establish a large-model scaling advantage.",
        "",
        "## Comparison protocol",
        "",
        "All experiments use the same 2,048-token vocabulary and 128 entity tokens. Input graphs "
        "have shuffled directed facts, a query, and a hop count. Answers are scored over the entire "
        "vocabulary. The content-hash test partition was not accessed. Gates use development cases; "
        "reported stage scores use separate validation cases. Later runs explicitly enforce unique, "
        "disjoint gate, stage-score, and final-grid cases.",
        "",
        "Uniform guessing among 128 entities gives 0.78%, but randomly copying one of the fact "
        "values gives **50% for two facts**, 16.7% for six facts, and 7.1% for fourteen facts. "
        "Exceeding 0.78% alone therefore does not demonstrate use of the query. Single-fact copying "
        "has a query-ignoring baseline of 100% and is only a prerequisite exercise.",
        "",
        "The floating and ternary branch models have the same architecture and parameter count. "
        "The dense two-block Transformer is exactly count matched; the one-branch serial control "
        "has three fewer role vectors. Core applications and training budgets differ and are recorded. "
        "All runs use seed 19. Multiple seeds and independently tuned models would be needed for "
        "a broad architecture comparison.",
        "",
    ]
    audit_path = args.output / "independent_model_audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text())
        a = audit["scores"]
        summary = [
            "## Main finding",
            "",
            "Training changed the result on **basic two-fact lookup**. On the same fresh "
            f"{audit['examples']}-question audit, the original mixed-task ternary pilot scored "
            f"{100 * a['original_mixed_pilot_ternary']['accuracy']:.2f}%, the longer ternary-from-scratch "
            f"run scored {100 * a['ternary_from_scratch_long']['accuracy']:.2f}%, and gradual ternarization "
            f"from a learned floating checkpoint scored {100 * a['gradual_ternary_precision_endpoint']['accuracy']:.2f}%.",
            "",
            "The precision-transition pair started with identical learned weights and received "
            "the same additional examples. Their audit models are the selected checkpoints at the "
            "end of the fixed two-fact transition, before training on additional distractors. "
            "The floating and ternary endpoint scores are comparable within this small audit.",
            "",
            "| Checkpoint | Audit accuracy | Correct / questions | Quantization strength |",
            "|---|---:|---:|---:|",
        ]
        for label in (
            "original_mixed_pilot_ternary",
            "ternary_from_scratch_long",
            "floating_before_ternarization",
            "floating_precision_control",
            "gradual_ternary_precision_endpoint",
            "dense_two_layer_long",
            "dense_three_layer_long",
        ):
            s = a[label]
            summary.append(
                f"| {label} | {100 * s['accuracy']:.2f}% | {s['correct']} / {s['examples']} | "
                f"{s['quantization_strength']:.1f} |"
            )
        summary += [
            "",
            "This demonstrates that the scaled-ternary parameterization can retain the learned "
            "two-fact behavior under this recipe. It does not demonstrate broad language-model "
            "quality, a scalable retrieval algorithm, or architectural superiority over fully "
            "tuned Transformer baselines. Supporting this narrow behavior is a smaller claim "
            "than solving the original larger-task goal.",
            "",
        ]
        for label in ("branch_qat_float_control", "branch_qat_gradual"):
            run = next(r for r in results if r["metadata"]["name"] == label)
            last = run["stages"][-1]
            final_score = a[
                "floating_after_curriculum"
                if label.endswith("control")
                else "ternary_after_curriculum"
            ]
            summary.append(
                f"After the six-fact stage, **{label}** scored "
                f"{100 * last['fresh_validation']['accuracy']:.2f}% on fresh six-fact questions "
                f"and {100 * final_score['accuracy']:.2f}% on the original two-fact audit. "
                "It failed the six-fact advancement gate."
            )
            summary += [""]
        summary += [
            "The successful small-task milestone is `branch_qat_gradual/best_precision_transition.pt`. "
            "The later `last.pt` checkpoint follows the unsuccessful six-fact stage and has lost "
            "much of that earlier skill. Continuing with more distractors did not produce the desired "
            "larger-task capability. Six facts fit inside the model's 32-token local attention window, "
            "so the remote-context lane mask alone cannot explain this failure.",
            "",
            "The successful lineage used answer loss only. Extra supporting-attention supervision "
            "was tested separately and did not produce the reported precision-retention result.",
            "",
        ]
        lines[2:2] = summary
    for label in sorted({phase(r["metadata"]["name"]) for r in results}):
        lines += [
            "## " + label,
            "",
            "Stage scores below are from the validation cases reserved for scoring after that stage.",
            "",
            "| Run | Stage | Updates | Gate score | Independent validation | Examples | Passed gate |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
        for row in stages:
            if row["phase"] == label:
                lines.append(
                    f"| {row['run']} | {row['stage']} | {row['updates_in_stage']:,} | "
                    f"{row['gate_accuracy'] * 100:.2f}% | {row['accuracy'] * 100:.2f}% | {row['examples']} | {row['passed']} |"
                )
        lines += [""]
    lines += [
        "## What the interventions mean",
        "",
        "The first controls memorized their fixed questions while failing the fresh two-fact "
        "retrieval gate. Lower learning rates and tighter master bounds were tested separately. "
        "Large fractions of the original masters exceeded the effective weight cap; the projected "
        "controls eliminated that overshoot, but this alone did not establish reliable retrieval.",
        "",
        "The copy-first recipe learns single-fact value copying before introducing distractors. "
        "It also preserves the best eligible checkpoint per stage. These are combined training "
        "changes, so differences from the original recipe cannot be assigned to a single component.",
        "",
        "Attention supervision supplies a supporting-fact label during training and supervises one "
        "long-range attention head per branch that can see that fact. It adds no learned parameters "
        "and changes no inference-time inputs or masks. Dense and ternary controls receive the same "
        "type of label. This is privileged synthetic supervision; similar annotations may not be "
        "available for real language tasks. The answer-only continuation isolates the effect of "
        "this extra loss on the floating branch model.",
        "",
        "The longer answer-only runs hold the two-fact task fixed, allow up to 6,000 additional "
        "updates with batch size 32, and require two checks at 95% before stopping early. "
        "Long-context and multi-hop cells for models that did not train on those tasks are "
        "generalization checks; their presence in the CSV does not mean the model mastered them.",
        "",
        "## Final evaluation grid",
        "",
        "The scores CSV contains every completed context/hop/depth cell, example counts, 95% Wilson "
        "intervals, training costs, status, and sample hashes. Compare hashes to confirm that two "
        "cells use identical questions. The intervals describe case sampling, not variability across "
        "training seeds. Both 3-pass and 6-pass recurrent scores are retained rather than selecting "
        "a favorable depth after evaluation.",
        "",
        "A fully ternary result requires quantization strength 1. Floating controls keep continuous "
        "weights. Checkpoints store float masters and optimizer state; these are simulated ternary "
        "models, not packed deployment binaries. Weight and checkpoint audits accompany the archive.",
        "",
        "Code and reproduction: [experiment/branch-training-diagnostics]"
        "(https://github.com/UltDstroyer/ternary-recurrence/tree/experiment/branch-training-diagnostics).",
        "",
    ]
    (args.output / "graph_training_diagnostics_report.md").write_text("\n".join(lines))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    selected = [r for r in results if r["metadata"]["name"].endswith("_long")]
    if not selected:
        selected = [
            r
            for r in results
            if r["metadata"]["name"]
            in (
                "branch_answer_continue",
                "branch_attention_supervised",
                "ternary_attention_supervised",
                "dense_attention_supervised",
            )
        ]
    colors = {
        "branch_float_long": "#2563eb",
        "branch_ternary_long": "#9333ea",
        "dense_float_long": "#15803d",
        "dense_three_layer_long": "#b45309",
    }
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")
    for r in selected:
        name = r["metadata"]["name"]
        color = colors.get(name)
        history = json.loads((args.runs / name / "history.json").read_text())
        checked = [row for row in history if "gate_validation" in row and "2facts" in row["stage"]]
        axes[0].plot(
            [row["step"] for row in checked],
            [100 * row["gate_validation"]["accuracy"] for row in checked],
            label=name,
            color=color,
        )
        depth = (
            r["metadata"]["experiment"].get("dense_layers", 2)
            if r["metadata"]["experiment"]["kind"] == "dense"
            else 3
        )
        contexts = [16, 32, 64, 128, 256, 512]
        cells = [r["final"].get(f"context{c}_hops1_passes{depth}") for c in contexts]
        valid = [(c, cell) for c, cell in zip(contexts, cells) if cell is not None]
        axes[1].plot(
            [c for c, _ in valid],
            [cell["accuracy"] * 100 for _, cell in valid],
            marker="o",
            label=name,
            color=color,
        )
        hops = [1, 2, 4]
        cells = [r["final"].get(f"context64_hops{h}_passes{depth}") for h in hops]
        valid = [(h, cell) for h, cell in zip(hops, cells) if cell is not None]
        axes[2].plot(
            [h for h, _ in valid],
            [cell["accuracy"] * 100 for _, cell in valid],
            marker="o",
            label=name,
            color=color,
        )
    axes[0].axhline(50, color="gray", ls=":", label="Random fact-value copy")
    axes[0].set(
        title="Two-fact learning", xlabel="Additional updates", ylabel="Development accuracy (%)"
    )
    axes[0].legend(fontsize=7)
    axes[1].set(
        title="One-hop context generalization",
        xlabel="Context tokens",
        ylabel="Accuracy (%)",
        xscale="log",
        xticks=[16, 64, 256, 512],
    )
    axes[1].set_xticklabels([16, 64, 256, 512])
    axes[2].set(
        title="Untrained harder hops: 14 facts",
        xlabel="Requested hops",
        ylabel="Accuracy (%)",
        xticks=[1, 2, 4],
    )
    for ax in axes:
        ax.set_ylim(0, 102)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.15)
    fig.suptitle(
        "Symbolic retrieval diagnostics · one training seed · general language quality not measured",
        fontsize=12,
    )
    fig.savefig(args.output / "graph_training_diagnostics.png", dpi=180)
    plt.close(fig)
    precision_runs = [
        r
        for r in results
        if r["metadata"]["name"] in ("branch_qat_float_control", "branch_qat_gradual")
    ]
    if len(precision_runs) == 2:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
        for r in precision_runs:
            name = r["metadata"]["name"]
            history = json.loads((args.runs / name / "history.json").read_text())
            checked = [
                row
                for row in history
                if row["stage"] == "precision_transition" and "gate_validation" in row
            ]
            label = "Gradual ternary" if name.endswith("gradual") else "Floating control"
            color = "#9333ea" if name.endswith("gradual") else "#2563eb"
            axes[0].plot(
                [row["step"] for row in checked],
                [100 * row["gate_validation"]["accuracy"] for row in checked],
                marker="o",
                label=label,
                color=color,
            )
            all_stages = r["stages"]
            x = list(range(len(all_stages)))
            axes[1].plot(
                x,
                [100 * s["fresh_validation"]["accuracy"] for s in all_stages],
                marker="o",
                label=label,
                color=color,
            )
        axes[0].axvline(1200, color="gray", ls=":", label="Fully ternary from here")
        axes[0].set(
            title="Two-fact precision transition",
            xlabel="Additional updates",
            ylabel="Development accuracy (%)",
        )
        axes[0].legend(fontsize=8)
        axes[1].set(
            title="Independent stage validation",
            xlabel="Curriculum stage",
            ylabel="Accuracy (%)",
            xticks=[0, 1],
            xticklabels=["Two facts", "Six facts"],
        )
        axes[1].axhline(90, color="gray", ls=":", label="Advancement threshold")
        axes[1].legend(fontsize=8)
        for ax in axes:
            ax.set_ylim(0, 102)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=0.15)
        fig.suptitle(
            "Learning before ternarization preserved the small task; distractor generalization remains weak",
            fontsize=11,
        )
        fig.savefig(args.output / "graph_precision_transition.png", dpi=180)
        plt.close(fig)
    print(json.dumps({"runs": len(results), "output": str(args.output)}))


if __name__ == "__main__":
    main()
