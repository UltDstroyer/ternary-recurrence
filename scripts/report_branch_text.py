"""Export paired pilot results to CSV, Markdown, and a scientific plot."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def wilson(correct: int, total: int) -> tuple[float, float]:
    p, z = correct / total, 1.959963984540054
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = [json.loads(path.read_text()) for path in sorted(args.runs.glob("*/result.json"))]
    if not results:
        raise SystemExit("no completed runs found")
    order = {"branch": 0, "serial": 1, "dense": 2}
    results.sort(
        key=lambda r: (r["metadata"]["model_config"]["width"], order[r["metadata"]["kind"]])
    )
    if len(results) != 6:
        raise SystemExit("this pilot report expects the six completed 128/192-width runs")
    args.output.mkdir(parents=True, exist_ok=True)
    csv_rows, table, diagnostic_rows = [], [], []
    for result in results:
        meta, evaluation = result["metadata"], result["evaluation"]
        label = meta["run_name"]
        ppl = evaluation["text"]
        graph = evaluation["graph"]
        table.append(
            f"| {label} | {meta['parameters']:,} | "
            + " | ".join(
                f"{ppl[str(context)]['bpe_perplexity']:.2f}" for context in (128, 256, 512)
            )
            + " | "
            + " / ".join(
                f"{graph[f'context512_hops{h}']['exact_accuracy'] * 100:.2f}%" for h in (1, 2, 4, 8)
            )
            + " |"
        )
        for key, cell in graph.items():
            context, hops = key.replace("context", "").split("_hops")
            low, high = wilson(cell["correct"], cell["examples"])
            csv_rows.append(
                {
                    "run": label,
                    "width": meta["model_config"]["width"],
                    "kind": meta["kind"],
                    "seed": meta["seed"],
                    "parameters": meta["parameters"],
                    "context": int(context),
                    "hops": int(hops),
                    "correct": cell["correct"],
                    "examples": cell["examples"],
                    "exact_accuracy": cell["exact_accuracy"],
                    "wilson95_low": low,
                    "wilson95_high": high,
                    "node_only_accuracy": cell["node_only_accuracy"],
                    "query_ignoring_accuracy": cell["query_ignoring_accuracy"],
                    "nll": cell["nll"],
                    "bpe_perplexity": ppl[context]["bpe_perplexity"],
                    "sample_hash": cell["sample_hash"],
                }
            )
        if meta["kind"] == "branch":
            stats = graph["context256_hops4"]["diagnostics"]
            diagnostic_rows.append(
                f"| {label} | {stats['branch_cosine']:.3f} | "
                f"{stats['router_effective_branches']:.2f} | "
                f"{evaluation['weights']['master_abs_max']:.3f} | "
                f"{evaluation['weights']['effective_abs_max']:.3f} |"
            )
    csv_path = args.output / "branch_text_pilot.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    (args.output / "branch_text_results.json").write_text(json.dumps(results, indent=2) + "\n")
    comparisons = []
    for width in (128, 192):
        by_kind = {
            r["metadata"]["kind"]: r
            for r in results
            if r["metadata"]["model_config"]["width"] == width
        }
        branch_ppl = by_kind["branch"]["evaluation"]["text"]["512"]["bpe_perplexity"]
        dense_ppl = by_kind["dense"]["evaluation"]["text"]["512"]["bpe_perplexity"]
        comparisons.append(
            f"At width {width}, branching scored {branch_ppl:.2f} versus "
            f"{dense_ppl:.2f} dense-model perplexity on 512-token contexts."
        )
    lines = [
        "# Branching text-training pilot",
        "",
        f"Completed {len(results)} runs at two parameter budgets. Each run received 600 optimizer updates: "
        "195,840 supervised text-token predictions and 1,200 supervised graph answers. "
        "All models used the same example seeds and update schedule. Seed: 19. Test data was not accessed.",
        "",
        "## Results",
        "",
        " ".join(comparisons),
        "",
        "Text columns are validation BPE perplexity; lower is better. Graph columns are full-vocabulary "
        "exact-answer accuracies at 512-token context, in 1/2/4/8-hop order. "
        "Each graph cell contains 64 validation questions. Uniform guessing among 128 nodes is 0.78%.",
        "",
        "| Model | Parameters | PPL 128 | PPL 256 | PPL 512 | Graph 1 / 2 / 4 / 8 hops |",
        "|---|---:|---:|---:|---:|---|",
        *table,
        "",
        "## Interpretation",
        "",
        "Graph accuracy stayed near chance for all three models. This pilot has not demonstrated "
        "the desired larger-task capability. The 512-token text perplexity gap narrowed from "
        "20.1% at the smaller width to 7.9% at the larger width; this is an observation from "
        "two one-seed runs, not evidence of an eventual crossover.",
        "",
        "The runs demonstrate a functioning causal training path and bounded, fully ternary final weights. "
        "They do not establish a branching scaling advantage. Multi-hop results must be judged against "
        "the query-ignoring controls in the CSV; low single-digit scores with 64 examples are inconclusive. "
        "For example, zero successes in 64 cases has a 95% Wilson upper bound of about 5.7%.",
        "",
        "The larger width is approximately 1.87 times the parameter count, but two widths, one seed, "
        "and a short training budget cannot establish a scaling law. The dense control has exactly the "
        "branch model's parameter count and uses full precision. Training FLOPs differ substantially. "
        "Both controls require their own tuning before a broad architecture claim.",
        "",
        "The learning-curve plot uses eight fixed text windows per checkpoint. Final text scores "
        "use 64 windows per context length, so the curve endpoint and final table use different "
        "validation sample sizes.",
        "",
        "## Branch and weight diagnostics",
        "",
        "Diagnostics use the first validation batch at context 256 / 4 hops. "
        "Effective branch count is exp(router entropy). "
        "Distinct states or distributed routing do not prove useful specialization.",
        "",
        "| Model | State cosine | Effective branches | Max master weight | Max effective weight |",
        "|---|---:|---:|---:|---:|",
        *diagnostic_rows,
        "",
        "All final branch/serial matrices use {-scale, 0, +scale}; masters are bounded by 1 "
        "and effective weights by 0.125. The checkpoint stores float masters and optimizer state, "
        "not a packed ternary deployment model.",
        "",
        "## What is implemented",
        "",
        "Private branch states reuse one multi-head attention and gated SiLU FFN core. "
        "Branches use complementary context views, read a synchronized causal memory snapshot, "
        "and commit an aggregate write after each pass. A learned per-token router combines their outputs. "
        "This first stage uses a fixed branch cap; a discrete split/merge/pause/terminate controller "
        "has not been trained.",
        "",
        "The curriculum grows from 64 to 128 to 256 tokens and from 1 to 2 to 4 hops. "
        "512-token contexts and 8-hop questions are development generalization checks. "
        "Extra-pass, single-branch, and no-memory interventions are included in the raw JSON. "
        "BPE is fitted only on WikiText-2 train; graph partitions use content hashes.",
        "",
        "## Larger follow-up",
        "",
        "The prepared GPU profile uses width 352, FFN 1,888, eight branches, six passes, "
        "an 8,192-token vocabulary, and 5,748,160 learned parameters. It specifies contexts "
        "512 → 1,024 → 2,048, three seeds, and 10,000 updates per model. "
        "That larger profile has not been trained. GPU memory fit has not been measured. "
        "Larger-task gains across sizes and seeds remain the criterion for continuing this design, "
        "even if small-model accuracy is initially lower.",
        "",
        "Reproduction commands and architecture details are in `docs/branch_text_training.md`. "
        "Per-run metadata records source, tokenizer, and data hashes. Checkpoints include optimizer "
        "state for exact continuation of the specified run.",
        "",
    ]
    (args.output / "branch_text_pilot_report.md").write_text("\n".join(lines))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Markdown/CSV/JSON exported; install matplotlib for the plot.")
        return
    colors = {"branch": "#2563eb", "serial": "#b45309", "dense": "#15803d"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), layout="constrained")
    for result in results:
        meta = result["metadata"]
        width, kind = meta["model_config"]["width"], meta["kind"]
        history = json.loads((args.runs / meta["run_name"] / "history.json").read_text())
        rows = [row for row in history if "validation_text" in row]
        axes[0].plot(
            [row["step"] for row in rows],
            [row["validation_text"]["nll"] for row in rows],
            color=colors[kind],
            ls="--" if width == 128 else "-",
            label=f"{kind} w{width}",
        )
    axes[0].set(
        title="Text learning (128 tokens, 8 windows)",
        xlabel="Optimizer updates",
        ylabel="Nats / BPE token",
    )
    axes[0].legend(fontsize=8, ncol=2)
    for kind in ("branch", "serial", "dense"):
        result = next(
            r
            for r in results
            if r["metadata"]["kind"] == kind and r["metadata"]["model_config"]["width"] == 192
        )
        evaluation = result["evaluation"]
        contexts = (128, 256, 512)
        axes[1].plot(
            contexts,
            [evaluation["text"][str(c)]["bpe_perplexity"] for c in contexts],
            marker="o",
            color=colors[kind],
            label=kind,
        )
        cells = [evaluation["graph"][f"context512_hops{h}"] for h in (1, 2, 4, 8)]
        estimates = [cell["exact_accuracy"] for cell in cells]
        bounds = [wilson(cell["correct"], cell["examples"]) for cell in cells]
        offset = {"branch": -0.1, "serial": 0, "dense": 0.1}[kind]
        axes[2].errorbar(
            [i + offset for i in range(4)],
            [100 * p for p in estimates],
            yerr=[
                [100 * (p - low) for p, (low, _) in zip(estimates, bounds)],
                [100 * (high - p) for p, (_, high) in zip(estimates, bounds)],
            ],
            color=colors[kind],
            fmt="o",
            capsize=3,
            label=kind,
        )
    axes[1].set(
        title="Longer text context (width 192)",
        xlabel="Context tokens",
        ylabel="BPE perplexity (lower is better)",
        xticks=[128, 256, 512],
    )
    axes[1].legend(fontsize=8)
    axes[2].axhline(100 / 128, color="gray", ls=":", label="Uniform node guess")
    axes[2].set(
        title="Graph QA: 512 tokens, width 192",
        xlabel="Required hops",
        ylabel="Exact accuracy (%)",
        xticks=range(4),
        xticklabels=[1, 2, 4, 8],
        ylim=(0, None),
    )
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.15)
    fig.suptitle(
        "One-seed development pilot · 600 updates/model · QA intervals are per-example Wilson 95%",
        fontsize=12,
    )
    fig.savefig(args.output / "branch_text_pilot.png", dpi=180)
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
