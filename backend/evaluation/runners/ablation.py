"""P2-10 ablation study: runs every required retrieval combination against
the benchmark and assembles a single comparison report.

Dense-only and hybrid+dense combinations from the roadmap's suggested list
are skipped since dense embeddings (P2-07) are deferred (see Phase 2 design
discussion) — noted explicitly in the report's `config`, not silently
omitted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from backend.evaluation.runners.report import current_git_commit, write_report
from backend.evaluation.runners.run import run_experiment

ABLATION_MODELS = [
    "tfidf_v1",
    "bm25_v1",
    "svd_200_v1",
    "hybrid_no_fuzzy_v1",
    "hybrid_v1",
]

_COMPARISON_METRICS = ["ndcg@10", "recall@10", "mrr", "precision@5", "hit_rate@10"]


def _best_worst_queries(per_query: list[dict], n: int = 3) -> dict:
    scored = [q for q in per_query if "ndcg@10" in q["metrics"]]
    scored.sort(key=lambda q: q["metrics"]["ndcg@10"], reverse=True)
    return {
        "best": [{"query_id": q["query_id"], "ndcg@10": q["metrics"]["ndcg@10"]} for q in scored[:n]],
        "worst": [
            {"query_id": q["query_id"], "ndcg@10": q["metrics"]["ndcg@10"]} for q in scored[-n:]
        ],
    }


def run_ablation(queries_path: Path, output_path: Path, force: bool = False) -> dict:
    """Runs `run_experiment()` once per model in `ABLATION_MODELS` and
    assembles a single comparison report.

    Preconditions:
        `queries_path` is a valid `queries_v*.json` benchmark file.

    Parameters:
        queries_path: Path to the query/judgment benchmark file.
        output_path: Destination for the combined ablation report.
        force: If `True`, overwrite `output_path` if it already exists.

    Returns:
        The combined report dict (also written to `output_path`): per-model
        full experiment reports under `"experiments"`, a flat metric
        comparison table under `"comparison"`, best/worst queries per model
        under `"best_worst_queries"`, and per-category metrics per model
        under `"category_comparison"`.

    Side effects:
        Runs every model in `ABLATION_MODELS` via `run_experiment()`
        (fitting/loading each retriever, querying the full benchmark), and
        writes the combined report to `output_path` via `write_report`
        (which itself refuses to silently overwrite without `force`). Each
        individual model's report is written to a temporary per-model path
        alongside `output_path` and left on disk (not cleaned up), so
        individual model reports remain inspectable.

    Raises:
        `FileExistsError` if `output_path` already exists and `force` is
        `False`. Propagates whatever `run_experiment()` raises for any
        individual model.
    """
    experiments = {}
    comparison = {}
    best_worst = {}
    category_comparison = {}

    for model_name in ABLATION_MODELS:
        model_output_path = output_path.parent / f"{output_path.stem}__{model_name}.json"
        report = run_experiment(model_name, queries_path, model_output_path, force=force)
        experiments[model_name] = report

        comparison[model_name] = {
            metric: report["aggregate_metrics"].get(metric, 0.0) for metric in _COMPARISON_METRICS
        }
        comparison[model_name]["intra_list_diversity"] = sum(
            q["metrics"].get("intra_list_diversity", 0.0) for q in report["per_query"]
        ) / max(len(report["per_query"]), 1)
        comparison[model_name]["mean_latency_ms"] = report["latency_summary"]["total"]["mean"]
        comparison[model_name]["p95_latency_ms"] = report["latency_summary"]["total"]["p95"]

        best_worst[model_name] = _best_worst_queries(report["per_query"])
        category_comparison[model_name] = report["category_metrics"]

    combined = {
        "git_commit": current_git_commit(),
        "dataset_version": experiments[ABLATION_MODELS[0]]["dataset_version"],
        "config": {
            "models": ABLATION_MODELS,
            "skipped": {
                "dense_v1": "deferred (P2-07) pending ablation evidence",
                "hybrid_dense_v1": "deferred (P2-07) pending ablation evidence",
            },
        },
        "experiments": experiments,
        "comparison": comparison,
        "best_worst_queries": best_worst,
        "category_comparison": category_comparison,
    }
    write_report(combined, output_path, force=force)
    return combined


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the Phase 2 retrieval ablation study")
    parser.add_argument("--queries", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    combined = run_ablation(args.queries, args.output, force=args.force)
    print(f"wrote {args.output}")
    print(json.dumps(combined["comparison"], indent=2))


if __name__ == "__main__":
    main()
