"""CLI experiment runner: evaluates a retriever against a benchmark query set."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from backend.evaluation.datasets.loader import TEAM_SUMMARIES_PATH, dataset_version, load_queries
from backend.evaluation.metrics.diversity import (
    catalog_coverage,
    intra_list_diversity,
    league_coverage,
    sport_coverage,
)
from backend.evaluation.metrics.latency import StageTimer, aggregate_latencies
from backend.evaluation.metrics.ranking import (
    NoLabelsError,
    average_precision,
    hit_rate_at_k,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from backend.evaluation.runners.report import build_report, write_report
from backend.retrieval.bm25 import Bm25Retriever
from backend.retrieval.cache import load_or_fit
from backend.retrieval.documents import TEAM_DATA_VERSION, build_documents
from backend.retrieval.fusion import HybridRetriever, reciprocal_rank_fusion
from backend.retrieval.fuzzy import FuzzyAliasRetriever
from backend.retrieval.svd import SvdRetriever
from backend.retrieval.tfidf import TfidfRetriever

logger = logging.getLogger(__name__)

MODEL_REGISTRY = {
    "tfidf_v1": TfidfRetriever,
    "tfidf_bigram_v1": lambda: TfidfRetriever(ngram_range=(1, 2), name="tfidf_bigram_v1"),
    "bm25_v1": Bm25Retriever,
    "svd_100_v1": lambda: SvdRetriever(n_components=100),
    "svd_200_v1": lambda: SvdRetriever(n_components=200),
    "svd_300_v1": lambda: SvdRetriever(n_components=300),
    "fuzzy_v1": FuzzyAliasRetriever,
    "hybrid_no_fuzzy_v1": lambda: HybridRetriever(
        [Bm25Retriever(), SvdRetriever(n_components=200)], name="hybrid_no_fuzzy_v1"
    ),
    "hybrid_v1": lambda: HybridRetriever(
        [Bm25Retriever(), SvdRetriever(n_components=200), FuzzyAliasRetriever()],
        name="hybrid_v1",
    ),
}


def _load_team_metadata() -> tuple[dict[str, dict], set[str], set[str]]:
    import json

    with open(TEAM_SUMMARIES_PATH) as f:
        team_summaries = json.load(f)
    all_leagues = {info["league"] for info in team_summaries.values() if info.get("league")}
    all_sports = {info["sport"] for info in team_summaries.values() if info.get("sport")}
    return team_summaries, all_leagues, all_sports


def _compute_query_metrics(ranked_ids: list[str], judgments: dict[str, int]) -> dict:
    metrics = {}
    try:
        metrics["precision@5"] = precision_at_k(ranked_ids, judgments, k=5)
        metrics["recall@10"] = recall_at_k(ranked_ids, judgments, k=10)
        metrics["hit_rate@10"] = hit_rate_at_k(ranked_ids, judgments, k=10)
        metrics["mrr"] = mrr(ranked_ids, judgments)
        metrics["average_precision"] = average_precision(ranked_ids, judgments)
        metrics["ndcg@10"] = ndcg_at_k(ranked_ids, judgments, k=10)
    except NoLabelsError:
        return {}
    return metrics


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _search_with_stage_timing(
    retriever, query: str, top_k: int, timer: StageTimer
) -> list:
    """Runs `retriever.search()`, timing `retrieval` and `fusion` separately
    for a HybridRetriever (component searches vs. the RRF merge), or
    recording `fusion` as 0.0 for any other retriever."""
    if isinstance(retriever, HybridRetriever):
        with timer.stage("retrieval"):
            results_by_retriever = {
                component.name: component.search(query, top_k) for component in retriever.components
            }
        with timer.stage("fusion"):
            fused = reciprocal_rank_fusion(
                results_by_retriever, weights=retriever.weights, k=retriever.k
            )
        return fused[:top_k]

    with timer.stage("retrieval"):
        results = retriever.search(query, top_k)
    with timer.stage("fusion"):
        pass  # non-hybrid retrievers have no fusion step
    return results


def run_experiment(
    model_name: str, queries_path: Path, output_path: Path, force: bool = False
) -> dict:
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"unknown model {model_name!r}; choices: {sorted(MODEL_REGISTRY)}")

    query_judgments = load_queries(queries_path)
    team_summaries, all_leagues, all_sports = _load_team_metadata()

    retriever = MODEL_REGISTRY[model_name]()
    documents = build_documents(TEAM_SUMMARIES_PATH)
    load_or_fit(retriever, documents, model_name=model_name, data_version=TEAM_DATA_VERSION)

    per_query = []
    all_ranked_ids = []
    latency_samples = []
    metric_totals: dict[str, list[float]] = {}
    category_metric_totals: dict[str, dict[str, list[float]]] = {}

    for record in query_judgments:
        timer = StageTimer()
        with timer.stage("preprocessing"):
            pass  # tokenization happens inside each retriever's search()
        results = _search_with_stage_timing(retriever, record.query, top_k=10, timer=timer)
        with timer.stage("rerank"):
            pass  # not implemented until Phase 4
        timer.stages_ms["total"] = sum(
            timer.stages_ms[s] for s in ("preprocessing", "retrieval", "fusion", "rerank")
        )
        latency_samples.append(timer.stages_ms)

        ranked_ids = [r.team_id for r in results]
        all_ranked_ids.append(ranked_ids)

        query_metrics = _compute_query_metrics(ranked_ids, record.judgments)
        if not query_metrics:
            logger.warning("skipping %s: no positively-labeled documents", record.query_id)
        else:
            for name, value in query_metrics.items():
                metric_totals.setdefault(name, []).append(value)
            category_metric_totals.setdefault(record.category, {})
            for name, value in query_metrics.items():
                category_metric_totals[record.category].setdefault(name, []).append(value)

        result_dicts = [
            {"team_id": r.team_id, "sport": r.sport, "league": r.league} for r in results
        ]
        diversity_metrics = {
            "intra_list_diversity": intra_list_diversity(result_dicts),
            "league_coverage": league_coverage(result_dicts, all_leagues),
            "sport_coverage": sport_coverage(result_dicts, all_sports),
        }

        per_query.append(
            {
                "query_id": record.query_id,
                "category": record.category,
                "ranking": ranked_ids,
                "metrics": {**query_metrics, **diversity_metrics},
                "latency_ms": dict(timer.stages_ms),
            }
        )

    aggregate_metrics = {name: _mean(values) for name, values in metric_totals.items()}
    aggregate_metrics["catalog_coverage"] = catalog_coverage(
        all_ranked_ids, catalog_size=len(team_summaries)
    )
    category_metrics = {
        category: {name: _mean(values) for name, values in metrics.items()}
        for category, metrics in category_metric_totals.items()
    }
    latency_summary = aggregate_latencies(latency_samples)

    report = build_report(
        experiment_name=f"{model_name}",
        dataset_version=dataset_version(queries_path),
        model_version=model_name,
        config={"top_k": 10, **getattr(retriever, "config", {})},
        per_query=per_query,
        aggregate_metrics=aggregate_metrics,
        category_metrics=category_metrics,
        latency_summary=latency_summary,
    )
    write_report(report, output_path, force=force)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run a retrieval evaluation experiment")
    parser.add_argument("--model", required=True, choices=sorted(MODEL_REGISTRY))
    parser.add_argument("--queries", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_experiment(args.model, args.queries, args.output, force=args.force)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
