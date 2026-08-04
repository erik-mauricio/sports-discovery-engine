"""Tests for experiment report building and writing in runners/report.py."""

import pytest

from backend.evaluation.runners.report import build_report, write_report


def _sample_report():
    return build_report(
        experiment_name="test_v1",
        dataset_version="v1",
        model_version="tfidf_v1",
        config={},
        per_query=[],
        aggregate_metrics={},
        category_metrics={},
        latency_summary={},
    )


def test_write_report_creates_file(tmp_path):
    """write_report creates the JSON report file at the given path."""
    output_path = tmp_path / "report.json"
    write_report(_sample_report(), output_path)
    assert output_path.exists()


def test_write_report_refuses_overwrite_without_force(tmp_path):
    """write_report raises FileExistsError if the output path already exists and force is not set."""
    output_path = tmp_path / "report.json"
    write_report(_sample_report(), output_path)
    with pytest.raises(FileExistsError):
        write_report(_sample_report(), output_path)


def test_write_report_overwrites_with_force(tmp_path):
    """write_report overwrites an existing file when force=True."""
    output_path = tmp_path / "report.json"
    write_report(_sample_report(), output_path)
    write_report(_sample_report(), output_path, force=True)
    assert output_path.exists()
