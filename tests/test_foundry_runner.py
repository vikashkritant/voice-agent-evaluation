"""Day 5 — Step 3: Unit tests for Foundry input preparation and Whole-Call vs. Sliced evaluation comparison."""

import json
from pathlib import Path

from src.foundry.run_evaluation import (
    prepare_foundry_leg_row,
    run_whole_call_vs_sliced_comparison,
)
from src.validate_data import build_validated_datasets


def test_prepare_foundry_leg_row_maps_required_columns() -> None:
    """Verify AgentLeg maps cleanly to customer_query, leg_context, and agent_response for Foundry EvaluatorConfig."""
    legs, _ = build_validated_datasets()
    row = prepare_foundry_leg_row(legs[0])

    assert row["call_id"] == "CALL-1001"
    assert row["leg_id"] == "CALL-1001_leg_0"
    assert "ACC-10492" in row["customer_query"]
    assert "64 dollars and 50 cents" in row["agent_response"]

    parsed_ctx = json.loads(row["leg_context"])
    assert parsed_ctx["agent_id"] == "Triage_Bot"
    assert parsed_ctx["kb_articles_used"] == ["KB-101"]


def test_whole_call_vs_sliced_comparison_proves_hero_recovery_masking(tmp_path: Path) -> None:
    """Done-When Test: Prove that naive whole-call evaluation masks mid-call handoff/leg failures."""
    output_file = tmp_path / "foundry_sample_output.json"
    report = run_whole_call_vs_sliced_comparison(output_path=output_file)

    assert output_file.exists()
    summary = report["summary"]
    assert summary["total_calls_evaluated"] == 12
    assert summary["total_legs_evaluated"] == 28
    assert summary["true_passing_calls"] == 5
    assert summary["true_failing_calls"] == 7

    # Naive whole-call evaluation falsely passes 6 calls where a later agent rescued the caller
    assert summary["naive_whole_call_false_passes"] == 6
    assert "CALL-1010" in summary["masked_failure_call_ids"]
    assert "CALL-1007" in summary["masked_failure_call_ids"]