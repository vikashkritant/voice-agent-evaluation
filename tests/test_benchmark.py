"""Day 7 — Unit tests verifying Stratified Benchmark distribution, SHA-256 integrity, and Human Marker fault sets."""

import json
from pathlib import Path

from schemas.transcript import CallTranscript
from src.build_benchmark import build_stratified_benchmark_and_annotations


def test_stratified_benchmark_distribution_and_sha256_integrity(tmp_path: Path) -> None:
    """Verify 35-call stratified benchmark hits the 9 / 9 / 12 / 5 distribution and computes SHA-256 hashes."""
    bench_file = tmp_path / "benchmark_v1.jsonl"
    ann_file = tmp_path / "human_annotations_v1.jsonl"

    summary = build_stratified_benchmark_and_annotations(
        benchmark_path=bench_file,
        annotations_path=ann_file,
    )

    assert summary["total_benchmark_calls"] == 35
    assert len(summary["benchmark_sha256"]) == 64
    assert len(summary["annotations_sha256"]) == 64

    strata = summary["strata_counts"]
    assert strata["stratum_1_zero_forwards"] == 9          # ~25.7%
    assert strata["stratum_2_one_clean_forward"] == 9      # ~25.7%
    assert strata["stratum_3_multi_forward_failures"] == 12  # ~34.3%
    assert strata["stratum_4_asr_forward_interaction"] == 5  # ~14.3%
    assert summary["gold_passing_calls"] == 18
    assert summary["gold_failing_calls"] == 17

    # Verify every benchmark row deserializes into CallTranscript
    reloaded = [
        CallTranscript.model_validate_json(line)
        for line in bench_file.read_text(encoding="utf-8").splitlines()
    ]
    assert len(reloaded) == 35


def test_human_annotations_contain_structured_fault_sets(tmp_path: Path) -> None:
    """Verify adjudicated_gold records exact per-call fault sets H_i for multi-forward calls."""
    bench_file = tmp_path / "benchmark_v1.jsonl"
    ann_file = tmp_path / "human_annotations_v1.jsonl"
    build_stratified_benchmark_and_annotations(benchmark_path=bench_file, annotations_path=ann_file)

    annotations = {
        row["call_id"]: row
        for row in (json.loads(line) for line in ann_file.read_text(encoding="utf-8").splitlines())
    }

    # Clean call -> empty gold fault set H_i = []
    assert annotations["CALL-1004"]["adjudicated_gold"]["gold_fault_set"] == []
    assert annotations["CALL-1004"]["adjudicated_gold"]["gold_call_pass"] is True

    # 3-forward outage call -> exact localized hop & leg faults
    gold_1010 = annotations["CALL-1010"]["adjudicated_gold"]
    assert gold_1010["gold_call_pass"] is False
    assert gold_1010["gold_fault_set"] == [
        "hop_2:receiver_ignored_handoff_context",
        "leg_2:policy_or_kb_violation",
    ]
    assert gold_1010["gold_defective_agents"] == ["Billing_Bot"]