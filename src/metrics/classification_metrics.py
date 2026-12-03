"""Day 8 — Step 1: Per-Request Fault Localization Precision/Recall and Per-Hop Dataset Classification Metrics."""

import json
from pathlib import Path
from typing import Any

from src.build_benchmark import (
    BENCHMARK_V1_PATH,
    HUMAN_ANNOTATIONS_V1_PATH,
    build_stratified_benchmark_and_annotations,
    extract_predicted_fault_set_from_rollup,
)
from src.evaluators.llm_judge import DualLayerVoiceJudge
from src.load_calls import load_calls


def compute_per_request_fault_metrics(
    gold_faults: list[str] | set[str],
    predicted_faults: list[str] | set[str],
) -> dict[str, Any]:
    """Compute set-based fault localization Precision, Recall, and F1 for a single Call Request."""
    h_set = set(gold_faults)
    e_set = set(predicted_faults)

    # Clean call where AI also predicted no faults -> perfect alignment
    if not h_set and not e_set:
        return {
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "matched_faults": [],
            "missed_faults": [],
            "false_alarm_faults": [],
        }

    # False alarm on a clean call (H_i is empty, E_i is non-empty)
    if not h_set and e_set:
        return {
            "precision": 0.0,
            "recall": 1.0,
            "f1": 0.0,
            "matched_faults": [],
            "missed_faults": [],
            "false_alarm_faults": sorted(e_set),
        }

    # Missed all faults on a defective call (H_i is non-empty, E_i is empty)
    if h_set and not e_set:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "matched_faults": [],
            "missed_faults": sorted(h_set),
            "false_alarm_faults": [],
        }

    intersection = h_set & e_set
    precision = len(intersection) / len(e_set)
    recall = len(intersection) / len(h_set)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "matched_faults": sorted(intersection),
        "missed_faults": sorted(h_set - e_set),
        "false_alarm_faults": sorted(e_set - h_set),
    }


def compute_binary_classification_metrics(
    y_true_defect: list[bool],
    y_pred_defect: list[bool],
) -> dict[str, Any]:
    """Compute dataset-level Confusion Matrix, Precision, Recall, F1 (Positive class = Defective Call)."""
    if len(y_true_defect) != len(y_pred_defect):
        raise ValueError("y_true_defect and y_pred_defect must have the same length.")

    tp = sum(1 for t, p in zip(y_true_defect, y_pred_defect) if t and p)
    fp = sum(1 for t, p in zip(y_true_defect, y_pred_defect) if not t and p)
    fn = sum(1 for t, p in zip(y_true_defect, y_pred_defect) if t and not p)
    tn = sum(1 for t, p in zip(y_true_defect, y_pred_defect) if not t and not p)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / len(y_true_defect) if y_true_defect else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
    }


def evaluate_benchmark_classification_metrics(
    benchmark_path: Path = BENCHMARK_V1_PATH,
    annotations_path: Path = HUMAN_ANNOTATIONS_V1_PATH,
) -> dict[str, Any]:
    """Evaluate Per-Request Precision/Recall and Per-Hop metrics across the 35-call benchmark."""
    if not benchmark_path.exists() or not annotations_path.exists():
        build_stratified_benchmark_and_annotations(benchmark_path, annotations_path)

    calls = load_calls(benchmark_path)
    annotations = {
        row["call_id"]: row
        for row in (json.loads(line) for line in annotations_path.read_text(encoding="utf-8").splitlines())
    }

    judge = DualLayerVoiceJudge(mode="mock", use_cache=False)

    per_request_rows: list[dict[str, Any]] = []
    y_true_defect_gold: list[bool] = []
    y_pred_defect_ai: list[bool] = []
    y_pred_defect_marker2: list[bool] = []

    transfer_pair_stats: dict[str, dict[str, int]] = {}

    for call in calls:
        cid = call["call_id"]
        ann = annotations[cid]
        gold = ann["adjudicated_gold"]
        marker2 = ann["marker_2"]

        rollup = judge.evaluate_call(call)
        ai_faults = extract_predicted_fault_set_from_rollup(rollup)
        gold_faults = gold["gold_fault_set"]

        # Compare AI vs Adjudicated Gold fault localization, and Marker 2 vs Gold
        ai_vs_gold_loc = compute_per_request_fault_metrics(gold_faults, ai_faults)
        m2_vs_gold_loc = compute_per_request_fault_metrics(gold_faults, marker2["fault_set"])

        hop_bucket = (
            "0_forwards"
            if rollup.total_forwards == 0
            else ("1_forward" if rollup.total_forwards == 1 else "2_plus_forwards")
        )

        per_request_rows.append(
            {
                "call_id": cid,
                "hop_bucket": hop_bucket,
                "total_forwards": rollup.total_forwards,
                "gold_faults": gold_faults,
                "ai_predicted_faults": ai_faults,
                "ai_precision": ai_vs_gold_loc["precision"],
                "ai_recall": ai_vs_gold_loc["recall"],
                "ai_f1": ai_vs_gold_loc["f1"],
                "marker2_precision": m2_vs_gold_loc["precision"],
                "marker2_recall": m2_vs_gold_loc["recall"],
                "marker2_f1": m2_vs_gold_loc["f1"],
            }
        )

        # In QA defect detection, "Positive" = Call Failed (not call_pass)
        y_true_defect_gold.append(not gold["gold_call_pass"])
        y_pred_defect_ai.append(not rollup.call_overall_pass)
        y_pred_defect_marker2.append(not marker2["call_pass"])

        # Track bottleneck transfer pairs (from_agent -> to_agent_or_queue)
        for hj in rollup.handoff_judgments:
            pair_key = f"{hj.from_agent} -> {hj.to_agent_or_queue}"
            if pair_key not in transfer_pair_stats:
                transfer_pair_stats[pair_key] = {"total_transfers": 0, "failed_transfers": 0}
            transfer_pair_stats[pair_key]["total_transfers"] += 1
            if not hj.handoff_overall_pass:
                transfer_pair_stats[pair_key]["failed_transfers"] += 1

    # Aggregate mean Per-Request Precision/Recall across all 35 calls and by Hop Bucket
    def _mean_metrics(rows: list[dict[str, Any]], prefix: str = "ai") -> dict[str, float]:
        n = len(rows) or 1
        return {
            "count": len(rows),
            "mean_per_request_precision": round(sum(r[f"{prefix}_precision"] for r in rows) / n, 4),
            "mean_per_request_recall": round(sum(r[f"{prefix}_recall"] for r in rows) / n, 4),
            "mean_per_request_f1": round(sum(r[f"{prefix}_f1"] for r in rows) / n, 4),
        }

    by_hop_bucket = {
        bucket: _mean_metrics([r for r in per_request_rows if r["hop_bucket"] == bucket], "ai")
        for bucket in ("0_forwards", "1_forward", "2_plus_forwards")
    }

    return {
        "total_calls": len(calls),
        "ai_vs_gold_per_request": _mean_metrics(per_request_rows, "ai"),
        "marker2_vs_gold_per_request": _mean_metrics(per_request_rows, "marker2"),
        "ai_vs_gold_binary_defect_detection": compute_binary_classification_metrics(
            y_true_defect_gold, y_pred_defect_ai
        ),
        "marker2_vs_gold_binary_defect_detection": compute_binary_classification_metrics(
            y_true_defect_gold, y_pred_defect_marker2
        ),
        "by_hop_bucket": by_hop_bucket,
        "transfer_pair_bottlenecks": transfer_pair_stats,
        "per_request_rows": per_request_rows,
    }


if __name__ == "__main__":
    results = evaluate_benchmark_classification_metrics()
    print("=== Day 8 Step 1: Per-Request Fault Localization & Binary Defect Metrics ===")
    print("AI vs. Gold (Per-Request Fault Localization):", results["ai_vs_gold_per_request"])
    print("Marker 2 vs. Gold (Per-Request Fault Localization):", results["marker2_vs_gold_per_request"])
    print("\nBreakdown by Hop Count (AI vs. Gold):")
    for bucket, stats in results["by_hop_bucket"].items():
        print(f"  {bucket:<16}: {stats}")
    print("\nTransfer Pair Bottleneck Analysis:")
    for pair, counts in results["transfer_pair_bottlenecks"].items():
        rate = round(counts["failed_transfers"] / counts["total_transfers"] * 100, 1)
        print(f"  {pair:<42}: {counts['failed_transfers']}/{counts['total_transfers']} failed ({rate}%)")