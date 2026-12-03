"""Day 8 — Step 3: Unit tests for Per-Request Precision/Recall, Confusion Matrix, Cohen's Kappa, Weighted Kappa, and Gwet's AC1."""

from pathlib import Path

from src.metrics.agreement import (
    compute_cohens_kappa,
    compute_exact_match,
    compute_gwets_ac1,
    compute_quadratic_weighted_kappa,
    evaluate_benchmark_agreement,
    generate_metrics_report_markdown,
)
from src.metrics.classification_metrics import (
    compute_binary_classification_metrics,
    compute_per_request_fault_metrics,
    evaluate_benchmark_classification_metrics,
)


def test_per_request_fault_localization_precision_and_recall() -> None:
    """Verify set-based Per-Request Precision & Recall across exact, partial, false-alarm, and clean cases."""
    # 1. Clean call (both empty) -> Precision=1.0, Recall=1.0, F1=1.0
    clean = compute_per_request_fault_metrics([], [])
    assert clean["precision"] == 1.0 and clean["recall"] == 1.0 and clean["f1"] == 1.0

    # 2. Partial match on a 3-forward call:
    # Human found 2 faults; AI found 1 of those 2 plus 1 false alarm -> Precision=0.5, Recall=0.5, F1=0.5
    partial = compute_per_request_fault_metrics(
        gold_faults=["hop_2:receiver_ignored_handoff_context", "leg_2:policy_or_kb_violation"],
        predicted_faults=["hop_2:receiver_ignored_handoff_context", "hop_1:premature_forward"],
    )
    assert partial["precision"] == 0.5
    assert partial["recall"] == 0.5
    assert partial["f1"] == 0.5
    assert partial["matched_faults"] == ["hop_2:receiver_ignored_handoff_context"]
    assert partial["missed_faults"] == ["leg_2:policy_or_kb_violation"]
    assert partial["false_alarm_faults"] == ["hop_1:premature_forward"]


def test_binary_classification_confusion_matrix() -> None:
    """Verify TP, FP, FN, TN, Precision, Recall, and F1 calculation."""
    y_true = [True, True, False, False]
    y_pred = [True, False, False, False]  # 1 TP, 0 FP, 1 FN, 2 TN

    res = compute_binary_classification_metrics(y_true, y_pred)
    assert res["tp"] == 1 and res["fp"] == 0 and res["fn"] == 1 and res["tn"] == 2
    assert res["precision"] == 1.0
    assert res["recall"] == 0.5
    assert res["f1"] == 0.6667


def test_kappa_paradox_vs_gwets_ac1_and_weighted_kappa() -> None:
    """Prove why Gwet's AC1 remains stable on skewed 95% pass-rate data where Cohen's Kappa collapses."""
    # 20 calls: 18 agreed PASS, 1 Rater A FAIL, 1 Rater B FAIL -> 90% Exact Match!
    rater_a = [True] * 18 + [True, False]
    rater_b = [True] * 18 + [False, True]

    exact = compute_exact_match(rater_a, rater_b)
    kappa = compute_cohens_kappa(rater_a, rater_b)
    ac1 = compute_gwets_ac1(rater_a, rater_b)

    assert exact == 0.90
    # The Kappa Paradox: despite 90% agreement, Cohen's Kappa is negative (-0.0526)!
    assert kappa < 0.0
    # Gwet's AC1 properly reflects the high 89% chance-corrected agreement!
    assert ac1 > 0.85

    # Quadratic Weighted Kappa: small 1-point ordinal differences should still yield high agreement (>0.80)
    scores_a = [5, 5, 4, 2, 1]
    scores_b = [5, 4, 4, 2, 1]
    w_kappa = compute_quadratic_weighted_kappa(scores_a, scores_b)
    assert w_kappa > 0.90


def test_benchmark_metrics_and_report_generation(tmp_path: Path) -> None:
    """Verify end-to-end 35-call metrics evaluation and markdown report generation."""
    cls_res = evaluate_benchmark_classification_metrics()
    iaa_res = evaluate_benchmark_agreement()

    assert cls_res["total_calls"] == 35
    assert cls_res["ai_vs_gold_per_request"]["mean_per_request_f1"] == 1.0
    assert iaa_res["human_marker1_vs_marker2"]["cohens_kappa"] > 0.80

    report_file = tmp_path / "metrics_v1.md"
    generate_metrics_report_markdown(output_path=report_file)
    assert report_file.exists()
    assert "Per-Request Fault Localization Precision & Recall" in report_file.read_text(encoding="utf-8")