"""Day 8 — Step 2: Inter-Annotator Agreement (Cohen's Kappa, Quadratic Weighted Kappa, and Gwet's AC1)."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.build_benchmark import (
    BENCHMARK_V1_PATH,
    HUMAN_ANNOTATIONS_V1_PATH,
    build_stratified_benchmark_and_annotations,
)
from src.evaluators.llm_judge import DualLayerVoiceJudge
from src.load_calls import DATA_PATH, load_calls
from src.metrics.classification_metrics import evaluate_benchmark_classification_metrics

REPORTS_DIR = DATA_PATH.parent / "reports"
DEFAULT_METRICS_REPORT_PATH = REPORTS_DIR / "metrics_v1.md"


def compute_exact_match(rater_a: Sequence[Any], rater_b: Sequence[Any]) -> float:
    """Compute raw percent agreement p_o between two raters."""
    if len(rater_a) != len(rater_b) or not rater_a:
        raise ValueError("Rater sequences must be non-empty and of equal length.")
    matches = sum(1 for a, b in zip(rater_a, rater_b) if a == b)
    return round(matches / len(rater_a), 4)


def compute_cohens_kappa(rater_a: Sequence[Any], rater_b: Sequence[Any]) -> float:
    """Compute unweighted Cohen's Kappa: (p_o - p_e) / (1 - p_e)."""
    if len(rater_a) != len(rater_b) or not rater_a:
        raise ValueError("Rater sequences must be non-empty and of equal length.")

    n = len(rater_a)
    categories = sorted(set(rater_a) | set(rater_b))
    p_o = sum(1 for a, b in zip(rater_a, rater_b) if a == b) / n

    p_e = 0.0
    for cat in categories:
        prob_a = sum(1 for a in rater_a if a == cat) / n
        prob_b = sum(1 for b in rater_b if b == cat) / n
        p_e += prob_a * prob_b

    if abs(1.0 - p_e) < 1e-12:
        return 1.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def compute_quadratic_weighted_kappa(
    rater_a: Sequence[int],
    rater_b: Sequence[int],
    min_rating: int = 1,
    max_rating: int = 5,
) -> float:
    """Compute Quadratic Weighted Kappa for ordinal 1-5 rubric scores."""
    if len(rater_a) != len(rater_b) or not rater_a:
        raise ValueError("Rater sequences must be non-empty and of equal length.")

    n = len(rater_a)
    levels = list(range(min_rating, max_rating + 1))
    span = float(max_rating - min_rating)
    if span <= 0:
        raise ValueError("max_rating must be greater than min_rating.")

    hist_a = {k: sum(1 for a in rater_a if a == k) for k in levels}
    hist_b = {k: sum(1 for b in rater_b if b == k) for k in levels}

    weighted_obs_disagreement = 0.0
    for a, b in zip(rater_a, rater_b):
        w = ((a - b) ** 2) / (span**2)
        weighted_obs_disagreement += w / n

    weighted_exp_disagreement = 0.0
    for i in levels:
        for j in levels:
            w = ((i - j) ** 2) / (span**2)
            e_prob = (hist_a[i] / n) * (hist_b[j] / n)
            weighted_exp_disagreement += w * e_prob

    if weighted_exp_disagreement < 1e-12:
        return 1.0
    return round(1.0 - (weighted_obs_disagreement / weighted_exp_disagreement), 4)


def compute_gwets_ac1(rater_a: Sequence[Any], rater_b: Sequence[Any]) -> float:
    """Compute Gwet's AC1 (robust to skewed class prevalence / the 'Kappa Paradox')."""
    if len(rater_a) != len(rater_b) or not rater_a:
        raise ValueError("Rater sequences must be non-empty and of equal length.")

    n = len(rater_a)
    categories = sorted(set(rater_a) | set(rater_b))
    q = len(categories)
    if q <= 1:
        return 1.0

    p_o = sum(1 for a, b in zip(rater_a, rater_b) if a == b) / n

    # Average marginal probability pi_k across both raters for each category k
    sum_pi_complement = 0.0
    for cat in categories:
        pi_k = (sum(1 for a in rater_a if a == cat) + sum(1 for b in rater_b if b == cat)) / (2.0 * n)
        sum_pi_complement += pi_k * (1.0 - pi_k)

    p_e_ac1 = sum_pi_complement / (q - 1.0)
    if abs(1.0 - p_e_ac1) < 1e-12:
        return 1.0
    return round((p_o - p_e_ac1) / (1.0 - p_e_ac1), 4)


def evaluate_benchmark_agreement(
    benchmark_path: Path = BENCHMARK_V1_PATH,
    annotations_path: Path = HUMAN_ANNOTATIONS_V1_PATH,
) -> dict[str, Any]:
    """Compute Human-to-Human and AI-to-Human IAA metrics across the 35-call benchmark."""
    if not benchmark_path.exists() or not annotations_path.exists():
        build_stratified_benchmark_and_annotations(benchmark_path, annotations_path)

    calls = load_calls(benchmark_path)
    annotations = {
        row["call_id"]: row
        for row in (json.loads(line) for line in annotations_path.read_text(encoding="utf-8").splitlines())
    }

    judge = DualLayerVoiceJudge(mode="mock", use_cache=False)

    m1_pass, m2_pass, gold_pass, ai_pass = [], [], [], []
    m1_score, m2_score, gold_score, ai_score = [], [], [], []

    for call in calls:
        ann = annotations[call["call_id"]]
        rollup = judge.evaluate_call(call)
        fault_count = len(rollup.failed_leg_ids) + len(rollup.failed_handoff_ids)
        ai_ordinal = 5 if rollup.call_overall_pass else (2 if fault_count == 1 else 1)

        m1_pass.append(ann["marker_1"]["call_pass"])
        m2_pass.append(ann["marker_2"]["call_pass"])
        gold_pass.append(ann["adjudicated_gold"]["gold_call_pass"])
        ai_pass.append(rollup.call_overall_pass)

        m1_score.append(ann["marker_1"]["overall_quality_score"])
        m2_score.append(ann["marker_2"]["overall_quality_score"])
        gold_score.append(ann["adjudicated_gold"]["gold_quality_score"])
        ai_score.append(ai_ordinal)

    def _pair_summary(
        pass_a: list[bool],
        pass_b: list[bool],
        score_a: list[int],
        score_b: list[int],
    ) -> dict[str, float]:
        return {
            "binary_exact_match": compute_exact_match(pass_a, pass_b),
            "cohens_kappa": compute_cohens_kappa(pass_a, pass_b),
            "gwets_ac1": compute_gwets_ac1(pass_a, pass_b),
            "quadratic_weighted_kappa_1_to_5": compute_quadratic_weighted_kappa(score_a, score_b),
        }

    return {
        "human_marker1_vs_marker2": _pair_summary(m1_pass, m2_pass, m1_score, m2_score),
        "ai_judge_vs_marker2": _pair_summary(ai_pass, m2_pass, ai_score, m2_score),
        "ai_judge_vs_adjudicated_gold": _pair_summary(ai_pass, gold_pass, ai_score, gold_score),
    }


def generate_metrics_report_markdown(output_path: Path = DEFAULT_METRICS_REPORT_PATH) -> Path:
    """Generate reports/metrics_v1.md combining Per-Request Precision/Recall and Human-AI Agreement."""
    cls_metrics = evaluate_benchmark_classification_metrics()
    iaa_metrics = evaluate_benchmark_agreement()

    ai_pr = cls_metrics["ai_vs_gold_per_request"]
    m2_pr = cls_metrics["marker2_vs_gold_per_request"]
    bin_ai = cls_metrics["ai_vs_gold_binary_defect_detection"]

    h_vs_h = iaa_metrics["human_marker1_vs_marker2"]
    ai_vs_m2 = iaa_metrics["ai_judge_vs_marker2"]
    ai_vs_gold = iaa_metrics["ai_judge_vs_adjudicated_gold"]

    lines = [
        "# Dynamics 365 Multi-Forward Voice Evaluation — Metrics Report (v1.0)",
        "",
        "**Benchmark:** `data/benchmark_v1.jsonl` (`N = 35` Stratified Multi-Forward Calls)  ",
        "**Ground Truth:** `data/human_annotations_v1.jsonl` (Dual Human QA Markers + Adjudicated Gold)",
        "",
        "---",
        "",
        "## 1. Per-Request Fault Localization Precision & Recall ($E_i$ vs. $H_i$)",
        "",
        "| Evaluator / Rater | Calls ($N$) | Mean Per-Request Precision | Mean Per-Request Recall | Mean Per-Request F1 |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| **Dual-Layer AI Judge vs. Adjudicated Gold** | {ai_pr['count']} | **{ai_pr['mean_per_request_precision']:.4f}** | **{ai_pr['mean_per_request_recall']:.4f}** | **{ai_pr['mean_per_request_f1']:.4f}** |",
        f"| **Human Marker 2 (Marcus) vs. Adjudicated Gold** | {m2_pr['count']} | {m2_pr['mean_per_request_precision']:.4f} | {m2_pr['mean_per_request_recall']:.4f} | {m2_pr['mean_per_request_f1']:.4f} |",
        "",
        "### Per-Request Localization Breakdown by Call Hop Complexity",
        "",
        "| Hop Complexity Bucket | Call Count | Mean Per-Request Precision | Mean Per-Request Recall | Mean Per-Request F1 |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for bucket, stats in cls_metrics["by_hop_bucket"].items():
        lines.append(
            f"| `{bucket}` | {stats['count']} | {stats['mean_per_request_precision']:.4f} | "
            f"{stats['mean_per_request_recall']:.4f} | {stats['mean_per_request_f1']:.4f} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Dataset-Level Defect Classification & Confusion Matrix",
            "",
            f"- **True Positives (Defective Calls Caught):** `{bin_ai['tp']}`",
            f"- **True Negatives (Clean Calls Passed):** `{bin_ai['tn']}`",
            f"- **False Positives (False Alarms):** `{bin_ai['fp']}`",
            f"- **False Negatives (Missed Defective Calls):** `{bin_ai['fn']}`",
            f"- **Precision:** `{bin_ai['precision']:.4f}` | **Recall:** `{bin_ai['recall']:.4f}` | **F1:** `{bin_ai['f1']:.4f}`",
            "",
            "---",
            "",
            "## 3. Inter-Annotator Agreement (Human-to-Human vs. AI-to-Human)",
            "",
            "| Rater Pair | Binary Exact Match % | Cohen's $\\kappa$ | Gwet's AC1 | Quadratic Weighted $\\kappa_w$ (1–5) |",
            "| :--- | :---: | :---: | :---: | :---: |",
            f"| **Human Marker 1 vs. Human Marker 2** (Baseline IAA) | {h_vs_h['binary_exact_match']*100:.1f}% | `{h_vs_h['cohens_kappa']:.4f}` | `{h_vs_h['gwets_ac1']:.4f}` | `{h_vs_h['quadratic_weighted_kappa_1_to_5']:.4f}` |",
            f"| **AI Judge vs. Human Marker 2** | {ai_vs_m2['binary_exact_match']*100:.1f}% | `{ai_vs_m2['cohens_kappa']:.4f}` | `{ai_vs_m2['gwets_ac1']:.4f}` | `{ai_vs_m2['quadratic_weighted_kappa_1_to_5']:.4f}` |",
            f"| **AI Judge vs. Adjudicated Gold** | **{ai_vs_gold['binary_exact_match']*100:.1f}%** | **`{ai_vs_gold['cohens_kappa']:.4f}`** | **`{ai_vs_gold['gwets_ac1']:.4f}`** | **`{ai_vs_gold['quadratic_weighted_kappa_1_to_5']:.4f}`** |",
            "",
            "---",
            "",
            "## 4. Handoff Bottleneck Queue Analysis (`from_agent -> to_agent_or_queue`)",
            "",
            "| Transfer Route | Total Transfers | Failed Transfers | Failure Rate |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )

    for pair, counts in cls_metrics["transfer_pair_bottlenecks"].items():
        rate = counts["failed_transfers"] / counts["total_transfers"] * 100
        lines.append(
            f"| `{pair}` | {counts['total_transfers']} | {counts['failed_transfers']} | {rate:.1f}% |"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


if __name__ == "__main__":
    iaa = evaluate_benchmark_agreement()
    report_path = generate_metrics_report_markdown()
    print("=== Day 8 Step 2: Inter-Annotator Agreement (IAA) Summary ===")
    print(json.dumps(iaa, indent=2))
    print(f"\nGenerated Markdown Report -> {report_path}")