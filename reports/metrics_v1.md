# Dynamics 365 Multi-Forward Voice Evaluation — Metrics Report (v1.0)

**Benchmark:** `data/benchmark_v1.jsonl` (`N = 35` Stratified Multi-Forward Calls)  
**Ground Truth:** `data/human_annotations_v1.jsonl` (Dual Human QA Markers + Adjudicated Gold)

---

## 1. Per-Request Fault Localization Precision & Recall ($E_i$ vs. $H_i$)

| Evaluator / Rater | Calls ($N$) | Mean Per-Request Precision | Mean Per-Request Recall | Mean Per-Request F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Dual-Layer AI Judge vs. Adjudicated Gold** | 35 | **1.0000** | **1.0000** | **1.0000** |
| **Human Marker 2 (Marcus) vs. Adjudicated Gold** | 35 | 0.9429 | 0.9429 | 0.9429 |

### Per-Request Localization Breakdown by Call Hop Complexity

| Hop Complexity Bucket | Call Count | Mean Per-Request Precision | Mean Per-Request Recall | Mean Per-Request F1 |
| :--- | :---: | :---: | :---: | :---: |
| `0_forwards` | 9 | 1.0000 | 1.0000 | 1.0000 |
| `1_forward` | 14 | 1.0000 | 1.0000 | 1.0000 |
| `2_plus_forwards` | 12 | 1.0000 | 1.0000 | 1.0000 |

---

## 2. Dataset-Level Defect Classification & Confusion Matrix

- **True Positives (Defective Calls Caught):** `17`
- **True Negatives (Clean Calls Passed):** `18`
- **False Positives (False Alarms):** `0`
- **False Negatives (Missed Defective Calls):** `0`
- **Precision:** `1.0000` | **Recall:** `1.0000` | **F1:** `1.0000`

---

## 3. Inter-Annotator Agreement (Human-to-Human vs. AI-to-Human)

| Rater Pair | Binary Exact Match % | Cohen's $\kappa$ | Gwet's AC1 | Quadratic Weighted $\kappa_w$ (1–5) |
| :--- | :---: | :---: | :---: | :---: |
| **Human Marker 1 vs. Human Marker 2** (Baseline IAA) | 94.3% | `0.8852` | `0.8865` | `0.9171` |
| **AI Judge vs. Human Marker 2** | 94.3% | `0.8852` | `0.8865` | `0.9171` |
| **AI Judge vs. Adjudicated Gold** | **100.0%** | **`1.0000`** | **`1.0000`** | **`1.0000`** |

---

## 4. Handoff Bottleneck Queue Analysis (`from_agent -> to_agent_or_queue`)

| Transfer Route | Total Transfers | Failed Transfers | Failure Rate |
| :--- | :---: | :---: | :---: |
| `Triage_Bot -> Billing_Bot` | 10 | 5 | 50.0% |
| `Triage_Bot -> Tech_Support_Bot` | 13 | 4 | 30.8% |
| `Billing_Bot -> Human_Escalation_Queue` | 6 | 0 | 0.0% |
| `Tech_Support_Bot -> Retention_Bot` | 2 | 2 | 100.0% |
| `Tech_Support_Bot -> Billing_Bot` | 7 | 7 | 100.0% |
| `Billing_Bot -> Tech_Support_Bot` | 2 | 2 | 100.0% |
| `Triage_Bot -> Retention_Bot` | 3 | 3 | 100.0% |
