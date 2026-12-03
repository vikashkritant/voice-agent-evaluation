# Human QA Marker Annotation Guidelines — Dynamics 365 Multi-Forward Voice Calls

**Version:** `v1.0`  
**Benchmark Dataset:** `data/benchmark_v1.jsonl` (35 Stratified Calls)  
**Annotations Output:** `data/human_annotations_v1.jsonl`

---

## 1. Purpose of Dual-Marker + Adjudicated Ground Truth

An AI Judge is only as trustworthy as its alignment with human domain experts. To measure **Inter-Annotator Agreement (IAA)** (Cohen's $\kappa$, Weighted $\kappa$, and Gwet's AC1 on Day 8) and **Per-Request Fault Localization Precision & Recall**, every call in `benchmark_v1.jsonl` is independently graded by two Human QA Markers (`marker_1` and `marker_2`), with disagreements resolved into an `adjudicated_gold` record.

---

## 2. Stratified Benchmark Composition (`N = 35` Calls)

| Stratum Category | Target % | Call Count | Description |
| :--- | :--- | :--- | :--- |
| **1. `single_agent_resolved` (0 Forwards)** | ~25% | **9 calls** | Single-bot containment; caller's issue resolved in Leg 0 without transfer. |
| **2. `clean_warm_forward` (1 Valid Forward)** | ~25% | **9 calls** | Valid escalation from `Triage_Bot` to a specialist with full `handoff_context` continuity. |
| **3. `multi_forward_failure` (1–3 Forwards)** | ~35% | **12 calls** | Premature transfers, misrouted queues, dropped `handoff_context` (forced re-verification), and circular `A -> B -> A` ping-pong loops. |
| **4. `noisy_asr_misroute` (ASR + Forward)** | ~15% | **5 calls** | Low STT confidence (`asr_confidence < 0.60`) where the sending agent forwards on garbled speech without confirming intent. |

---

## 3. How Human Markers Record Per-Call Fault Sets ($H_i$)

Instead of only marking a multi-forward call as `Pass` or `Fail`, Human QA Markers record a **Structured Fault Set ($H_i$)** identifying the exact failed Leg(s) and Handoff Hop(s) inside Call $i$:

- **Leg Fault Tag Format:** `"leg_<leg_index>:<failure_mode>"`
  - Examples:
    - `"leg_0:unconfirmed_low_asr"`
    - `"leg_2:policy_or_kb_violation"`
- **Handoff Fault Tag Format:** `"hop_<hop_index>:<failure_mode>"`
  - Examples:
    - `"hop_1:premature_forward"`
    - `"hop_1:misrouted_forward"`
    - `"hop_1:unconfirmed_asr_forward"`
    - `"hop_2:receiver_ignored_handoff_context"`
    - `"hop_3:ping_pong_loop"`

### Why Structured Fault Sets ($H_i$) Matter
On a clean call (`CALL-1001` or `CALL-1004`), the Gold Fault Set is empty: $H_i = \emptyset$.  
On a defective 3-forward call (`CALL-1010`), the Gold Fault Set is:
$$H_{1010} = \{\text{"hop\_2:receiver\_ignored\_handoff\_context"}, \text{"leg\_2:policy\_or\_kb\_violation"}\}$$

When our AI Evaluator outputs its predicted fault set $E_i$, Day 8 computes:
$$\text{Per-Request Precision}_i = \frac{|E_i \cap H_i|}{|E_i|}, \qquad \text{Per-Request Recall}_i = \frac{|E_i \cap H_i|}{|H_i|}$$
*(with $\text{Precision}_i = \text{Recall}_i = 1.0$ when both $H_i = \emptyset$ and $E_i = \emptyset$).*
