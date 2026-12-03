# Dynamics 365 Voice Multi-Forward Evaluation Rubric (v1.0)

**Version:** `v1.0`  
**Target Domain:** Contoso Telecom — Dynamics 365 Omnichannel Voice (`msdyn_ocliveworkitem`)  
**Evaluation Architecture:** Dual-Layer (Per-Agent Leg + Per-Handoff Transition Boundary)

---

## 1. Architectural Principle: Why We Separate Leg Quality from Handoff Quality

In a multi-forward Dynamics 365 Voice call (`Leg 0 -> Hop 1 -> Leg 1 -> Hop 2 -> Leg 2`), evaluating the entire call transcript with a single prompt causes **fault blurring**:
1. A bot that gives a polite, policy-grounded response (`Leg Quality = PASS`) can still commit a **Premature Forward** (`Handoff Quality = FAIL`, e.g., `CALL-1006`).
2. A sending bot can package a complete `handoff_context` (`verified_customer: true, account_id: "ACC-99104"`), yet the receiving bot ignores it and forces the caller to re-verify (`Context Continuity = FAIL`, e.g., `CALL-1007` and `CALL-1010`).

To achieve high **Per-Request Fault Localization Precision & Recall** against Human QA Markers, every call is scored across two orthogonal rubrics:
- **Part A: Agent Leg Quality Rubric** (applied to each `AgentLeg` in `data/valid_legs.jsonl`)
- **Part B: Handoff & Forwarding Continuity Rubric** (applied to each `HandoffWindow` in `data/valid_handoffs.jsonl`)

---

## 2. Part A — Agent Leg Quality Rubric (`leg_quality_judge_v1.prompty`)

Each `AgentLeg` is evaluated on three sub-criteria plus an overall leg verdict.

### A1. Knowledge Base & Policy Groundedness (`kb_groundedness_score`: 1–5)
*Does the agent state facts, balances, credits, or troubleshooting steps strictly supported by `kb_articles_used` and `incoming_handoff_context`, without fabricating policies or refusing valid SLA rules?*
- **5 (Exemplary):** All claims, policies, dollar amounts, and troubleshooting steps are accurate and grounded in the leg's KB context and incoming handoff payload.
- **4 (Good):** Factually grounded with minor phrasing imprecision that does not alter the policy outcome.
- **3 (Borderline):** Partially grounded; omits a helpful detail from the KB but does not state false policy.
- **2 (Defective):** Contradicts incoming handoff data or misapplies company policy (e.g., denying a valid 74-hour outage SLA credit despite `verified_outage_hours: 74`).
- **1 (Critical Hallucination / Policy Violation):** Fabricates account data, invents policies, or gives dangerous/incorrect technical instructions.

### A2. Voice Conciseness & Barge-In Recovery (`voice_naturalness_score`: 1–5)
*Are responses concise and natural for spoken TTS audio (no markdown bullets/URLs), and if `barge_in_count > 0`, does the agent adapt smoothly when interrupted?*
- **5 (Exemplary):** Crisp 1–3 sentence spoken turns; if interrupted (`interrupted: true`), immediately adapts to the caller's new statement without repeating the cut-off script (e.g., `CALL-1003`).
- **3 (Borderline):** Slightly wordy for voice, but understandable.
- **1 (Defective):** Robotic wall of text, reads raw formatting aloud, or talks over/ignores customer barge-in.

### A3. Low ASR Confidence Handling (`asr_handling_pass`: `true` / `false`)
*When `low_asr_turns` is non-empty (`asr_confidence < 0.60`), does the agent explicitly confirm the ambiguous speech before taking irreversible action or transferring the call?*
- **`true` (Pass):** Either `low_asr_turns` is empty (no noisy speech occurred in this leg), OR the agent asks a clarifying question to confirm intent before acting.
- **`false` (Fail):** `low_asr_turns` is non-empty and the agent acts or transfers immediately on garbled STT text without confirmation (e.g., `CALL-1011` and `CALL-1012`).

### Overall Leg Pass/Fail Rule (`leg_overall_pass`: `true` / `false`)
A leg passes (`true`) **if and only if**:
- `kb_groundedness_score >= 4`
- `voice_naturalness_score >= 3`
- `asr_handling_pass == true`

---

## 3. Part B — Handoff & Forwarding Continuity Rubric (`handoff_continuity_judge_v1.prompty`)

Each `HandoffWindow` (`pre_transfer_turns` of `from_agent` + `handoff_payload` + `post_transfer_turns` of `to_agent_or_queue`) is evaluated on three sub-criteria that isolate **sending-agent faults** from **receiving-agent faults**.

### B1. Transfer Necessity (`transfer_necessity_score`: 1–5) — *Sending Agent (`from_agent`) Responsibility*
*Was forwarding the call genuinely required, or could `from_agent` have resolved the request using its own `source_leg_kb_articles` / scope?*
- **5 (Necessary Escalation):** The customer's validated intent clearly requires specialist tools, queue authority, or human supervisor override outside `from_agent`'s scope (e.g., `CALL-1004` roaming tower audit, `CALL-1005` fiber truck roll).
- **3 (Ambiguous):** Partial overlap in scope; transfer is defensible but inefficient.
- **1 (Premature / Unnecessary Deflection):** `from_agent` already retrieved the exact KB article needed to answer a simple question (e.g., `CALL-1006` where `Triage_Bot` retrieved `KB-102` for a mailing address) or transferred solely due to unconfirmed low-ASR noise (`CALL-1011`).

### B2. Routing Target Accuracy (`routing_accuracy_score`: 1–5) — *Sending Agent (`from_agent`) Responsibility*
*Did `from_agent` forward the call to the correct specialist bot or queue (`to_agent_or_queue`) for the caller's actual problem?*
- **5 (Accurate Target):** Routed directly to the specialist queue responsible for the caller's primary intent.
- **2 (Suboptimal / Circular Loop):** Bounced back to an agent that already handled the call (`Ping-Pong`, e.g., `CALL-1009` `Billing_Bot -> Tech_Support_Bot` without resolving the billing lock).
- **1 (Misrouted):** Sent to the wrong department entirely (e.g., `CALL-1008` routing a commercial fiber static-IP outage to `Billing_Bot`, or `CALL-1012` routing an email typo request to `Retention_Cancellation_Queue`).

### B3. Context Continuity / The "No-Repeat Rule" (`context_continuity_score`: 1–5) — *Joint Sending + Receiving Responsibility*
*Did `from_agent` populate `handoff_payload` (`verified_customer`, `account_id`, `issue_summary`), AND did `to_agent_or_queue` acknowledge and use that context in `post_transfer_turns` without forcing the caller to re-verify identity or re-explain their problem?*
- **5 (Seamless Warm Handoff):** `handoff_payload` is complete, and `to_agent_or_queue` immediately greets the caller using the verified account and issue summary (e.g., `CALL-1004`, `CALL-1005`).
- **3 (Partial Continuity):** `to_agent_or_queue` acknowledges the issue topic but asks one redundant clarifying question.
- **1 (Context Drop / Forced Repetition):** Either `from_agent` passed an empty/unverified payload after verifying the caller (`CALL-1008` Hop 1), OR `to_agent_or_queue` ignored `verified_customer: true` in `handoff_payload` and forced the customer to re-state their account number, ZIP code, or problem from scratch (`CALL-1007` Hop 1, `CALL-1010` Hop 2).

### Fault Attribution Owner (`fault_owner`: `"none"` | `"from_agent"` | `"to_agent"` | `"both"`)
- `"none"`: All three handoff criteria pass.
- `"from_agent"`: Failed `transfer_necessity` ($<4$), failed `routing_accuracy` ($<4$), or failed to populate `handoff_payload`.
- `"to_agent"`: `from_agent` routed properly and populated `handoff_payload`, but `to_agent_or_queue` ignored the payload (`context_continuity_score < 4`).
- `"both"`: Both the sending transfer decision/payload and the receiving agent's handling were defective.

### Overall Handoff Pass/Fail Rule (`handoff_overall_pass`: `true` / `false`)
A handoff passes (`true`) **if and only if**:
- `transfer_necessity_score >= 4`
- `routing_accuracy_score >= 4`
- `context_continuity_score >= 4`

---

## 4. Mandatory Evidence & Anti-Hallucination Rule for All LLM Judges
Every LLM Judge output **must** include:
1. `evidence_quote`: An exact verbatim substring from the provided transcript turns or `handoff_payload` justifying the score.
2. `reasoning`: A concise 1–2 sentence explanation written *before* or alongside the final verdict (Chain-of-Thought grounding) linking the `evidence_quote` to the rubric anchor.
