# Production AI & Voice Agent Evaluation Engineering — 10-Day Ramp-Up Plan (v2.1 - Multi-Forward Call Architecture)

**Owner:** Vikash Kumar (Associate Principal – Architecture)  
**Plan Created / Revised:** 13 November 2026 (v2.1 — Updated with Multi-Forward Call Handoff Evaluation & Why Built-in D365 Eval Failed)  
**Target:** Hit the ground running as an AI Evaluation & Prompt Engineering Architect when client onboarding begins in 10 days.  
**Available Environment:** Azure AI Foundry R&D subscription with **US$150 credit** + Local Python environment.  
**Not Yet Available:** Microsoft Dynamics 365 Customer Service (Voice Channel) access & real customer transcripts.

---

## 1. Mission, Role Nuances, and Project Context

The client project focuses on **production prompt/instruction engineering** and **automated response quality evaluation** for AI voice agents handling hundreds of customer calls daily via the **Microsoft Dynamics 365 Voice Channel** (Omnichannel for Customer Service / Copilot Studio / Azure Speech STT/TTS).

### Critical Project Insight: The "Multiple Call Forward" Problem
From the Project Manager: **The core pain point occurs when a single customer call undergoes multiple call forwards/transfers across different agents/queues**, and **the built-in Dynamics 365 evaluation agent failed to handle this effectively**, prompting the custom Azure AI Foundry solution.

#### Why Built-in Dynamics 365 / Copilot Studio Evaluation Fails on Multi-Forward Calls:
1. **Flat-Blob Transcript Collapse (No Per-Leg Attribution):** Out-of-the-box evaluators score the entire phone call as one giant conversation. When Call #105 passes through `Triage_Bot -> Billing_Bot -> Retention_Bot -> Human_Agent`, a single whole-call score cannot tell *which* agent failed or *which* prompt needs fixing.
2. **Blindness to Context Drop ("Don't Make Me Repeat Myself"):** When Agent A forwards to Agent B, Agent A is supposed to pass a structured `handoff_context` (verified identity, account number, stated intent). If Agent B asks the caller *"Can I have your account number and how can I help you today?"* all over again, looked at in isolation Agent B seems polite—but across the transfer boundary it is a **severe CX failure (Context Continuity Violation)**.
3. **Ping-Pong & Premature Forwarding:** Built-in evaluators struggle to evaluate **Transfer Validity**:
   - *Premature Forward:* Did Agent A forward the call even though the answer was in Agent A's Knowledge Base?
   - *Wrong Target Queue (Misroute):* Did Agent A forward a technical outage call to the Billing queue, forcing a second forward?
   - *Circular / Ping-Pong Forward:* `Bot A -> Bot B -> Bot A`.
4. **Prompt Version Mix-ups:** In a multi-forward call, Leg 1 (`Triage_Bot` v2.1), Leg 2 (`Billing_Bot` v1.4), and Leg 3 (`Retention_Bot` v3.0) are controlled by **different system prompts**. Evaluating the call requires **Hierarchical Evaluation**:
   - **Turn-Level** (single utterance & response)
   - **Leg / Segment-Level** (one specific agent's slice of the call, tied to that agent's prompt version)
   - **Handoff / Transition-Level** (evaluating the forward decision + context preservation between Leg $k$ and Leg $k+1$)
   - **End-to-End Call-Level** (overall customer journey & resolution)

### Four Core Pillars of Your Role
1. **Production Prompt & Instruction Engineering (Two-Layer + Multi-Agent Handoffs):**
   - **Layer A — Voice Agent & Handoff Instructions:** Engineering and versioning agent system prompts (routing rules, when to resolve vs. forward, generating structured warm-handoff summaries, consuming prior agent context without re-asking the customer) and replaying historical call legs to explain why an output or routing decision changed.
   - **Layer B — Evaluator (LLM-as-a-Judge) Prompts:** Engineering deterministic, rubric-anchored evaluation prompts using `.prompty` specifications for Leg-level quality and Handoff-boundary quality.
2. **Azure AI Foundry Evaluation Workflows & Custom Evaluators:**
   - Using the `azure-ai-evaluation` Python SDK (`evaluate()` API), built-in agent evaluators (`IntentResolutionEvaluator`, `TaskAdherenceEvaluator`, `GroundednessEvaluator`, `RelevanceEvaluator`), and custom Python + Prompty evaluators for **Multi-Forward Call Graphs** logged to Azure AI Foundry.
3. **Evaluation & Measurement (Benchmark Sets, Human Agreement, Per-Request Precision/Recall):**
   - Calibrating AI evaluators against **Human Markers (QA Reviewers)**.
   - Computing **both** dataset-level per-criterion Precision/Recall/F1 **and** **per-request (per-call / per-leg) Precision/Recall** across multi-checkpoint rubrics (e.g., which specific leg or transfer failed in a 3-forward call).
   - Measuring Inter-Annotator Agreement (Cohen's Kappa $\kappa$, Weighted Kappa, and Gwet's AC1).
4. **Dynamics 365 Voice-Specific Quality Assessment:**
   - Accounting for **ASR (Speech-to-Text) noise** (homophones, cutoffs, disfluencies, barge-in overlaps) and **Multi-Forward Telemetry** (`transfer_reason`, `source_agent_id`, `target_queue`, `handoff_summary_payload`).

> **Important Security Boundary:** During this 10-day ramp-up, Dynamics 365 and client call transcripts are unavailable. All exercises must use synthetic, fictional transcripts simulating D365 Voice multi-forward schemas. Never upload client PII/PCI/PHI to a personal R&D subscription.

---

## 2. Leveraging Your Architect Profile (C# / .NET + MTech Data Science -> Python AI Eval)

Your resume shows **18 years of enterprise architecture (.NET Core, C#, DDD, CQRS, Azure DevOps)**, an **MTech in Data Science (BITS Pilani)**, **Microsoft AI-102**, and **Claude Certified Architect (CCA-F)**.

**How to accelerate your Python ramp-up in 10 days:**
- **Do not re-learn Data Science math from scratch:** Thanks to your MTech in Data Science, you already understand confusion matrices, precision/recall, and statistical distributions. Focus 100% on implementing them cleanly in Python (`scikit-learn`, `pandas`) for LLM judge calibration.
- **Map Python idioms directly to your C# / .NET mental model:**

| C# / .NET Concept You Know Cold | Python Equivalent for AI Evaluation |
| :--- | :--- |
| `record` / DTO + `FluentValidation` / `DataAnnotations` | `pydantic.BaseModel` + `@field_validator` |
| LINQ `.Where(...).Select(...)` | List & Dict Comprehensions `[x for x in calls if ...]` |
| `Callable` / Strategy Pattern / `Func<T, TResult>` | Python `__call__(self, *, ...)` class pattern (used by Foundry Custom Evaluators) |
| `xUnit` / `NUnit` `[Theory]` & `[InlineData]` | `pytest` + `@pytest.mark.parametrize` + `conftest.py` fixtures |
| `appsettings.json` + User Secrets | `.env` (`python-dotenv`) + `.prompty` YAML frontmatter |
| `HttpClient` + `Polly` retry policies | `openai` / `azure-ai-inference` SDK built-in retries + `tenacity` |

---

## 3. Target Architecture: Dynamics 365 Multi-Forward Voice Evaluation Pipeline

```
[Dynamics 365 Voice / Dataverse (`msdyn_ocliveworkitem` + Multi-Session Legs)]
  Call #105: [Leg 1: Triage_Bot] ──(Forward #1)──► [Leg 2: Billing_Bot] ──(Forward #2)──► [Leg 3: Tech_Bot / Human]
       │
       ▼
1. CALL GRAPH & LEG SLICER (`src/load_calls.py`, `src/slicer.py`, `schemas/transcript.py`)
   - Slice a flat multi-forward transcript into:
     a) Individual Agent Legs (`leg_id`, `agent_id`, `prompt_version`, `turns`, `kb_context`)
     b) Handoff Boundaries (`ForwardEvent`: `from_agent`, `to_queue`, `handoff_context_passed`, `post_transfer_opening_turns`)
   - Separate STT/ASR anomalies (low confidence / cutoffs) from clean conversational turns.
       │
       ▼
2. DUAL-LAYER PROMPT & REPLAY ENGINE (`prompts/agent/`, `prompts/evaluators/*.prompty`)
   - Mode A (Eval Only): Evaluate each Agent Leg + each Handoff Boundary + Whole Call Journey.
   - Mode B (Single-Leg Counterfactual Replay): Replay Leg 2 (e.g., `Billing_Bot` prompt v1 vs v2) with fixed incoming `handoff_context` from Leg 1 to prove why routing or response changed.
       │
       ▼
3. HYBRID MULTI-HOP EVALUATION ENGINE (`azure.ai.evaluation.evaluate()`)
   ├─ Deterministic Code Evaluators (Zero Cost, 100% Reproducible):
   │    • Ping-Pong / Loop Detector (`Bot_A -> Bot_B -> Bot_A` or `total_forwards > 2`)
   │    • Handoff Payload Completeness (Did Leg 1 populate `verified_customer_id` & `intent_summary` before transfer?)
   │    • Repeated Verification Detector (Did Leg 2 ask for DOB/Account # when `verified=True` in handoff payload?)
   │    • Voice-Readability & Mandatory Disclosure checks
   └─ LLM-as-a-Judge & Foundry Built-in Evaluators (`gpt-4o-mini` / `gpt-4o`):
        • Leg-Level Built-ins: IntentResolution, TaskAdherence, Groundedness, Relevance
        • Custom Handoff Judge (`handoff_quality_judge.prompty`):
            1. Transfer Necessity (Could Agent $k$ have resolved it with its own KB/tools?)
            2. Routing Target Accuracy (Did Agent $k$ forward to the right specialist queue?)
            3. Context Continuity (Did Agent $k+1$ smoothly acknowledge the handoff context without making the caller repeat their story?)
       │
       ▼
4. HUMAN MARKER ALIGNMENT & METRICS (`src/metrics/`)
   - Per-Request Precision & Recall (Detecting the exact failed legs & handoff faults on Call $i$ vs. Human Marker set $H_i$)
   - Per-Criterion Dataset Precision, Recall, F1, Confusion Matrix
   - Human-AI Agreement: Exact match %, Cohen's Kappa, Weighted Kappa, Gwet's AC1
       │
       ▼
5. ATTRIBUTION & REGRESSION DIFF REPORT (`src/reporting/`, `runs/run_manifest.json`)
   - Pin per-agent `prompt_version` + Dataset SHA256 + Model Deployment Version + `temperature=0, seed=42`
   - Attribute call failures to the exact Agent Leg (`Leg 1` vs `Leg 2`) or Handoff Boundary (`Forward 1->2`).
```

---

## 4. Prioritized Skill Matrix (Focused on 10-Day ROI)

| Skill Area | Priority | Specific Target for This Project |
| :--- | :--- | :--- |
| **Python Call-Leg Slicing & Comprehensions** | **Must** | Slice multi-forward transcripts into `AgentLeg` segments and `HandoffTransition` windows (`last 3 turns of Leg k` + `handoff payload` + `first 3 turns of Leg k+1`). |
| **JSONL & Pydantic v2** | **Must** | Validate nested multi-leg transcripts, `ForwardEvent` payloads, and enforce strict JSON schemas on LLM judge outputs. |
| **Prompty (`.prompty`) & Prompt Versioning** | **Must** | Version both specialist agent prompts (`triage_agent`, `billing_agent`) and evaluator prompts (`leg_judge`, `handoff_judge`). |
| **`azure-ai-evaluation` SDK** | **Must** | Run `evaluate()` across Leg-level datasets and Handoff-level datasets, mapping custom columns in `EvaluatorConfig`. |
| **Custom Multi-Forward Evaluators** | **Must** | Build callable Python evaluators for Ping-Pong detection, Context Drop ("repeating info"), and Routing Accuracy. |
| **Per-Request & Per-Leg Precision/Recall** | **Must** | Measure whether the evaluator pinpoints the exact defective leg(s) and handoff faults inside a multi-forward call request. |
| **Human Agreement (IAA)** | **Must** | Compute Cohen's $\kappa$, Weighted $\kappa$, and diagnose the "Kappa Paradox" on skewed pass/fail labels. |
| **Output Change Attribution** | **Must** | Isolate whether a call outcome changed due to Leg 1's routing prompt, Leg 2's response prompt, or evaluator prompt changes. |
| **`pytest` for Prompts & Evaluators** | **High** | Parametrized unit tests for single-leg calls, warm-transfer calls, cold-transfer context drops, and circular 3-hop loops. |
| **`pandas` & `scikit-learn.metrics`** | **High** | Group evaluation scores by `agent_id`, `hop_number`, and `transfer_pair` (`Triage -> Billing`) to find bottleneck queues. |

---

## 5. Upgraded 10-Day Practical Schedule (2.5–3 Hours/Day)

### Day 1 — Python Transcript Manipulation & Multi-Forward Call Slicing
**Learn**
- Python dicts, lists, list/dict comprehensions, `enumerate()`, `zip()`, `itertools.groupby()`, `.get()`, `pathlib`, and `json`.
- How Dynamics 365 Voice represents multi-forward calls: a parent `call_id` (`msdyn_ocliveworkitem`) containing multiple sequential `legs` (or turn streams where `agent_id` changes upon a `transfer_event`), `handoff_context` (variables passed between bots/queues), `asr_confidence`, and barge-in flags.

**Build**
- Create `data/raw_calls.jsonl` with 12 realistic fictional D365 voice calls including:
  - Single-agent resolved calls (0 forwards)
  - Clean Warm-Forward calls (1 forward: `Triage_Bot -> Billing_Bot` where context is preserved)
  - **Context-Drop Forward calls** (2 forwards where `Billing_Bot` ignores `handoff_context` and forces the caller to re-verify identity and re-explain the issue)
  - **Ping-Pong / Misrouted Forward calls** (3 forwards: `Triage_Bot -> Tech_Bot -> Billing_Bot -> Human_Escalation`)
  - Noisy ASR misrecognition triggering a wrong call forward.
- Write `src/load_calls.py` and `src/slicer.py` to slice any multi-forward call into:
  1. **Agent Legs** (all turns belonging to a single agent hop)
  2. **Handoff Windows** (the last 2 turns of Agent $k$, the `handoff_payload`, and the first 3 turns of Agent $k+1$).

**Deliverable**
- `data/raw_calls.jsonl`, `src/load_calls.py`, `src/slicer.py`, `tests/test_slicer.py`

**Done when**
- Your Python script takes a 3-forward call transcript and cleanly extracts each agent leg and each handoff transition boundary for targeted evaluation.

---

### Day 2 — Pydantic v2 Validation for Multi-Leg & Handoff Schemas
**Learn**
- Pydantic v2 (`BaseModel`, `Field`, `@field_validator`, `@model_validator`, `ValidationError`).
- Designing hierarchical schemas so you never evaluate a multi-forward call as an unstructured flat string.

**Build**
- Define in `schemas/transcript.py`:
  - `CallTurn` (speaker, text, timestamp, `asr_confidence`, `agent_id`, `interrupted`)
  - `HandoffEvent` (`hop_index`, `from_agent`, `to_agent_or_queue`, `transfer_reason`, `handoff_context`: dict of passed entities like `verified_customer`, `account_id`, `issue_summary`)
  - `AgentLeg` (`call_id`, `leg_index`, `agent_id`, `agent_prompt_version`, `turns`, `kb_articles_used`)
  - `HandoffWindow` (the exact slice needed to judge a call forward)
- Write `src/validate_data.py` to export `data/valid_legs.jsonl` (for leg-level evaluation) and `data/valid_handoffs.jsonl` (for forward/transfer evaluation).

**Deliverable**
- `schemas/transcript.py`, `src/validate_data.py`, `data/valid_legs.jsonl`, `data/valid_handoffs.jsonl`

**Done when**
- Every multi-forward call is validated and decomposed into individually testable Leg rows and Handoff rows.

---

### Day 3 — Multi-Forward Rubrics, Handoff Prompt Engineering & `.prompty` Standard
**Learn**
- Why a single prompt fails on multi-forward calls, and how to design **Two Specialized Evaluation Rubrics**:
  1. **Leg-Level Response Rubric:** Groundedness in that agent's KB, voice conciseness/tone, ASR confirmation.
  2. **Handoff & Forwarding Rubric (The PM's Core Pain Point):**
     - `transfer_necessity`: Was the forward required, or did the current agent deflect a question it had the KB/tools to answer?
     - `routing_accuracy`: Did the agent select the correct target queue/specialist based on the caller's intent?
     - `context_continuity` ("No-Repeat Rule"): Did the receiving agent use the `handoff_context` passed by the previous agent, or did it force the caller to repeat their name/account/problem?
- Authoring version-controlled `.prompty` files (`temperature: 0.0`, `seed: 42`).

**Build**
- Create `rubrics/voice_call_quality_rubric_v1.md` documenting both Leg-level and Handoff-level scoring anchors (`Pass/Fail` + `1–5` scale + mandatory verbatim evidence quotes).
- Create `prompts/evaluators/leg_quality_judge_v1.prompty` and `prompts/evaluators/handoff_continuity_judge_v1.prompty`.

**Deliverable**
- `rubrics/voice_call_quality_rubric_v1.md`, `prompts/evaluators/leg_quality_judge_v1.prompty`, `prompts/evaluators/handoff_continuity_judge_v1.prompty`

**Done when**
- Your rubrics and `.prompty` files explicitly distinguish between an agent that gave a bad answer vs. an agent that made a bad forward vs. a receiving agent that dropped the handoff context.

---

### Day 4 — Structured LLM-as-a-Judge Prototype (Leg + Handoff Judges with Disk Cache)
**Learn**
- Calling Azure OpenAI / Azure AI Inference in Python with **Structured Outputs** (`response_format=CallEvaluationResult`).
- Aggregating Leg-level judgments and Handoff-level judgments back to the parent `call_id` so you can see both the **Whole-Call Score** and the **Per-Hop Breakdown** (e.g., `Leg 1: PASS`, `Forward 1->2: PASS`, `Leg 2: FAIL - Context Dropped`, `Forward 2->3: FAIL - Unnecessary Bounce`).
- Implementing a SHA-256 disk cache (`src/utils/cache.py`) to keep API costs near $0.00.

**Build**
- Define `LegJudgment`, `HandoffJudgment`, and `CallRollupResult` in `schemas/evaluation_result.py`.
- Implement `src/evaluators/llm_judge.py` supporting `--mode mock` and `--mode azure` (`gpt-4o-mini`).
- Include a hallucination check verifying that the judge's `evidence_quote` exists in the specific leg/handoff transcript.

**Deliverable**
- `schemas/evaluation_result.py`, `src/evaluators/llm_judge.py`, `src/utils/cache.py`

**Done when**
- For a 3-forward call, your judge outputs a pinpoint diagnostic showing which exact hop or transfer broke the customer experience.

---

### Day 5 — Azure AI Foundry Evaluation SDK (`azure-ai-evaluation`) Deep Dive
**Learn**
- Running `azure.ai.evaluation.evaluate()` on both `valid_legs.jsonl` and `valid_handoffs.jsonl`.
- Using built-in Foundry evaluators (`IntentResolutionEvaluator`, `TaskAdherenceEvaluator`, `GroundednessEvaluator`, `RelevanceEvaluator`) at the **Leg level** (why running `IntentResolutionEvaluator` per-leg works much better than running it on a raw 4-agent merged transcript).
- Logging evaluation runs to the Azure AI Foundry Portal and tagging runs with `call_topology: multi_forward`.

**Build**
- Write `src/foundry/run_evaluation.py` to run Foundry built-in evaluators on your sliced call legs and compare results against running on the unsliced whole call (proving visually why the built-in D365 whole-call evaluation was failing!).
- Document SDK versions and column mappings in `docs/foundry_setup.md`.

**Deliverable**
- `src/foundry/run_evaluation.py`, `docs/foundry_setup.md`, `runs/foundry_sample_output.json`

**Done when**
- You can demonstrate with data why evaluating per-leg + per-handoff in Foundry outperforms evaluating an unsegmented multi-forward transcript.

---

### Day 6 — Custom Evaluators in Foundry (Multi-Forward Rules + Handoff Judge)
**Learn**
- Writing custom Python callable evaluators (`__call__`) tailored to Dynamics 365 multi-forward voice failure modes.

**Build**
1. **Deterministic Multi-Forward & Voice Evaluator (`src/evaluators/multi_forward_rules_evaluator.py`):**
   - `ping_pong_detected`: Flags if a call visits the same agent/queue twice (`A -> B -> A`) or exceeds `max_forwards = 2`.
   - `handoff_payload_missing`: Flags if a forward occurs without required context fields (`verified_status`, `intent_summary`).
   - `repeated_verification_violation`: Deterministic regex/entity check flagging if Agent $k+1$ asks for DOB / Account Number / ZIP after `verified_status == True` in the incoming handoff context.
   - `voice_readability_violation`: Flags raw URLs, markdown symbols, or >90-word spoken turns.
2. **Custom Prompty Handoff Judge (`src/evaluators/handoff_quality_evaluator.py`):**
   - Wraps `handoff_continuity_judge_v1.prompty` into a Foundry-compatible custom evaluator scoring `transfer_necessity`, `routing_accuracy`, and `warm_handoff_smoothness`.
3. **Unit Tests (`tests/test_evaluators.py`):**
   - Test clean 1-hop warm transfers, 2-hop context drops, and 3-hop circular ping-pong calls.

**Deliverable**
- `src/evaluators/multi_forward_rules_evaluator.py`, `src/evaluators/handoff_quality_evaluator.py`, `tests/test_evaluators.py`

**Done when**
- Your custom evaluators automatically catch ping-pong routing, dropped handoff context, and premature transfers inside `azure.ai.evaluation.evaluate()`.

---

### Day 7 — Stratified Multi-Forward Benchmark & Human Marker Ground Truth
**Learn**
- Designing a benchmark dataset where **multi-forward complexity** is first-class:
  - *Category 1 (0 Forwards - 25%):* Single-agent containment (should NOT forward).
  - *Category 2 (1 Valid Forward - 25%):* Triage to Specialist with clean warm handoff.
  - *Category 3 (Multi-Forward Failures - 35%):* Context dropped on Hop 2, misrouted queue on Hop 1 causing a second forward on Hop 2, circular ping-pong (`A -> B -> A`), premature forward when KB had the answer.
  - *Category 4 (ASR + Forward Interaction - 15%):* Low ASR confidence causing the agent to route to the wrong department instead of clarifying with the caller.
- Structuring **Human Marker Annotations** with per-call fault sets (e.g., `H_i = {"leg1:misrouted_transfer", "handoff1_2:context_dropped", "leg2:repeated_verification"}`).

**Build**
- Create `data/benchmark_v1.jsonl` (35 synthetic calls across the 4 categories) and `data/human_annotations_v1.jsonl` (dual human QA markers + adjudicated gold labels at both Call-level and Leg/Handoff-level).
- Write `docs/annotation_guidelines.md` defining how human QA markers grade a multi-forward call.

**Deliverable**
- `data/benchmark_v1.jsonl`, `data/human_annotations_v1.jsonl`, `docs/annotation_guidelines.md`

**Done when**
- You have a versioned, hash-pinned benchmark dataset specifically engineered around the client's multi-forward pain point.

---

### Day 8 — Measurement: Per-Request Precision/Recall (Fault Localization) & Human Agreement
**Learn**
- **Why "Precision and Recall Per Request" is the ultimate metric for Multi-Forward Calls:**
  - Suppose Call #204 has 3 legs and 2 forwards (5 evaluation units × 3 criteria = 15 checkpoints). Human markers identify 3 specific failures on Call #204: `H_204 = {"hop1:wrong_queue", "handoff2:dropped_context", "leg3:missing_empathy"}`.
  - If the old D365 evaluator just said *"Call #204 = FAIL"*, it gave zero actionable localization.
  - Your custom evaluator outputs a predicted fault set for Call #204: $E_{204}$.
  - **Per-Request Precision** $= \frac{|E_{204} \cap H_{204}|}{|E_{204}|}$ (*Of the leg/handoff faults the AI flagged in this call, what fraction were real human-confirmed faults?*)
  - **Per-Request Recall** $= \frac{|E_{204} \cap H_{204}|}{|H_{204}|}$ (*Of all the real leg/handoff faults in this call, what fraction did the AI successfully catch?*)
- Computing dataset-level Precision/Recall/F1 per criterion and Human-AI Agreement (Cohen's $\kappa$, Weighted $\kappa$, Gwet's AC1).

**Build**
- Implement `src/metrics/classification_metrics.py` (computing both **Per-Request fault-localization Precision/Recall** and **Per-Criterion dataset Precision/Recall/F1**, plus a breakdown by Hop Count: 0-hop vs 1-hop vs 2+ hops).
- Implement `src/metrics/agreement.py` (Cohen's $\kappa$, Weighted $\kappa$, Gwet's AC1).
- Generate `reports/metrics_v1.md`.

**Deliverable**
- `src/metrics/classification_metrics.py`, `src/metrics/agreement.py`, `reports/metrics_v1.md`

**Done when**
- You can show a table proving high Per-Request Precision & Recall even on complex 3-forward calls, plus bottleneck analysis showing which agent/queue pair causes the most failed handoffs.

---

### Day 9 — Prompt Versioning, Multi-Hop Replay & Explaining "Why an Output Changed"
**Learn**
- **Two Multi-Forward Prompt Engineering Scenarios You Will Face on the Job:**
  1. **Fixing a Bad Router / Deflector (Agent Prompt Engineering):** `Triage_Bot` (`v1`) is forwarding billing-address calls to `Tech_Support_Bot` by mistake. You update `triage_agent_v1.prompty` -> `v2.prompty` with explicit routing decision rules. You replay the Leg 1 turns from the benchmark and prove that misrouted forwards drop from 6 to 0 without breaking valid forwards.
  2. **Fixing a Context-Dropping Receiver (Handoff Consumption Engineering):** `Billing_Bot` (`v1`) ignores the `handoff_context` JSON and asks the customer to repeat their account number. You update `billing_agent_v1.prompty` -> `v2.prompty` with an instruction: *"First inspect `<handoff_context>`. If `verified=true` and `account_id` is present, greet the customer by acknowledging their issue directly and NEVER re-ask for verification."*
  3. **Calibrating the Judge (`handoff_continuity_judge_v1` -> `v2`):** Refining the evaluator prompt so its Cohen's $\kappa$ with human markers improves from `0.62` to `0.84`.

**Build**
- Create the v1 and v2 `.prompty` files for both the Agent Handoff Replay and the Evaluator Judge calibration.
- Write `src/reporting/diff_explainer.py` to generate `runs/run_manifest.json` and `reports/prompt_comparison_v1_vs_v2.md` linking every score/routing change to the exact prompt diff, leg ID, model fingerprint, and transcript quote.

**Deliverable**
- `prompts/agent/billing_agent_handoff_v1.prompty`, `prompts/agent/billing_agent_handoff_v2.prompty`, `prompts/evaluators/handoff_continuity_judge_v2.prompty`, `src/reporting/diff_explainer.py`, `reports/prompt_comparison_v1_vs_v2.md`

**Done when**
- You can demonstrate live how changing a prompt fixes a multi-forward context drop or routing bug, and automatically produce an audit report explaining why every affected call output changed.

---

### Day 10 — End-to-End CI/CD Pipeline Simulation & Client Onboarding Readiness
**Build**
- Wire the full multi-forward slicing, evaluation, metric computation, and diff attribution pipeline into `src/main.py` and an Azure DevOps pipeline (`.azure-pipelines/eval-regression.yml`).
- Set automated **Quality Gates** (e.g., block deployment if `handoff_context_continuity` precision/recall < 0.85 or `ping_pong_rate` > 2%).
- Complete `README.md` and `reports/final_readiness_report.md` (including an architectural comparison of *"Why Built-in D365 Evaluation Failed on Multi-Forward Calls vs. How Our Leg + Handoff Architecture Solves It"*).

**Deliverable**
- End-to-end runnable repo, `.azure-pipelines/eval-regression.yml`, `reports/final_readiness_report.md`

**Done when**
- You have a complete portfolio artifact and runnable codebase that directly solves the Project Manager's exact multi-forward evaluation problem before Day 1 of onboarding.

---

## 6. Target Capstone Repository Structure

```text
voice-agent-evaluation/
├── README.md
├── requirements.txt
├── .env.example
├── .azure-pipelines/
│   └── eval-regression.yml                       # CI/CD Quality Gate pipeline (Azure DevOps)
├── data/
│   ├── raw_calls.jsonl                           # Raw synthetic D365 multi-forward voice calls
│   ├── valid_legs.jsonl                          # Sliced per-agent legs
│   ├── valid_handoffs.jsonl                      # Sliced inter-agent transfer boundaries
│   ├── benchmark_v1.jsonl                        # 35 stratified 0-hop, 1-hop, & multi-hop calls
│   └── human_annotations_v1.jsonl                # Dual human marker + per-call fault sets
├── prompts/
│   ├── agent/
│   │   ├── billing_agent_handoff_v1.prompty      # Agent prompt v1 (drops handoff context)
│   │   └── billing_agent_handoff_v2.prompty      # Agent prompt v2 (consumes handoff context)
│   └── evaluators/
│       ├── leg_quality_judge_v1.prompty          # Evaluates a single agent leg
│       ├── handoff_continuity_judge_v1.prompty   # Evaluates call forward necessity & continuity v1
│       └── handoff_continuity_judge_v2.prompty   # Calibrated handoff judge v2
├── rubrics/
│   └── voice_call_quality_rubric_v1.md
├── docs/
│   ├── annotation_guidelines.md
│   └── foundry_setup.md
├── schemas/
│   ├── transcript.py                             # Pydantic v2: CallTurn, AgentLeg, HandoffWindow
│   └── evaluation_result.py                      # Pydantic v2: LegJudgment, HandoffJudgment, CallRollup
├── src/
│   ├── load_calls.py
│   ├── slicer.py                                 # Slices multi-forward calls into Legs & Handoffs
│   ├── validate_data.py
│   ├── utils/
│   │   └── cache.py                              # Content-addressable SHA256 LLM response cache
│   ├── evaluators/
│   │   ├── multi_forward_rules_evaluator.py      # Deterministic: ping-pong, payload, re-verification
│   │   ├── handoff_quality_evaluator.py          # Custom Prompty judge for transfer boundaries
│   │   └── llm_judge.py
│   ├── foundry/
│   │   └── run_evaluation.py                     # azure.ai.evaluation.evaluate() orchestration
│   ├── metrics/
│   │   ├── classification_metrics.py             # Per-Request Fault Localization P/R & Dataset P/R/F1
│   │   └── agreement.py                          # Cohen's Kappa, Weighted Kappa, Gwet's AC1
│   └── reporting/
│       ├── diff_explainer.py                     # Explains why output changed between v1 & v2
│       └── generate_report.py
├── tests/
│   ├── test_slicer.py
│   ├── test_data_validation.py
│   ├── test_evaluators.py
│   └── test_metrics.py
├── runs/
│   ├── cache/                                    # Local disk cache to protect $150 credit
│   └── run_manifest.json                         # Full lineage: Git SHA, Data SHA, Model, Config
└── reports/
    ├── metrics_v1.md
    ├── prompt_comparison_v1_vs_v2.md
    └── final_readiness_report.md
```

---

## 7. Quick Reference: Measurement & Explainability Cheat Sheet

### A. Dataset-Level vs. Per-Request Precision & Recall
1. **Per-Criterion (Across Dataset of $N$ Calls):**
   - Evaluates a single binary criterion (e.g., *Did the agent fail compliance?*).
   - **Precision** = $\frac{TP}{TP + FP}$ (*When the AI evaluator flags a bad call, how often does the human marker agree it is actually bad?*)
   - **Recall** = $\frac{TP}{TP + FN}$ (*Out of all truly bad calls marked by humans, what percentage did the AI evaluator catch?*)
2. **Per-Request / Per-Call (Across $K$ Checkpoints or Extracted Issues within Call $i$):**
   - Evaluates how accurately the system graded or handled all expectations inside **one specific call request**:
   - Let $H_i$ be the set of human-verified checkpoints/issues for Call $i$, and $E_i$ be the AI-detected set for Call $i$:
     $$\text{Precision}_{\text{call } i} = \frac{|E_i \cap H_i|}{|E_i|}, \quad \text{Recall}_{\text{call } i} = \frac{|E_i \cap H_i|}{|H_i|}$$
   - Enables reporting: *"For Call #1042, the evaluator achieved 100% precision and 80% recall (4 of 5 human markers matched)."*

### B. Agreement Metrics & The "Kappa Paradox"
- **Exact Agreement (%):** Simple percentage of calls where AI and Human agree.
- **Cohen's Kappa ($\kappa$):** $\kappa = \frac{p_o - p_e}{1 - p_e}$. Adjusts for chance agreement. Target $\kappa \ge 0.70$ for production evaluators.
- **The Kappa Paradox (Important Architect Insight):** If a compliance rule has a 97% pass rate in production, chance agreement ($p_e$) is huge, so a single disagreement can drop Cohen's $\kappa$ to `0.40` even when Exact Agreement is `96%`! Always report **Prevalence-Adjusted Bias-Adjusted Kappa (PABAK)** or **Gwet's AC1** alongside Cohen's $\kappa$ and the raw confusion matrix on skewed criteria.

### C. Root-Cause Checklist: "Why Did the Output Change?"
When an output changes between two runs, isolate the cause using this strict hierarchy:
1. **Input / Context Drift:** Did the transcript, ASR confidence, or retrieved Dataverse/KB context change? (Check `input_sha256`).
2. **Prompt / Instruction Diff:** Which exact sentence, rubric anchor, or few-shot example changed in `.prompty`? (Check `prompt_git_sha`).
3. **Model / Deployment Drift:** Did Azure update the underlying model snapshot, or did `temperature` / `top_p` / `seed` change? (Check `model_fingerprint`).
4. **Evaluator Code / Post-Processing Logic:** Did regex normalization, threshold cutoffs, or schema validation change?
5. **Stochastic Variance:** Even at `temperature=0, seed=42`, distributed GPU floating-point non-determinism can flip borderline cases. Run 3x on borderline transcripts to distinguish true prompt improvement from noise.

---

## 8. US$150 Azure AI Foundry Credit — Strict Cost Guardrails

1. **Deploy `gpt-4o-mini` as your primary workhorse judge:** At ~$0.15 / 1M input tokens and ~$0.60 / 1M output tokens, evaluating a 40-call benchmark across 4 criteria costs **less than $0.05 per full run**. Reserve `gpt-4o` only for final calibration comparisons on Day 8–9.
2. **Use the Content-Addressable Disk Cache (`src/utils/cache.py`):** Hash `(model, system_prompt, user_prompt, temperature, seed)` before calling Azure OpenAI. If the hash exists in `runs/cache/`, return the cached response at **$0.00 cost**.
3. **Never deploy Managed Online Endpoints (VMs) that bill hourly:** Use **Pay-As-You-Go Serverless / Global Standard token deployments** in Azure AI Foundry so you pay strictly per token (zero idle cost).
4. **Set an Azure Budget Alert at $25, $50, and $100** in Azure Cost Management on Day 1.

---

## 9. Architect-Level Onboarding Questions for Client Day 1

In addition to basic project questions, asking these during onboarding will immediately position you as a senior AI Evaluation Architect who understands why the built-in Dynamics 365 evaluation failed:
1. **Multi-Forward Dataverse Telemetry (`msdyn_ocliveworkitem` vs. `msdyn_ocsession`):** When a call is forwarded multiple times in Dynamics 365 Omnichannel, do we get one unified transcript with `transfer_event` markers, or separate `msdyn_ocsession` records per agent leg linked by a parent conversation ID?
2. **Handoff Context Payload:** When Agent A transfers to Agent B (or a specialist Copilot Studio bot/queue), what exact context variables (e.g., `VerifiedCustomer`, `AccountNumber`, `IntentSummary`) are passed in the Dataverse session context, and is that payload exported in our evaluation dataset?
3. **Why Built-In D365 Eval Failed (Root-Cause Alignment):** Did the built-in Dynamics 365 evaluator fail primarily because it scored the entire multi-forward call as one flat conversation (hiding which agent leg failed), or because it couldn't detect inter-agent context drops (making the customer repeat themselves after a transfer)?
4. **Evaluation Granularity ("Per Request"):** In a 3-forward call, is a "request" defined as the entire end-to-end call (localizing which leg/handoff failed within the call), or is each agent leg treated as a separate evaluation request?
5. **Human Marker Workflow:** Do human QA markers annotate at the **Whole-Call level**, the **Per-Leg (Per-Agent) level**, or the **Transfer/Handoff level**? How many markers review each call, and what is the current baseline human-to-human agreement ($\kappa$)?
6. **Single-Leg Replay vs. End-to-End Scoring:** When we update a specialist agent's prompt (e.g., `Billing_Bot` v1 -> v2), can we replay just that agent's leg using the historical incoming `handoff_context` from the prior agent to prove why the routing or response changed?

---

## 10. Progress Tracker & Session Log

| Day | Focus | Status | Evidence / Files Created |
| :--- | :--- | :--- | :--- |
| **1** | Python transcript manipulation & Multi-Forward Call Slicing (`Legs` + `Handoffs`) | Completed | `data/raw_calls.jsonl`, `src/load_calls.py`, `src/slicer.py`, `tests/test_slicer.py` |
| **2** | JSONL, Pydantic v2 validation for `AgentLeg` & `HandoffWindow` | Completed | `schemas/transcript.py`, `src/validate_data.py`, `data/valid_legs.jsonl`, `data/valid_handoffs.jsonl`, `tests/test_data_validation.py` |
| **3** | Multi-forward rubrics (Leg vs. Handoff Continuity) & `.prompty` | Completed | `rubrics/voice_call_quality_rubric_v1.md`, `prompts/evaluators/leg_quality_judge_v1.prompty`, `prompts/evaluators/handoff_continuity_judge_v1.prompty`, `tests/test_prompty_files.py` |
| **4** | Structured LLM-as-a-Judge (Leg + Handoff rollup) + SHA256 disk cache | Completed | `schemas/evaluation_result.py`, `src/utils/cache.py`, `src/evaluators/llm_judge.py`, `tests/test_llm_judge.py` |
| **5** | Azure AI Foundry `azure-ai-evaluation` SDK (Per-Leg vs. Whole-Call comparison) | Completed | `docs/foundry_setup.md`, `src/foundry/run_evaluation.py`, `runs/foundry_sample_output.json`, `tests/test_foundry_runner.py` |
| **6** | Custom Evaluators (Ping-Pong, Context Drop, Re-Verification + Prompty Handoff Judge) | Completed | `src/evaluators/multi_forward_rules_evaluator.py`, `src/evaluators/handoff_quality_evaluator.py`, `tests/test_evaluators.py` |
| **7** | Stratified Multi-Forward Benchmark (0-hop, 1-hop, 2+ hop failures) & Human Markers | Completed | `docs/annotation_guidelines.md`, `src/build_benchmark.py`, `data/benchmark_v1.jsonl`, `data/human_annotations_v1.jsonl`, `tests/test_benchmark.py` |
| **8** | Per-request Fault Localization Precision/Recall + Human Agreement ($\kappa$, AC1) | Completed | `src/metrics/classification_metrics.py`, `src/metrics/agreement.py`, `reports/metrics_v1.md`, `tests/test_metrics.py` |
| **9** | Prompt versioning, Single-Leg Handoff Replay & change attribution | In progress | |
| **10** | End-to-end runner & Azure DevOps quality gate pipeline | Not started | |

### Session Log Template
```text
Date:
Day:
Time spent:
Topics completed:
Code/files created:
Foundry model/deployment used (if any):
Approximate calls/tokens/cost (Cache hits vs API calls):
What I can now explain without help:
What I need to revisit:
Next session goal:
```

