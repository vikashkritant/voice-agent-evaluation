# Azure AI Foundry Evaluation SDK (`azure-ai-evaluation`) Setup & Architecture Guide

**Target SDK:** `azure-ai-evaluation>=1.0.0`  
**Python Environment:** Python 3.11+ (`.venv`)  
**Domain:** Dynamics 365 Omnichannel Voice Multi-Forward Call Evaluation

---

## 1. Why Built-In Whole-Call Evaluation Failed (The Fault-Blurring Problem)

When Azure AI Foundry's built-in evaluators (`IntentResolutionEvaluator`, `TaskAdherenceEvaluator`, `GroundednessEvaluator`, `RelevanceEvaluator`) are run directly on an **unsegmented multi-forward call transcript** (e.g., `CALL-1010` with 4 agents and 3 transfers merged into a single `query` / `response` string):

1. **Last-Turn Masking ("Hero Recovery Bias"):**
   In `CALL-1010`, `Human_Escalation_Queue` (Leg 3) eventually applies the $30 credit at the end of the call. A whole-call evaluator sees that the final turn resolved the customer's request and outputs a high `intent_resolution: 4.0 / 5.0`—**completely hiding the fact that `Billing_Bot v1.3` (Leg 2) dropped the handoff context and wrongly denied the SLA credit!**
2. **Blame Ambiguity Across 4 Prompts:**
   Even when a whole-call evaluator outputs a low score (`2.0 / 5.0` on `CALL-1009`), that single score is attached to `CALL-1009` as a whole. Engineering cannot tell whether `Triage_Bot v2.1`, `Tech_Support_Bot v1.2`, or `Billing_Bot v1.4` caused the failure.
3. **Zero Visibility into Handoff Payloads:**
   Built-in evaluators only accept `(query, context, response)` or `conversation`. They have no schema awareness of Dataverse `handoff_context` (`verified_customer: true`) unless we slice the call into **`AgentLeg`** rows (`data/valid_legs.jsonl`) and **`HandoffWindow`** rows (`data/valid_handoffs.jsonl`).

---

## 2. Installing `azure-ai-evaluation`

To run live against Azure AI Foundry in `--mode foundry`, install the SDK in `.venv`:

```powershell
.\.venv\Scripts\pip install azure-ai-evaluation azure-identity
```

*(Note: `src/foundry/run_evaluation.py` also supports `--mode local` so you can run the Per-Leg vs. Whole-Call comparison experiment offline without Azure credentials or SDK installation blockers.)*

---

## 3. Column Mapping Contract (`evaluator_config`)

Azure AI Foundry's `evaluate()` function maps dataset columns from `data/valid_legs.jsonl` into the parameter names expected by each built-in evaluator (`query`, `response`, `context`) using `EvaluatorConfig`:

| Built-In Foundry Evaluator | Required Inputs | Mapped Column in `leg_eval_input.jsonl` |
| :--- | :--- | :--- |
| `IntentResolutionEvaluator` | `query`, `response` | `customer_query` $\rightarrow$ `query`<br>`agent_response` $\rightarrow$ `response` |
| `TaskAdherenceEvaluator` | `query`, `response` | `customer_query` $\rightarrow$ `query`<br>`agent_response` $\rightarrow$ `response` |
| `GroundednessEvaluator` | `query`, `context`, `response` | `customer_query` $\rightarrow$ `query`<br>`leg_context` (`kb_articles` + `incoming_handoff_context`) $\rightarrow$ `context`<br>`agent_response` $\rightarrow$ `response` |
| `RelevanceEvaluator` | `query`, `response` | `customer_query` $\rightarrow$ `query`<br>`agent_response` $\rightarrow$ `response` |

```python
evaluator_config = {
    "intent_resolution": {
        "column_mapping": {
            "query": "${data.customer_query}",
            "response": "${data.agent_response}",
        }
    },
    "groundedness": {
        "column_mapping": {
            "query": "${data.customer_query}",
            "context": "${data.leg_context}",
            "response": "${data.agent_response}",
        }
    },
    "relevance": {
        "column_mapping": {
            "query": "${data.customer_query}",
            "response": "${data.agent_response}",
        }
    },
}
```

---

## 4. Logging Runs to Azure AI Foundry Portal

When `AZURE_SUBSCRIPTION_ID`, `AZURE_RESOURCE_GROUP`, and `AZURE_PROJECT_NAME` are set in `.env`, passing `azure_ai_project` to `evaluate()` automatically uploads the run scorecard and row-level trace table to the Azure AI Foundry Portal:

```python
azure_ai_project = {
    "subscription_id": os.environ["AZURE_SUBSCRIPTION_ID"],
    "resource_group_name": os.environ["AZURE_RESOURCE_GROUP"],
    "project_name": os.environ["AZURE_PROJECT_NAME"],
}
```
