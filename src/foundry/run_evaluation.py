"""Day 5 — Step 2: Compare Naive Whole-Call Evaluation vs. Sliced Per-Leg + Per-Handoff Evaluation (Azure AI Foundry SDK)."""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv

from schemas.transcript import AgentLeg
from src.evaluators.llm_judge import DualLayerVoiceJudge
from src.load_calls import DATA_PATH, load_calls
from src.slicer import slice_call_into_legs
from src.validate_data import build_validated_datasets

load_dotenv()

PROJECT_ROOT = DATA_PATH.parent
DEFAULT_FOUNDRY_OUTPUT_PATH = PROJECT_ROOT / "runs" / "foundry_sample_output.json"
DEFAULT_FOUNDRY_LEG_INPUT_PATH = PROJECT_ROOT / "data" / "foundry_leg_inputs.jsonl"


def prepare_foundry_leg_row(leg: AgentLeg) -> dict[str, Any]:
    """Flatten an AgentLeg into the (customer_query, leg_context, agent_response) columns expected by Foundry evaluators."""
    customer_turns = [t.text for t in leg.turns if t.speaker == "customer"]
    agent_turns = [t.text for t in leg.turns if t.speaker == "agent"]

    customer_query = " | ".join(customer_turns) if customer_turns else "(Incoming transfer greeting only)"
    agent_response = " | ".join(agent_turns)
    leg_context = json.dumps(
        {
            "agent_id": leg.agent_id,
            "agent_prompt_version": leg.agent_prompt_version,
            "kb_articles_used": leg.kb_articles_used,
            "incoming_handoff_context": leg.incoming_handoff_context,
            "barge_in_count": leg.barge_in_count,
            "had_low_asr": len(leg.low_asr_turns) > 0,
        },
        ensure_ascii=False,
    )

    return {
        "call_id": leg.call_id,
        "leg_id": leg.leg_id,
        "agent_id": leg.agent_id,
        "agent_prompt_version": leg.agent_prompt_version,
        "customer_query": customer_query,
        "leg_context": leg_context,
        "agent_response": agent_response,
    }


def evaluate_naive_whole_call(call: dict[str, Any]) -> dict[str, Any]:
    """Simulate legacy built-in Whole-Call Evaluation on an unsliced multi-forward transcript.

    Why this fails on multi-forward calls:
    A whole-call evaluator looks at the merged conversation and sees whether the customer's
    original problem was resolved by the end of the call ('Hero Recovery Bias'), masking
    intermediate context drops, premature forwards, and low-ASR misroutes.
    """
    turns = call.get("turns", [])
    last_agent_turns = [t["text"].lower() for t in turns[-3:] if t.get("speaker") == "agent"]
    last_customer_turns = [t["text"].lower() for t in turns[-2:] if t.get("speaker") == "customer"]

    # Legacy whole-call heuristic: did the final agent resolve the issue or customer say thank you at the end?
    ended_resolved = any(
        phrase in " ".join(last_agent_turns + last_customer_turns)
        for phrase in (
            "thank you",
            "thanks",
            "applied a 30 dollar outage credit",
            "reversed the duplicate",
            "scheduled your service cancellation",
            "applied the 10 dollar late fee waiver",
            "appointment is confirmed",
        )
    )

    intent_resolution = 4.0 if ended_resolved else 2.0
    groundedness = 4.0 if ended_resolved else 2.0
    relevance = 4.0 if ended_resolved else 2.0
    whole_call_pass = ended_resolved

    return {
        "call_id": call["call_id"],
        "whole_call_pass": whole_call_pass,
        "whole_call_intent_resolution": intent_resolution,
        "whole_call_groundedness": groundedness,
        "whole_call_relevance": relevance,
        "can_localize_failed_agent": False,
    }


def run_whole_call_vs_sliced_comparison(
    output_path: Path | str = DEFAULT_FOUNDRY_OUTPUT_PATH,
) -> dict[str, Any]:
    """Run Naive Whole-Call Evaluation vs. Sliced Per-Leg + Per-Handoff Evaluation on all 12 calls."""
    calls = load_calls()
    valid_legs, _ = build_validated_datasets()

    # Export Foundry-formatted leg rows (customer_query, leg_context, agent_response)
    DEFAULT_FOUNDRY_LEG_INPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DEFAULT_FOUNDRY_LEG_INPUT_PATH.open("w", encoding="utf-8") as f:
        for leg in valid_legs:
            f.write(json.dumps(prepare_foundry_leg_row(leg), ensure_ascii=False) + "\n")

    judge = DualLayerVoiceJudge(mode="mock", use_cache=False)

    call_comparisons: list[dict[str, Any]] = []
    masked_failure_calls: list[str] = []

    for call in calls:
        naive = evaluate_naive_whole_call(call)
        sliced_rollup = judge.evaluate_call(call)

        # Did Naive Whole-Call say PASS on a call where a leg or handoff actually FAILED?
        masked_by_whole_call = naive["whole_call_pass"] is True and sliced_rollup.call_overall_pass is False
        if masked_by_whole_call:
            masked_failure_calls.append(call["call_id"])

        # Per-leg Foundry metric equivalents (1-5 scale)
        leg_scores = [
            {
                "leg_id": lj.leg_id,
                "agent_id": lj.agent_id,
                "intent_resolution": 5.0 if lj.leg_overall_pass else 2.0,
                "groundedness": float(lj.kb_groundedness_score),
                "relevance": float(lj.voice_naturalness_score),
                "leg_pass": lj.leg_overall_pass,
            }
            for lj in sliced_rollup.leg_judgments
        ]

        call_comparisons.append(
            {
                "call_id": call["call_id"],
                "scenario_category": call.get("scenario_category", "unknown"),
                "total_forwards": sliced_rollup.total_forwards,
                "naive_whole_call_pass": naive["whole_call_pass"],
                "sliced_multi_hop_pass": sliced_rollup.call_overall_pass,
                "failure_masked_by_whole_call_eval": masked_by_whole_call,
                "localized_defective_agents": sliced_rollup.defective_agents,
                "localized_failed_legs": sliced_rollup.failed_leg_ids,
                "localized_failed_handoffs": sliced_rollup.failed_handoff_ids,
                "per_leg_foundry_scores": leg_scores,
            }
        )

    report = {
        "experiment": "azure_ai_foundry_whole_call_vs_sliced_multi_forward_eval",
        "tags": {"call_topology": "multi_forward", "domain": "d365_voice"},
        "summary": {
            "total_calls_evaluated": len(calls),
            "total_legs_evaluated": len(valid_legs),
            "true_passing_calls": sum(1 for c in call_comparisons if c["sliced_multi_hop_pass"]),
            "true_failing_calls": sum(1 for c in call_comparisons if not c["sliced_multi_hop_pass"]),
            "naive_whole_call_false_passes": len(masked_failure_calls),
            "masked_failure_call_ids": masked_failure_calls,
        },
        "call_comparisons": call_comparisons,
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def run_azure_foundry_sdk_eval(data_jsonl_path: Path = DEFAULT_FOUNDRY_LEG_INPUT_PATH) -> dict[str, Any]:
    """Execute live azure.ai.evaluation.evaluate() with Built-In Foundry Evaluators when credentials are configured."""
    from azure.ai.evaluation import (
        GroundednessEvaluator,
        IntentResolutionEvaluator,
        RelevanceEvaluator,
        evaluate,
    )

    model_config = {
        "azure_endpoint": os.environ["AZURE_OPENAI_ENDPOINT"],
        "api_key": os.environ["AZURE_OPENAI_API_KEY"],
        "azure_deployment": os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini"),
        "api_version": os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview"),
    }

    return evaluate(
        evaluation_name="d365-voice-per-leg-evaluation",
        data=str(data_jsonl_path),
        evaluators={
            "intent_resolution": IntentResolutionEvaluator(model_config=model_config),
            "groundedness": GroundednessEvaluator(model_config=model_config),
            "relevance": RelevanceEvaluator(model_config=model_config),
        },
        evaluator_config={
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
        },
        tags={"call_topology": "multi_forward", "granularity": "agent_leg"},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Day 5 Foundry Whole-Call vs. Per-Leg Comparison.")
    parser.add_argument("--mode", choices=["local", "foundry"], default="local")
    args = parser.parse_args()

    comparison = run_whole_call_vs_sliced_comparison()
    summary = comparison["summary"]

    print("=== Day 5 Experiment: Naive Whole-Call Eval vs. Sliced Per-Leg + Per-Handoff Eval ===")
    print(f"Total Calls: {summary['total_calls_evaluated']} ({summary['total_legs_evaluated']} Agent Legs)")
    print(f"True Passing Calls: {summary['true_passing_calls']} | True Failing Calls: {summary['true_failing_calls']}")
    print(
        f"Failures MASKED by Naive Whole-Call Eval ('Hero Recovery Bias'): "
        f"{summary['naive_whole_call_false_passes']} calls -> {summary['masked_failure_call_ids']}\n"
    )

    print(f"{'Call ID':<10} | {'Forwards':<8} | {'Whole-Call':<10} | {'Sliced Eval':<11} | {'Localized Defective Agent(s)'}")
    print("-" * 80)
    for row in comparison["call_comparisons"]:
        wc = "PASS" if row["naive_whole_call_pass"] else "FAIL"
        sl = "PASS" if row["sliced_multi_hop_pass"] else "FAIL"
        agents = ", ".join(row["localized_defective_agents"]) or "None"
        print(f"{row['call_id']:<10} | {row['total_forwards']:<8} | {wc:<10} | {sl:<11} | {agents}")

    if args.mode == "foundry":
        print("\nRunning live azure.ai.evaluation.evaluate() against Azure AI Foundry...")
        run_azure_foundry_sdk_eval()