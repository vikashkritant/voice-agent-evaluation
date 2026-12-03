"""Day 1 — Step 2 & 3: Slice multi-forward Dynamics 365 Voice call transcripts into Agent Legs and Handoff Windows."""

import itertools
import json
from typing import Any
from src.load_calls import get_call_by_id, load_calls

# We will implement slice_call_into_legs() and slice_call_into_handoffs() here in Step 2 & Step 3.

def _deduplicate_preserve_order(items: list[str]) -> list[str]:
    """Deduplicate a list of strings while preserving first-seen order."""
    return list(dict.fromkeys(items))


def slice_call_into_legs(
    call: dict[str, Any],
    low_asr_threshold: float = 0.60,
) -> list[dict[str, Any]]:
    """Slice a single call transcript into sequential Agent Legs."""
    call_id = call["call_id"]
    turns = call.get("turns", [])
    handoff_events = call.get("handoff_events", [])

    legs: list[dict[str, Any]] = []

    # Group contiguous turns by agent_id
    grouped_turns = itertools.groupby(turns, key=lambda t: t.get("agent_id", "unknown_agent"))

    for leg_index, (agent_id, turn_iter) in enumerate(grouped_turns):
        # IMPORTANT: turn_iter is a one-pass iterator, so materialize it into a list first!
        leg_turns = list(turn_iter)

        prompt_versions = [
            t.get("agent_prompt_version")
            for t in leg_turns
            if t.get("agent_prompt_version")
        ]
        agent_prompt_version = prompt_versions[0] if prompt_versions else "unknown"

        # Flatten kb_articles_used across turns in this leg (like LINQ SelectMany) and deduplicate
        kb_articles = _deduplicate_preserve_order(
            [kb for t in leg_turns for kb in t.get("kb_articles_used", [])]
        )

        # Find customer turns with low STT/ASR confidence
        low_asr_turns = [
            t
            for t in leg_turns
            if t.get("speaker") == "customer"
            and t.get("asr_confidence") is not None
            and t["asr_confidence"] < low_asr_threshold
        ]

        barge_in_count = sum(1 for t in leg_turns if t.get("interrupted", False))

        # Link incoming handoff context (if leg_index > 0) and outgoing transfer reason
        incoming_handoff = (
            handoff_events[leg_index - 1].get("handoff_context")
            if 0 < leg_index <= len(handoff_events)
            else None
        )
        outgoing_transfer_reason = (
            handoff_events[leg_index].get("transfer_reason")
            if leg_index < len(handoff_events)
            else None
        )

        legs.append(
            {
                "call_id": call_id,
                "leg_id": f"{call_id}_leg_{leg_index}",
                "leg_index": leg_index,
                "agent_id": agent_id,
                "agent_prompt_version": agent_prompt_version,
                "turns": leg_turns,
                "turn_count": len(leg_turns),
                "kb_articles_used": kb_articles,
                "incoming_handoff_context": incoming_handoff,
                "outgoing_transfer_reason": outgoing_transfer_reason,
                "low_asr_turns": low_asr_turns,
                "barge_in_count": barge_in_count,
            }
        )

    return legs

def slice_call_into_handoffs(
    call: dict[str, Any],
    pre_turns: int = 2,
    post_turns: int = 3,
) -> list[dict[str, Any]]:
    """Slice a multi-forward call into Handoff Windows across every agent transition boundary."""
    if pre_turns < 1 or post_turns < 1:
        raise ValueError("pre_turns and post_turns must both be >= 1")
    call_id = call["call_id"]
    legs = slice_call_into_legs(call)
    handoff_events = call.get("handoff_events", [])
    # Single-agent call (0 forwards) -> no handoff windows
    if len(legs) <= 1:
        return []
    if len(handoff_events) != len(legs) - 1:
        raise ValueError(
            f"Call {call_id} has {len(legs)} legs but {len(handoff_events)} handoff_events "
            f"(expected {len(legs) - 1})."
        )
    handoff_windows: list[dict[str, Any]] = []
    # Pair (Leg k, Leg k+1, HandoffEvent k) using zip()
    for idx, (leg_k, leg_k_plus_1, event) in enumerate(
        zip(legs, legs[1:], handoff_events), start=1
    ):
        hop_index = event.get("hop_index", idx)
        handoff_context = event.get("handoff_context", {})
        # Negative slice [-pre_turns:] gets last N turns of Leg k
        pre_slice = leg_k["turns"][-pre_turns:]
        # Positive slice [:post_turns] gets first M turns of Leg k+1
        post_slice = leg_k_plus_1["turns"][:post_turns]
        handoff_windows.append(
            {
                "call_id": call_id,
                "handoff_id": f"{call_id}_hop_{hop_index}",
                "hop_index": hop_index,
                "from_leg_index": leg_k["leg_index"],
                "to_leg_index": leg_k_plus_1["leg_index"],
                "from_agent": event.get("from_agent", leg_k["agent_id"]),
                "from_agent_prompt_version": leg_k["agent_prompt_version"],
                "to_agent_or_queue": event.get("to_agent_or_queue", leg_k_plus_1["agent_id"]),
                "to_agent_prompt_version": leg_k_plus_1["agent_prompt_version"],
                "transfer_reason": event.get("transfer_reason", "unspecified"),
                "handoff_timestamp": event.get("timestamp"),
                "handoff_context": handoff_context,
                "handoff_payload": handoff_context,
                "pre_transfer_turns": pre_slice,
                "post_transfer_turns": post_slice,
                "source_leg_kb_articles": leg_k["kb_articles_used"],
                "source_leg_had_low_asr": len(leg_k["low_asr_turns"]) > 0,
            }
        )
    return handoff_windows

def slice_call(
    call: dict[str, Any],
    pre_turns: int = 2,
    post_turns: int = 3,
) -> dict[str, Any]:
    """Produce a complete structural decomposition of a single call into Legs and Handoff Windows."""
    legs = slice_call_into_legs(call)
    handoffs = slice_call_into_handoffs(call, pre_turns=pre_turns, post_turns=post_turns)
    agent_sequence = [leg["agent_id"] for leg in legs]
    is_ping_pong = len(agent_sequence) > len(set(agent_sequence))
    return {
        "call_id": call["call_id"],
        "workitem_id": call.get("workitem_id"),
        "scenario_category": call.get("scenario_category", "unknown"),
        "agent_sequence": agent_sequence,
        "total_legs": len(legs),
        "total_forwards": len(handoffs),
        "is_ping_pong": is_ping_pong,
        "legs": legs,
        "handoff_windows": handoffs,
    }

def slice_all_calls(
    calls: list[dict[str, Any]],
    pre_turns: int = 2,
    post_turns: int = 3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Slice a dataset of calls into flat lists of all AgentLegs and all HandoffWindows."""
    all_legs = [leg for call in calls for leg in slice_call_into_legs(call)]
    all_handoffs = [
        hw
        for call in calls
        for hw in slice_call_into_handoffs(call, pre_turns=pre_turns, post_turns=post_turns)
    ]
    return all_legs, all_handoffs

if __name__ == "__main__":
    all_calls = load_calls()
    all_legs_list, all_handoffs_list = slice_all_calls(all_calls)
    print(f"Sliced {len(all_calls)} calls -> {len(all_legs_list)} Legs and {len(all_handoffs_list)} Handoff Windows.\n")

    sliced = slice_call(get_call_by_id("CALL-1010", all_calls))
    print(f"=== 3-Forward Call Breakdown: {sliced['call_id']} ===")
    print(f"Agent Route: {' -> '.join(sliced['agent_sequence'])}")
    for hw in sliced["handoff_windows"]:
        print(
            f"  [Hop {hw['hop_index']}] {hw['from_agent']} -> {hw['to_agent_or_queue']} "
            f"(reason={hw['transfer_reason']}) | "
            f"pre_turns={len(hw['pre_transfer_turns'])}, post_turns={len(hw['post_transfer_turns'])}, "
            f"verified={hw['handoff_payload'].get('verified_customer')}"
        )