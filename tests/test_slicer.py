"""Day 1 — Step 4: Unit tests for Dynamics 365 Voice transcript loading and multi-forward call slicing."""

import pytest

from src.load_calls import get_call_by_id, load_calls, summarize_dataset
from src.slicer import (
    slice_all_calls,
    slice_call,
    slice_call_into_handoffs,
    slice_call_into_legs,
)


# 1. Shared Fixture (like xUnit IClassFixture): loads raw_calls.jsonl once for all tests in this file
@pytest.fixture(scope="module")
def raw_calls() -> list[dict]:
    return load_calls()


# 2. Test Dataset Summary
def test_raw_calls_dataset_completeness(raw_calls: list[dict]) -> None:
    summary = summarize_dataset(raw_calls)
    assert summary["total_calls"] == 12
    assert summary["zero_forward_calls"] == 3
    assert summary["single_forward_calls"] == 4
    assert summary["multi_forward_calls"] == 5
    assert summary["max_forwards_in_a_call"] == 3


# 3. Data-Driven Test (like xUnit [Theory] + [InlineData]) across 0, 1, 2, and 3 forwards
@pytest.mark.parametrize(
    "call_id,expected_legs,expected_forwards,expected_route,expected_ping_pong",
    [
        ("CALL-1001", 1, 0, ["Triage_Bot"], False),
        ("CALL-1004", 2, 1, ["Triage_Bot", "Billing_Bot"], False),
        ("CALL-1007", 3, 2, ["Triage_Bot", "Billing_Bot", "Human_Escalation_Queue"], False),
        (
            "CALL-1009",
            4,
            3,
            ["Triage_Bot", "Tech_Support_Bot", "Billing_Bot", "Tech_Support_Bot"],
            True,  # Ping-Pong: Tech_Support_Bot visited twice!
        ),
        (
            "CALL-1010",
            4,
            3,
            ["Triage_Bot", "Tech_Support_Bot", "Billing_Bot", "Human_Escalation_Queue"],
            False,
        ),
    ],
)
def test_multi_forward_topologies(
    raw_calls: list[dict],
    call_id: str,
    expected_legs: int,
    expected_forwards: int,
    expected_route: list[str],
    expected_ping_pong: bool,
) -> None:
    call = get_call_by_id(call_id, raw_calls)
    sliced = slice_call(call)

    assert sliced["total_legs"] == expected_legs
    assert sliced["total_forwards"] == expected_forwards
    assert sliced["agent_sequence"] == expected_route
    assert sliced["is_ping_pong"] is expected_ping_pong


# 4. Done-When Test: 3-forward call extracts exact pre/post turns & handoff payload
def test_three_forward_call_handoff_windows(raw_calls: list[dict]) -> None:
    call = get_call_by_id("CALL-1010", raw_calls)
    handoffs = slice_call_into_handoffs(call, pre_turns=2, post_turns=3)

    assert len(handoffs) == 3

    # Hop 2: Tech_Support_Bot -> Billing_Bot (where Billing_Bot v1.3 drops context)
    hop2 = handoffs[1]
    assert hop2["handoff_id"] == "CALL-1010_hop_2"
    assert hop2["from_agent"] == "Tech_Support_Bot"
    assert hop2["to_agent_or_queue"] == "Billing_Bot"
    assert hop2["handoff_payload"]["verified_outage_hours"] == 74
    assert [t["turn_index"] for t in hop2["pre_transfer_turns"]] == [3, 4]
    assert [t["turn_index"] for t in hop2["post_transfer_turns"]] == [5, 6, 7]


# 5. Test Low ASR Confidence & Barge-In detection
def test_voice_telemetry_flags(raw_calls: list[dict]) -> None:
    # CALL-1003 has a customer barge-in (interrupted=True)
    legs_1003 = slice_call_into_legs(get_call_by_id("CALL-1003", raw_calls))
    assert legs_1003[0]["barge_in_count"] == 1

    # CALL-1011 has low ASR confidence (0.41) on Leg 0 triggering a wrong forward
    handoffs_1011 = slice_call_into_handoffs(get_call_by_id("CALL-1011", raw_calls))
    assert handoffs_1011[0]["source_leg_had_low_asr"] is True


# 6. Test Exception Handling (like Assert.Throws<ValueError>)
def test_mismatched_handoff_events_raises_error() -> None:
    broken_call = {
        "call_id": "CALL-BROKEN",
        "turns": [
            {"turn_index": 0, "speaker": "agent", "agent_id": "Bot_A", "text": "Hi"},
            {"turn_index": 1, "speaker": "agent", "agent_id": "Bot_B", "text": "Hello"},
        ],
        "handoff_events": [],
    }
    with pytest.raises(ValueError, match="has 2 legs but 0 handoff_events"):
        slice_call_into_handoffs(broken_call)