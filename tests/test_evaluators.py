"""Day 6 — Step 3: Unit tests for MultiForwardRulesEvaluator and HandoffQualityEvaluator."""

from pathlib import Path

import pytest

from src.evaluators.handoff_quality_evaluator import HandoffQualityEvaluator
from src.evaluators.multi_forward_rules_evaluator import MultiForwardRulesEvaluator
from src.load_calls import get_call_by_id, load_calls
from src.slicer import slice_call_into_handoffs


@pytest.fixture(scope="module")
def raw_calls() -> list[dict]:
    return load_calls()


def test_clean_warm_transfer_passes_both_custom_evaluators(
    raw_calls: list[dict],
    tmp_path: Path,
) -> None:
    """CALL-1004 (1 clean warm forward) must pass all deterministic rules and handoff quality checks."""
    call = get_call_by_id("CALL-1004", raw_calls)

    rules_eval = MultiForwardRulesEvaluator()
    rules_res = rules_eval(call=call)
    assert rules_res["deterministic_rules_pass"] is True
    assert rules_res["ping_pong_detected"] is False
    assert rules_res["handoff_payload_missing"] is False
    assert rules_res["repeated_verification_violation"] is False
    assert rules_res["voice_readability_violation"] is False

    handoff_eval = HandoffQualityEvaluator(mode="mock", cache_dir=tmp_path)
    hw = slice_call_into_handoffs(call)[0]
    hw_res = handoff_eval(handoff_window=hw)
    assert hw_res["handoff_overall_pass"] is True
    assert hw_res["transfer_necessity"] == 5
    assert hw_res["routing_accuracy"] == 5
    assert hw_res["warm_handoff_smoothness"] == 5
    assert hw_res["fault_owner"] == "none"


def test_two_hop_context_drop_and_missing_payload_caught(
    raw_calls: list[dict],
    tmp_path: Path,
) -> None:
    """CALL-1007 (2 forwards) must flag repeated verification on Hop 1 & 2 and missing payload on Hop 2."""
    call = get_call_by_id("CALL-1007", raw_calls)

    rules_eval = MultiForwardRulesEvaluator()
    rules_res = rules_eval(call=call)
    assert rules_res["deterministic_rules_pass"] is False
    assert rules_res["ping_pong_detected"] is False
    assert rules_res["repeated_verification_violation"] is True
    assert "CALL-1007_hop_1" in rules_res["repeated_verification_hops"]
    assert rules_res["handoff_payload_missing"] is True
    assert rules_res["missing_payload_hops"] == ["CALL-1007_hop_2"]

    handoff_eval = HandoffQualityEvaluator(mode="mock", cache_dir=tmp_path)
    hop1 = slice_call_into_handoffs(call)[0]
    hop1_res = handoff_eval(**hop1)  # Test Foundry unpacked column binding (**kwargs)
    assert hop1_res["handoff_overall_pass"] is False
    assert hop1_res["warm_handoff_smoothness"] == 1
    assert hop1_res["fault_owner"] == "to_agent"


def test_three_hop_circular_ping_pong_call_caught(raw_calls: list[dict]) -> None:
    """CALL-1009 (Triage -> Tech -> Billing -> Tech) must trigger circular_bounce and exceeded_max_forwards."""
    call = get_call_by_id("CALL-1009", raw_calls)

    rules_eval = MultiForwardRulesEvaluator(max_forwards=2)
    rules_res = rules_eval(call=call)

    assert rules_res["deterministic_rules_pass"] is False
    assert rules_res["ping_pong_detected"] is True
    assert rules_res["circular_bounce_detected"] is True
    assert rules_res["exceeded_max_forwards"] is True
    assert rules_res["handoff_payload_missing"] is True
    assert "CALL-1009_hop_3" in rules_res["missing_payload_hops"]


def test_voice_readability_violation_catches_urls_markdown_and_long_turns() -> None:
    """Verify spoken turns containing URLs, **markdown**, or >90 words are flagged."""
    synthetic_bad_voice_call = {
        "call_id": "CALL-9999",
        "turns": [
            {
                "turn_index": 0,
                "speaker": "agent",
                "agent_id": "Triage_Bot",
                "text": "Please visit https://contoso.com/billing or read **Section 4** for details.",
                "timestamp": "2026-11-10T09:00:00Z",
            },
            {
                "turn_index": 1,
                "speaker": "agent",
                "agent_id": "Triage_Bot",
                "text": " ".join(["word"] * 95),  # 95 words > 90 max_words_per_turn
                "timestamp": "2026-11-10T09:00:10Z",
            },
        ],
        "handoff_events": [],
    }

    rules_eval = MultiForwardRulesEvaluator(max_words_per_turn=90)
    res = rules_eval(call=synthetic_bad_voice_call)
    assert res["voice_readability_violation"] is True
    assert res["voice_violating_turns"] == [0, 1]
    assert res["deterministic_rules_pass"] is False