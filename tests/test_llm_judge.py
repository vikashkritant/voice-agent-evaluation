"""Day 4 — Step 4: Unit tests for DualLayerVoiceJudge, 3-forward CallRollupResult, SHA-256 DiskCache, and Evidence Quote Verification."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from schemas.evaluation_result import HandoffJudgment, LegJudgment
from src.evaluators.llm_judge import DualLayerVoiceJudge, verify_evidence_quote
from src.load_calls import get_call_by_id, load_calls


@pytest.fixture(scope="module")
def raw_calls() -> list[dict]:
    return load_calls()


def test_clean_warm_forward_call_passes_rollup(raw_calls: list[dict], tmp_path: Path) -> None:
    """CALL-1004 (1 clean warm forward) should pass all legs and handoffs with zero defective agents."""
    judge = DualLayerVoiceJudge(mode="mock", cache_dir=tmp_path)
    rollup = judge.evaluate_call(get_call_by_id("CALL-1004", raw_calls))

    assert rollup.call_overall_pass is True
    assert rollup.failed_leg_ids == []
    assert rollup.failed_handoff_ids == []
    assert rollup.defective_agents == []
    assert all(lj.evidence_quote_verified for lj in rollup.leg_judgments)
    assert all(hj.evidence_quote_verified for hj in rollup.handoff_judgments)


def test_three_forward_call_pinpoints_exact_broken_hop_and_agent(
    raw_calls: list[dict],
    tmp_path: Path,
) -> None:
    """Done-When Test: CALL-1010 (3 forwards) must localize failure to Hop 2 and Leg 2 (Billing_Bot)."""
    judge = DualLayerVoiceJudge(mode="mock", cache_dir=tmp_path)
    rollup = judge.evaluate_call(get_call_by_id("CALL-1010", raw_calls))

    assert rollup.call_overall_pass is False
    assert rollup.total_legs == 4
    assert rollup.total_forwards == 3

    # Only Leg 2 (Billing_Bot) and Hop 2 (Tech_Support_Bot -> Billing_Bot) failed!
    assert rollup.failed_leg_ids == ["CALL-1010_leg_2"]
    assert rollup.failed_handoff_ids == ["CALL-1010_hop_2"]
    assert rollup.defective_agents == ["Billing_Bot"]

    hop2 = rollup.handoff_judgments[1]
    assert hop2.fault_owner == "to_agent"
    assert hop2.primary_failure_mode == "receiver_ignored_handoff_context"
    assert hop2.evidence_quote_verified is True


def test_premature_forward_distinguishes_good_leg_from_bad_transfer(
    raw_calls: list[dict],
    tmp_path: Path,
) -> None:
    """CALL-1006: Both bots speak politely (legs pass), but Hop 1 fails due to Triage_Bot premature transfer."""
    judge = DualLayerVoiceJudge(mode="mock", cache_dir=tmp_path)
    rollup = judge.evaluate_call(get_call_by_id("CALL-1006", raw_calls))

    assert rollup.call_overall_pass is False
    assert rollup.failed_leg_ids == []
    assert rollup.failed_handoff_ids == ["CALL-1006_hop_1"]
    assert rollup.defective_agents == ["Triage_Bot"]
    assert rollup.handoff_judgments[0].fault_owner == "from_agent"
    assert rollup.handoff_judgments[0].primary_failure_mode == "premature_forward"


def test_sha256_disk_cache_hits_on_repeat_evaluation(raw_calls: list[dict], tmp_path: Path) -> None:
    """First evaluation of CALL-1004 (2 legs + 1 handoff = 3 items) should miss cache; second run must hit 100%."""
    call_1004 = get_call_by_id("CALL-1004", raw_calls)

    judge_run1 = DualLayerVoiceJudge(mode="mock", cache_dir=tmp_path)
    judge_run1.evaluate_call(call_1004)
    assert judge_run1.cache.stats() == {"hits": 0, "misses": 3, "total_lookups": 3, "hit_rate": 0.0}

    judge_run2 = DualLayerVoiceJudge(mode="mock", cache_dir=tmp_path)
    judge_run2.evaluate_call(call_1004)
    assert judge_run2.cache.stats() == {"hits": 3, "misses": 0, "total_lookups": 3, "hit_rate": 1.0}


def test_evidence_quote_verification_and_rubric_contradiction_guards() -> None:
    """Verify hallucinated quotes return False and contradictory LLM pass/fail booleans raise ValidationError."""
    transcript_turns = [
        "Thank you for calling Contoso Telecom.",
        "Your current balance is 64 dollars and 50 cents.",
    ]
    assert verify_evidence_quote("current balance is 64 dollars", transcript_turns) is True
    assert verify_evidence_quote("I have cancelled your fiber service", transcript_turns) is False

    # Contradictory LLM output: kb_groundedness_score=2 (<4) but leg_overall_pass=True
    with pytest.raises(ValidationError, match="contradicts rubric scores"):
        LegJudgment(
            call_id="CALL-1001",
            leg_id="CALL-1001_leg_0",
            agent_id="Triage_Bot",
            kb_groundedness_score=2,
            voice_naturalness_score=5,
            asr_handling_pass=True,
            leg_overall_pass=True,  # Contradicts kb_groundedness_score=2!
            primary_failure_mode="policy_or_kb_violation",
            evidence_quote="Thank you",
            reasoning="Test contradiction.",
        )

    # Contradictory Handoff output: failing handoff cannot have fault_owner='none'
    with pytest.raises(ValidationError, match="failing handoff must attribute fault_owner"):
        HandoffJudgment(
            call_id="CALL-1007",
            handoff_id="CALL-1007_hop_1",
            hop_index=1,
            from_agent="Triage_Bot",
            to_agent_or_queue="Billing_Bot",
            transfer_necessity_score=5,
            routing_accuracy_score=5,
            context_continuity_score=1,
            handoff_overall_pass=False,
            fault_owner="none",  # Invalid when handoff_overall_pass is False!
            primary_failure_mode="receiver_ignored_handoff_context",
            evidence_quote="Please state your account number",
            reasoning="Test fault owner guard.",
        )