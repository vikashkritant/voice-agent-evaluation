"""Day 2 — Step 3: Unit tests for Pydantic v2 schema validation and JSONL dataset export."""

from datetime import datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from schemas.transcript import AgentLeg, CallTurn, HandoffWindow
from src.validate_data import build_validated_datasets


def test_build_validated_datasets_and_roundtrip_jsonl(tmp_path: Path) -> None:
    """Verify all 12 calls validate, export to JSONL, and deserialize back into Pydantic models."""
    legs_file = tmp_path / "valid_legs.jsonl"
    handoffs_file = tmp_path / "valid_handoffs.jsonl"

    legs, handoffs = build_validated_datasets(
        valid_legs_path=legs_file,
        valid_handoffs_path=handoffs_file,
    )

    assert len(legs) == 28
    assert len(handoffs) == 16
    assert legs_file.exists()
    assert handoffs_file.exists()

    # Round-trip deserialization from JSONL lines -> Pydantic models
    reloaded_legs = [
        AgentLeg.model_validate_json(line)
        for line in legs_file.read_text(encoding="utf-8").splitlines()
    ]
    reloaded_handoffs = [
        HandoffWindow.model_validate_json(line)
        for line in handoffs_file.read_text(encoding="utf-8").splitlines()
    ]

    assert len(reloaded_legs) == 28
    assert len(reloaded_handoffs) == 16
    assert isinstance(reloaded_legs[0].turns[0].timestamp, datetime)


def test_call_turn_rejects_customer_turn_without_asr_confidence() -> None:
    """Customer turns must always carry a numeric STT/ASR confidence score."""
    with pytest.raises(ValidationError, match="customer turns must include a numeric asr_confidence"):
        CallTurn(
            turn_index=1,
            speaker="customer",
            agent_id="Triage_Bot",
            text="Check my balance please.",
            timestamp="2026-11-10T09:00:10Z",
            asr_confidence=None,
        )


@pytest.mark.parametrize("bad_asr", [-0.05, 1.05, 2.0])
def test_call_turn_rejects_out_of_range_asr_confidence(bad_asr: float) -> None:
    """asr_confidence must be strictly within [0.0, 1.0]."""
    with pytest.raises(ValidationError):
        CallTurn(
            turn_index=1,
            speaker="customer",
            agent_id="Triage_Bot",
            text="Hello",
            timestamp="2026-11-10T09:00:10Z",
            asr_confidence=bad_asr,
        )


def test_call_turn_rejects_blank_text_and_invalid_timestamp() -> None:
    """Whitespace-only text or malformed timestamps must fail validation."""
    with pytest.raises(ValidationError, match="Turn text cannot be empty"):
        CallTurn(
            turn_index=0,
            speaker="agent",
            agent_id="Triage_Bot",
            text="    ",
            timestamp="2026-11-10T09:00:00Z",
        )

    with pytest.raises(ValidationError):
        CallTurn(
            turn_index=0,
            speaker="agent",
            agent_id="Triage_Bot",
            text="Hello",
            timestamp="not-a-valid-timestamp",
        )


def test_extra_fields_are_forbidden() -> None:
    """ConfigDict(extra='forbid') must reject undocumented telemetry fields."""
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        CallTurn(
            turn_index=0,
            speaker="agent",
            agent_id="Triage_Bot",
            text="Hello",
            timestamp="2026-11-10T09:00:00Z",
            unexpected_field="should_fail",  # type: ignore[call-arg]
        )


def test_handoff_window_rejects_non_sequential_leg_indices() -> None:
    """HandoffWindow must enforce to_leg_index == from_leg_index + 1."""
    sample_turn = CallTurn(
        turn_index=0,
        speaker="agent",
        agent_id="Triage_Bot",
        text="Transferring you now.",
        timestamp="2026-11-10T09:00:00Z",
    )
    with pytest.raises(ValidationError, match="to_leg_index .* must equal from_leg_index \\+ 1"):
        HandoffWindow(
            call_id="CALL-1004",
            handoff_id="CALL-1004_hop_1",
            hop_index=1,
            from_leg_index=0,
            to_leg_index=2,  # Invalid jump from Leg 0 -> Leg 2!
            from_agent="Triage_Bot",
            from_agent_prompt_version="v2.1",
            to_agent_or_queue="Billing_Bot",
            to_agent_prompt_version="v1.4",
            transfer_reason="billing_dispute",
            pre_transfer_turns=[sample_turn],
            post_transfer_turns=[sample_turn],
        )