"""Day 2 — Step 1: Pydantic v2 schemas for multi-leg and handoff voice transcripts."""

from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from datetime import datetime

class CallTurn(BaseModel):
    """Represents a single speaker turn inside a Dynamics 365 Voice call."""

    model_config = ConfigDict(extra="forbid")

    turn_index: int = Field(..., ge=0, description="Zero-based sequential turn index in the call.")
    speaker: Literal["customer", "agent"]
    agent_id: str = Field(..., min_length=1, description="Active bot or queue handling this turn.")
    agent_prompt_version: str = Field(default="unknown", min_length=1)
    text: str = Field(..., min_length=1, description="Transcribed customer speech or agent response.")
    timestamp: datetime 
    asr_confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Speech-to-text confidence (0.0 to 1.0) for customer turns; None for agent turns.",
    )
    interrupted: bool = Field(default=False, description="True if caller barged in during this turn.")
    kb_articles_used: list[str] = Field(default_factory=list)

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Turn text cannot be empty or whitespace-only.")
        return v.strip()

    @model_validator(mode="after")
    def validate_speaker_asr_consistency(self) -> "CallTurn":
        if self.speaker == "customer" and self.asr_confidence is None:
            raise ValueError(
                f"Turn {self.turn_index}: customer turns must include a numeric asr_confidence score."
            )
        return self


class HandoffEvent(BaseModel):
    """Telemetry event emitted when Agent k transfers the call to Agent k+1."""

    model_config = ConfigDict(extra="forbid")

    hop_index: int = Field(..., ge=1, description="1-based index of the call forward.")
    after_turn_index: int = Field(..., ge=0)
    timestamp: datetime 
    from_agent: str = Field(..., min_length=1)
    to_agent_or_queue: str = Field(..., min_length=1)
    transfer_reason: str = Field(..., min_length=1)
    handoff_context: dict[str, Any] = Field(
        default_factory=dict,
        description="Session variables passed across the transfer boundary (e.g., verified_customer, account_id).",
    )


class CallTranscript(BaseModel):
    """Root aggregate schema for a raw Dynamics 365 Voice call in raw_calls.jsonl."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(..., pattern=r"^CALL-\d+$")
    workitem_id: str = Field(..., min_length=1)
    channel: Literal["d365_voice"] = "d365_voice"
    scenario_category: str = Field(..., min_length=1)
    turns: list[CallTurn] = Field(..., min_length=1)
    handoff_events: list[HandoffEvent] = Field(default_factory=list)


class AgentLeg(BaseModel):
    """Validated schema for a single contiguous Agent hop (exported to data/valid_legs.jsonl)."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(..., pattern=r"^CALL-\d+$")
    leg_id: str = Field(..., min_length=1)
    leg_index: int = Field(..., ge=0)
    agent_id: str = Field(..., min_length=1)
    agent_prompt_version: str = Field(..., min_length=1)
    turns: list[CallTurn] = Field(..., min_length=1)
    turn_count: int = Field(..., ge=1)
    kb_articles_used: list[str] = Field(default_factory=list)
    incoming_handoff_context: dict[str, Any] | None = None
    outgoing_transfer_reason: str | None = None
    low_asr_turns: list[CallTurn] = Field(default_factory=list)
    barge_in_count: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_turn_count_matches_turns(self) -> "AgentLeg":
        if self.turn_count != len(self.turns):
            raise ValueError(
                f"AgentLeg {self.leg_id}: turn_count ({self.turn_count}) != len(turns) ({len(self.turns)})."
            )
        return self


class HandoffWindow(BaseModel):
    """Validated schema for a call transfer boundary slice (exported to data/valid_handoffs.jsonl)."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(..., pattern=r"^CALL-\d+$")
    handoff_id: str = Field(..., min_length=1)
    hop_index: int = Field(..., ge=1)
    from_leg_index: int = Field(..., ge=0)
    to_leg_index: int = Field(..., ge=1)
    from_agent: str = Field(..., min_length=1)
    from_agent_prompt_version: str = Field(..., min_length=1)
    to_agent_or_queue: str = Field(..., min_length=1)
    to_agent_prompt_version: str = Field(..., min_length=1)
    transfer_reason: str = Field(..., min_length=1)
    handoff_timestamp: datetime | None = None
    handoff_context: dict[str, Any] = Field(default_factory=dict)
    handoff_payload: dict[str, Any] = Field(default_factory=dict)
    pre_transfer_turns: list[CallTurn] = Field(..., min_length=1)
    post_transfer_turns: list[CallTurn] = Field(..., min_length=1)
    source_leg_kb_articles: list[str] = Field(default_factory=list)
    source_leg_had_low_asr: bool = False

    @model_validator(mode="after")
    def validate_leg_progression(self) -> "HandoffWindow":
        if self.to_leg_index != self.from_leg_index + 1:
            raise ValueError(
                f"HandoffWindow {self.handoff_id}: to_leg_index ({self.to_leg_index}) must equal "
                f"from_leg_index + 1 ({self.from_leg_index + 1})."
            )
        return self


if __name__ == "__main__":
    # Quick smoke test on CallTurn validation
    sample_turn = CallTurn(
        turn_index=0,
        speaker="customer",
        agent_id="Triage_Bot",
        agent_prompt_version="v2.1",
        text="  Hi, I need help with my bill.  ",
        timestamp="2026-11-10T09:00:00Z",
        asr_confidence=0.95,
    )
    print("Validated CallTurn:", sample_turn.model_dump())
    print("JSON-ready dict:", sample_turn.model_dump(mode="json"))