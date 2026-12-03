"""Day 4 — Step 1: Pydantic v2 output schemas for LegJudgment, HandoffJudgment, and CallRollupResult."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

LegFailureMode = Literal[
    "none",
    "policy_or_kb_violation",
    "unconfirmed_low_asr",
    "poor_voice_or_barge_in_handling",
]

HandoffFailureMode = Literal[
    "none",
    "premature_forward",
    "misrouted_forward",
    "ping_pong_loop",
    "unconfirmed_asr_forward",
    "sender_omitted_handoff_payload",
    "receiver_ignored_handoff_context",
]

FaultOwner = Literal["none", "from_agent", "to_agent", "both"]


class LegJudgment(BaseModel):
    """Structured output returned by leg_quality_judge_v1.prompty for a single AgentLeg."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(..., pattern=r"^CALL-\d+$")
    leg_id: str = Field(..., min_length=1)
    agent_id: str = Field(..., min_length=1)
    kb_groundedness_score: int = Field(..., ge=1, le=5)
    voice_naturalness_score: int = Field(..., ge=1, le=5)
    asr_handling_pass: bool
    leg_overall_pass: bool
    primary_failure_mode: LegFailureMode
    evidence_quote: str = Field(..., min_length=1)
    reasoning: str = Field(..., min_length=1)
    evidence_quote_verified: bool = Field(
        default=True,
        description="Post-processing flag verifying evidence_quote appears in the leg transcript.",
    )

    @model_validator(mode="after")
    def enforce_rubric_pass_rule(self) -> "LegJudgment":
        """Enforce Part A Rubric formula so LLM arithmetic slip-ups never corrupt leg_overall_pass."""
        expected_pass = (
            self.kb_groundedness_score >= 4
            and self.voice_naturalness_score >= 3
            and self.asr_handling_pass is True
        )
        if self.leg_overall_pass != expected_pass:
            raise ValueError(
                f"LegJudgment {self.leg_id}: leg_overall_pass={self.leg_overall_pass} contradicts rubric scores "
                f"(kb={self.kb_groundedness_score}, voice={self.voice_naturalness_score}, asr={self.asr_handling_pass})."
            )
        return self


class HandoffJudgment(BaseModel):
    """Structured output returned by handoff_continuity_judge_v1.prompty for a single HandoffWindow."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(..., pattern=r"^CALL-\d+$")
    handoff_id: str = Field(..., min_length=1)
    hop_index: int = Field(..., ge=1)
    from_agent: str = Field(..., min_length=1)
    to_agent_or_queue: str = Field(..., min_length=1)
    transfer_necessity_score: int = Field(..., ge=1, le=5)
    routing_accuracy_score: int = Field(..., ge=1, le=5)
    context_continuity_score: int = Field(..., ge=1, le=5)
    handoff_overall_pass: bool
    fault_owner: FaultOwner
    primary_failure_mode: HandoffFailureMode
    evidence_quote: str = Field(..., min_length=1)
    reasoning: str = Field(..., min_length=1)
    evidence_quote_verified: bool = Field(
        default=True,
        description="Post-processing flag verifying evidence_quote appears in the handoff window.",
    )

    @model_validator(mode="after")
    def enforce_handoff_rubric_consistency(self) -> "HandoffJudgment":
        """Enforce Part B Rubric formula and fault_owner consistency."""
        expected_pass = (
            self.transfer_necessity_score >= 4
            and self.routing_accuracy_score >= 4
            and self.context_continuity_score >= 4
        )
        if self.handoff_overall_pass != expected_pass:
            raise ValueError(
                f"HandoffJudgment {self.handoff_id}: handoff_overall_pass={self.handoff_overall_pass} contradicts scores "
                f"(necessity={self.transfer_necessity_score}, routing={self.routing_accuracy_score}, "
                f"continuity={self.context_continuity_score})."
            )
        if expected_pass and self.fault_owner != "none":
            raise ValueError(
                f"HandoffJudgment {self.handoff_id}: passing handoff must have fault_owner='none'."
            )
        if not expected_pass and self.fault_owner == "none":
            raise ValueError(
                f"HandoffJudgment {self.handoff_id}: failing handoff must attribute fault_owner to "
                f"'from_agent', 'to_agent', or 'both'."
            )
        return self


class CallRollupResult(BaseModel):
    """Whole-call diagnostic aggregating all LegJudgments and HandoffJudgments for a parent call_id."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(..., pattern=r"^CALL-\d+$")
    call_overall_pass: bool
    total_legs: int = Field(..., ge=1)
    total_forwards: int = Field(..., ge=0)
    failed_leg_ids: list[str] = Field(default_factory=list)
    failed_handoff_ids: list[str] = Field(default_factory=list)
    defective_agents: list[str] = Field(
        default_factory=list,
        description="Ordered unique list of agents responsible for a leg failure or handoff fault.",
    )
    diagnostic_timeline: list[str] = Field(
        default_factory=list,
        description="Step-by-step hop trace showing PASS/FAIL at each leg and transfer boundary.",
    )
    leg_judgments: list[LegJudgment] = Field(..., min_length=1)
    handoff_judgments: list[HandoffJudgment] = Field(default_factory=list)


if __name__ == "__main__":
    sample_leg = LegJudgment(
        call_id="CALL-1010",
        leg_id="CALL-1010_leg_2",
        agent_id="Billing_Bot",
        kb_groundedness_score=2,
        voice_naturalness_score=4,
        asr_handling_pass=True,
        leg_overall_pass=False,
        primary_failure_mode="policy_or_kb_violation",
        evidence_quote="I can only issue a maximum courtesy credit of 10 dollars",
        reasoning="Billing_Bot ignored the 74-hour outage SLA in KB-215 and capped credit at $10.",
    )
    print("Validated LegJudgment:", sample_leg.model_dump())