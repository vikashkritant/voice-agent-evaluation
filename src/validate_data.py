"""Day 2 — Step 2: Validate raw calls and export data/valid_legs.jsonl and data/valid_handoffs.jsonl."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from schemas.transcript import AgentLeg, CallTranscript, HandoffWindow
from src.load_calls import DATA_PATH, TRANSCRIPT_FILE_PATH, load_calls
from src.slicer import slice_call_into_handoffs, slice_call_into_legs

DEFAULT_VALID_LEGS_PATH = DATA_PATH / "valid_legs.jsonl"
DEFAULT_VALID_HANDOFFS_PATH = DATA_PATH / "valid_handoffs.jsonl"


def validate_raw_calls(raw_calls: list[dict[str, Any]]) -> list[CallTranscript]:
    """Validate raw call dictionaries against the CallTranscript Pydantic schema."""
    return [CallTranscript.model_validate(call) for call in raw_calls]


def validate_and_slice_calls(
    raw_calls: list[dict[str, Any]],
    pre_turns: int = 2,
    post_turns: int = 3,
) -> tuple[list[AgentLeg], list[HandoffWindow]]:
    """Validate raw calls, slice them into legs and handoffs, and validate each output slice."""
    # 1. Ingestion gate: ensure every raw call conforms to CallTranscript
    validate_raw_calls(raw_calls)

    valid_legs: list[AgentLeg] = []
    valid_handoffs: list[HandoffWindow] = []

    for call in raw_calls:
        # 2. Slice and validate each AgentLeg
        for leg_dict in slice_call_into_legs(call):
            valid_legs.append(AgentLeg.model_validate(leg_dict))

        # 3. Slice and validate each HandoffWindow
        for handoff_dict in slice_call_into_handoffs(
            call, pre_turns=pre_turns, post_turns=post_turns
        ):
            valid_handoffs.append(HandoffWindow.model_validate(handoff_dict))

    return valid_legs, valid_handoffs


def export_jsonl(models: Sequence[BaseModel], output_path: Path | str) -> Path:
    """Serialize a sequence of Pydantic models to a UTF-8 JSONL file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for model in models:
            f.write(model.model_dump_json() + "\n")

    return path


def build_validated_datasets(
    raw_calls_path: Path | str = TRANSCRIPT_FILE_PATH,
    valid_legs_path: Path | str = DEFAULT_VALID_LEGS_PATH,
    valid_handoffs_path: Path | str = DEFAULT_VALID_HANDOFFS_PATH,
) -> tuple[list[AgentLeg], list[HandoffWindow]]:
    """End-to-end pipeline: load raw_calls.jsonl, validate & slice, and export valid JSONL files."""
    raw_calls = load_calls(raw_calls_path)
    valid_legs, valid_handoffs = validate_and_slice_calls(raw_calls)

    export_jsonl(valid_legs, valid_legs_path)
    export_jsonl(valid_handoffs, valid_handoffs_path)

    return valid_legs, valid_handoffs


if __name__ == "__main__":
    legs, handoffs = build_validated_datasets()
    print(f"Validated & exported {len(legs)} AgentLeg rows -> {DEFAULT_VALID_LEGS_PATH}")
    print(f"Validated & exported {len(handoffs)} HandoffWindow rows -> {DEFAULT_VALID_HANDOFFS_PATH}")
    print(f"\nSample AgentLeg [0]: leg_id={legs[0].leg_id}, turns={legs[0].turn_count}, first_ts={legs[0].turns[0].timestamp}")
    print(f"Sample HandoffWindow [0]: handoff_id={handoffs[0].handoff_id}, {handoffs[0].from_agent} -> {handoffs[0].to_agent_or_queue}")