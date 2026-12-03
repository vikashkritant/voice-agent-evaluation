"""Day 1 — Step 1: Load and inspect raw Dynamics 365 Voice multi-forward call transcripts from JSONL."""

from pathlib import Path
import json
from typing import Any
# Write your code below following Step 1 instructions:
DATA_PATH=Path(__file__).parent.parent / "data" 
TRANSCRIPT_FILE_PATH=DATA_PATH / "raw_calls.jsonl"

def load_calls(jsonl_path: Path | str = TRANSCRIPT_FILE_PATH) -> list[dict[str, Any]]:
    """Load all call records from a JSONL file."""
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"Call transcript file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def index_calls_by_id(calls:list[dict[str,Any]])->dict[str,dict[str,Any]]:
    """ build a dictionary lookup of call_id -> call record."""
    return {call["call_id"]: call for call in calls if "call_id" in call}

def get_call_by_id(
    call_id: str,
    calls: list[dict[str, Any]] | None = None,
    jsonl_path: Path | str = TRANSCRIPT_FILE_PATH,
) -> dict[str, Any]:
    """Retrieve a single call by its call_id."""
    loaded_calls = calls if calls is not None else load_calls(jsonl_path)
    lookup = index_calls_by_id(loaded_calls)
    if call_id not in lookup:
        raise KeyError(f"Call ID '{call_id}' not found in dataset.")
    return lookup[call_id]
 
def summarize_dataset(calls: list[dict[str, Any]]) -> dict[str, Any]:
    """Produce a quick topology summary of the loaded multi-forward calls."""
    forward_counts = [len(call.get("handoff_events", [])) for call in calls]

    categories: dict[str, int] = {}
    for call in calls:
        cat = call.get("scenario_category", "unknown")
        categories[cat] = categories.get(cat, 0) + 1

    return {
        "total_calls": len(calls),
        "zero_forward_calls": sum(1 for n in forward_counts if n == 0),
        "single_forward_calls": sum(1 for n in forward_counts if n == 1),
        "multi_forward_calls": sum(1 for n in forward_counts if n >= 2),
        "max_forwards_in_a_call": max(forward_counts, default=0),
        "by_scenario_category": categories,
    }

if __name__ == "__main__":
    calls_data = load_calls()
    summary = summarize_dataset(calls_data)
    print(f"Loaded {summary['total_calls']} Dynamics 365 Voice calls:")
    print(json.dumps(summary, indent=2))