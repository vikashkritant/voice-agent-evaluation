"""Day 3 — Step 4: Contract tests verifying .prompty files align with Day 2 Pydantic schemas."""

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import BaseModel

from schemas.transcript import AgentLeg, HandoffWindow

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts" / "evaluators"
LEG_PROMPTY_PATH = PROMPTS_DIR / "leg_quality_judge_v1.prompty"
HANDOFF_PROMPTY_PATH = PROMPTS_DIR / "handoff_continuity_judge_v1.prompty"


def parse_prompty(path: Path) -> tuple[dict[str, Any], str]:
    """Split a .prompty file into its parsed YAML frontmatter dict and Jinja2 body string."""
    raw_text = path.read_text(encoding="utf-8")
    parts = raw_text.split("---", maxsplit=2)
    assert len(parts) == 3, f"{path.name} must contain a single YAML frontmatter block delimited by '---'."

    frontmatter = yaml.safe_load(parts[1])
    body = parts[2].strip()
    return frontmatter, body


@pytest.mark.parametrize(
    "prompty_path,expected_name",
    [
        (LEG_PROMPTY_PATH, "leg_quality_judge_v1"),
        (HANDOFF_PROMPTY_PATH, "handoff_continuity_judge_v1"),
    ],
)
def test_prompty_governance_and_determinism_settings(
    prompty_path: Path,
    expected_name: str,
) -> None:
    """Every judge .prompty must enforce temperature=0.0, seed=42, and json_object output."""
    assert prompty_path.exists(), f"Missing prompty file: {prompty_path}"
    frontmatter, body = parse_prompty(prompty_path)

    assert frontmatter["name"] == expected_name
    assert "version" in frontmatter

    params = frontmatter["model"]["parameters"]
    assert params["temperature"] == 0.0
    assert params["seed"] == 42
    assert params["response_format"]["type"] == "json_object"
    assert params["max_tokens"] >= 500

    assert "system:" in body
    assert "user:" in body
    assert "evidence_quote" in body
    assert "reasoning" in body


@pytest.mark.parametrize(
    "prompty_path,pydantic_model",
    [
        (LEG_PROMPTY_PATH, AgentLeg),
        (HANDOFF_PROMPTY_PATH, HandoffWindow),
    ],
)
def test_prompty_inputs_match_pydantic_schema_and_template_placeholders(
    prompty_path: Path,
    pydantic_model: type[BaseModel],
) -> None:
    """Every declared input in .prompty must exist on the Pydantic model and appear in the prompt body."""
    frontmatter, body = parse_prompty(prompty_path)
    declared_inputs = set(frontmatter.get("inputs", {}).keys())
    model_fields = set(pydantic_model.model_fields.keys())

    # 1. Every declared input must be a valid field on AgentLeg / HandoffWindow
    missing_in_schema = declared_inputs - model_fields
    assert not missing_in_schema, (
        f"{prompty_path.name} declares inputs {missing_in_schema} that do not exist on {pydantic_model.__name__}."
    )

    # 2. Every declared input must actually be used as {{input_name}} in the template body
    for var_name in declared_inputs:
        assert f"{{{{{var_name}}}}}" in body, (
            f"{prompty_path.name} declares input '{var_name}' but never references '{{{{{var_name}}}}}' in body."
        )