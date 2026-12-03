"""Day 6 — Step 2: Foundry-compatible Custom Prompty Handoff Quality Evaluator (__call__ pattern)."""
"""Day 6 — Step 2: Foundry-compatible Custom Prompty Handoff Quality Evaluator (__call__ pattern)."""

from pathlib import Path
from typing import Any, Literal

from schemas.transcript import HandoffWindow
from src.evaluators.llm_judge import DualLayerVoiceJudge
from src.utils.cache import DEFAULT_CACHE_DIR
from src.validate_data import build_validated_datasets


class HandoffQualityEvaluator:
    """Foundry-compatible custom evaluator wrapping handoff_continuity_judge_v1.prompty."""

    def __init__(
        self,
        mode: Literal["mock", "azure"] = "mock",
        model_deployment: str | None = None,
        cache_dir: Path | str = DEFAULT_CACHE_DIR,
        use_cache: bool = True,
    ) -> None:
        self.judge = DualLayerVoiceJudge(
            mode=mode,
            model_deployment=model_deployment,
            cache_dir=cache_dir,
            use_cache=use_cache,
        )

    def __call__(
        self,
        *,
        handoff_window: HandoffWindow | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Evaluate a HandoffWindow (passed either as an object/dict or unpacked JSONL columns)."""
        if isinstance(handoff_window, HandoffWindow):
            hw = handoff_window
        elif isinstance(handoff_window, dict):
            hw = HandoffWindow.model_validate(handoff_window)
        else:
            hw = HandoffWindow.model_validate(kwargs)

        judgment = self.judge.evaluate_handoff(hw)

        return {
            "call_id": judgment.call_id,
            "handoff_id": judgment.handoff_id,
            "hop_index": judgment.hop_index,
            "from_agent": judgment.from_agent,
            "to_agent_or_queue": judgment.to_agent_or_queue,
            "transfer_necessity": judgment.transfer_necessity_score,
            "routing_accuracy": judgment.routing_accuracy_score,
            "warm_handoff_smoothness": judgment.context_continuity_score,
            "handoff_overall_pass": judgment.handoff_overall_pass,
            "fault_owner": judgment.fault_owner,
            "primary_failure_mode": judgment.primary_failure_mode,
            "evidence_quote": judgment.evidence_quote,
            "evidence_quote_verified": judgment.evidence_quote_verified,
            "reasoning": judgment.reasoning,
        }


if __name__ == "__main__":
    _, valid_handoffs = build_validated_datasets()
    evaluator = HandoffQualityEvaluator(mode="mock")

    print(
        f"{'Handoff ID':<16} | {'Route':<38} | {'Nec':<3} | {'Rte':<3} | {'Smth':<4} | {'Pass':<5} | {'Fault Owner'}"
    )
    print("-" * 92)
    for hw in valid_handoffs:
        res = evaluator(handoff_window=hw)
        route = f"{res['from_agent']} -> {res['to_agent_or_queue']}"
        print(
            f"{res['handoff_id']:<16} | "
            f"{route:<38} | "
            f"{res['transfer_necessity']:<3} | "
            f"{res['routing_accuracy']:<3} | "
            f"{res['warm_handoff_smoothness']:<4} | "
            f"{str(res['handoff_overall_pass']):<5} | "
            f"{res['fault_owner']}"
        )