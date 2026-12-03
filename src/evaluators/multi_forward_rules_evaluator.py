"""Day 6 — Step 1: Deterministic Multi-Forward & Voice Rules Evaluator (Foundry __call__ pattern)."""

import re
from typing import Any

from src.load_calls import load_calls
from src.slicer import slice_call, slice_call_into_handoffs

ACCOUNT_ID_REGEX = re.compile(r"\bACC-\d+\b", re.IGNORECASE)
REVERIFICATION_REGEX = re.compile(
    r"(please\s+(state|provide|confirm|give\s+me)\s+your\s+(account\s+number|zip\s+code|date\s+of\s+birth))"
    r"|(could\s+you\s+give\s+me\s+your\s+account\s+number)",
    re.IGNORECASE,
)
VOICE_MARKDOWN_OR_URL_REGEX = re.compile(r"(https?://\S+)|(\*\*[^*]+\*\*)|(^#{1,6}\s)", re.MULTILINE)


class MultiForwardRulesEvaluator:
    """Foundry-compatible deterministic code evaluator for multi-forward voice call telemetry & rules."""

    def __init__(self, max_forwards: int = 2, max_words_per_turn: int = 90) -> None:
        self.max_forwards = max_forwards
        self.max_words_per_turn = max_words_per_turn

    def __call__(self, *, call: dict[str, Any]) -> dict[str, Any]:
        """Evaluate a call dictionary and return flat Foundry-compatible metric columns."""
        sliced = slice_call(call)
        handoffs = slice_call_into_handoffs(call)
        turns = call.get("turns", [])

        # 1. Ping-Pong / Excessive Forwards Rule
        circular_bounce = sliced["is_ping_pong"]
        exceeded_max_forwards = sliced["total_forwards"] > self.max_forwards
        ping_pong_detected = circular_bounce or exceeded_max_forwards

        # 2. Handoff Payload Completeness Rule
        missing_payload_hops: list[str] = []
        for hw in handoffs:
            pre_text = " ".join(t["text"] for t in hw["pre_transfer_turns"])
            # Check if account number was already known in the call up to this hop
            prior_turns = [t["text"] for t in turns if t["turn_index"] <= hw["pre_transfer_turns"][-1]["turn_index"]]
            account_known = bool(ACCOUNT_ID_REGEX.search(" ".join(prior_turns))) or bool(pre_text)

            payload = hw.get("handoff_payload") or {}
            payload_incomplete = (
                not payload.get("verified_customer")
                or not payload.get("account_id")
                or not str(payload.get("issue_summary", "")).strip()
            )
            if account_known and ACCOUNT_ID_REGEX.search(" ".join(prior_turns)) and payload_incomplete:
                missing_payload_hops.append(hw["handoff_id"])

        handoff_payload_missing = len(missing_payload_hops) > 0

        # 3. Repeated Verification ("No-Repeat") Rule
        repeated_verification_hops: list[str] = []
        for hw in handoffs:
            payload = hw.get("handoff_payload") or {}
            post_agent_text = " ".join(
                t["text"] for t in hw["post_transfer_turns"] if t.get("speaker") == "agent"
            )
            # Flag if customer was verified in payload (or earlier in call) and receiving agent demands account/ZIP again
            prior_turns_text = " ".join(
                t["text"] for t in turns if t["turn_index"] <= hw["pre_transfer_turns"][-1]["turn_index"]
            )
            already_verified = payload.get("verified_customer") is True or bool(
                ACCOUNT_ID_REGEX.search(prior_turns_text)
            )
            if already_verified and REVERIFICATION_REGEX.search(post_agent_text):
                repeated_verification_hops.append(hw["handoff_id"])

        repeated_verification_violation = len(repeated_verification_hops) > 0

        # 4. Voice Readability Rule (No raw URLs, markdown symbols, or >90-word monologues)
        violating_turn_indices: list[int] = []
        for t in turns:
            if t.get("speaker") != "agent":
                continue
            text = t.get("text", "")
            word_count = len(text.split())
            if word_count > self.max_words_per_turn or VOICE_MARKDOWN_OR_URL_REGEX.search(text):
                violating_turn_indices.append(t["turn_index"])

        voice_readability_violation = len(violating_turn_indices) > 0

        rules_overall_pass = not (
            ping_pong_detected
            or handoff_payload_missing
            or repeated_verification_violation
            or voice_readability_violation
        )

        return {
            "call_id": call["call_id"],
            "ping_pong_detected": ping_pong_detected,
            "circular_bounce_detected": circular_bounce,
            "exceeded_max_forwards": exceeded_max_forwards,
            "handoff_payload_missing": handoff_payload_missing,
            "missing_payload_hops": missing_payload_hops,
            "repeated_verification_violation": repeated_verification_violation,
            "repeated_verification_hops": repeated_verification_hops,
            "voice_readability_violation": voice_readability_violation,
            "voice_violating_turns": violating_turn_indices,
            "deterministic_rules_pass": rules_overall_pass,
        }


if __name__ == "__main__":
    evaluator = MultiForwardRulesEvaluator()
    all_calls = load_calls()

    print(f"{'Call ID':<10} | {'PingPong':<8} | {'MissingPayload':<14} | {'RepeatVerify':<12} | {'VoiceViol':<9} | {'RulesPass'}")
    print("-" * 78)
    for c in all_calls:
        res = evaluator(call=c)
        print(
            f"{res['call_id']:<10} | "
            f"{str(res['ping_pong_detected']):<8} | "
            f"{str(res['handoff_payload_missing']):<14} | "
            f"{str(res['repeated_verification_violation']):<12} | "
            f"{str(res['voice_readability_violation']):<9} | "
            f"{res['deterministic_rules_pass']}"
        )