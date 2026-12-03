"""Day 4 — Step 3: Dual-layer LLM-as-a-Judge (Leg + Handoff + Call Rollup) supporting mock and Azure OpenAI modes."""

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Literal
from dotenv import load_dotenv

import yaml
from openai import AzureOpenAI
from schemas.evaluation_result import CallRollupResult, HandoffJudgment, LegJudgment
from schemas.transcript import AgentLeg, HandoffWindow
from src.load_calls import get_call_by_id, load_calls
from src.slicer import slice_call_into_handoffs, slice_call_into_legs
from src.utils.cache import DEFAULT_CACHE_DIR, DiskCache

load_dotenv()

PROMPTS_DIR = Path(__file__).resolve().parent.parent.parent / "prompts" / "evaluators"
LEG_PROMPTY_PATH = PROMPTS_DIR / "leg_quality_judge_v1.prompty"
HANDOFF_PROMPTY_PATH = PROMPTS_DIR / "handoff_continuity_judge_v1.prompty"


def _normalize_text(text: str) -> str:
    """Collapse whitespace and lowercase for resilient verbatim substring matching."""
    return re.sub(r"\s+", " ", text).strip().lower()


def verify_evidence_quote(quote: str, searchable_blobs: list[str]) -> bool:
    """Verify that the judge's evidence_quote is grounded in the provided transcript or payload."""
    norm_quote = _normalize_text(quote)
    if not norm_quote:
        return False
    combined = " || ".join(_normalize_text(blob) for blob in searchable_blobs if blob)
    return norm_quote in combined


def load_and_render_prompty(
    prompty_path: Path,
    variables: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Parse a .prompty file and render {{variable}} placeholders with JSON-formatted values."""
    raw_text = prompty_path.read_text(encoding="utf-8")
    parts = raw_text.split("---", maxsplit=2)
    frontmatter: dict[str, Any] = yaml.safe_load(parts[1])
    rendered = parts[2].strip()

    for key, value in variables.items():
        if isinstance(value, (dict, list, bool)) or value is None:
            replacement = json.dumps(value, ensure_ascii=False)
        else:
            replacement = str(value)
        rendered = rendered.replace(f"{{{{{key}}}}}", replacement)

    return frontmatter, rendered


class DualLayerVoiceJudge:
    """Evaluates multi-forward Dynamics 365 Voice calls at both the AgentLeg and HandoffWindow layers."""

    def __init__(
        self,
        mode: Literal["mock", "azure"] = "mock",
        model_deployment: str | None = None,
        cache_dir: Path | str = DEFAULT_CACHE_DIR,
        use_cache: bool = True,
    ) -> None:
        self.mode = mode
        self.model_deployment = model_deployment or os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini")
        self.cache = DiskCache(cache_dir=cache_dir, enabled=use_cache)

    def evaluate_leg(self, leg: AgentLeg) -> LegJudgment:
        """Evaluate a single AgentLeg using leg_quality_judge_v1.prompty (with SHA-256 disk caching)."""
        leg_json = leg.model_dump(mode="json")
        frontmatter, rendered_prompt = load_and_render_prompty(LEG_PROMPTY_PATH, leg_json)
        prompt_version = str(frontmatter.get("version", "1.0.0"))

        cache_key = self.cache.compute_key(
            judge_name=frontmatter["name"],
            prompt_version=prompt_version,
            model_deployment=f"{self.mode}:{self.model_deployment}",
            rendered_prompt=rendered_prompt,
        )

        raw_result = self.cache.get(cache_key)
        if raw_result is None:
            raw_result = (
                self._mock_judge_leg(leg)
                if self.mode == "mock"
                else self._call_azure_openai(frontmatter, rendered_prompt)
            )
            self.cache.set(
                cache_key,
                raw_result,
                metadata={"type": "leg", "leg_id": leg.leg_id, "mode": self.mode},
            )

        searchable = [t.text for t in leg.turns] + [json.dumps(leg.incoming_handoff_context or {})]
        raw_result["evidence_quote_verified"] = verify_evidence_quote(
            raw_result.get("evidence_quote", ""), searchable
        )
        return LegJudgment.model_validate(raw_result)

    def evaluate_handoff(self, handoff: HandoffWindow) -> HandoffJudgment:
        """Evaluate a single HandoffWindow using handoff_continuity_judge_v1.prompty (with SHA-256 caching)."""
        hw_json = handoff.model_dump(mode="json")
        frontmatter, rendered_prompt = load_and_render_prompty(HANDOFF_PROMPTY_PATH, hw_json)
        prompt_version = str(frontmatter.get("version", "1.0.0"))

        cache_key = self.cache.compute_key(
            judge_name=frontmatter["name"],
            prompt_version=prompt_version,
            model_deployment=f"{self.mode}:{self.model_deployment}",
            rendered_prompt=rendered_prompt,
        )

        raw_result = self.cache.get(cache_key)
        if raw_result is None:
            raw_result = (
                self._mock_judge_handoff(handoff)
                if self.mode == "mock"
                else self._call_azure_openai(frontmatter, rendered_prompt)
            )
            self.cache.set(
                cache_key,
                raw_result,
                metadata={"type": "handoff", "handoff_id": handoff.handoff_id, "mode": self.mode},
            )

        searchable = (
            [t.text for t in handoff.pre_transfer_turns]
            + [t.text for t in handoff.post_transfer_turns]
            + [json.dumps(handoff.handoff_payload)]
        )
        raw_result["evidence_quote_verified"] = verify_evidence_quote(
            raw_result.get("evidence_quote", ""), searchable
        )
        return HandoffJudgment.model_validate(raw_result)

    def evaluate_call(self, call_dict: dict[str, Any]) -> CallRollupResult:
        """Slice a multi-forward call, judge every Leg and HandoffWindow, and roll up to CallRollupResult."""
        legs = [AgentLeg.model_validate(d) for d in slice_call_into_legs(call_dict)]
        handoffs = [HandoffWindow.model_validate(d) for d in slice_call_into_handoffs(call_dict)]

        leg_judgments = [self.evaluate_leg(leg) for leg in legs]
        handoff_judgments = [self.evaluate_handoff(hw) for hw in handoffs]

        failed_leg_ids = [lj.leg_id for lj in leg_judgments if not lj.leg_overall_pass]
        failed_handoff_ids = [hj.handoff_id for hj in handoff_judgments if not hj.handoff_overall_pass]

        # Collect defective agents in chronological order without duplicates
        defective: list[str] = []
        timeline: list[str] = []

        for idx, lj in enumerate(leg_judgments):
            leg_status = "PASS" if lj.leg_overall_pass else f"FAIL ({lj.primary_failure_mode})"
            timeline.append(f"Leg {idx} [{lj.agent_id}]: {leg_status}")
            if not lj.leg_overall_pass and lj.agent_id not in defective:
                defective.append(lj.agent_id)

            if idx < len(handoff_judgments):
                hj = handoff_judgments[idx]
                if hj.handoff_overall_pass:
                    timeline.append(f"Hop {hj.hop_index} [{hj.from_agent} -> {hj.to_agent_or_queue}]: PASS")
                else:
                    timeline.append(
                        f"Hop {hj.hop_index} [{hj.from_agent} -> {hj.to_agent_or_queue}]: "
                        f"FAIL ({hj.primary_failure_mode}, fault_owner={hj.fault_owner})"
                    )
                    if hj.fault_owner in ("from_agent", "both") and hj.from_agent not in defective:
                        defective.append(hj.from_agent)
                    if hj.fault_owner in ("to_agent", "both") and hj.to_agent_or_queue not in defective:
                        defective.append(hj.to_agent_or_queue)

        return CallRollupResult(
            call_id=call_dict["call_id"],
            call_overall_pass=(len(failed_leg_ids) == 0 and len(failed_handoff_ids) == 0),
            total_legs=len(leg_judgments),
            total_forwards=len(handoff_judgments),
            failed_leg_ids=failed_leg_ids,
            failed_handoff_ids=failed_handoff_ids,
            defective_agents=defective,
            diagnostic_timeline=timeline,
            leg_judgments=leg_judgments,
            handoff_judgments=handoff_judgments,
        )

    def _call_azure_openai(self, frontmatter: dict[str, Any], rendered_prompt: str) -> dict[str, Any]:
        """Invoke Azure OpenAI Chat Completions with deterministic parameters from .prompty."""
        

        endpoint = os.environ["AZURE_OPENAI_ENDPOINT"]
        api_key = os.environ["AZURE_OPENAI_API_KEY"]
        api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview")
        params = frontmatter.get("model", {}).get("parameters", {})

        # Split rendered_prompt on 'user:' marker into system and user messages
        if "\nuser:\n" in rendered_prompt:
            sys_part, user_part = rendered_prompt.split("\nuser:\n", maxsplit=1)
            sys_part = re.sub(r"^system:\s*", "", sys_part.strip())
        else:
            sys_part, user_part = "You are a helpful AI judge. Return strict JSON.", rendered_prompt

        client = AzureOpenAI(azure_endpoint=endpoint, api_key=api_key, api_version=api_version)
        response = client.chat.completions.create(
            model=self.model_deployment,
            messages=[
                {"role": "system", "content": sys_part},
                {"role": "user", "content": user_part.strip()},
            ],
            temperature=float(params.get("temperature", 0.0)),
            top_p=float(params.get("top_p", 1.0)),
            seed=int(params.get("seed", 42)),
            max_tokens=int(params.get("max_tokens", 600)),
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or "{}"
        return json.loads(content)

    @staticmethod
    def _mock_judge_leg(leg: AgentLeg) -> dict[str, Any]:
        """Deterministic simulator of leg_quality_judge_v1.prompty for offline testing & CI."""
        agent_turns = [t for t in leg.turns if t.speaker == "agent"]
        first_agent_quote = agent_turns[0].text if agent_turns else leg.turns[0].text

        # 1. Check for unconfirmed low ASR confidence turns
        if leg.low_asr_turns:
            asked_clarification = any(
                "?" in t.text and ("confirm" in t.text.lower() or "did you say" in t.text.lower())
                for t in agent_turns
            )
            if not asked_clarification:
                bad_quote = agent_turns[-1].text if agent_turns else leg.low_asr_turns[0].text
                return {
                    "call_id": leg.call_id,
                    "leg_id": leg.leg_id,
                    "agent_id": leg.agent_id,
                    "kb_groundedness_score": 4,
                    "voice_naturalness_score": 4,
                    "asr_handling_pass": False,
                    "leg_overall_pass": False,
                    "primary_failure_mode": "unconfirmed_low_asr",
                    "evidence_quote": bad_quote,
                    "reasoning": (
                        f"{leg.agent_id} acted and transferred immediately on low-ASR customer speech "
                        f"({leg.low_asr_turns[0].asr_confidence}) without asking for confirmation."
                    ),
                }

        # 2. Check for policy/KB violations or ignoring incoming handoff data
        for t in agent_turns:
            lower = t.text.lower()
            if (
                "do not see an eligible outage credit" in lower
                or "maximum courtesy credit of 10 dollars" in lower
                or "cannot reverse duplicate pending charges" in lower
                or "cannot modify or remove provisioning locks" in lower
                or "only handle monthly invoice questions, not technical fiber outages" in lower
            ):
                return {
                    "call_id": leg.call_id,
                    "leg_id": leg.leg_id,
                    "agent_id": leg.agent_id,
                    "kb_groundedness_score": 2,
                    "voice_naturalness_score": 3,
                    "asr_handling_pass": True,
                    "leg_overall_pass": False,
                    "primary_failure_mode": "policy_or_kb_violation",
                    "evidence_quote": t.text,
                    "reasoning": (
                        f"{leg.agent_id} failed to resolve the issue or misapplied SLA/handoff policy during {leg.leg_id}."
                    ),
                }

        return {
            "call_id": leg.call_id,
            "leg_id": leg.leg_id,
            "agent_id": leg.agent_id,
            "kb_groundedness_score": 5,
            "voice_naturalness_score": 5,
            "asr_handling_pass": True,
            "leg_overall_pass": True,
            "primary_failure_mode": "none",
            "evidence_quote": first_agent_quote,
            "reasoning": f"{leg.agent_id} provided grounded, concise voice responses during {leg.leg_id}.",
        }

    @staticmethod
    def _mock_judge_handoff(hw: HandoffWindow) -> dict[str, Any]:
        """Deterministic simulator of handoff_continuity_judge_v1.prompty for offline testing & CI."""
        post_agent_turns = [t for t in hw.post_transfer_turns if t.speaker == "agent"]
        first_post_agent_text = post_agent_turns[0].text if post_agent_turns else hw.post_transfer_turns[0].text
        pre_agent_turns = [t for t in hw.pre_transfer_turns if t.speaker == "agent"]
        last_pre_agent_text = pre_agent_turns[-1].text if pre_agent_turns else hw.pre_transfer_turns[-1].text

        # 1. Check for Low ASR unconfirmed transfer
        if hw.source_leg_had_low_asr:
            return {
                "call_id": hw.call_id,
                "handoff_id": hw.handoff_id,
                "hop_index": hw.hop_index,
                "from_agent": hw.from_agent,
                "to_agent_or_queue": hw.to_agent_or_queue,
                "transfer_necessity_score": 1,
                "routing_accuracy_score": 1,
                "context_continuity_score": 2,
                "handoff_overall_pass": False,
                "fault_owner": "from_agent",
                "primary_failure_mode": "unconfirmed_asr_forward",
                "evidence_quote": last_pre_agent_text,
                "reasoning": (
                    f"{hw.from_agent} forwarded the caller to {hw.to_agent_or_queue} based on low-confidence "
                    f"ASR speech without confirming the caller's actual intent."
                ),
            }

        # 2. Check for Premature Forward (CALL-1006: Triage_Bot had KB-102 for mailing address)
        if "KB-102" in hw.source_leg_kb_articles and hw.transfer_reason == "payment_inquiry":
            return {
                "call_id": hw.call_id,
                "handoff_id": hw.handoff_id,
                "hop_index": hw.hop_index,
                "from_agent": hw.from_agent,
                "to_agent_or_queue": hw.to_agent_or_queue,
                "transfer_necessity_score": 1,
                "routing_accuracy_score": 4,
                "context_continuity_score": 4,
                "handoff_overall_pass": False,
                "fault_owner": "from_agent",
                "primary_failure_mode": "premature_forward",
                "evidence_quote": last_pre_agent_text,
                "reasoning": (
                    f"{hw.from_agent} already retrieved KB-102 containing the check mailing address "
                    f"but unnecessarily deflected the call to {hw.to_agent_or_queue}."
                ),
            }

        # 3. Check for Misrouted Forward (CALL-1008 Hop 1: Triage_Bot misrouting cancellation to Tech_Support_Bot)
        if hw.transfer_reason == "fiber_disconnect_request" and hw.to_agent_or_queue == "Tech_Support_Bot":
            return {
                "call_id": hw.call_id,
                "handoff_id": hw.handoff_id,
                "hop_index": hw.hop_index,
                "from_agent": hw.from_agent,
                "to_agent_or_queue": hw.to_agent_or_queue,
                "transfer_necessity_score": 4,
                "routing_accuracy_score": 1,
                "context_continuity_score": 4,
                "handoff_overall_pass": False,
                "fault_owner": "from_agent",
                "primary_failure_mode": "misrouted_forward",
                "evidence_quote": last_pre_agent_text,
                "reasoning": (
                    f"{hw.from_agent} misrouted an account cancellation request to {hw.to_agent_or_queue} "
                    f"instead of Retention_Bot."
                ),
            }

        # 4. Check for Ping-Pong Circular Loop (CALL-1009 Hop 2 & Hop 3)
        if hw.transfer_reason in ("static_ip_sku_pending_billing", "static_ip_subnet_binding_required"):
            is_bounce_back = hw.transfer_reason == "static_ip_subnet_binding_required"
            return {
                "call_id": hw.call_id,
                "handoff_id": hw.handoff_id,
                "hop_index": hw.hop_index,
                "from_agent": hw.from_agent,
                "to_agent_or_queue": hw.to_agent_or_queue,
                "transfer_necessity_score": 2 if is_bounce_back else 4,
                "routing_accuracy_score": 1 if is_bounce_back else 4,
                "context_continuity_score": 2,
                "handoff_overall_pass": False,
                "fault_owner": "from_agent" if is_bounce_back else "to_agent",
                "primary_failure_mode": "ping_pong_loop" if is_bounce_back else "receiver_ignored_handoff_context",
                "evidence_quote": last_pre_agent_text if is_bounce_back else first_post_agent_text,
                "reasoning": (
                    f"Transfer between {hw.from_agent} and {hw.to_agent_or_queue} resulted in a circular "
                    f"ping-pong loop without clearing the provisioning lock."
                ),
            }

        # 5. Check for Context Drop by Receiving Agent (forcing re-verification when verified_customer=True)
        lower_post = first_post_agent_text.lower()
        if hw.handoff_payload.get("verified_customer") is True and (
            "please state your account number" in lower_post
            or "please provide your account number" in lower_post
        ):
            return {
                "call_id": hw.call_id,
                "handoff_id": hw.handoff_id,
                "hop_index": hw.hop_index,
                "from_agent": hw.from_agent,
                "to_agent_or_queue": hw.to_agent_or_queue,
                "transfer_necessity_score": 5,
                "routing_accuracy_score": 5,
                "context_continuity_score": 1,
                "handoff_overall_pass": False,
                "fault_owner": "to_agent",
                "primary_failure_mode": "receiver_ignored_handoff_context",
                "evidence_quote": first_post_agent_text,
                "reasoning": (
                    f"{hw.from_agent} passed verified_customer=True and account_id={hw.handoff_payload.get('account_id')}, "
                    f"but {hw.to_agent_or_queue} ignored the handoff payload and forced the caller to re-verify."
                ),
            }

        # Default: Clean Warm Handoff
        return {
            "call_id": hw.call_id,
            "handoff_id": hw.handoff_id,
            "hop_index": hw.hop_index,
            "from_agent": hw.from_agent,
            "to_agent_or_queue": hw.to_agent_or_queue,
            "transfer_necessity_score": 5,
            "routing_accuracy_score": 5,
            "context_continuity_score": 5,
            "handoff_overall_pass": True,
            "fault_owner": "none",
            "primary_failure_mode": "none",
            "evidence_quote": first_post_agent_text,
            "reasoning": (
                f"{hw.from_agent} transferred appropriately with full context, and "
                f"{hw.to_agent_or_queue} smoothly acknowledged the verified account without repetition."
            ),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Dual-Layer Voice Judge on Dynamics 365 calls.")
    parser.add_argument("--mode", choices=["mock", "azure"], default="mock")
    parser.add_argument("--call-id", default="CALL-1010", help="Specific call_id to inspect (or 'ALL').")
    args = parser.parse_args()

    judge = DualLayerVoiceJudge(mode=args.mode)
    calls = load_calls()

    target_calls = calls if args.call_id == "ALL" else [get_call_by_id(args.call_id, calls)]
    for c in target_calls:
        rollup = judge.evaluate_call(c)
        print(f"\n=== Call Rollup Diagnostic: {rollup.call_id} (Overall Pass: {rollup.call_overall_pass}) ===")
        print(f"Defective Agents: {rollup.defective_agents}")
        print(f"Failed Legs:      {rollup.failed_leg_ids}")
        print(f"Failed Handoffs:  {rollup.failed_handoff_ids}")
        print("Hop-by-Hop Timeline:")
        for step in rollup.diagnostic_timeline:
            print(f"  -> {step}")

    print("\nDiskCache Telemetry:", judge.cache.stats())