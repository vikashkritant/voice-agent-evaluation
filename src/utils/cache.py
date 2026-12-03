"""Day 4 — Step 2: Deterministic SHA-256 disk cache for LLM judge calls."""

import hashlib
import json
from pathlib import Path
from typing import Any

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent.parent / "runs" / ".judge_cache"


class DiskCache:
    """Content-addressable SHA-256 disk cache for deterministic LLM Judge responses."""

    def __init__(self, cache_dir: Path | str = DEFAULT_CACHE_DIR, enabled: bool = True) -> None:
        self.cache_dir = Path(cache_dir)
        self.enabled = enabled
        self.hits = 0
        self.misses = 0
        if self.enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_key(
        judge_name: str,
        prompt_version: str,
        model_deployment: str,
        rendered_prompt: str,
        extra_params: dict[str, Any] | None = None,
    ) -> str:
        """Compute a deterministic SHA-256 hex digest over all inputs that affect LLM output."""
        canonical_payload = {
            "judge_name": judge_name,
            "prompt_version": prompt_version,
            "model_deployment": model_deployment,
            "rendered_prompt": rendered_prompt,
            "extra_params": extra_params or {},
        }
        # sort_keys=True ensures key ordering never changes the SHA-256 digest
        serialized = json.dumps(canonical_payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def _path_for_key(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        """Retrieve a cached JSON response dict if present; increments hit/miss counters."""
        if not self.enabled:
            self.misses += 1
            return None

        cache_file = self._path_for_key(key)
        if not cache_file.exists():
            self.misses += 1
            return None

        self.hits += 1
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        return data.get("response")

    def set(self, key: str, response: dict[str, Any], metadata: dict[str, Any] | None = None) -> Path:
        """Persist a validated JSON response dict to disk keyed by its SHA-256 digest."""
        cache_file = self._path_for_key(key)
        if not self.enabled:
            return cache_file

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        envelope = {
            "cache_key": key,
            "metadata": metadata or {},
            "response": response,
        }
        cache_file.write_text(json.dumps(envelope, indent=2, ensure_ascii=False), encoding="utf-8")
        return cache_file

    def stats(self) -> dict[str, int | float]:
        """Return cache hit/miss telemetry for cost/audit logging."""
        total = self.hits + self.misses
        hit_rate = round(self.hits / total, 4) if total > 0 else 0.0
        return {"hits": self.hits, "misses": self.misses, "total_lookups": total, "hit_rate": hit_rate}


if __name__ == "__main__":
    cache = DiskCache()
    sample_key = cache.compute_key(
        judge_name="leg_quality_judge_v1",
        prompt_version="1.0.0",
        model_deployment="gpt-4o-mini",
        rendered_prompt="Evaluate CALL-1001_leg_0",
    )
    print("Computed SHA-256 Cache Key:", sample_key)
    cache.set(sample_key, {"call_id": "CALL-1001", "leg_overall_pass": True})
    cached_val = cache.get(sample_key)
    print("Retrieved from DiskCache:", cached_val)
    print("Cache Telemetry:", cache.stats())