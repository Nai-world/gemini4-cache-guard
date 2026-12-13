"""
gemini4_cache_guard.py — Drop-in Prompt Prefix & Billing Guard for Gemini 4 (Jan 12, 2027 Ready)
Author: Nai (https://neoai.world | @neoai_world)
License: MIT

Covers official Google Gemini API Context Caching rules for Gemini 4 models:
1. 4,096-token minimum floor on all Gemini 4 models (replaces legacy 2,048 assumption).
2. January 12, 2027 pricing transition:
   - Cache writes billed at 1.25x of service tier base input rate (default min 5-min TTL).
   - Cache reads remain at 0.05x (-95% discount) across Standard, Flex, Priority, Batch.
   - `cache_control={"mode": "off"}` opts out of 1.25x cache writes on single-turn / unique
     requests while STILL allowing 0.05x cached reads of already-warm prefixes.
3. Trailing 2,050-token window rule in multi-turn / agent loops.
4. Four-layer deterministic prefix hygiene:
   [1] thinking_level + response_format mode + built-in server tools
   [2] tools (serialized BEFORE system_instruction! Key/order mutations bust system_instruction)
   [3] system_instruction (must contain zero volatile timestamps/UUIDs)
   [4] prior turns + response_format schema + latest user input (volatile fields belong here)
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

GEMINI4_MIN_CACHE_TOKENS: int = 4096
GEMINI4_TRAILING_WINDOW_TOKENS: int = 2050
JAN_2027_CACHE_SURCHARGE_UTC = datetime(2027, 1, 12, 0, 0, 0, tzinfo=timezone.utc)

CACHE_READ_MULTIPLIER: float = 0.05   # -95% discount on all Gemini 4 tiers
CACHE_WRITE_MULTIPLIER_PRE_JAN12: float = 1.00
CACHE_WRITE_MULTIPLIER_FROM_JAN12: float = 1.25

# Volatile pattern detector for static prefix auditing (ISO dates, Unix timestamps, UUIDs)
_VOLATILE_REGEX = re.compile(
    r"(\b202[4-9]-\d{2}-\d{2}[T ]\d{2}:\d{2})"
    r"|(\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-5][0-9a-fA-F]{3}-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}\b)"
)


@dataclass(frozen=True)
class CarbonBillingQuote:
    """Exact USD & micro-USD breakdown for a single Gemini 4 interaction step."""
    input_base_rate_per_1m: float
    cache_write_rate_per_1m: float
    cache_read_rate_per_1m: float
    output_rate_per_1m: float
    cached_read_tokens: int
    cache_write_tokens: int
    uncached_standard_tokens: int
    output_and_thought_tokens: int
    search_queries_count: int
    total_usd: float
    total_micro_usd: int
    hit_rate_pct: float


def get_carbon_rates_per_1m(
    is_flex: bool = False,
    now_utc: datetime | None = None,
    is_batch: bool = False,
) -> tuple[float, float, float, float]:
    """
    Returns (base_input, cache_write_input, cached_read_input, output) in USD per 1M tokens
    for `gemini-4-carbon`, accounting for Flex (-50%) and the Jan 12, 2027 cache-write rule.
    """
    ts = now_utc or datetime.now(timezone.utc)
    base_in = 4.00
    base_out = 20.00
    if is_flex:
        base_in *= 0.5
        base_out *= 0.5

    cached_read = round(base_in * CACHE_READ_MULTIPLIER, 6)
    # Batch API remains exempt from the 1.25x write surcharge per Google announcement
    if (not is_batch) and ts >= JAN_2027_CACHE_SURCHARGE_UTC:
        cache_write = round(base_in * CACHE_WRITE_MULTIPLIER_FROM_JAN12, 6)
    else:
        cache_write = base_in

    return (base_in, cache_write, cached_read, base_out)


def recommend_cache_control(
    expected_turns_within_ttl: int,
    prefix_tokens_est: int = GEMINI4_MIN_CACHE_TOKENS,
    cache_already_warm: bool = False,
) -> dict[str, str] | None:
    """
    Decides whether to pass `cache_control={"mode": "off"}` on `interactions.create`.

    Math from First Principles (from Jan 12, 2027):
    - Writing P tokens costs 1.25x, reading costs 0.05x.
    - Break-even requires at least 1 subsequent cached read within TTL (1.25 + 0.05 = 1.30 < 2.00).
    - If `expected_turns_within_ttl <= 1` (e.g., an isolated single-step cron check with cold cache
      or a one-off unique document summary), disabling cache writes saves 20% on input (1.00x vs 1.25x)
      while STILL reading any already-cached prefix at 0.05x (-95%)!
    """
    if prefix_tokens_est < GEMINI4_MIN_CACHE_TOKENS:
        return None
    if expected_turns_within_ttl <= 1:
        return {"mode": "off"}
    if cache_already_warm and expected_turns_within_ttl == 1:
        return {"mode": "off"}
    return None


def compute_carbon_step_cost(
    total_input_tokens: int,
    total_cached_tokens: int,
    output_and_thought_tokens: int,
    cache_write_tokens: int | None = None,
    cache_write_disabled: bool = False,
    is_flex: bool = False,
    is_batch: bool = False,
    search_queries_count: int = 0,
    free_search_exhausted: bool = False,
    now_utc: datetime | None = None,
) -> CarbonBillingQuote:
    """
    Computes exact step cost before parser validation.
    Compatible both before and after January 12, 2027:
    - If `usage` exposes explicit `cache_write_tokens` (or `total_cache_write_tokens`), pass it directly.
    - Otherwise, after Jan 12, 2027, when `cache_write_disabled` is False and `total_input_tokens >= 4096`,
      conservatively estimates newly written prefix tokens outside the 2,050-token trailing window
      so local budget guards never under-account API spend.
    """
    ts = now_utc or datetime.now(timezone.utc)
    base_in, write_in, read_in, out_r = get_carbon_rates_per_1m(
        is_flex=is_flex, now_utc=ts, is_batch=is_batch
    )

    total_in = max(0, int(total_input_tokens))
    cached = max(0, min(total_in, int(total_cached_tokens)))
    remaining_in = total_in - cached

    if cache_write_tokens is not None:
        written = max(0, min(remaining_in, int(cache_write_tokens)))
    elif (
        ts >= JAN_2027_CACHE_SURCHARGE_UTC
        and not cache_write_disabled
        and not is_batch
        and total_in >= GEMINI4_MIN_CACHE_TOKENS
    ):
        # Conservative upper bound: Gemini 4 keeps a trailing 2,050-token uncached window
        written = max(0, remaining_in - GEMINI4_TRAILING_WINDOW_TOKENS)
    else:
        written = 0

    uncached_std = max(0, remaining_in - written)

    token_usd = (
        (cached / 1_000_000.0) * read_in
        + (written / 1_000_000.0) * write_in
        + (uncached_std / 1_000_000.0) * base_in
        + (max(0, int(output_and_thought_tokens)) / 1_000_000.0) * out_r
    )
    search_usd = (max(0, int(search_queries_count)) * 0.014) if free_search_exhausted else 0.0
    total_usd = round(token_usd + search_usd, 6)
    total_micro_usd = int(round((token_usd + search_usd) * 1_000_000))
    hit_rate = round((cached / total_in) * 100.0, 2) if total_in > 0 else 0.0

    return CarbonBillingQuote(
        input_base_rate_per_1m=base_in,
        cache_write_rate_per_1m=write_in,
        cache_read_rate_per_1m=read_in,
        output_rate_per_1m=out_r,
        cached_read_tokens=cached,
        cache_write_tokens=written,
        uncached_standard_tokens=uncached_std,
        output_and_thought_tokens=max(0, int(output_and_thought_tokens)),
        search_queries_count=max(0, int(search_queries_count)),
        total_usd=total_usd,
        total_micro_usd=total_micro_usd,
        hit_rate_pct=hit_rate,
    )


def _sort_json_tree(obj: Any) -> Any:
    """Recursively sorts dictionary keys to prevent Layer-2 tool schema serialization drift."""
    if isinstance(obj, Mapping):
        return {k: _sort_json_tree(obj[k]) for k in sorted(obj.keys())}
    if isinstance(obj, list):
        return [_sort_json_tree(item) for item in obj]
    return obj


def canonicalize_tools_for_gemini4(tools: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """
    Stabilizes Layer 2 of the Gemini 4 prompt prefix:
    - Preserves exact array order of non-deferred custom functions (or sorts by `name` once at boot);
    - Recursively sorts all nested JSON Schema keys (`parameters`, `properties`, `required`)
      so dict key ordering never invalidates `system_instruction` below Layer 2.
    """
    stabilized = [_sort_json_tree(copy.deepcopy(t)) for t in tools]
    return stabilized


def audit_gemini4_request_prefix(payload: Mapping[str, Any]) -> list[str]:
    """
    Static linter for `client.interactions.create` payloads.
    Returns human-readable warnings for any pattern known to break Gemini 4 implicit caching.
    """
    warnings: list[str] = []

    sys_inst = str(payload.get("system_instruction") or "")
    tools = payload.get("tools") or []
    prev_id = payload.get("previous_interaction_id")
    gen_cfg = payload.get("generation_config") or {}

    # 1. Stateful follow-up omission check
    if prev_id:
        if not sys_inst:
            warnings.append(
                "previous_interaction_id set without system_instruction: stateful turns do NOT "
                "persist system_instruction; omitting it busts the prefix."
            )
        if not tools:
            warnings.append(
                "previous_interaction_id set without tools: resend identical tools on every turn."
            )
        if "thinking_level" not in gen_cfg:
            warnings.append(
                "previous_interaction_id set without explicit generation_config.thinking_level: "
                "Layer 1 must remain identical across turns."
            )

    # 2. Volatile data inside system_instruction or tool descriptions
    if _VOLATILE_REGEX.search(sys_inst):
        warnings.append(
            "Detected ISO timestamp or UUID inside system_instruction (Layer 3). "
            "Move all volatile timestamps/IDs to the final user input block (Layer 4)."
        )

    tools_dump = json.dumps(tools, ensure_ascii=False)
    if _VOLATILE_REGEX.search(tools_dump):
        warnings.append(
            "Detected dynamic timestamp or UUID inside tools schema (Layer 2). "
            "Mutating Layer 2 invalidates both tools and system_instruction."
        )

    # 3. Rough 4,096-token floor check (~4 chars per token heuristic)
    rough_tokens = (len(sys_inst) + len(tools_dump) + len(json.dumps(payload.get("input", ""), ensure_ascii=False))) // 4
    if rough_tokens < GEMINI4_MIN_CACHE_TOKENS:
        warnings.append(
            f"Estimated total input (~{rough_tokens} tokens) is below Gemini 4's 4,096-token "
            "implicit cache floor (note: 2,048 applies only to legacy Gemini 2.5)."
        )

    return warnings
