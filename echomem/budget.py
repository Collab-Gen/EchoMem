"""Delivery budget and submission contract verification (<= 10 items, <= 2,048 cl100k_base tokens)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import tiktoken

_ENC = tiktoken.get_encoding("cl100k_base")

DEFAULT_BUDGET_TOKENS = 2048
DEFAULT_MAX_ITEMS = int(os.environ.get("ECHOMEM_MAX_ITEMS", "10"))


class BudgetExceededError(RuntimeError):
    """Raised when a system's retrieve() output violates item or token caps."""


class SubmissionValidationError(RuntimeError):
    """Raised when a prediction file violates schema, budget, or split-coverage contracts."""


def count_tokens(text: str) -> int:
    return len(_ENC.encode(text, disallowed_special=()))


def count_items_tokens(items: list[str]) -> int:
    return sum(count_tokens(t) for t in items)


def verify_delivery(
    items: list[str],
    conv_id: str,
    query: str,
    budget_tokens: int = DEFAULT_BUDGET_TOKENS,
    max_items: int = DEFAULT_MAX_ITEMS,
) -> int:
    """Verify both item count and total token caps; return total token count."""
    if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
        raise TypeError(f"{conv_id}: `delivered_memories` / retrieve() output must be list[str].")
    if len(items) > max_items:
        raise BudgetExceededError(
            f"{conv_id}: delivered {len(items)} items > max_items={max_items} "
            f"(query: {query[:60]!r}). Systems must pack within budget inside retrieve()."
        )
    n_tok = count_items_tokens(items)
    if n_tok > budget_tokens:
        raise BudgetExceededError(
            f"{conv_id}: delivered {n_tok} tokens > budget_tokens={budget_tokens} "
            f"(query: {query[:60]!r}). Systems must pack within budget inside retrieve()."
        )
    return n_tok


def pack_greedy(
    candidates: list[str],
    budget_tokens: int = DEFAULT_BUDGET_TOKENS,
    max_items: int = DEFAULT_MAX_ITEMS,
) -> list[str]:
    """Helper for baselines: pack rank-ordered strings without mid-entry truncation."""
    delivered: list[str] = []
    used = 0
    for text in candidates:
        if len(delivered) >= max_items:
            break
        n = count_tokens(text)
        if used + n > budget_tokens:
            continue
        delivered.append(text)
        used += n
    return delivered


def validate_predictions_jsonl(
    pred_path: Path,
    expected_instances: list[dict] | None = None,
    *,
    budget_tokens: int = DEFAULT_BUDGET_TOKENS,
    max_items: int = DEFAULT_MAX_ITEMS,
    require_response: bool = False,
    allow_partial: bool = False,
) -> dict[str, dict]:
    """Load, deduplicate (latest row per `sample_id`), and strictly validate a predictions JSONL file."""
    if not Path(pred_path).exists():
        raise SubmissionValidationError(f"Predictions file not found: {pred_path}")

    latest_by_sid: dict[str, dict] = {}
    errors: list[str] = []

    for idx, line in enumerate(Path(pred_path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append(f"Line {idx}: invalid JSON ({e}).")
            continue
        if not isinstance(r, dict):
            errors.append(f"Line {idx}: each JSONL line must be a JSON object.")
            continue
        sid = r.get("sample_id")
        if not isinstance(sid, str) or not sid.strip():
            errors.append(f"Line {idx}: missing or invalid string `sample_id`.")
            continue
        latest_by_sid[sid] = r

    if expected_instances is not None:
        expected_map = {x["sample_id"]: x for x in expected_instances}
        unknown = sorted(set(latest_by_sid) - set(expected_map))
        if unknown:
            errors.append(
                f"Found {len(unknown)} unknown `sample_id`(s) not in the target split "
                f"(first 5: {unknown[:5]})."
            )
        missing = sorted(set(expected_map) - set(latest_by_sid))
        if missing and not allow_partial:
            errors.append(
                f"Incomplete submission: missing {len(missing)} / {len(expected_map)} expected `sample_id`(s) "
                f"(pass `--allow-partial` only for local subset debugging)."
            )
    else:
        expected_map = {}

    for sid, r in latest_by_sid.items():
        if expected_instances is not None and sid not in expected_map:
            continue
        if r.get("error") is not None:
            errors.append(f"Sample {sid}: recorded runtime error: {r['error']}")
            continue
        delivered = r.get("delivered_memories")
        try:
            verify_delivery(
                delivered,
                r.get("conv_id") or expected_map.get(sid, {}).get("conv_id", sid),
                r.get("question") or expected_map.get(sid, {}).get("question", ""),
                budget_tokens=budget_tokens,
                max_items=max_items,
            )
        except Exception as e:  # noqa: BLE001
            errors.append(f"Sample {sid}: {e}")

        response = r.get("response")
        if response is not None and not isinstance(response, str):
            errors.append(f"Sample {sid}: `response` must be a string when supplied.")
        elif require_response and not (response and response.strip()):
            errors.append(f"Sample {sid}: missing or empty string `response` required for E2E judging.")

    if errors:
        preview = "\n  - ".join(errors[:20])
        more = f"\n  ... and {len(errors) - 20} more." if len(errors) > 20 else ""
        raise SubmissionValidationError(f"Found {len(errors)} contract violation(s) in {pred_path}:\n  - {preview}{more}")

    if expected_instances is not None:
        return {sid: r for sid, r in latest_by_sid.items() if sid in expected_map}
    return latest_by_sid
