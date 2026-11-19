#!/usr/bin/env python3
"""Verify that a prediction JSONL file satisfies EchoMem's delivery budget, schema, and split coverage."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from echomem import budget, dataset  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify EchoMem predictions JSONL.")
    ap.add_argument("--outputs", required=True, type=Path, help="Path to predictions JSONL")
    ap.add_argument("--data-dir", type=Path, default=None, help="Dataset directory to enforce exact sample_id split coverage")
    ap.add_argument("--split", default="all", help="Dataset split name: all | main_1006 | extended_303 (default: all)")
    ap.add_argument("--budget-tokens", type=int, default=budget.DEFAULT_BUDGET_TOKENS)
    ap.add_argument("--max-items", type=int, default=budget.DEFAULT_MAX_ITEMS)
    ap.add_argument("--require-response", action="store_true", help="Also verify non-empty `response` strings")
    ap.add_argument("--allow-partial", action="store_true", help="Allow missing sample_ids (still rejects unknown IDs and over-budget rows)")
    args = ap.parse_args()

    expected = dataset.load_instances(args.data_dir, split=args.split) if args.data_dir is not None else None
    try:
        validated = budget.validate_predictions_jsonl(
            args.outputs,
            expected,
            budget_tokens=args.budget_tokens,
            max_items=args.max_items,
            require_response=args.require_response,
            allow_partial=args.allow_partial,
        )
    except budget.SubmissionValidationError as e:
        print(f"[FAIL] {e}", file=sys.stderr)
        return 1

    print(
        f"[OK] Verified {len(validated)} unique predictions within budget "
        f"(<= {args.max_items} items, <= {args.budget_tokens} tokens)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
