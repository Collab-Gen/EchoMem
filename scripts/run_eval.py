#!/usr/bin/env python3
"""End-to-end and stage-wise evaluation CLI for EchoMem."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from echomem import budget, client, dataset, evaluator, runner  # noqa: E402


SCORE_FIELDS = {
    "e2e": ("e_i", {0, 0.25, 0.5, 0.75, 1}),
    "edr": ("d_i", {0, 0.5, 1}),
    "bhr": ("b_i", {0, 1}),
}


def _fingerprint(*values: object) -> str:
    payload = json.dumps(values, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _load_cache(path: Path, keys: dict[str, str]) -> dict[str, dict]:
    if not path.is_file():
        return {}
    matches = {}
    for line in path.read_bytes().splitlines():
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(row, dict):
            continue
        sid = row.get("sample_id")
        if isinstance(sid, str) and sid in keys and row.get("input_sha256") == keys[sid]:
            matches[sid] = row
    return {sid: row for sid, row in matches.items() if row.get("error") is None}


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(row, ensure_ascii=False) + "\n").encode()
    # Keep later records readable even after a previously interrupted append.
    with path.open("a+b") as f:
        f.seek(0, os.SEEK_END)
        if f.tell():
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                payload = b"\n" + payload
        f.write(payload)


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        staged = Path(f.name)
        try:
            f.write(text)
            f.close()
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def _has_response(row: dict) -> bool:
    response = row.get("response")
    return isinstance(response, str) and bool(response.strip())


def _valid_score(metric: str, row: dict) -> bool:
    field, allowed = SCORE_FIELDS[metric]
    score = row.get(field)
    return row.get("error") is None and type(score) in (float, int) and score in allowed


def _load_scores(metric: str, path: Path, keys: dict[str, str]) -> dict[str, dict]:
    return {sid: row for sid, row in _load_cache(path, keys).items() if _valid_score(metric, row)}


def _record_score(metric: str, path: Path, scores: dict[str, dict], sid: str, key: str, result: dict) -> None:
    row = {**result, "sample_id": sid, "input_sha256": key}
    _append_jsonl(path, row)
    if _valid_score(metric, row):
        scores[sid] = row


def _external_answers(
    instances: dict[str, dict],
    preds: dict[str, dict],
    path: Path,
    *,
    generate: bool,
    llm_config: tuple[str, str, bool],
) -> None:
    prompt_version = hashlib.sha256(Path(runner.__file__).read_bytes()).hexdigest()
    keys = {
        sid: _fingerprint(
            prompt_version, llm_config, runner.build_response_prompt(instances[sid], row["delivered_memories"])
        )
        for sid, row in preds.items()
        if not _has_response(row)
    }
    cached = _load_cache(path, keys)
    for sid, key in keys.items():
        row = preds[sid]
        answer = cached.get(sid, {})
        if not _has_response(answer) and generate:
            instance = instances[sid]
            client.set_context(stage="answer", conv_id=instance["conv_id"])
            answer = {
                **row,
                "response": runner.generate_response(instance, row["delivered_memories"]),
                "input_sha256": key,
            }
            _append_jsonl(path, answer)
        if _has_response(answer):
            preds[sid] = {**row, "response": answer["response"]}


def main() -> int:
    ap = argparse.ArgumentParser(description="Run EchoMem baseline pipeline and multi-stage evaluation.")
    ap.add_argument("--arm", default=None, help="Baseline module name under `baselines/<arm>/arm.py`")
    ap.add_argument("--predictions", type=Path, default=None, help="External predictions JSONL (skips build/retrieve)")
    ap.add_argument("--data-dir", required=True, type=Path, help="Path to downloaded EchoMem dataset directory")
    ap.add_argument("--out-dir", type=Path, default=Path("./outputs"), help="Output directory for stores, runs, and scores")
    ap.add_argument("--split", default="all", help="Dataset split: all (1,309) | main_1006 (<=100K) | extended_303 (>100K)")
    ap.add_argument(
        "--stages",
        default="build,retrieve,answer,judge_e2e,judge_edr,judge_bhr,report",
        help="Comma-separated stages to execute",
    )
    ap.add_argument("--budget-tokens", type=int, default=budget.DEFAULT_BUDGET_TOKENS)
    ap.add_argument("--max-items", type=int, default=budget.DEFAULT_MAX_ITEMS)
    ap.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow subset evaluation with missing sample_ids (still enforces budget and rejects unknown IDs)",
    )
    args = ap.parse_args()

    os.environ["ECHOMEM_DATA_DIR"] = str(args.data_dir.resolve())
    stages = {s.strip() for s in args.stages.split(",") if s.strip()}
    tag = dataset.split_tag(args.split)

    if args.predictions is not None:
        if stages & {"build", "retrieve"}:
            ap.error("`--predictions` cannot be combined with `build` or `retrieve` stages.")
        arm_name = args.arm or args.predictions.stem
        pred_path = args.predictions
    elif args.arm:
        arm_name = args.arm
        pred_path = args.out_dir / "runs" / arm_name / f"predictions_{tag}.jsonl"
    else:
        ap.error("Provide either `--arm <name>` or `--predictions <file.jsonl>`.")
        return 2

    run_dir = args.out_dir / "runs" / arm_name
    client.configure_cost_log(run_dir / "cost_log.jsonl")
    client.set_context(arm=arm_name)

    # 1. Built-in arm pipeline execution (build / retrieve / answer)
    if args.predictions is None and (stages & {"build", "retrieve", "answer"}):
        pred_path = runner.run_pipeline(
            arm_name=arm_name,
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            split=args.split,
            budget_tokens=args.budget_tokens,
            max_items=args.max_items,
            do_build="build" in stages,
            do_retrieve="retrieve" in stages,
            do_answer="answer" in stages,
            repo_root=ROOT,
        )

    instances = dataset.load_instances(args.data_dir, split=args.split)
    by_id = {row["sample_id"]: row for row in instances}
    score_paths = {metric: run_dir / f"scores_{metric}_{tag}.jsonl" for metric in SCORE_FIELDS}
    active_metrics = {
        metric
        for metric, path in score_paths.items()
        if f"judge_{metric}" in stages or ("report" in stages and path.is_file())
    }
    if args.predictions is not None:
        active_metrics.discard("bhr")

    preds = {}
    if args.predictions is not None or active_metrics & {"e2e", "edr"}:
        try:
            preds = budget.validate_predictions_jsonl(
                pred_path,
                instances,
                budget_tokens=args.budget_tokens,
                max_items=args.max_items,
                allow_partial=args.allow_partial,
            )
        except budget.SubmissionValidationError as e:
            print(f"[FAIL] {e}", file=sys.stderr)
            return 1

    llm_config = client.llm_configuration()
    generate_external = args.predictions is not None and "answer" in stages
    if args.predictions is not None and (generate_external or "e2e" in active_metrics):
        answer_cache = run_dir / f"answers_cache_{tag}.jsonl"
        _external_answers(by_id, preds, answer_cache, generate=generate_external, llm_config=llm_config)

    if generate_external or "judge_e2e" in stages:
        missing_responses = [sid for sid, row in preds.items() if not _has_response(row)]
        if missing_responses:
            print(
                f"[FAIL] Missing or empty string response required on "
                f"{len(missing_responses)} prediction(s). Provide responses or run the answer stage.",
                file=sys.stderr,
            )
            return 1

    if generate_external:
        answer_path = run_dir / f"predictions_with_answers_{tag}.jsonl"
        _write_atomic(answer_path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in preds.values()))

    judge_version = hashlib.sha256(Path(evaluator.__file__).read_bytes()).hexdigest()
    scores: dict[str, dict] = {}
    for metric, field, judge in (
        ("e2e", "response", evaluator.score_e2e_instance),
        ("edr", "delivered_memories", evaluator.score_edr_instance),
    ):
        if metric not in active_metrics:
            continue
        keys = {
            sid: _fingerprint(metric, judge_version, llm_config, by_id[sid], row[field])
            for sid, row in preds.items()
            if metric != "e2e" or _has_response(row)
        }
        path = score_paths[metric]
        valid = scores[metric] = _load_scores(metric, path, keys)
        if f"judge_{metric}" in stages:
            for sid, key in keys.items():
                if sid not in valid:
                    result = judge(by_id[sid], preds[sid][field])
                    _record_score(metric, path, valid, sid, key, result)

    if "bhr" in active_metrics:
        arm_mod = runner.load_arm_module(args.arm, ROOT)
        export = getattr(arm_mod, "export_store_entries", None)
        if export is None:
            print(f"[INFO] `{args.arm}` does not implement `export_store_entries`; skipping BHR.", file=sys.stderr)
        else:
            is_raw = bool(getattr(arm_mod, "IS_RAW_DIALOGUE_STORE", False))
            embed_config = client.embedding_configuration()
            by_conv: dict[str, list[dict]] = defaultdict(list)
            for inst in instances:
                by_conv[inst["conv_id"]].append(inst)
            entries_by_conv = {}
            keys = {}
            for conv_id, conv_instances in by_conv.items():
                store_dir = args.out_dir / "stores" / arm_name / conv_id
                entries = entries_by_conv[conv_id] = export(conv_id, store_dir)
                store_key = _fingerprint("bhr", judge_version, llm_config, embed_config, is_raw, entries)
                keys.update({inst["sample_id"]: _fingerprint(store_key, inst) for inst in conv_instances})
            path = score_paths["bhr"]
            valid = scores["bhr"] = _load_scores("bhr", path, keys)
            if "judge_bhr" in stages:
                for conv_id, conv_instances in by_conv.items():
                    pending = [inst for inst in conv_instances if inst["sample_id"] not in valid]
                    if pending:
                        results = evaluator.score_bhr_conv(conv_id, pending, entries_by_conv[conv_id], is_raw)
                        for sid, result in results.items():
                            _record_score("bhr", path, valid, sid, keys[sid], result)

    if "report" in stages:
        if not scores:
            print("[FAIL] No judgments available. Run the desired judging stages before reporting.", file=sys.stderr)
            return 1
        if not args.allow_partial:
            incomplete = {metric: len(valid) for metric, valid in scores.items() if valid.keys() != by_id.keys()}
            if incomplete:
                counts = ", ".join(f"{metric.upper()} {count}/{len(by_id)}" for metric, count in incomplete.items())
                print(
                    f"[FAIL] Missing valid judgments for the current inputs ({counts}). "
                    "Run the corresponding judge stages to fill missing scores, or use `--allow-partial` for debugging.",
                    file=sys.stderr,
                )
                return 1
        summary = evaluator.aggregate_metrics(instances, scores.get("e2e", {}), scores.get("edr", {}), scores.get("bhr"))
        summary_path = run_dir / f"summary_{tag}.json"
        _write_atomic(summary_path, json.dumps(summary, indent=2, ensure_ascii=False))
        print(json.dumps(summary["overall"], indent=2, ensure_ascii=False))
        print(f"[OK] Summary written to {summary_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
