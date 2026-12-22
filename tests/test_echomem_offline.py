"""Offline unit tests for EchoMem budget checks, dataset loader, and judge parsers."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from echomem import budget, dataset, evaluator, runner


def test_count_tokens_handles_literal_special_tokens():
    # Must not raise ValueError on literal special tokens in user/dialogue text.
    n = budget.count_tokens("User mentioned <|endoftext|> and <|fim_prefix|> literally.")
    assert n > 0


def test_pack_greedy_and_verify_delivery():
    candidates = ["short memory " * 5, "very long memory " * 400, "another short memory"]
    packed = budget.pack_greedy(candidates, budget_tokens=50, max_items=10)
    assert len(packed) == 2
    assert budget.verify_delivery(packed, "conv1", "q", budget_tokens=50, max_items=10) <= 50

    with pytest.raises(budget.BudgetExceededError):
        budget.verify_delivery(["x"] * 11, "conv1", "q", budget_tokens=2048, max_items=10)

    with pytest.raises(budget.BudgetExceededError):
        budget.verify_delivery(["word " * 100], "conv1", "q", budget_tokens=20, max_items=10)


def test_validate_predictions_jsonl_contract(tmp_path: Path):
    instances = [
        {"sample_id": "s1", "conv_id": "c1", "question": "q1"},
        {"sample_id": "s2", "conv_id": "c1", "question": "q2"},
    ]
    pred_path = tmp_path / "preds.jsonl"
    rows = [
        {"sample_id": "s1", "delivered_memories": ["mem1"], "response": "ans1"},
        {"sample_id": "s2", "delivered_memories": ["mem2"], "response": "ans2"},
    ]
    pred_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    validated = budget.validate_predictions_jsonl(pred_path, instances, require_response=True)
    assert set(validated) == {"s1", "s2"}

    # Missing sample rejected unless allow_partial=True
    partial_path = tmp_path / "partial.jsonl"
    partial_path.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    with pytest.raises(budget.SubmissionValidationError):
        budget.validate_predictions_jsonl(partial_path, instances)
    ok_partial = budget.validate_predictions_jsonl(partial_path, instances, allow_partial=True)
    assert set(ok_partial) == {"s1"}


def test_dataset_load_dialogue_and_instances(tmp_path: Path):
    chat_file = tmp_path / "dialogues" / "1M" / "35-b03" / "chat.json"
    chat_file.parent.mkdir(parents=True)
    chat_file.write_text(
        json.dumps([
            {
                "turns": [
                    [
                        {"role": "user", "content": "Hello ->-> 123 world", "time_anchor": "2025-01-01"},
                        {"role": "assistant", "content": "Hi there!"},
                    ]
                ]
            }
        ]),
        encoding="utf-8",
    )
    sessions = dataset.load_dialogue(tmp_path, "1M#35-b03")
    assert len(sessions) == 1
    assert sessions[0]["time_anchor"] == "2025-01-01"
    assert sessions[0]["messages"][0]["text"] == "Hello   world"

    inst_file = tmp_path / "instances.jsonl"
    inst_rows = [
        {"sample_id": "s1", "subset": "main_1006"},
        {"sample_id": "s2", "subset": "extended_303"},
    ]
    inst_file.write_text("\n".join(json.dumps(r) for r in inst_rows) + "\n", encoding="utf-8")
    assert len(dataset.load_instances(tmp_path, split="all")) == 2
    assert [r["sample_id"] for r in dataset.load_instances(tmp_path, split="main_1006")] == ["s1"]
    assert [r["sample_id"] for r in dataset.load_instances(tmp_path, split="extended_303")] == ["s2"]


def test_judge_parsers_and_aggregation():
    e2e = evaluator.parse_e2e_output(
        '{"scores": [{"id": "R3", "tier": "full", "reason": "ok"}, '
        '{"id": "R4", "tier": "partial", "reason": "caveat"}]}'
    )
    assert e2e is not None and e2e["e_i"] == 0.75
    assert evaluator.parse_e2e_output("not json") is None

    edr_full = evaluator._parse_edr_output('```json\n{"coverage":"full","evidence":[1]}\n```', n_items=3)
    assert edr_full == {"coverage": "full", "d_i": 1.0, "evidence": [1]}
    # Full coverage with empty evidence is invalid
    assert evaluator._parse_edr_output('{"coverage":"full","evidence":[]}', n_items=3) is None

    bhr_hit = evaluator._parse_bhr_output('{"present": true, "item": 2}', n_candidates=5)
    assert bhr_hit == {"b_i": 1, "item": 2}
    assert evaluator._parse_bhr_output('{"present": true, "item": 9}', n_candidates=5) is None
    assert evaluator._parse_bhr_output('{"present": false, "item": null}', n_candidates=5) == {"b_i": 0, "item": None}

    instances = [
        {"sample_id": "s1", "category": "C", "type": "C1", "gt_reference_score": 1.0},
        {"sample_id": "s2", "category": "O", "type": "O3", "gt_reference_score": 0.5},
    ]
    summary = evaluator.aggregate_metrics(
        instances,
        e2e_scores={"s1": {"e_i": 1.0}, "s2": {"e_i": 0.5}},
        edr_scores={"s1": {"d_i": 1.0}, "s2": {"d_i": 0.5}},
        bhr_scores={"s1": {"b_i": 1}, "s2": {"b_i": 0}},
    )
    assert summary["overall"]["E2E"] == 75.0
    assert summary["overall"]["EDR"] == 75.0
    assert summary["overall"]["BHR"] == 50.0
    assert summary["overall"]["UR"] == 100.0
    assert summary["overall"]["UR_paired_n"] == 1


def test_bm25_clip_window_and_prompt_builder():
    docs = ["cats sleep all day", "son has severe soy allergy in teriyaki sauce", "weather is sunny"]
    top = evaluator._bm25_top_indices(docs, "soy allergy teriyaki", top_k=2)
    assert top[0] == 1

    clipped = evaluator._clip_window("prefix <|endoftext|> " + ("word " * 400), "word", max_tokens=40)
    assert budget.count_tokens(clipped) <= 40

    prompt = runner.build_response_prompt(
        {"question": "Any glaze ideas?", "lead_in": [{"role": "user", "content": "Cooking tonight."}]},
        ["Son has severe soy allergy."],
    )
    assert "[1] Son has severe soy allergy." in prompt
    assert "user: Any glaze ideas?" in prompt


def test_split_tag_and_batch_time_anchor(tmp_path: Path):
    assert dataset.split_tag("all") == "all"
    assert dataset.split_tag("main_1006") == "main_1006"
    assert dataset.split_tag("/tmp/subsets/my custom subset.jsonl") == "my_custom_subset"

    chat_file = tmp_path / "dialogues" / "100K" / "1-b01" / "chat.json"
    chat_file.parent.mkdir(parents=True)
    chat_file.write_text(
        json.dumps([{"time_anchor": "2026-01-15", "turns": [[{"role": "user", "content": "Hi"}]]}]),
        encoding="utf-8",
    )
    sessions = dataset.load_dialogue(tmp_path, "100K#1-b01")
    assert sessions[0]["time_anchor"] == "2026-01-15"


def test_end_to_end_cli_dry_run_with_gt_reference(tmp_path: Path, monkeypatch):
    """Verify build -> retrieve -> verify_submission using gt_reference without any API calls."""
    import subprocess
    import sys

    data_dir = tmp_path / "data"
    chat_file = data_dir / "dialogues" / "100K" / "1-b01" / "chat.json"
    chat_file.parent.mkdir(parents=True)
    chat_file.write_text(
        json.dumps([{"turns": [[{"role": "user", "content": "I am allergic to peanuts."}]]}]),
        encoding="utf-8",
    )
    inst = {
        "sample_id": "demo_001",
        "conv_id": "100K#1-b01",
        "subset": "main_1006",
        "category": "C",
        "type": "C1",
        "target_memory": "User is allergic to peanuts.",
        "supporting_quote": "I am allergic to peanuts.",
        "question": "Can I eat pad thai?",
        "gt_reference_score": 1.0,
    }
    custom_split = tmp_path / "custom_sub.jsonl"
    (data_dir / "instances.jsonl").write_text(json.dumps(inst) + "\n", encoding="utf-8")
    custom_split.write_text(json.dumps(inst) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out"
    repo_root = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "run_eval.py"),
            "--arm", "gt_reference",
            "--data-dir", str(data_dir),
            "--out-dir", str(out_dir),
            "--split", str(custom_split),
            "--stages", "build,retrieve",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    pred_file = out_dir / "runs" / "gt_reference" / "predictions_custom_sub.jsonl"
    assert pred_file.is_file(), res.stderr
    res2 = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "verify_submission.py"),
            "--outputs", str(pred_file),
            "--data-dir", str(data_dir),
            "--split", str(custom_split),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[OK] Verified 1 unique predictions" in res2.stdout
