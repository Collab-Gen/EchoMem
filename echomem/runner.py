"""Shared closed-book response generator and arm execution loop."""
from __future__ import annotations

import importlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from echomem import budget, client, dataset

RESPONSE_SYSTEM_PROMPT = (
    "You are a helpful assistant with long-term memory about the user. "
    "You are given retrieved memories and the current conversation. "
    "Answer the user's final message directly and concisely, in the style "
    "of a natural chat reply — a few sentences, not a report. "
    "Use only the few most relevant memories; do not enumerate or restate "
    "the memory list. "
    "If the memories do not contain the information needed, say so plainly. "
    "Do not fabricate memories."
)


def build_response_prompt(instance: dict, delivered_memories: list[str]) -> str:
    mem_block = "\n".join(f"[{i + 1}] {m}" for i, m in enumerate(delivered_memories))
    if not mem_block:
        mem_block = "(no memory retrieved)"
    lead_in = instance.get("lead_in") or []
    if lead_in:
        lead_str = "\n".join(f"{m['role']}: {m['content']}" for m in lead_in)
        convo = f"{lead_str}\nuser: {instance['question']}"
    else:
        convo = f"user: {instance['question']}"
    return f"## Retrieved memories\n{mem_block}\n\n## Current conversation\n{convo}"


def generate_response(instance: dict, delivered_memories: list[str]) -> str:
    return client.llm(
        [
            {"role": "system", "content": RESPONSE_SYSTEM_PROMPT},
            {"role": "user", "content": build_response_prompt(instance, delivered_memories)},
        ],
        purpose="answer",
        temperature=1.0,
        thinking=True,
    )


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_arm_module(arm_name: str, repo_root: Path):
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    return importlib.import_module(f"baselines.{arm_name}.arm")


def run_pipeline(
    arm_name: str,
    data_dir: Path,
    out_dir: Path,
    split: str = "all",
    budget_tokens: int = budget.DEFAULT_BUDGET_TOKENS,
    max_items: int = budget.DEFAULT_MAX_ITEMS,
    do_build: bool = True,
    do_retrieve: bool = True,
    do_answer: bool = True,
    repo_root: Path | None = None,
) -> Path:
    """Run build -> retrieve -> closed-book answer with append-only resume."""
    repo_root = Path(repo_root or Path(__file__).resolve().parents[1])
    out_dir = Path(out_dir)
    tag = dataset.split_tag(split)
    store_root = out_dir / "stores" / arm_name
    pred_path = out_dir / "runs" / arm_name / f"predictions_{tag}.jsonl"
    build_log = out_dir / "runs" / arm_name / f"built_{tag}.jsonl"
    client.configure_cost_log(out_dir / "runs" / arm_name / "cost_log.jsonl")

    arm = load_arm_module(arm_name, repo_root)
    instances = dataset.load_instances(data_dir, split=split)
    by_conv: dict[str, list[dict]] = defaultdict(list)
    for inst in instances:
        by_conv[inst["conv_id"]].append(inst)

    built_convs: set[str] = set()
    if build_log.exists():
        for line in build_log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                built_convs.add(json.loads(line)["conv_id"])

    done_samples: dict[str, dict] = {}
    if pred_path.exists():
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("error") is None:
                    done_samples[r["sample_id"]] = r

    for conv_id, conv_instances in by_conv.items():
        conv_store_dir = store_root / conv_id
        if do_build and conv_id not in built_convs:
            client.set_context(arm=arm_name, stage="build", conv_id=conv_id)
            t0 = time.time()
            sessions = dataset.load_dialogue(data_dir, conv_id)
            arm.build(conv_id, sessions, store_dir=conv_store_dir)
            _append_jsonl(
                build_log,
                {
                    "conv_id": conv_id,
                    "arm": arm_name,
                    "build_wall_s": round(time.time() - t0, 3),
                },
            )
            built_convs.add(conv_id)

        if not (do_retrieve or do_answer):
            continue

        for inst in conv_instances:
            sid = inst["sample_id"]
            existing = done_samples.get(sid)
            if existing and (not do_answer or existing.get("response")):
                continue
            try:
                if existing and not do_retrieve and existing.get("delivered_memories") is not None:
                    delivered = existing["delivered_memories"]
                    mem_tokens = budget.verify_delivery(
                        delivered, conv_id, inst["question"], budget_tokens=budget_tokens, max_items=max_items
                    )
                    r_wall = existing.get("retrieve_wall_s", 0.0)
                else:
                    client.set_context(arm=arm_name, stage="retrieve", conv_id=conv_id)
                    t0 = time.time()
                    delivered = arm.retrieve(
                        conv_id,
                        inst["question"],
                        budget_tokens=budget_tokens,
                        max_items=max_items,
                        store_dir=conv_store_dir,
                    )
                    r_wall = round(time.time() - t0, 3)
                    mem_tokens = budget.verify_delivery(
                        delivered, conv_id, inst["question"], budget_tokens=budget_tokens, max_items=max_items
                    )

                resp = None
                a_wall = None
                if do_answer:
                    client.set_context(arm=arm_name, stage="answer", conv_id=conv_id)
                    t0 = time.time()
                    resp = generate_response(inst, delivered)
                    a_wall = round(time.time() - t0, 3)

                row = {
                    "sample_id": sid,
                    "conv_id": conv_id,
                    "category": inst["category"],
                    "type": inst["type"],
                    "question": inst["question"],
                    "delivered_memories": delivered,
                    "delivered_tokens": mem_tokens,
                    "response": resp,
                    "retrieve_wall_s": r_wall,
                    "answer_wall_s": a_wall,
                    "error": None,
                }
                _append_jsonl(pred_path, row)
                done_samples[sid] = row
            except Exception as e:  # noqa: BLE001
                _append_jsonl(
                    pred_path,
                    {
                        "sample_id": sid,
                        "conv_id": conv_id,
                        "category": inst["category"],
                        "type": inst["type"],
                        "question": inst["question"],
                        "delivered_memories": None,
                        "delivered_tokens": None,
                        "response": None,
                        "error": f"{type(e).__name__}: {e}",
                    },
                )
    return pred_path
