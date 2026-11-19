"""Vanilla RAG baseline: turn-pair dense vector retrieval with greedy budget packing."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from echomem import budget, client

IS_RAW_DIALOGUE_STORE = True


def _segment_turns(sessions: list[dict]) -> list[str]:
    turns: list[str] = []
    cur: list[str] = []
    for s in sessions:
        for m in s["messages"]:
            if m["role"] == "user" and cur:
                turns.append("\n".join(cur))
                cur = []
            cur.append(f"{m['role']}: {m['text']}")
    if cur:
        turns.append("\n".join(cur))
    return turns


def build(conv_id: str, sessions: list[dict], store_dir: Path) -> None:
    store_dir.mkdir(parents=True, exist_ok=True)
    items = _segment_turns(sessions)
    vecs = (
        client.embed(items, is_query=False, purpose="build_embed")
        if items
        else np.zeros((0, client.get_embed_dim()), dtype=np.float32)
    )
    (store_dir / "items.jsonl").write_text(
        "\n".join(json.dumps({"text": t}, ensure_ascii=False) for t in items),
        encoding="utf-8",
    )
    np.save(store_dir / "vecs.npy", vecs)


def retrieve(
    conv_id: str,
    query: str,
    budget_tokens: int = 2048,
    max_items: int = 10,
    store_dir: Path | None = None,
) -> list[str]:
    assert store_dir is not None
    items = [
        json.loads(line)["text"]
        for line in (store_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not items:
        return []
    vecs = np.load(store_dir / "vecs.npy")
    q_vec = client.embed([query], is_query=True, purpose="retrieve_embed")[0]
    order = np.argsort(-(vecs @ q_vec))
    ranked = [items[int(i)] for i in order]
    return budget.pack_greedy(ranked, budget_tokens=budget_tokens, max_items=max_items)


def export_store_entries(conv_id: str, store_dir: Path) -> list[str]:
    p = store_dir / "items.jsonl"
    if not p.exists():
        return []
    return [json.loads(line)["text"] for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
