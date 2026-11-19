"""Minimal template for plugging your own memory system into EchoMem.

Required functions:
1. `build(conv_id, sessions, store_dir)` -> None
2. `retrieve(conv_id, query, budget_tokens, max_items, store_dir)` -> list[str]

Optional function (for automated BHR store-retention auditing):
3. `export_store_entries(conv_id, store_dir)` -> list[str]
"""
from __future__ import annotations

import json
from pathlib import Path

from echomem import budget, client

# Set True ONLY if your store keeps verbatim raw dialogue turns/chunks without LLM rewriting
IS_RAW_DIALOGUE_STORE = False


def build(conv_id: str, sessions: list[dict], store_dir: Path) -> None:
    """Ingest `sessions` once for `conv_id` and persist your memory index under `store_dir`."""
    store_dir.mkdir(parents=True, exist_ok=True)

    # Replace with your own memory extraction / indexing logic:
    entries: list[str] = []
    for session in sessions:
        for msg in session["messages"]:
            if msg["role"] == "user" and msg["text"].strip():
                entries.append(msg["text"].strip())

    vectors = client.embed(entries, is_query=False, purpose="build_embed")
    (store_dir / "entries.json").write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
    import numpy as np

    np.save(store_dir / "vectors.npy", vectors)


def retrieve(
    conv_id: str,
    query: str,
    budget_tokens: int = 2048,
    max_items: int = 10,
    store_dir: Path | None = None,
) -> list[str]:
    """Return <= `max_items` memory strings totaling <= `budget_tokens` (`cl100k_base`)."""
    assert store_dir is not None
    import numpy as np

    entries: list[str] = json.loads((store_dir / "entries.json").read_text(encoding="utf-8"))
    if not entries:
        return []
    vectors = np.load(store_dir / "vectors.npy")
    q_vec = client.embed([query], is_query=True, purpose="retrieve_embed")[0]
    sims = vectors @ q_vec
    ranked = [entries[i] for i in np.argsort(-sims)]
    return budget.pack_greedy(ranked, budget_tokens=budget_tokens, max_items=max_items)


def export_store_entries(conv_id: str, store_dir: Path) -> list[str]:
    """Return all stored text entries in `conv_id` so EchoMem can compute BHR."""
    p = store_dir / "entries.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
