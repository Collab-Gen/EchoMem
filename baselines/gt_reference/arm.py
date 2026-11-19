"""Ground-Truth Reference (GT) condition (§3.5): delivers only the annotated target memory `m_i`."""
from __future__ import annotations

import json
import os
from pathlib import Path

IS_RAW_DIALOGUE_STORE = False


def build(conv_id: str, sessions: list[dict], store_dir: Path) -> None:
    store_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(os.environ.get("ECHOMEM_DATA_DIR", "./data"))
    mapping: dict[str, str] = {}
    fp = data_dir / "instances.jsonl"
    if fp.exists():
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if d["conv_id"] == conv_id:
                mapping[d["question"]] = d["target_memory"]
    (store_dir / "gt_map.json").write_text(json.dumps(mapping, ensure_ascii=False), encoding="utf-8")


def retrieve(
    conv_id: str,
    query: str,
    budget_tokens: int = 2048,
    max_items: int = 10,
    store_dir: Path | None = None,
) -> list[str]:
    assert store_dir is not None
    mapping = json.loads((store_dir / "gt_map.json").read_text(encoding="utf-8"))
    m = mapping.get(query)
    return [m] if m else []


def export_store_entries(conv_id: str, store_dir: Path) -> list[str]:
    p = store_dir / "gt_map.json"
    return list(json.loads(p.read_text(encoding="utf-8")).values()) if p.exists() else []
