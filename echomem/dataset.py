"""Dataset loader for EchoMem dialogue segments and evaluation instances."""
from __future__ import annotations

import json
import re
from pathlib import Path

_ARTIFACT_RE = re.compile(r"->->\s*[\d,]+")

INSTANCES_FILE = "instances.jsonl"


def strip_artifacts(text: str) -> str:
    return _ARTIFACT_RE.sub(" ", text).strip()


def _iter_raw_batches(raw: list) -> list[dict]:
    batches: list[dict] = []
    for item in raw:
        if isinstance(item, dict) and "turns" in item:
            batches.append(item)
        elif isinstance(item, dict):
            for val in item.values():
                if isinstance(val, list):
                    batches.extend(b for b in val if isinstance(b, dict) and "turns" in b)
    return batches


def split_tag(split: str) -> str:
    """Return a filesystem-safe tag for artifact filenames (supports custom JSONL split paths)."""
    if split in ("all", "main_1006", "extended_303"):
        return split
    stem = Path(split).stem
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_")
    return safe or "custom"


def dialogue_path(data_dir: Path, conv_id: str) -> Path:
    tier, cid = conv_id.split("#", 1)
    return Path(data_dir) / "dialogues" / tier / cid / "chat.json"


def load_dialogue(data_dir: Path, conv_id: str) -> list[dict]:
    """Load ordered sessions for `conv_id` as [{"time_anchor": str|None, "messages": [{"role", "text"}, ...]}]."""
    p = dialogue_path(data_dir, conv_id)
    raw = json.loads(p.read_text(encoding="utf-8"))
    sessions: list[dict] = []
    for b in _iter_raw_batches(raw):
        messages: list[dict] = []
        t_anchor = b.get("time_anchor")
        for turn in b.get("turns", []):
            for msg in turn:
                if t_anchor is None and msg.get("time_anchor"):
                    t_anchor = msg["time_anchor"]
                messages.append(
                    {
                        "role": msg.get("role") or "unknown",
                        "text": strip_artifacts(msg.get("content", "")),
                    }
                )
        sessions.append({"time_anchor": t_anchor, "messages": messages})
    return sessions


def load_instances(data_dir: Path, split: str = "all") -> list[dict]:
    """Load benchmark instances from `instances.jsonl`.

    `split`:
      - `"all"` (default): all 1,309 EchoMem instances (`18K` to `193K` tokens)
      - `"main_1006"`: the 1,006 instances with `history_tokens <= 100K` (`subset == "main_1006"`)
      - `"extended_303"`: the 303 instances with `100K < history_tokens <= 193K` (`subset == "extended_303"`)
      - or a custom path to a JSONL file
    """
    data_dir = Path(data_dir)
    if split in ("all", "main_1006", "extended_303"):
        fp = data_dir / INSTANCES_FILE
    else:
        fp = Path(split)
        if not fp.exists():
            raise ValueError(
                f"Unknown split {split!r}; expected 'all', 'main_1006', 'extended_303', or a valid JSONL path."
            )

    rows: list[dict] = []
    with open(fp, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if split in ("main_1006", "extended_303") and r.get("subset") != split:
                continue
            rows.append(r)
    return rows
