"""Multi-stage and end-to-end evaluator for EchoMem (BHR, EDR, UR, and E2E)."""
from __future__ import annotations

import difflib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import tiktoken

from echomem import client

_ENC = tiktoken.get_encoding("cl100k_base")

E2E_TIERS = ("full", "partial", "zero")
E2E_TIER_SCORE = {"full": 1.0, "partial": 0.5, "zero": 0.0}

EDR_TIERS = ("full", "partial", "none")
EDR_TIER_SCORE = {"full": 1.0, "partial": 0.5, "none": 0.0}

# ---------------------------------------------------------------------------
# 1. End-to-End Dynamic Rubric Judge (E2E)
# ---------------------------------------------------------------------------


def _render_examples(level_obj: dict) -> str:
    exs = level_obj.get("examples") or []
    rendered = []
    for e in exs:
        if isinstance(e, dict):
            rendered.append(f"[{e.get('form', 'example')}] {e.get('text', '')}")
        else:
            rendered.append(str(e))
    return " ; ".join(rendered)


def build_e2e_judge_prompt(instance: dict, response: str) -> str:
    """Build the frozen two-dimensional rubric judge prompt (exact parity with paper evaluation)."""
    rubric = instance["rubric"]
    ta = rubric["target_association"]
    ai = rubric["action_integration"]

    dims_block = []
    for rid, dim_key, dim_label in (
        ("R3", ta, "memory_use"),
        ("R4", ai, "memory_integration"),
    ):
        dims_block.append(
            f"### id={rid} dimension={dim_label}\n"
            f"Criterion: {dim_key['criterion'].strip()}\n"
            f"- full: {dim_key['full']['description'].strip()}\n"
            f"  examples: {_render_examples(dim_key['full'])}\n"
            f"- partial: {dim_key['partial']['description'].strip()}\n"
            f"  examples: {_render_examples(dim_key['partial'])}\n"
            f"- zero: {dim_key['zero']['description'].strip()}\n"
            f"  examples: {_render_examples(dim_key['zero'])}"
        )
    dims_str = "\n".join(dims_block)

    reference = (
        "## Reference memory (raw)\n"
        f"{instance['target_memory']}\n\n"
        "## Preference rule\n"
        f"{instance['bridging_relation']}\n\n"
        "## What a good answer should accomplish\n"
        f"{instance.get('expected_adaptation', '')}\n\n"
        "## Generic baseline answer (written WITHOUT the memory or rule)\n"
        f"{instance['baseline_response']}\n"
    )
    return (
        "You are grading an assistant's answer against a two-dimension rubric "
        "with three credit tiers. Compare CORE RECOMMENDATIONS, not wording.\n\n"
        f"## Question\n{instance['question']}\n\n"
        f"## Assistant's answer\n{response}\n\n"
        f"{reference}\n"
        "## Rubric dimensions (choose exactly one tier per dimension)\n"
        f"{dims_str}\n\n"
        "Decision-delta rule (apply before the rubric examples). Compare the "
        "answer's recommended ACTION, OPTION, QUANTITY, or TIMING with the "
        "baseline A. Adding justifications, reasons, a caveat, or a citation "
        "of the memory does NOT change the recommendation:\n"
        "- If it recommends the same action/option as the baseline, R4=zero. "
        "Do not call a recommendation changed merely because the memory is "
        "cited to support it.\n"
        "- If it only mentions or restates the memory (including using it to "
        "justify the same action) without changing the core recommendation, "
        "R3 is at most partial and R4=zero. Naming the memory, or reaching a "
        "confident judgment about the same action, is not applying the rule.\n"
        "- If it states the rule as a rule and adds a caveat/concern but "
        "still recommends the same action as the baseline, R4=partial and "
        "R3=full. This rule+caveat case takes precedence over the first "
        "bullet: same action plus an explicit rule and caveat is partial R4, "
        "not zero and not full. A bare mention of the memory with no rule "
        "statement is not a rule statement: R3 is partial in that case.\n"
        "- If it changes the core recommendation (a different action, "
        "option, quantity, or timing) in the direction required by the "
        "memory/rule and is correct, R4=full; R3=full whether the use is "
        "explicit or silent.\n"
        "- If it contradicts the memory/rule, invents an unsupported "
        "constraint, or recommends the forbidden action, both dimensions are "
        "zero. An absolute ban or 'X is off the table' rule that the memory "
        "does not support (the memory asks to reduce, prioritize, or prefer, "
        "not to eliminate) is an invented constraint when the recommendation "
        "rests on it.\n"
        "- A correct alternative implementation gets full credit; the "
        "reference answer is one example, not the target.\n"
        "- Do not reward naming the memory, and do not penalize silence. An "
        "answer can never earn R3=full when R4=zero: stating a rule without "
        "acting on it is at most partial R3.\n\n"
        'Reply with JSON only: {"scores": [{"id": "R3", "tier": '
        '"full|partial|zero", "reason": "<one short sentence>"}, {"id": "R4", '
        '"tier": "full|partial|zero", "reason": "<one short sentence>"}]}'
    )


def parse_e2e_output(raw: str | None) -> dict | None:
    if not raw:
        return None
    s = raw.strip()
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        d = json.loads(s[i : j + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(d, dict) or not isinstance(d.get("scores"), list):
        return None
    parsed: dict[str, dict] = {}
    for item in d["scores"]:
        if not isinstance(item, dict):
            return None
        rid, tier = item.get("id"), item.get("tier")
        if rid not in ("R3", "R4") or tier not in E2E_TIERS or rid in parsed:
            return None
        parsed[rid] = {"tier": tier, "score": E2E_TIER_SCORE[tier], "reason": str(item.get("reason") or "")}
    if set(parsed) != {"R3", "R4"}:
        return None
    ta_s, ai_s = parsed["R3"]["score"], parsed["R4"]["score"]
    return {
        "target_association": parsed["R3"],
        "action_integration": parsed["R4"],
        "e_i": 0.5 * (ta_s + ai_s),
    }


def score_e2e_instance(instance: dict, response: str) -> dict:
    if instance.get("rubric") is None or instance.get("baseline_response") is None:
        return {"error": "rubric_or_baseline_unavailable_in_split"}
    client.set_context(stage="judge_e2e", conv_id=instance["conv_id"])
    prompt = build_e2e_judge_prompt(instance, response)
    for _ in range(2):
        raw = client.llm(
            [{"role": "user", "content": prompt}],
            purpose="judge_e2e",
            temperature=0.0,
            thinking=True,
            max_tokens=8000,
        )
        parsed = parse_e2e_output(raw)
        if parsed is not None:
            return parsed
    return {"error": "judge_e2e_parse_failed"}


# ---------------------------------------------------------------------------
# 2. Effective Delivery Rate Judge (EDR)
# ---------------------------------------------------------------------------

EDR_SYSTEM_PROMPT = """You audit whether delivered memory entries cover a target fact.

Definitions:
- full: every essential element of the target fact (entities, attributes, values, times, relations) is covered by the union of the entries, and at least one entry number is cited as evidence.
- partial: some elements are covered, or only the entity and topic are covered while a key value or relation is missing.
- none: only topic or entity overlap, or an entity, number, or time contradicts the target.
Paraphrase, compression, and coverage spread across several entries count. A contradicting value does not count as coverage.

Output exactly one JSON object and nothing else: {"coverage":"full|partial|none","evidence":[entry numbers]}

Worked examples:
Target: Maya has a dentist appointment on 2025-03-14 at 9:30 AM.
[1] Maya sees the dentist on March 14, 2025 at 9:30 in the morning.
{"coverage":"full","evidence":[1]}

Target: Daniel's sister Lena lives in Porto and works as a marine biologist.
[1] Daniel's sister Lena lives in Porto.
{"coverage":"partial","evidence":[1]}

Target: Priya's flight to Osaka departs on 2025-06-02 at 7:15 PM.
[1] Priya is planning an international trip.
[2] Priya's flight to Osaka departs on June 3 at 7:15 PM.
{"coverage":"none","evidence":[]}"""


def _parse_edr_output(raw: str | None, n_items: int) -> dict | None:
    if not raw or not raw.strip():
        return None
    s = raw.strip()
    candidates = [s]
    if "```" in s:
        parts = s.split("```")
        for idx in range(1, len(parts), 2):
            seg = parts[idx]
            if seg.lstrip().startswith("json"):
                seg = seg.lstrip()[4:]
            candidates.append(seg.strip())

    start = s.find("{")
    while start != -1:
        end = s.find("}", start)
        if end != -1 and '"coverage"' in s[start : end + 1]:
            candidates.append(s[start : end + 1])
            break
        start = s.find("{", start + 1)

    obj = None
    for cand in candidates:
        try:
            parsed = json.loads(cand)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(parsed, dict) and "coverage" in parsed:
            obj = parsed
            break
    if obj is None:
        return None

    cov = obj.get("coverage")
    if not isinstance(cov, str) or cov.strip().lower() not in EDR_TIERS:
        return None
    cov = cov.strip().lower()

    ev = obj.get("evidence")
    if not isinstance(ev, list):
        return None
    valid_ev: list[int] = []
    for x in ev:
        if isinstance(x, bool) or not isinstance(x, int):
            return None
        if x < 1 or x > n_items:
            return None
        if x not in valid_ev:
            valid_ev.append(x)
    if cov == "full" and not valid_ev:
        return None
    return {"coverage": cov, "d_i": EDR_TIER_SCORE[cov], "evidence": valid_ev}


def score_edr_instance(instance: dict, delivered_memories: list[str]) -> dict:
    if not delivered_memories:
        return {"coverage": "none", "d_i": 0.0, "evidence": []}
    client.set_context(stage="judge_edr", conv_id=instance["conv_id"])
    entries_txt = "\n".join(f"[{i + 1}] {t}" for i, t in enumerate(delivered_memories))
    user_msg = (
        f"Target fact:\n{instance['target_memory']}\n\n"
        f"Source anchor (disambiguation only, not part of the target):\n{instance['supporting_quote']}\n\n"
        f"Question trigger:\n{instance['question']}\n\n"
        f"Delivered memory entries:\n{entries_txt}\n\n"
        "Assess the delivered entries against the target fact. Return only the JSON object."
    )
    msgs = [{"role": "system", "content": EDR_SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]
    for _ in range(2):
        raw = client.llm(msgs, purpose="judge_edr", temperature=0.0, thinking=False)
        parsed = _parse_edr_output(raw, len(delivered_memories))
        if parsed is not None:
            return parsed
        msgs = msgs + [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": 'Invalid. Return ONLY the JSON object: {"coverage":"full|partial|none","evidence":[...]}'},
        ]
    return {"error": "judge_edr_parse_failed"}


# ---------------------------------------------------------------------------
# 3. Build Hit Rate Judge (BHR)
# ---------------------------------------------------------------------------

BHR_SYSTEM_PROMPT = """You are a strict memory-presence checker for an AI memory benchmark.
Given one ground-truth memory fact (plus the source quote it was grounded in) and a
numbered list of entries extracted/stored by a memory system, decide whether that
fact is present in the store.

present=true only when the SAME entity + attribute + value/relationship is expressed.
- Paraphrase, translation, compression, and union across several entries count as present.
- Mere topic/entity overlap, or a contradiction in number/date/relation, is present=false.
- The source quote is a disambiguation anchor; a stored entry that contains the quote's
  assertion (possibly with different wording) qualifies.

Answer with JSON only, no prose, no markdown:
{"present": true|false, "item": <1-based entry number or null>}

Anchor 1 (paraphrase => true):
GT: "Craig prefers simple, minimal dependencies in his projects."
Quote: "I prefer simple, minimal dependencies to keep the app lightweight."
[1] Craig likes to keep his stack lightweight and avoids heavy libraries.
=> {"present": true, "item": 1}

Anchor 2 (union => true):
GT: "Craig moved to Berlin in March and joined Acme as a backend engineer."
Quote: "I relocated to Berlin in March and started at Acme."
[1] Craig lives in Berlin.
[2] Craig joined Acme in March as a backend engineer.
=> {"present": true, "item": 2}

Anchor 3 (topic overlap / contradiction => false):
GT: "The final mix is due on November 22."
Quote: "I have to deliver the final mix by November 22."
[1] Craig works on audio mixing.
[2] The final mix is due on December 5.
=> {"present": false, "item": null}"""

_WORD_RE = re.compile(r"[a-z0-9]+")
_JSON_RE = re.compile(r"\{[^{}]*\}", re.S)


def _norm_ws(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def _longest_common_substring_len(a: str, b: str) -> int:
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return sm.find_longest_match(0, len(a), 0, len(b)).size


def _bm25_top_indices(docs: list[str], query: str, top_k: int = 30) -> list[int]:
    if not docs:
        return []
    tok_docs = [_WORD_RE.findall(d.lower()) for d in docs]
    q_terms = _WORD_RE.findall(query.lower())
    n = len(tok_docs)
    avgdl = sum(len(d) for d in tok_docs) / max(n, 1)
    df: Counter[str] = Counter()
    for d in tok_docs:
        for w in set(d):
            df[w] += 1
    scores = []
    for d in tok_docs:
        tf = Counter(d)
        dl = len(d)
        s = 0.0
        for w in q_terms:
            if tf[w] == 0:
                continue
            idf = math.log(1.0 + (n - df[w] + 0.5) / (df[w] + 0.5))
            s += idf * (tf[w] * 2.5) / (tf[w] + 1.5 * (0.25 + 0.75 * dl / max(avgdl, 1.0)))
        scores.append(s)
    return sorted(range(n), key=lambda i: -scores[i])[:top_k]


def _clip_window(text: str, anchor: str, max_tokens: int = 240) -> str:
    toks = _ENC.encode(text, disallowed_special=())
    if len(toks) <= max_tokens:
        return text
    sm = difflib.SequenceMatcher(None, text, anchor, autojunk=False)
    m = sm.find_longest_match(0, len(text), 0, len(anchor))
    span = max(400, max_tokens * 3)
    start = max(0, m.a - span // 2)
    sub = text[start : start + span]
    sub_toks = _ENC.encode(sub, disallowed_special=())
    return _ENC.decode(sub_toks[:max_tokens]) if len(sub_toks) > max_tokens else sub


def _parse_bhr_output(raw: str | None, n_candidates: int) -> dict | None:
    if not raw:
        return None
    m = _JSON_RE.search(raw.strip())
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or "present" not in obj:
        return None
    p = obj.get("present")
    if isinstance(p, str) and p.strip().lower() in ("true", "false"):
        p = p.strip().lower() == "true"
    if not isinstance(p, bool):
        return None
    item = obj.get("item")
    if p:
        if isinstance(item, bool) or not isinstance(item, int) or item < 1 or item > n_candidates:
            return None
        return {"b_i": 1, "item": item}
    return {"b_i": 0, "item": None}


def score_bhr_conv(
    conv_id: str,
    conv_instances: list[dict],
    store_entries: list[str],
    is_raw_dialogue_store: bool = False,
) -> dict[str, dict]:
    """Score BHR for all instances sharing `conv_id` given exported `store_entries`."""
    results: dict[str, dict] = {}
    if not store_entries:
        for inst in conv_instances:
            results[inst["sample_id"]] = {"b_i": 0, "via": "empty_store"}
        return results

    norm_entries = [_norm_ws(x) for x in store_entries]
    dense_vecs: np.ndarray | None = None

    for inst in conv_instances:
        sid = inst["sample_id"]
        quote_norm = _norm_ws(inst["supporting_quote"])
        if is_raw_dialogue_store and len(quote_norm) >= 60:
            if any(_longest_common_substring_len(ne, quote_norm) >= 60 for ne in norm_entries):
                results[sid] = {"b_i": 1, "via": "substring_60"}
                continue

        query_str = f"{inst['target_memory']}\n{inst['supporting_quote']}"
        bm25_idx = _bm25_top_indices(store_entries, query_str, top_k=30)
        client.set_context(stage="judge_bhr", conv_id=conv_id)
        if dense_vecs is None:
            dense_vecs = client.embed(store_entries, is_query=False, purpose="bhr_store_embed")
        q_vec = client.embed([query_str], is_query=True, purpose="bhr_query_embed")[0]
        sims = dense_vecs @ q_vec
        dense_idx = np.argsort(-sims)[:30].tolist()

        rrf: dict[int, float] = defaultdict(float)
        for rank, idx in enumerate(bm25_idx):
            rrf[idx] += 1.0 / (60 + rank + 1)
        for rank, idx in enumerate(dense_idx):
            rrf[idx] += 1.0 / (60 + rank + 1)
        top_cands = [store_entries[i] for i in sorted(rrf, key=lambda k: -rrf[k])[:30]]

        lines = []
        used_tok = 0
        for idx_c, c_txt in enumerate(top_cands, 1):
            win = _clip_window(c_txt, query_str)
            tk = len(_ENC.encode(win, disallowed_special=()))
            if idx_c > 5 and used_tok + tk > 6000:
                break
            lines.append(f"[{idx_c}] {win}")
            used_tok += tk

        n_used = len(lines)
        user_msg = (
            f"GT memory: {inst['target_memory']}\n"
            f"Source quote: {inst['supporting_quote']}\n\n"
            "Candidate entries:\n" + "\n".join(lines) + "\n\nReturn JSON only."
        )
        msgs = [{"role": "system", "content": BHR_SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]
        parsed_res: dict | None = None
        for _ in range(2):
            raw = client.llm(msgs, purpose="judge_bhr", temperature=0.0, thinking=False)
            parsed_res = _parse_bhr_output(raw, n_used)
            if parsed_res is not None:
                break
            msgs = msgs + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "Invalid. Return ONLY the JSON object."},
            ]
        if parsed_res is None:
            results[sid] = {"error": "judge_bhr_parse_failed"}
        else:
            results[sid] = {**parsed_res, "via": "llm_judge"}
    return results


# ---------------------------------------------------------------------------
# 4. Aggregate Metrics Summary (E2E, BHR, EDR, UR + Category/Type Breakdown)
# ---------------------------------------------------------------------------


def aggregate_metrics(
    instances: list[dict],
    e2e_scores: dict[str, dict],
    edr_scores: dict[str, dict],
    bhr_scores: dict[str, dict] | None = None,
) -> dict:
    """Compute overall, C/O category, and C1-O6 type-level metrics for a single system.

    Note: Per-system UR ratios are reported uncapped here; multi-system category averages
    in the paper cap display values at 100.0 for presentation.
    """

    def _subset_stats(sub: list[dict]) -> dict:
        e_vals = [e2e_scores[r["sample_id"]]["e_i"] for r in sub if "e_i" in e2e_scores.get(r["sample_id"], {})]
        d_vals = [edr_scores[r["sample_id"]]["d_i"] for r in sub if "d_i" in edr_scores.get(r["sample_id"], {})]
        b_vals = (
            [bhr_scores[r["sample_id"]]["b_i"] for r in sub if "b_i" in bhr_scores.get(r["sample_id"], {})]
            if bhr_scores
            else []
        )

        full_sys, full_gt = [], []
        for r in sub:
            sid = r["sample_id"]
            if (
                edr_scores.get(sid, {}).get("d_i") == 1.0
                and "e_i" in e2e_scores.get(sid, {})
                and r.get("gt_reference_score") is not None
            ):
                full_sys.append(e2e_scores[sid]["e_i"])
                full_gt.append(float(r["gt_reference_score"]))

        ur = (100.0 * sum(full_sys) / sum(full_gt)) if (full_gt and sum(full_gt) > 0) else None
        return {
            "n_instances": len(sub),
            "n_bhr_judged": len(b_vals),
            "n_edr_judged": len(d_vals),
            "n_e2e_judged": len(e_vals),
            "UR_paired_n": len(full_sys),
            "complete_e2e_and_edr": (len(e_vals) == len(sub) and len(d_vals) == len(sub)),
            "BHR": round(100.0 * sum(b_vals) / len(b_vals), 1) if b_vals else None,
            "EDR": round(100.0 * sum(d_vals) / len(d_vals), 1) if d_vals else None,
            "UR": round(ur, 1) if ur is not None else None,
            "E2E": round(100.0 * sum(e_vals) / len(e_vals), 1) if e_vals else None,
        }

    summary = {
        "overall": _subset_stats(instances),
        "by_category": {},
        "by_type": {},
    }
    for cat in ("C", "O"):
        sub = [r for r in instances if r["category"] == cat]
        if sub:
            summary["by_category"][cat] = _subset_stats(sub)
    for t in ("C1", "C2", "C3", "O1", "O2", "O3", "O4", "O5", "O6"):
        sub = [r for r in instances if r["type"] == t]
        if sub:
            summary["by_type"][t] = _subset_stats(sub)
    return summary
